from typing import Sequence
from ..libllaisys import LIB_LLAISYS
from ..libllaisys import DeviceType, DataType, MemcpyKind
from ..tensor import Tensor
from ..ops import Ops
from ..runtime import RuntimeAPI

from pathlib import Path
import json
import math
import safetensors
import torch


_TORCH_DTYPE = {
    DataType.F32: torch.float32,
    DataType.F16: torch.float16,
    DataType.BF16: torch.bfloat16,
}


def _dtype_from_torch(t: torch.dtype) -> DataType:
    if t == torch.float32:
        return DataType.F32
    if t == torch.float16:
        return DataType.F16
    if t == torch.bfloat16:
        return DataType.BF16
    raise ValueError(f"Unsupported torch dtype: {t}")


class Qwen2:
    def __init__(self, model_path, device: DeviceType = DeviceType.CPU):
        self.device = device
        self.api = RuntimeAPI(device)
        model_path = Path(model_path)

        with open(model_path / "config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)

        self.nlayer = cfg["num_hidden_layers"]
        self.hs = cfg["hidden_size"]
        self.nh = cfg["num_attention_heads"]
        self.nkvh = cfg["num_key_value_heads"]
        self.dh = self.hs // self.nh
        self.di = cfg["intermediate_size"]
        self.voc = cfg["vocab_size"]
        self.eps = cfg["rms_norm_eps"]
        self.theta = cfg["rope_theta"]
        self.end_token = cfg.get("eos_token_id", 151643)

        # collect raw weights (torch tensors as memory containers)
        raw = {}
        for file in sorted(model_path.glob("*.safetensors")):
            data_ = safetensors.safe_open(file, framework="pt", device="cpu")
            for name_ in data_.keys():
                raw[name_] = data_.get_tensor(name_)

        self._buffers = []  # keep torch tensors alive for their memory
        self.weights = {}

        def wrap(name):
            t = raw[name].contiguous()
            self._buffers.append(t)
            dt = _dtype_from_torch(t.dtype)
            lt = Tensor(tuple(t.shape), dtype=dt, device=self.device)
            self.api.memcpy_sync(
                lt.data_ptr(), t.data_ptr(),
                t.numel() * t.element_size(), MemcpyKind.H2H,
            )
            return lt

        self.in_embed = wrap("model.embed_tokens.weight")
        self.out_norm = wrap("model.norm.weight")
        if "lm_head.weight" in raw:
            self.out_embed = wrap("lm_head.weight")
        else:
            self.out_embed = self.in_embed

        self.layers = []
        for i in range(self.nlayer):
            p = f"model.layers.{i}."
            self.layers.append({
                "attn_norm": wrap(p + "input_layernorm.weight"),
                "q_w": wrap(p + "self_attn.q_proj.weight"),
                "q_b": wrap(p + "self_attn.q_proj.bias"),
                "k_w": wrap(p + "self_attn.k_proj.weight"),
                "k_b": wrap(p + "self_attn.k_proj.bias"),
                "v_w": wrap(p + "self_attn.v_proj.weight"),
                "v_b": wrap(p + "self_attn.v_proj.bias"),
                "o_w": wrap(p + "self_attn.o_proj.weight"),
                "mlp_norm": wrap(p + "post_attention_layernorm.weight"),
                "gate_w": wrap(p + "mlp.gate_proj.weight"),
                "up_w": wrap(p + "mlp.up_proj.weight"),
                "down_w": wrap(p + "mlp.down_proj.weight"),
            })

        self.dtype = self.in_embed.dtype()
        self._tdt = _TORCH_DTYPE[self.dtype]
        self._empty_bias = Tensor((0,), dtype=self.dtype, device=self.device)

    def _new(self, shape):
        return Tensor(tuple(shape), dtype=self.dtype, device=self.device)

    def _to_torch(self, t: Tensor, shape):
        buf = torch.empty(shape, dtype=self._tdt)
        self.api.memcpy_sync(
            buf.data_ptr(), t.data_ptr(),
            buf.numel() * buf.element_size(), MemcpyKind.H2H,
        )
        return buf

    def _from_torch(self, buf: torch.Tensor) -> Tensor:
        buf = buf.contiguous()
        lt = Tensor(tuple(buf.shape), dtype=self.dtype, device=self.device)
        self.api.memcpy_sync(
            lt.data_ptr(), buf.data_ptr(),
            buf.numel() * buf.element_size(), MemcpyKind.H2H,
        )
        return lt

    def _idx_tensor(self, ids):
        t = torch.tensor(ids, dtype=torch.int64).contiguous()
        lt = Tensor((len(ids),), dtype=DataType.I64, device=self.device)
        self.api.memcpy_sync(
            lt.data_ptr(), t.data_ptr(),
            t.numel() * t.element_size(), MemcpyKind.H2H,
        )
        return lt

    def _forward(self, token_ids, positions, kcache, vcache):
        ntok = len(token_ids)
        scale = 1.0 / math.sqrt(self.dh)

        idx = self._idx_tensor(token_ids)
        x = self._new((ntok, self.hs))
        Ops.embedding(x, idx, self.in_embed)

        pos = self._idx_tensor(positions)

        for li, lyr in enumerate(self.layers):
            xn = self._new((ntok, self.hs))
            Ops.rms_norm(xn, x, lyr["attn_norm"], self.eps)

            q = self._new((ntok, self.nh * self.dh))
            k = self._new((ntok, self.nkvh * self.dh))
            v = self._new((ntok, self.nkvh * self.dh))
            Ops.linear(q, xn, lyr["q_w"], lyr["q_b"])
            Ops.linear(k, xn, lyr["k_w"], lyr["k_b"])
            Ops.linear(v, xn, lyr["v_w"], lyr["v_b"])

            q3 = q.view(ntok, self.nh, self.dh)
            k3 = k.view(ntok, self.nkvh, self.dh)
            v3 = v.view(ntok, self.nkvh, self.dh)

            q_r = self._new((ntok, self.nh, self.dh))
            k_r = self._new((ntok, self.nkvh, self.dh))
            Ops.rope(q_r, q3, pos, self.theta)
            Ops.rope(k_r, k3, pos, self.theta)

            k_new = self._to_torch(k_r, (ntok, self.nkvh, self.dh))
            v_new = self._to_torch(v3, (ntok, self.nkvh, self.dh))
            if kcache[li] is None:
                kcache[li] = k_new
                vcache[li] = v_new
            else:
                kcache[li] = torch.cat([kcache[li], k_new], dim=0)
                vcache[li] = torch.cat([vcache[li], v_new], dim=0)
            kvlen = kcache[li].shape[0]

            K = self._from_torch(kcache[li])
            V = self._from_torch(vcache[li])

            attn = self._new((ntok, self.nh, self.dh))
            Ops.self_attention(attn, q_r, K, V, scale)

            attn2 = attn.view(ntok, self.nh * self.dh)
            o = self._new((ntok, self.hs))
            Ops.linear(o, attn2, lyr["o_w"], self._empty_bias)

            x2 = self._new((ntok, self.hs))
            Ops.add(x2, x, o)
            x = x2

            xn2 = self._new((ntok, self.hs))
            Ops.rms_norm(xn2, x, lyr["mlp_norm"], self.eps)

            gate = self._new((ntok, self.di))
            up = self._new((ntok, self.di))
            Ops.linear(gate, xn2, lyr["gate_w"], self._empty_bias)
            Ops.linear(up, xn2, lyr["up_w"], self._empty_bias)

            g = self._new((ntok, self.di))
            Ops.swiglu(g, gate, up)

            down = self._new((ntok, self.hs))
            Ops.linear(down, g, lyr["down_w"], self._empty_bias)

            x3 = self._new((ntok, self.hs))
            Ops.add(x3, x, down)
            x = x3

        xn = self._new((ntok, self.hs))
        Ops.rms_norm(xn, x, self.out_norm, self.eps)

        last = xn.slice(0, ntok - 1, ntok)  # [1, hs]
        logits = self._new((1, self.voc))
        Ops.linear(logits, last, self.out_embed, self._empty_bias)

        max_idx = Tensor((1,), dtype=DataType.I64, device=self.device)
        max_val = self._new((1,))
        Ops.argmax(max_idx, max_val, logits.view(self.voc))
        out_id = self._to_torch_i64(max_idx)
        return int(out_id[0])

    def _to_torch_i64(self, t: Tensor):
        buf = torch.empty((1,), dtype=torch.int64)
        self.api.memcpy_sync(
            buf.data_ptr(), t.data_ptr(),
            buf.numel() * buf.element_size(), MemcpyKind.H2H,
        )
        return buf

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 0.8,
        temperature: float = 0.8,
    ):
        tokens = list(inputs)
        kcache = [None] * self.nlayer
        vcache = [None] * self.nlayer

        if max_new_tokens is None:
            max_new_tokens = 128

        # prefill
        positions = list(range(len(tokens)))
        nxt = self._forward(tokens, positions, kcache, vcache)
        tokens.append(nxt)
        if nxt == self.end_token:
            return tokens

        # decode
        for _ in range(max_new_tokens - 1):
            pos = [len(tokens) - 1]
            nxt = self._forward([tokens[-1]], pos, kcache, vcache)
            tokens.append(nxt)
            if nxt == self.end_token:
                break

        return tokens
