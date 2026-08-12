#include "op.hpp"

#include "../../utils.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace llaisys::ops {

// q:   [qlen, nh, hd]
// k,v: [kvlen, nkvh, hd]
// out: [qlen, nh, hd]
// Causal mask: query i attends to key j iff j <= i + (kvlen - qlen).
template <typename T>
static void self_attention_(T *out, const T *q, const T *k, const T *v,
                            size_t qlen, size_t kvlen, size_t nh, size_t nkvh,
                            size_t hd, float scale) {
    size_t group = nh / nkvh; // GQA: heads per kv head
    std::vector<float> scores(kvlen);
    ptrdiff_t diag = static_cast<ptrdiff_t>(kvlen) - static_cast<ptrdiff_t>(qlen);

    for (size_t h = 0; h < nh; h++) {
        size_t kvh = h / group;
        for (size_t i = 0; i < qlen; i++) {
            const T *qvec = q + (i * nh + h) * hd;
            ptrdiff_t last = static_cast<ptrdiff_t>(i) + diag; // inclusive key limit

            // scores = q . k * scale, with causal mask
            float maxv = -std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < kvlen; j++) {
                if (static_cast<ptrdiff_t>(j) > last) {
                    scores[j] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                const T *kvec = k + (j * nkvh + kvh) * hd;
                float acc = 0.0f;
                for (size_t d = 0; d < hd; d++) {
                    acc += llaisys::utils::cast<float>(qvec[d]) * llaisys::utils::cast<float>(kvec[d]);
                }
                acc *= scale;
                scores[j] = acc;
                if (acc > maxv) {
                    maxv = acc;
                }
            }

            // softmax over valid keys
            float sum = 0.0f;
            for (size_t j = 0; j < kvlen; j++) {
                if (scores[j] == -std::numeric_limits<float>::infinity()) {
                    scores[j] = 0.0f;
                } else {
                    scores[j] = std::exp(scores[j] - maxv);
                    sum += scores[j];
                }
            }
            float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

            // weighted sum of v
            T *ovec = out + (i * nh + h) * hd;
            for (size_t d = 0; d < hd; d++) {
                float acc = 0.0f;
                for (size_t j = 0; j < kvlen; j++) {
                    if (scores[j] != 0.0f) {
                        const T *vvec = v + (j * nkvh + kvh) * hd;
                        acc += scores[j] * llaisys::utils::cast<float>(vvec[d]);
                    }
                }
                ovec[d] = llaisys::utils::cast<T>(acc * inv);
            }
        }
    }
}

void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
           "SelfAttention: all tensors must be contiguous.");

    size_t qlen = q->shape()[0];
    size_t nh = q->shape()[1];
    size_t hd = q->shape()[2];
    size_t kvlen = k->shape()[0];
    size_t nkvh = k->shape()[1];

    switch (attn_val->dtype()) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(reinterpret_cast<float *>(attn_val->data()),
                               reinterpret_cast<const float *>(q->data()),
                               reinterpret_cast<const float *>(k->data()),
                               reinterpret_cast<const float *>(v->data()),
                               qlen, kvlen, nh, nkvh, hd, scale);
    case LLAISYS_DTYPE_F16:
        return self_attention_(reinterpret_cast<llaisys::fp16_t *>(attn_val->data()),
                               reinterpret_cast<const llaisys::fp16_t *>(q->data()),
                               reinterpret_cast<const llaisys::fp16_t *>(k->data()),
                               reinterpret_cast<const llaisys::fp16_t *>(v->data()),
                               qlen, kvlen, nh, nkvh, hd, scale);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(reinterpret_cast<llaisys::bf16_t *>(attn_val->data()),
                               reinterpret_cast<const llaisys::bf16_t *>(q->data()),
                               reinterpret_cast<const llaisys::bf16_t *>(k->data()),
                               reinterpret_cast<const llaisys::bf16_t *>(v->data()),
                               qlen, kvlen, nh, nkvh, hd, scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(attn_val->dtype());
    }
}
} // namespace llaisys::ops
