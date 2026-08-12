#include "op.hpp"

#include "../../utils.hpp"

#include <cmath>

namespace llaisys::ops {

template <typename T>
static void swiglu_(T *out, const T *gate, const T *up, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float g = llaisys::utils::cast<float>(gate[i]);
        float u = llaisys::utils::cast<float>(up[i]);
        float silu = g / (1.0f + std::exp(-g));
        out[i] = llaisys::utils::cast<T>(u * silu);
    }
}

void swiglu(tensor_t out, tensor_t gate, tensor_t up) {
    CHECK_SAME_DEVICE(out, gate, up);
    CHECK_SAME_SHAPE(out->shape(), gate->shape(), up->shape());
    CHECK_SAME_DTYPE(out->dtype(), gate->dtype(), up->dtype());
    ASSERT(out->isContiguous() && gate->isContiguous() && up->isContiguous(),
           "SwiGLU: all tensors must be contiguous.");

    size_t n = out->numel();
    switch (out->dtype()) {
    case LLAISYS_DTYPE_F32:
        return swiglu_(reinterpret_cast<float *>(out->data()),
                       reinterpret_cast<const float *>(gate->data()),
                       reinterpret_cast<const float *>(up->data()), n);
    case LLAISYS_DTYPE_F16:
        return swiglu_(reinterpret_cast<llaisys::fp16_t *>(out->data()),
                       reinterpret_cast<const llaisys::fp16_t *>(gate->data()),
                       reinterpret_cast<const llaisys::fp16_t *>(up->data()), n);
    case LLAISYS_DTYPE_BF16:
        return swiglu_(reinterpret_cast<llaisys::bf16_t *>(out->data()),
                       reinterpret_cast<const llaisys::bf16_t *>(gate->data()),
                       reinterpret_cast<const llaisys::bf16_t *>(up->data()), n);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(out->dtype());
    }
}
} // namespace llaisys::ops
