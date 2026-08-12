#include "op.hpp"

#include "../../utils.hpp"

#include <cstdint>

namespace llaisys::ops {

template <typename T>
static void argmax_(int64_t *max_idx, T *max_val, const T *vals, size_t n) {
    size_t best = 0;
    float best_v = llaisys::utils::cast<float>(vals[0]);
    for (size_t i = 1; i < n; i++) {
        float v = llaisys::utils::cast<float>(vals[i]);
        if (v > best_v) {
            best_v = v;
            best = i;
        }
    }
    max_idx[0] = static_cast<int64_t>(best);
    max_val[0] = vals[best];
}

void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    CHECK_SAME_DEVICE(max_idx, max_val, vals);
    ASSERT(vals->isContiguous(), "Argmax: vals must be contiguous.");
    ASSERT(max_idx->dtype() == LLAISYS_DTYPE_I64, "Argmax: max_idx must be int64.");
    ASSERT(max_val->dtype() == vals->dtype(), "Argmax: max_val dtype must match vals.");

    size_t n = vals->numel();
    int64_t *idx_ptr = reinterpret_cast<int64_t *>(max_idx->data());
    switch (vals->dtype()) {
    case LLAISYS_DTYPE_F32:
        return argmax_(idx_ptr, reinterpret_cast<float *>(max_val->data()),
                       reinterpret_cast<const float *>(vals->data()), n);
    case LLAISYS_DTYPE_F16:
        return argmax_(idx_ptr, reinterpret_cast<llaisys::fp16_t *>(max_val->data()),
                       reinterpret_cast<const llaisys::fp16_t *>(vals->data()), n);
    case LLAISYS_DTYPE_BF16:
        return argmax_(idx_ptr, reinterpret_cast<llaisys::bf16_t *>(max_val->data()),
                       reinterpret_cast<const llaisys::bf16_t *>(vals->data()), n);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(vals->dtype());
    }
}
} // namespace llaisys::ops
