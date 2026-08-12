#include "op.hpp"

#include "../../utils.hpp"

#include <cmath>

namespace llaisys::ops {

template <typename T>
static void rms_norm_(T *out, const T *in, const T *weight, size_t rows, size_t dim, float eps) {
    for (size_t r = 0; r < rows; r++) {
        const T *x = in + r * dim;
        T *y = out + r * dim;
        float sumsq = 0.0f;
        for (size_t j = 0; j < dim; j++) {
            float v = llaisys::utils::cast<float>(x[j]);
            sumsq += v * v;
        }
        float rms = 1.0f / std::sqrt(sumsq / static_cast<float>(dim) + eps);
        for (size_t j = 0; j < dim; j++) {
            float v = llaisys::utils::cast<float>(x[j]);
            float w = llaisys::utils::cast<float>(weight[j]);
            y[j] = llaisys::utils::cast<T>(w * v * rms);
        }
    }
}

void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
           "RMSNorm: all tensors must be contiguous.");

    size_t rows = in->shape()[0];
    size_t dim = in->shape()[1];
    switch (out->dtype()) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(reinterpret_cast<float *>(out->data()),
                         reinterpret_cast<const float *>(in->data()),
                         reinterpret_cast<const float *>(weight->data()), rows, dim, eps);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(reinterpret_cast<llaisys::fp16_t *>(out->data()),
                         reinterpret_cast<const llaisys::fp16_t *>(in->data()),
                         reinterpret_cast<const llaisys::fp16_t *>(weight->data()), rows, dim, eps);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(reinterpret_cast<llaisys::bf16_t *>(out->data()),
                         reinterpret_cast<const llaisys::bf16_t *>(in->data()),
                         reinterpret_cast<const llaisys::bf16_t *>(weight->data()), rows, dim, eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(out->dtype());
    }
}
} // namespace llaisys::ops
