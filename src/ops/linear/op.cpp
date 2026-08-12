#include "op.hpp"

#include "../../utils.hpp"

namespace llaisys::ops {

// Y = X * W^T + b
// X: [M, K], W: [N, K], b: [N] (optional), Y: [M, N]
template <typename T>
static void linear_(T *y, const T *x, const T *w, const T *b,
                    size_t M, size_t N, size_t K) {
    for (size_t m = 0; m < M; m++) {
        const T *xrow = x + m * K;
        T *yrow = y + m * N;
        for (size_t n = 0; n < N; n++) {
            const T *wrow = w + n * K;
            float acc = 0.0f;
            for (size_t k = 0; k < K; k++) {
                acc += llaisys::utils::cast<float>(xrow[k]) * llaisys::utils::cast<float>(wrow[k]);
            }
            if (b != nullptr) {
                acc += llaisys::utils::cast<float>(b[n]);
            }
            yrow[n] = llaisys::utils::cast<T>(acc);
        }
    }
}

void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    CHECK_SAME_DEVICE(out, in, weight);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
           "Linear: out/in/weight must be contiguous.");

    size_t M = in->shape()[0];
    size_t K = in->shape()[1];
    size_t N = weight->shape()[0];
    ASSERT(weight->shape()[1] == K, "Linear: weight inner dim must match input.");
    ASSERT(out->shape()[0] == M && out->shape()[1] == N, "Linear: output shape mismatch.");

    bool has_bias = (bias != nullptr) && (bias->numel() > 0);

    switch (out->dtype()) {
    case LLAISYS_DTYPE_F32:
        return linear_(reinterpret_cast<float *>(out->data()),
                       reinterpret_cast<const float *>(in->data()),
                       reinterpret_cast<const float *>(weight->data()),
                       has_bias ? reinterpret_cast<const float *>(bias->data()) : nullptr,
                       M, N, K);
    case LLAISYS_DTYPE_F16:
        return linear_(reinterpret_cast<llaisys::fp16_t *>(out->data()),
                       reinterpret_cast<const llaisys::fp16_t *>(in->data()),
                       reinterpret_cast<const llaisys::fp16_t *>(weight->data()),
                       has_bias ? reinterpret_cast<const llaisys::fp16_t *>(bias->data()) : nullptr,
                       M, N, K);
    case LLAISYS_DTYPE_BF16:
        return linear_(reinterpret_cast<llaisys::bf16_t *>(out->data()),
                       reinterpret_cast<const llaisys::bf16_t *>(in->data()),
                       reinterpret_cast<const llaisys::bf16_t *>(weight->data()),
                       has_bias ? reinterpret_cast<const llaisys::bf16_t *>(bias->data()) : nullptr,
                       M, N, K);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(out->dtype());
    }
}
} // namespace llaisys::ops
