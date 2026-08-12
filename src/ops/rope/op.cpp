#include "op.hpp"

#include "../../utils.hpp"

#include <cmath>
#include <cstdint>

namespace llaisys::ops {

// in/out: [seqlen, nhead, d], pos_ids: [seqlen] int64
template <typename T>
static void rope_(T *out, const T *in, const int64_t *pos, size_t seqlen,
                  size_t nhead, size_t d, float theta) {
    size_t half = d / 2;
    for (size_t s = 0; s < seqlen; s++) {
        float p = static_cast<float>(pos[s]);
        for (size_t h = 0; h < nhead; h++) {
            const T *x = in + (s * nhead + h) * d;
            T *y = out + (s * nhead + h) * d;
            for (size_t j = 0; j < half; j++) {
                float freq = p / std::pow(theta, (2.0f * static_cast<float>(j)) / static_cast<float>(d));
                float c = std::cos(freq);
                float sn = std::sin(freq);
                float a = llaisys::utils::cast<float>(x[j]);
                float b = llaisys::utils::cast<float>(x[j + half]);
                y[j] = llaisys::utils::cast<T>(a * c - b * sn);
                y[j + half] = llaisys::utils::cast<T>(b * c + a * sn);
            }
        }
    }
}

void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    ASSERT(pos_ids->dtype() == LLAISYS_DTYPE_I64, "RoPE: pos_ids must be int64.");
    ASSERT(out->isContiguous() && in->isContiguous(), "RoPE: out/in must be contiguous.");

    size_t seqlen = in->shape()[0];
    size_t nhead = in->shape()[1];
    size_t d = in->shape()[2];
    const int64_t *pos = reinterpret_cast<const int64_t *>(pos_ids->data());

    switch (out->dtype()) {
    case LLAISYS_DTYPE_F32:
        return rope_(reinterpret_cast<float *>(out->data()),
                     reinterpret_cast<const float *>(in->data()), pos, seqlen, nhead, d, theta);
    case LLAISYS_DTYPE_F16:
        return rope_(reinterpret_cast<llaisys::fp16_t *>(out->data()),
                     reinterpret_cast<const llaisys::fp16_t *>(in->data()), pos, seqlen, nhead, d, theta);
    case LLAISYS_DTYPE_BF16:
        return rope_(reinterpret_cast<llaisys::bf16_t *>(out->data()),
                     reinterpret_cast<const llaisys::bf16_t *>(in->data()), pos, seqlen, nhead, d, theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(out->dtype());
    }
}
} // namespace llaisys::ops
