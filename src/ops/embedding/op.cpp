#include "op.hpp"

#include "../../utils.hpp"

#include <cstdint>
#include <cstring>

namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);
    ASSERT(index->dtype() == LLAISYS_DTYPE_I64, "Embedding: index must be int64.");
    ASSERT(out->dtype() == weight->dtype(), "Embedding: out dtype must match weight.");
    ASSERT(out->isContiguous() && weight->isContiguous(), "Embedding: out and weight must be contiguous.");

    size_t nrows = index->numel();
    size_t dim = weight->shape()[1];
    size_t row_bytes = dim * weight->elementSize();

    const int64_t *idx = reinterpret_cast<const int64_t *>(index->data());
    const std::byte *w = weight->data();
    std::byte *o = out->data();

    for (size_t i = 0; i < nrows; i++) {
        int64_t row = idx[i];
        std::memcpy(o + i * row_bytes, w + static_cast<size_t>(row) * row_bytes, row_bytes);
    }
}
} // namespace llaisys::ops
