#pragma once

#include <stdint.h>

// Opt-in for matmul nodes in a small verification batch. Use the same
// arithmetic for each token as the single-token decode kernel.
static constexpr int32_t GGML_TENSOR_FLAG_EXACT_BATCH = 32;

// Vector matmuls use groups of at most eight columns.
static constexpr int GGML_EXACT_BATCH_TILE = 8;
static constexpr int GGML_EXACT_BATCH_MAX = 33;
