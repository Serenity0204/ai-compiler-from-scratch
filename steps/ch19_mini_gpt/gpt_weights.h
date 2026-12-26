// gpt_weights.h - The weights of a GPT-2 style model, as read from a .tgpt file.
#pragma once

#include <string>
#include <vector>

#include "ch01_graph/tensor.h"

namespace tnpu {

struct GptLayer {
  Tensor norm1_gain, norm1_shift;  // [width]
  Tensor qkv, qkv_bias;            // [3 * width, width]: Q, K and V below each other
  Tensor proj, proj_bias;          // [width, width]
  Tensor norm2_gain, norm2_shift;
  Tensor up, up_bias;              // [4 * width, width]
  Tensor down, down_bias;          // [width, 4 * width]
};

struct GptWeights {
  int vocab = 0, context = 0, width = 0, heads = 0;
  float eps = 1e-5f;               // LayerNorm
  bool approximate_gelu = false;   // GPT-2 uses the tanh formula
  Tensor tokens;                   // [vocab, width], also the weights of the output layer
  Tensor positions;                // [context, width]
  Tensor head;                     // the output layer, if it is not the same as `tokens` (chapter 22)
  std::vector<GptLayer> layers;
  Tensor norm_gain, norm_shift;
};

// The file format is described in train.py: a header, then all weights as float32.
GptWeights load_gpt(const std::string& path);

// The first part of the model runs on the CPU: a table lookup is not worth sending to the chip.
// Returns [1, rows, width]: token ids[i] at position first + i, and zeros behind the last token.
Tensor embed_tokens(const GptWeights& w, const std::vector<int>& ids, int first, int rows);

}  // namespace tnpu
