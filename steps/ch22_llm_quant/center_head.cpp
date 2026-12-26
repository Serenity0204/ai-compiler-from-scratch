#include "ch22_llm_quant/center_head.h"

namespace tnpu {

GptWeights center_head(GptWeights w) {
  Tensor head = w.head.shape.empty() ? w.tokens : w.head;
  int words = head.shape[0], width = head.shape[1];
  for (int i = 0; i < width; i++) {
    double mean = 0;
    for (int v = 0; v < words; v++) mean += head.f32[int64_t{v} * width + i];
    mean /= words;
    for (int v = 0; v < words; v++) head.f32[int64_t{v} * width + i] -= static_cast<float>(mean);
  }
  w.head = head;
  return w;
}

}  // namespace tnpu
