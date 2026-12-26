// center_head.h - Makes the scores smaller without changing a single probability.
#pragma once

#include "ch19_mini_gpt/gpt_weights.h"

namespace tnpu {

// Subtracts the average word from every word in the output layer. All scores of a row then change
// by the same amount, and softmax does not notice.
GptWeights center_head(GptWeights w);

}  // namespace tnpu
