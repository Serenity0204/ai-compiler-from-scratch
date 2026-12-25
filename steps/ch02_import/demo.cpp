// Chapter 2 demo: load the exported PyTorch models and look at what is inside.
#include <cstdio>
#include <map>
#include <string>

#include "ch02_import/importer.h"

using namespace tnpu;

static void summarize(const Graph& g) {
  std::map<std::string, int> ops;
  for (const Node& n : g.nodes) ops[op_name(n.op)]++;
  int64_t params = 0;
  for (const Value& v : g.values) {
    if (v.is_const) params += v.data.size();
  }
  std::printf("%s: %d nodes, %d parameters (%.1f KB as f32)\n  ops:", g.name.c_str(),
              static_cast<int>(g.nodes.size()), static_cast<int>(params), params * 4 / 1024.0);
  for (const auto& entry : ops) std::printf(" %s x%d", entry.first.c_str(), entry.second);
  std::printf("\n");
}

int main() {
  std::printf("== 1. What the files contain ==\n");
  Graph mlp = load_tgraph("models/mlp.tgraph");
  Graph cnn = load_tgraph("models/cnn.tgraph");
  summarize(mlp);
  summarize(cnn);

  std::printf("\n== 2. The MLP as a graph ==\n%s", to_string(mlp).c_str());

  std::printf("\n== 3. One input image ==\n");
  Tensor image = load_idx_images("models/data/test-images.idx", 1)[0];
  int label = load_idx_labels("models/data/test-labels.idx", 1)[0];
  for (int h = 6; h < 28; h++) {
    for (int w = 4; w < 24; w++) {
      float v = image.f32[h * 28 + w];
      std::printf("%s", v > 0.6f ? "##" : v > 0.2f ? "+ " : ". ");
    }
    std::printf("\n");
  }
  std::printf("shape %s, label %d\n", shape_str(image.shape).c_str(), label);
  return 0;
}
