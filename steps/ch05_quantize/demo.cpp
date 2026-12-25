// Chapter 5 demo: from floating point to int8.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "ch03_interpreter/host_kernels.h"
#include "ch02_import/importer.h"
#include "ch03_interpreter/interpreter.h"
#include "ch04_passes/passes.h"
#include "ch05_quantize/quant_math.h"
#include "ch05_quantize/quantize.h"

using namespace tnpu;

static int argmax(const Tensor& t) {
  return static_cast<int>(std::max_element(t.f32.begin(), t.f32.end()) - t.f32.begin());
}

// Average rounding error of a weight tensor, with one scale for everything or one per channel.
static double weight_error(const Tensor& w, bool per_channel) {
  int groups = per_channel ? w.shape[0] : 1;
  int64_t n = w.size() / groups;
  double total = 0;
  for (int g = 0; g < groups; g++) {
    float biggest = 0;
    for (int64_t i = 0; i < n; i++) biggest = std::max(biggest, std::fabs(w.f32[g * n + i]));
    double scale = biggest / 127.0;
    for (int64_t i = 0; i < n; i++) {
      double v = w.f32[g * n + i];
      total += std::fabs(std::round(v / scale) * scale - v);
    }
  }
  return total / w.size();
}

int main() {
  std::printf("== 1. Four numbers, largest absolute value 2.54 ==\n");
  Tensor x = make_f32({4}, {-1.0f, 0.013f, 0.5f, 2.54f});
  float scale = 2.54f / 127;
  Tensor q = quantize_tensor(x, scale);
  Tensor back = dequantize_tensor(q, scale);
  for (int i = 0; i < 4; i++) {
    std::printf("  %7.3f -> %4d -> %7.3f   error %.3f\n", x.f32[i], q.i8[i], back.f32[i], std::fabs(back.f32[i] - x.f32[i]));
  }

  std::printf("\n== 2. Multiplying by 0.0072 without floating point ==\n");
  int32_t mult = 0, shift = 0;
  to_fixed_point(0.0072, mult, shift);
  std::printf("  0.0072 = %d / 2^%d\n", mult, shift);
  std::printf("  requantize(10000) = %d   (10000 * 0.0072 = 72)\n", static_cast<int>(requantize(10000, mult, shift)));

  std::printf("\n== 3. One scale per tensor or one per channel? ==\n");
  Graph cnn = load_tgraph("models/cnn.tgraph");
  optimize_graph(cnn);
  for (const Node& n : cnn.nodes) {
    if (n.op != OpKind::Conv2D) continue;
    const Tensor& w = cnn.values[n.inputs[1]].data;
    double t = weight_error(w, false), c = weight_error(w, true);
    std::printf("  %s average weight error: per tensor %.5f, per channel %.5f (%.1fx smaller)\n",
                n.name.c_str(), t, c, t / c);
  }

  std::printf("\n== 4. Whole models ==\n");
  std::vector<Tensor> calib = load_idx_images("models/data/calib-images.idx");
  std::vector<Tensor> images = load_idx_images("models/data/test-images.idx");
  std::vector<int> labels = load_idx_labels("models/data/test-labels.idx");
  for (std::string name : {"mlp", "cnn"}) {
    Graph g = load_tgraph("models/" + name + ".tgraph");
    optimize_graph(g);
    Graph qg = quantize_graph(g, calibrate(g, calib));
    int f32_hits = 0, i8_hits = 0;
    double worst = 0;
    for (size_t i = 0; i < images.size(); i++) {
      Tensor a = run_graph(g, {images[i]}), b = run_graph(qg, {images[i]});
      f32_hits += argmax(a) == labels[i];
      i8_hits += argmax(b) == labels[i];
      worst = std::max(worst, max_abs_diff(a, b));
    }
    std::printf("  %s: correct f32 %d / 200, int8 %d / 200, largest change of a probability %.3f\n",
                name.c_str(), f32_hits, i8_hits, worst);
    if (name == "cnn") std::printf("\n%s", to_string(qg).c_str());
  }
  return 0;
}
