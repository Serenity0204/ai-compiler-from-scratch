// tnrun - runs a compiled *.tnpu program on images. Links only the runtime, not the compiler.
#include <algorithm>
#include <cstdio>
#include <exception>
#include <string>

#include "ch02_import/dataset.h"
#include "ch12_runtime/runtime.h"

using namespace tnpu;

static const char* kUsage =
    "usage: tnrun PROGRAM.tnpu [options]\n"
    "  --images FILE  idx image file (default: models/data/test-images.idx)\n"
    "  --labels FILE  idx label file (default: models/data/test-labels.idx)\n"
    "  --show N       print the prediction for the first N images (default: 5)\n"
    "  --profile      print cycles, utilization and DRAM traffic\n";

int main(int argc, char** argv) {
  std::string path, images = "models/data/test-images.idx", labels = "models/data/test-labels.idx";
  int show = 5;
  bool profile = false;
  try {
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      auto value = [&] {
        check(i + 1 < argc, a + " needs a value");
        return std::string(argv[++i]);
      };
      if (a == "-h" || a == "--help") { std::printf("%s", kUsage); return 0; }
      else if (a == "--images") images = value();
      else if (a == "--labels") labels = value();
      else if (a == "--show") show = std::stoi(value());
      else if (a == "--profile") profile = true;
      else if (a[0] == '-') check(false, "unknown option " + a);
      else path = a;
    }
    if (path.empty()) { std::fprintf(stderr, "%s", kUsage); return 2; }

    Session session(load_program(path));
    std::vector<Tensor> x = load_idx_images(images);
    std::vector<int> y = load_idx_labels(labels);
    check(x.size() == y.size() && !x.empty(), "images and labels do not match");

    int hits = 0;
    for (size_t i = 0; i < x.size(); i++) {
      Tensor p = session.run(x[i]);
      int guess = static_cast<int>(std::max_element(p.f32.begin(), p.f32.end()) - p.f32.begin());
      if (guess == y[i]) hits++;
      if (static_cast<int>(i) < show) {
        std::printf("image %d: predicted %d (%.1f%%), label %d\n", static_cast<int>(i), guess,
                    100.0 * p.f32[guess], y[i]);
      }
    }
    std::printf("accuracy: %d / %d = %.2f%%\n", hits, static_cast<int>(x.size()), 100.0 * hits / x.size());
    if (profile) std::printf("per image: %s", format_stats(session.stats()).c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tnrun: error: %s\n", e.what());
    return 1;
  }
  return 0;
}
