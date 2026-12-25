// Calls the function that MLIR compiled and compares it with our own interpreter.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>

#include "ch02_import/importer.h"
#include "ch03_interpreter/interpreter.h"

// How MLIR passes a tensor across a C interface: a "memref descriptor".
template <int Rank>
struct MemRef {
  float* allocated;       // pointer to free
  float* aligned;         // pointer to use
  int64_t offset;         // first element, relative to `aligned`
  int64_t sizes[Rank];
  int64_t strides[Rank];  // the same idea as in chapter 1
};

// MLIR's generated code calls this helper to copy between buffers with different strides
// (it does so for tensor.pad). It normally comes from MLIR's own runtime library; writing
// it ourselves avoids installing the large development package. Rank 4 is all we need.
struct UnrankedMemRef {
  int64_t rank;
  MemRef<4>* descriptor;
};
extern "C" void memrefCopy(int64_t element_size, UnrankedMemRef* from, UnrankedMemRef* to) {
  if (from->rank != 4 || element_size != sizeof(float)) std::abort();
  const MemRef<4>& s = *from->descriptor;
  const MemRef<4>& d = *to->descriptor;
  for (int64_t i = 0; i < s.sizes[0]; i++)
    for (int64_t j = 0; j < s.sizes[1]; j++)
      for (int64_t k = 0; k < s.sizes[2]; k++)
        for (int64_t l = 0; l < s.sizes[3]; l++)
          d.aligned[d.offset + i * d.strides[0] + j * d.strides[1] + k * d.strides[2] + l * d.strides[3]] =
              s.aligned[s.offset + i * s.strides[0] + j * s.strides[1] + k * s.strides[2] + l * s.strides[3]];
}

extern "C" void _mlir_ciface_model(MemRef<2>* result, MemRef<4>* input);

int main(int argc, char** argv) {
  using namespace tnpu;
  try {
    check(argc == 2, "usage: check_mlir MODEL.tgraph");
    Graph g = load_tgraph(argv[1]);
    std::vector<Tensor> images = load_idx_images("models/data/test-images.idx", 20);
    double worst = 0;
    for (Tensor& x : images) {
      float* p = x.f32.data();
      MemRef<4> in = {p, p, 0, {1, 1, 28, 28}, {784, 784, 28, 1}};
      MemRef<2> out;
      _mlir_ciface_model(&out, &in);
      Tensor ours = run_graph(g, {x});
      for (int64_t i = 0; i < ours.size(); i++) {
        double d = out.aligned[out.offset + i * out.strides[1]] - ours.f32[i];
        worst = std::max(worst, d < 0 ? -d : d);
      }
      std::free(out.allocated);
    }
    std::printf("%s: MLIR and our interpreter agree on %d images, largest difference %.2g\n",
                g.name.c_str(), static_cast<int>(images.size()), worst);
    return worst < 1e-5 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "check_mlir: error: %s\n", e.what());
    return 1;
  }
}
