// random_graph.h - Generates small random models, to test combinations nobody thought of.
#pragma once

#include <random>
#include <string>
#include <vector>

#include "ch01_graph/graph.h"

namespace tnpu {

class RandomGraph {
 public:
  explicit RandomGraph(int seed) : rng_(seed) {}

  Tensor random_tensor(const Shape& shape, float range) {
    std::uniform_real_distribution<float> d(-range, range);
    Tensor t = make_tensor(DType::F32, shape);
    for (float& v : t.f32) v = d(rng_);
    return t;
  }

  Graph make() {
    Graph g;
    g.name = "random";
    int side = pick(5, 20);
    int x = g.add_input("x", {1, pick(1, 5), side, side});
    int layers = pick(1, 7);
    for (int i = 0; i < layers; i++) x = add_layer(g, x, "n" + std::to_string(i));
    if (pick(0, 1) == 1) x = g.add_node(OpKind::Flatten, "flat", {x});
    x = add_gemm(g, x, "fc");
    if (pick(0, 1) == 1) x = g.add_node(OpKind::Softmax, "prob", {x});
    g.outputs.push_back(x);
    verify(g);
    return g;
  }

 private:
  int pick(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng_); }

  int add_gemm(Graph& g, int x, const std::string& name) {
    int in = static_cast<int>(num_elements(g.values[x].shape)), out = pick(2, 40);
    int w = g.add_constant(name + ".w", random_tensor({out, in}, 0.5f));
    int b = g.add_constant(name + ".b", random_tensor({out}, 0.5f));
    return g.add_node(OpKind::Gemm, name, {x, w, b});
  }

  int add_conv(Graph& g, int x, const std::string& name, int out_c, int kernel, int stride, int pad) {
    int in_c = g.values[x].shape[1];
    int w = g.add_constant(name + ".w", random_tensor({out_c, in_c, kernel, kernel}, 0.5f));
    int b = g.add_constant(name + ".b", random_tensor({out_c}, 0.5f));
    Attrs a;
    a.stride = stride;
    a.pad = pad;
    return g.add_node(OpKind::Conv2D, name, {x, w, b}, a);
  }

  int add_batch_norm(Graph& g, int x, const std::string& name) {
    int c = g.values[x].shape[1];
    Tensor var = random_tensor({c}, 1.0f);
    for (float& v : var.f32) v = v * v + 0.1f;
    return g.add_node(OpKind::BatchNorm, name,
                      {x, g.add_constant(name + ".s", random_tensor({c}, 1.5f)),
                       g.add_constant(name + ".o", random_tensor({c}, 0.5f)),
                       g.add_constant(name + ".m", random_tensor({c}, 0.5f)),
                       g.add_constant(name + ".v", var)});
  }

  int add_layer(Graph& g, int x, const std::string& name) {
    int side = g.values[x].shape[2], c = g.values[x].shape[1];
    switch (pick(0, 6)) {
      case 0: {  // convolution, maybe with BatchNorm and Relu
        int kernel = pick(1, side < 3 ? side : 3);
        x = add_conv(g, x, name, pick(1, 40), kernel, pick(1, 2), pick(0, kernel / 2));
        if (pick(0, 1) == 1) x = add_batch_norm(g, x, name + "_bn");
        return pick(0, 1) == 1 ? g.add_node(OpKind::Relu, name + "_relu", {x}) : x;
      }
      case 1: return g.add_node(OpKind::Relu, name, {x});
      case 2:
      case 3: {  // pooling
        Attrs a;
        a.kernel = pick(1, side < 3 ? side : 3);
        a.stride = pick(1, 2);
        a.pad = pick(0, a.kernel / 2);
        return g.add_node(pick(0, 1) == 1 ? OpKind::MaxPool : OpKind::AvgPool, name, {x}, a);
      }
      case 4: {  // residual block; the operands of Add come in random order
        int y = add_conv(g, x, name + "_a", c, 1, 1, 0);
        if (pick(0, 1) == 1) y = g.add_node(OpKind::Relu, name + "_r", {y});
        y = pick(0, 1) == 1 ? g.add_node(OpKind::Add, name, {x, y}) : g.add_node(OpKind::Add, name, {y, x});
        return pick(0, 1) == 1 ? g.add_node(OpKind::Relu, name + "_relu", {y}) : y;
      }
      case 5: return g.add_node(OpKind::Add, name, {x, x});  // both operands are the same value
      default: {  // two branches that meet again
        int out_c = pick(1, 24);
        int a = add_conv(g, x, name + "_l", out_c, 1, 1, 0);
        int b = add_conv(g, x, name + "_r", out_c, 1, 1, 0);
        return g.add_node(OpKind::Add, name, {a, b});
      }
    }
  }

  std::mt19937 rng_;
};

}  // namespace tnpu
