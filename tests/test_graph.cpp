#include "mini_test.h"
#include "ch01_graph/graph.h"

using namespace tnpu;

static void test_strides() {
  expect(row_major_strides({2, 3}) == std::vector<int64_t>{3, 1}, "2x3 strides");
  expect(row_major_strides({1, 3, 4, 4}) == std::vector<int64_t>{48, 16, 4, 1}, "NCHW strides");
}

static void test_transpose() {
  Tensor m = make_f32({2, 3}, {0, 1, 2, 3, 4, 5});
  Tensor t = transpose(m, {1, 0});
  expect(t.shape == Shape{3, 2}, "transposed shape");
  expect(t.f32 == std::vector<float>{0, 3, 1, 4, 2, 5}, "transposed data");

  Tensor x = make_tensor(DType::F32, {1, 2, 3, 4});
  for (int i = 0; i < 24; i++) x.f32[i] = static_cast<float>(i);
  Tensor back = transpose(transpose(x, {0, 2, 3, 1}), {0, 3, 1, 2});
  expect(max_abs_diff(x, back) == 0, "NCHW -> NHWC -> NCHW is the identity");
}

static void test_shape_inference() {
  Graph g;
  int x = g.add_input("x", {1, 3, 28, 28});
  int w = g.add_constant("w", make_tensor(DType::F32, {16, 3, 3, 3}));
  int b = g.add_constant("b", make_tensor(DType::F32, {16}));
  Attrs a;
  a.stride = 2;
  a.pad = 1;
  int c = g.add_node(OpKind::Conv2D, "c", {x, w, b}, a);
  expect(g.values[c].shape == Shape{1, 16, 14, 14}, "conv with stride 2");
  Attrs p;
  p.kernel = 2;
  p.stride = 2;
  expect(g.values[g.add_node(OpKind::MaxPool, "p", {c}, p)].shape == Shape{1, 16, 7, 7}, "pool");
  expect(g.values[g.add_node(OpKind::Flatten, "f", {c})].shape == Shape{1, 16 * 14 * 14}, "flatten");
}

static Graph chain() {
  Graph g;
  int x = g.add_input("x", {1, 4});
  int a = g.add_node(OpKind::Relu, "a", {x});
  int b = g.add_node(OpKind::Add, "b", {a, a});
  g.outputs.push_back(b);
  return g;
}

static void test_queries() {
  Graph g = chain();
  int a = g.nodes[0].output;
  expect(g.producer_of(a) == 0, "producer");
  expect(g.producer_of(g.inputs[0]) == -1, "inputs have no producer");
  expect(g.users_of(a).size() == 1, "one node uses a");
  expect(!g.has_single_use(a), "but it uses it twice");
  expect(!g.has_single_use(g.outputs[0]), "graph outputs are used by the outside world");
}

static void test_replace() {
  Graph g = chain();
  g.replace_all_uses(g.nodes[0].output, g.inputs[0]);
  expect(g.nodes[1].inputs == std::vector<int>{g.inputs[0], g.inputs[0]}, "both uses replaced");
  verify(g);
}

static void test_verifier() {
  Graph g = chain();
  verify(g);
  Graph swapped = g;
  std::swap(swapped.nodes[0], swapped.nodes[1]);
  expect_error([&] { verify(swapped); }, "before it is defined");
  Graph twice = g;
  twice.nodes[1].output = twice.nodes[0].output;
  expect_error([&] { verify(twice); }, "breaks SSA");
  Graph stale = g;
  stale.values[stale.nodes[1].output].shape = {1, 5};
  expect_error([&] { verify(stale); }, "stale");
  expect_error([&] { g.add_node(OpKind::Transpose, "t", {0}); }, "perm");
}

int main() {
  return run_tests({{"row-major strides", test_strides},
                    {"transpose", test_transpose},
                    {"shape inference", test_shape_inference},
                    {"producer / users / single use", test_queries},
                    {"replace all uses", test_replace},
                    {"verifier rejects broken graphs", test_verifier}});
}
