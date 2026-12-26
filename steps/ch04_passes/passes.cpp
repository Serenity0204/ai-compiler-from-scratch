#include "ch04_passes/passes.h"

#include <cmath>
#include <map>
#include <sstream>

#include "ch03_interpreter/interpreter.h"

namespace tnpu {

static void erase_node(Graph& g, int index) { g.nodes.erase(g.nodes.begin() + index); }

// Inserts a node in front of nodes[index] and returns the id of its result.
static int insert_node(Graph& g, int index, OpKind op, const std::string& name,
                       const std::vector<int>& inputs, const Attrs& attrs) {
  int out = g.add_node(op, name, inputs, attrs);  // appended at the end...
  Node node = g.nodes.back();
  g.nodes.pop_back();
  g.nodes.insert(g.nodes.begin() + index, node);  // ...then moved into place
  return out;
}

// ---------------------------------------------------------------- cleanup passes

bool eliminate_identity(Graph& g) {
  bool changed = false;
  for (size_t i = 0; i < g.nodes.size();) {
    if (g.nodes[i].op == OpKind::Identity) {
      g.replace_all_uses(g.nodes[i].output, g.nodes[i].inputs[0]);
      erase_node(g, static_cast<int>(i));
      changed = true;
    } else {
      i++;
    }
  }
  return changed;
}

bool constant_fold(Graph& g) {
  bool changed = false;
  for (size_t i = 0; i < g.nodes.size();) {
    const Node& n = g.nodes[i];
    std::vector<const Tensor*> args;
    for (int in : n.inputs) {
      if (g.values[in].is_const) args.push_back(&g.values[in].data);
    }
    if (args.size() != n.inputs.size()) {  // at least one input is unknown until run time
      i++;
      continue;
    }
    Tensor result = eval_node(g, n, args);
    Value& out = g.values[n.output];
    out.is_const = true;
    out.data = result;
    erase_node(g, static_cast<int>(i));
    changed = true;
  }
  return changed;
}

// Two nodes with the same key compute the same thing.
static std::string cse_key(const Node& n) {
  std::ostringstream os;
  os << op_name(n.op) << "|";
  for (int in : n.inputs) os << in << ",";
  os << "|" << n.attrs.kernel << "," << n.attrs.stride << "," << n.attrs.pad << ","
     << n.attrs.eps << "," << n.attrs.alpha << "," << n.attrs.approximate << "," << static_cast<int>(n.attrs.layout) << "|";
  for (int p : n.attrs.perm) os << p << ",";
  os << "|" << n.attrs.axis << "," << n.attrs.begin << "," << n.attrs.length;
  return os.str();
}

bool common_subexpression(Graph& g) {
  bool changed = false;
  std::map<std::string, int> seen;  // key -> value id of the first computation
  for (size_t i = 0; i < g.nodes.size();) {
    std::string key = cse_key(g.nodes[i]);
    auto it = seen.find(key);
    if (it == seen.end()) {
      seen[key] = g.nodes[i].output;
      i++;
    } else {
      g.replace_all_uses(g.nodes[i].output, it->second);
      erase_node(g, static_cast<int>(i));
      changed = true;
    }
  }
  return changed;
}

bool dead_code(Graph& g) {
  bool changed = false;
  // Backwards: once a user is removed, the nodes feeding it may become dead too.
  for (int i = static_cast<int>(g.nodes.size()) - 1; i >= 0; i--) {
    int out = g.nodes[i].output;
    if (g.users_of(out).empty() && !g.is_output(out)) {
      erase_node(g, i);
      changed = true;
    }
  }
  return changed;
}

// ---------------------------------------------------------------- Conv + BatchNorm

bool fold_conv_batchnorm(Graph& g) {
  bool changed = false;
  for (size_t i = 0; i < g.nodes.size();) {
    const Node bn = g.nodes[i];  // a copy: the vector is modified below
    int conv_index = bn.op == OpKind::BatchNorm ? g.producer_of(bn.inputs[0]) : -1;
    bool match = conv_index >= 0 && g.nodes[conv_index].op == OpKind::Conv2D &&
                 g.has_single_use(bn.inputs[0]);
    if (match) {
      for (int in = 1; in < 5; in++) match = match && g.values[bn.inputs[in]].is_const;
      for (int in = 1; in < 3; in++) match = match && g.values[g.nodes[conv_index].inputs[in]].is_const;
    }
    if (!match) {
      i++;
      continue;
    }
    const Node conv = g.nodes[conv_index];
    Tensor weight = g.values[conv.inputs[1]].data;  // copies: other users keep the originals
    Tensor bias = g.values[conv.inputs[2]].data;
    const Tensor& gamma = g.values[bn.inputs[1]].data;
    const Tensor& beta = g.values[bn.inputs[2]].data;
    const Tensor& mean = g.values[bn.inputs[3]].data;
    const Tensor& var = g.values[bn.inputs[4]].data;

    //   bn(conv(x)) = k * (w*x + b - mean) + beta        with k = gamma / sqrt(var + eps)
    //               = (k*w) * x + (k*(b - mean) + beta)
    int channels = weight.shape[0];
    int64_t per_channel = weight.size() / channels;
    for (int c = 0; c < channels; c++) {
      float k = gamma.f32[c] / std::sqrt(var.f32[c] + bn.attrs.eps);
      for (int64_t j = 0; j < per_channel; j++) weight.f32[c * per_channel + j] *= k;
      bias.f32[c] = k * (bias.f32[c] - mean.f32[c]) + beta.f32[c];
    }
    int new_w = g.add_constant(conv.name + ".weight_bn", weight);
    int new_b = g.add_constant(conv.name + ".bias_bn", bias);
    g.nodes[conv_index].inputs[1] = new_w;
    g.nodes[conv_index].inputs[2] = new_b;
    g.replace_all_uses(bn.output, conv.output);
    erase_node(g, static_cast<int>(i));
    changed = true;
  }
  return changed;
}

// ---------------------------------------------------------------- layout

static const std::vector<int> kToNHWC = {0, 2, 3, 1};
static const std::vector<int> kToNCHW = {0, 3, 1, 2};

// Every op on 4-D activations is converted. Relu and Add would work in either layout, but
// converting them too means that no Transpose can get stuck in the middle of the graph.
static bool needs_nhwc(const Graph& g, const Node& n) {
  bool known = n.op == OpKind::Conv2D || n.op == OpKind::BatchNorm || n.op == OpKind::MaxPool ||
               n.op == OpKind::AvgPool || n.op == OpKind::Relu || n.op == OpKind::Add;
  return known && g.values[n.output].shape.size() == 4 && n.attrs.layout == Layout::NCHW;
}

bool convert_layout_to_nhwc(Graph& g) {
  bool changed = false;
  for (size_t i = 0; i < g.nodes.size(); i++) {
    if (!needs_nhwc(g, g.nodes[i])) continue;
    std::string name = g.nodes[i].name;
    Attrs to_nhwc, to_nchw;
    to_nhwc.perm = kToNHWC;
    to_nchw.perm = kToNCHW;

    // 1. Transpose every 4-D input: activations, and for Conv2D the weight (OIHW -> OHWI).
    for (size_t k = 0; k < g.nodes[i].inputs.size(); k++) {
      int in = g.nodes[i].inputs[k];
      if (g.values[in].shape.size() != 4) continue;
      int t = insert_node(g, static_cast<int>(i), OpKind::Transpose, g.values[in].name + ".nhwc",
                          {in}, to_nhwc);
      i++;  // the original node moved one slot to the right
      g.nodes[i].inputs[k] = t;
    }
    // 2. Switch the op itself.
    Node& n = g.nodes[i];
    n.attrs.layout = Layout::NHWC;
    int old_out = n.output;
    Shape new_shape = infer_shape(g, n.op, n.inputs, n.attrs);
    int new_out = g.add_value(name, g.values[old_out].dtype, new_shape);
    g.nodes[i].output = new_out;
    // 3. Transpose the result back, so that all users still see the old NCHW value.
    int back = insert_node(g, static_cast<int>(i) + 1, OpKind::Transpose, name + ".nchw",
                           {new_out}, to_nchw);
    g.replace_all_uses(old_out, back);
    i++;
    changed = true;
  }
  return changed;
}

static bool is_identity_perm(const std::vector<int>& perm) {
  for (size_t i = 0; i < perm.size(); i++) {
    if (perm[i] != static_cast<int>(i)) return false;
  }
  return true;
}

// Applies the rules below in one sweep over the graph. Returns true if any rule fired.
static bool simplify_transposes_once(Graph& g) {
  bool changed = false;
  for (size_t i = 0; i < g.nodes.size(); i++) {
    Node& n = g.nodes[i];

    // Which Transpose (if any) produces input k of this node?
    auto transpose_input = [&](int k) {
      int p = g.producer_of(n.inputs[k]);
      return p >= 0 && g.nodes[p].op == OpKind::Transpose ? p : -1;
    };

    if (n.op == OpKind::Transpose) {
      // Rule 1: Transpose with the identity permutation does nothing.
      if (is_identity_perm(n.attrs.perm)) {
        g.replace_all_uses(n.output, n.inputs[0]);
        erase_node(g, static_cast<int>(i));
        return true;
      }
      // Rule 2: Transpose(Transpose(x, p), q) -> Transpose(x, p[q]).
      int p = transpose_input(0);
      if (p >= 0) {
        std::vector<int> merged;
        for (int q : n.attrs.perm) merged.push_back(g.nodes[p].attrs.perm[q]);
        n.inputs[0] = g.nodes[p].inputs[0];
        n.attrs.perm = merged;
        changed = true;
        continue;
      }
      // Rule 5 (chapter 19): Transpose(Slice(x)) -> Slice(Transpose(x)). All heads then transpose
      // the same x, and common_subexpression() leaves only one of these Transposes.
      int s = g.producer_of(n.inputs[0]);
      if (s >= 0 && g.nodes[s].op == OpKind::Slice && n.attrs.perm == std::vector<int>{0, 2, 1}) {
        Attrs cut = g.nodes[s].attrs, swap = n.attrs;
        cut.axis = 3 - cut.axis;  // rows become features, features become rows
        std::string name = g.values[g.nodes[s].inputs[0]].name + ".t";
        int t = insert_node(g, static_cast<int>(i), OpKind::Transpose, name, {g.nodes[s].inputs[0]}, swap);
        Node& moved = g.nodes[i + 1];
        moved.op = OpKind::Slice;
        moved.inputs = {t};
        moved.attrs = cut;
        return true;
      }
      // Rule 4 (chapter 17): MatMul computes a * b^T, and (a * b^T)^T = b * a^T. So a
      // transposed product is the same product with its two inputs swapped.
      int m = g.producer_of(n.inputs[0]);
      bool swappable = m >= 0 && g.nodes[m].op == OpKind::MatMul && g.nodes[m].inputs.size() == 2 &&
                       n.attrs.perm == std::vector<int>{0, 2, 1} && g.has_single_use(n.inputs[0]);
      if (swappable) {
        n.op = OpKind::MatMul;
        n.inputs = {g.nodes[m].inputs[1], g.nodes[m].inputs[0]};
        n.attrs = g.nodes[m].attrs;
        erase_node(g, m);
        return true;
      }
      continue;
    }

    // Rule 3: Gemm(T(x), w) -> Gemm(x, w'), by permuting the columns of w at compile time.
    // (Gemm flattens its input, so a Transpose in front only shuffles which column is which.)
    if (n.op == OpKind::Gemm && g.values[n.inputs[1]].is_const) {
      int t = transpose_input(0);
      if (t < 0) continue;
      const Shape& x_shape = g.values[g.nodes[t].inputs[0]].shape;
      // source[j] = position in the flattened x of element j of the flattened T(x).
      Tensor positions = make_tensor(DType::I32, x_shape);
      for (int64_t j = 0; j < positions.size(); j++) positions.i32[j] = static_cast<int32_t>(j);
      Tensor source = transpose(positions, g.nodes[t].attrs.perm);

      const Tensor w = g.values[n.inputs[1]].data;
      Tensor new_w = w;
      int64_t cols = w.shape[1];
      for (int64_t row = 0; row < w.shape[0]; row++) {
        for (int64_t j = 0; j < cols; j++) {
          new_w.f32[row * cols + source.i32[j]] = w.f32[row * cols + j];
        }
      }
      int x = g.nodes[t].inputs[0];
      int w_id = g.add_constant(n.name + ".weight_perm", new_w);
      g.nodes[i].inputs[0] = x;
      g.nodes[i].inputs[1] = w_id;
      changed = true;
    }
  }
  return changed;
}

bool simplify_transposes(Graph& g) {
  bool changed = false;
  while (simplify_transposes_once(g)) changed = true;  // one rewrite often enables the next
  return changed;
}

bool absorb_flatten_into_gemm(Graph& g) {
  bool changed = false;
  for (Node& n : g.nodes) {
    if (n.op != OpKind::Gemm) continue;
    int p = g.producer_of(n.inputs[0]);
    if (p < 0 || g.nodes[p].op != OpKind::Flatten) continue;
    n.inputs[0] = g.nodes[p].inputs[0];
    changed = true;
  }
  return changed;
}

// ---------------------------------------------------------------- pass manager

void PassManager::add(const std::string& name, const std::function<bool(Graph&)>& run) {
  passes_.push_back({name, run});
}

int PassManager::run_to_fixpoint(Graph& g) {
  const int kMaxRounds = 200;
  for (int round = 1; round <= kMaxRounds; round++) {
    bool changed = false;
    for (const Pass& pass : passes_) {
      size_t before = g.nodes.size();
      if (!pass.run(g)) continue;
      verify(g);  // catch a broken pass right where it happened
      changed = true;
      log_.push_back(pass.name + ": " + std::to_string(before) + " -> " +
                     std::to_string(g.nodes.size()) + " nodes");
    }
    if (!changed) return round;
  }
  check(false, "PassManager: no fixpoint after 200 rounds (two passes undo each other?)");
  return 0;
}

std::vector<std::string> optimize_graph(Graph& g) {
  PassManager pm;
  pm.add("eliminate-identity", eliminate_identity);
  pm.add("fold-conv-batchnorm", fold_conv_batchnorm);
  pm.add("convert-layout-nhwc", convert_layout_to_nhwc);
  pm.add("move-value-bias", move_value_bias);
  pm.add("simplify-transposes", simplify_transposes);
  pm.add("absorb-flatten", absorb_flatten_into_gemm);
  pm.add("constant-fold", constant_fold);
  pm.add("cse", common_subexpression);
  pm.add("dce", dead_code);
  pm.run_to_fixpoint(g);
  return pm.log();
}

}  // namespace tnpu
