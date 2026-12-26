#include "ch20_kv_cache/cached_gpt.h"

#include <algorithm>
#include <map>

#include "ch04_passes/passes.h"
#include "ch05_quantize/quantize.h"
#include "ch15_transformer/tiny_gpt.h"  // pick_word()
#include "ch19_mini_gpt/gpt_graph.h"

namespace tnpu {

Graph build_cached_gpt_graph(const GptWeights& w, int tokens, int context, bool with_scores) {
  check(tokens >= 1 && tokens <= context && context <= w.context, "build_cached_gpt_graph: impossible sizes");
  GptBuilder b(with_scores ? "decode" : "prefill", w);
  int d = w.width, depth = d / w.heads;
  std::vector<int> caches;
  Attrs rows, columns;
  rows.axis = 1;
  columns.axis = 2;

  int x = b.g.add_input("x", {1, tokens, d});
  for (int i = 0; i < static_cast<int>(w.layers.size()); i++) {
    const GptLayer& l = w.layers[static_cast<size_t>(i)];
    std::string p = "h" + std::to_string(i) + ".";
    int old_k = b.g.add_input(p + "k_cache", {1, context, d});
    int old_v = b.g.add_input(p + "v_cache", {1, d, context});

    // Q, K and V of the new tokens only. V stays without its bias: chapter 19 adds it later.
    int n = b.norm(p + "norm1", x, l.norm1_gain, l.norm1_shift);
    int q = b.linear(p + "q", n, rows_of(l.qkv, 0, d), rows_of(l.qkv_bias, 0, d));
    int k = b.linear(p + "k", n, rows_of(l.qkv, d, d), rows_of(l.qkv_bias, d, d));
    int v = b.g.add_node(OpKind::MatMul, p + "v", {n, b.g.add_constant(p + "v.w", rows_of(l.qkv, 2 * d, d))});

    // K and V of all tokens so far.
    int all_k = b.g.add_node(OpKind::Append, p + "k_all", {old_k, k}, rows);
    int all_v = b.g.add_node(OpKind::Append, p + "v_all", {old_v, b.swap(p + "vt", v)}, columns);
    caches.push_back(all_k);
    caches.push_back(all_v);

    std::vector<int> heads;
    for (int h = 0; h < w.heads; h++) {
      std::string head = p + "head" + std::to_string(h) + ".";
      int qh = b.slice(head + "q", q, 2, h * depth, depth);
      int kh = b.slice(head + "k", all_k, 2, h * depth, depth);
      int vh = b.slice(head + "v", all_v, 1, h * depth, depth);  // features are rows here
      int bias = b.g.add_constant(head + "mix.b", rows_of(l.qkv_bias, 2 * d + h * depth, depth));
      heads.push_back(b.g.add_node(OpKind::MatMul, head + "mix", {b.attention_weights(head, qh, kh), vh, bias}));
    }
    x = b.finish_layer(i, x, heads);
  }
  if (with_scores) b.g.outputs.push_back(b.scores(x));
  b.g.outputs.insert(b.g.outputs.end(), caches.begin(), caches.end());
  verify(b.g);
  return b.g;
}

CachedPrograms compile_cached_gpt(const GptWeights& w, int context, int chunk, const std::vector<int>& text,
                                  const CompileOptions& o, const QuantOptions& quant) {
  check(context % chunk == 0, "the context must be a multiple of the chunk size");
  // Calibrate with a graph that reads a full context at once, starting with empty caches.
  Graph all = build_cached_gpt_graph(w, context, context, true);
  optimize_graph(all);
  std::vector<Tensor> samples;
  for (size_t at = 0; at + static_cast<size_t>(context) <= text.size(); at += static_cast<size_t>(context)) {
    samples.push_back(embed_tokens(w, {text.begin() + at, text.begin() + at + context}, 0, context));
  }
  Ranges measured = measure_ranges(all, samples, quant);
  std::map<std::string, int> id_of;
  for (const auto& entry : measured.max_abs) id_of[all.values[entry.first].name] = entry.first;

  // Both programs must use the same scales, because they share the caches. A value has the same
  // name in all graphs.
  auto quantize = [&](Graph g) {
    optimize_graph(g);
    Ranges ranges;
    for (size_t i = 0; i < g.values.size(); i++) {
      auto it = id_of.find(g.values[i].name);
      if (it == id_of.end()) continue;
      int id = static_cast<int>(i);
      ranges.max_abs[id] = measured.max_abs.at(it->second);
      if (measured.feature_max.count(it->second) > 0) ranges.feature_max[id] = measured.feature_max.at(it->second);
    }
    return quantize_graph(g, ranges);
  };
  std::vector<CompileResult> r = compile_int8_graphs(
      {quantize(build_cached_gpt_graph(w, chunk, context, false)), quantize(build_cached_gpt_graph(w, 1, context, true))}, o);
  return {std::move(r[0]), std::move(r[1]), chunk, context};
}

std::vector<float> CachedGenerator::start(const std::vector<int>& ids) {
  int count = static_cast<int>(ids.size());
  check(count >= 1 && count <= context_, "start: the text must have 1 to " + std::to_string(context_) + " tokens");
  // Old entries need not be erased: the softmax never looks behind the current position.
  for (position_ = 0; position_ < count - 1; position_ += chunk_) {
    std::vector<int> part(ids.begin() + position_, ids.begin() + std::min(position_ + chunk_, count - 1));
    session_.run(0, embed_tokens(weights_, part, position_, chunk_), position_);
    prefill_cycles_ += session_.stats().total_cycles;
  }
  position_ = count - 1;  // the padding of the last chunk will be overwritten
  return next(ids.back());
}

std::vector<float> CachedGenerator::next(int id) {
  check(position_ < context_, "next: the cache is full");
  Tensor scores = session_.run(1, embed_tokens(weights_, {id}, position_, 1), position_);
  decode_cycles_ += session_.stats().total_cycles;
  position_++;
  return scores.f32;
}

std::vector<int> CachedGenerator::generate(std::vector<int> ids, int count, const Sampling& s) {
  std::mt19937 rng(s.seed);
  std::vector<float> scores;
  for (int i = 0; i < count; i++) {
    bool full = position_ == context_;
    if (i == 0 || full) {  // when the cache is full, start again with the last half of the text
      size_t keep = std::min(ids.size(), static_cast<size_t>(full && i > 0 ? context_ / 2 : context_));
      scores = start({ids.end() - static_cast<int64_t>(keep), ids.end()});
    } else {
      scores = next(ids.back());
    }
    ids.push_back(pick_word(scores, s.temperature, s.top_k, rng));
  }
  return ids;
}

}  // namespace tnpu
