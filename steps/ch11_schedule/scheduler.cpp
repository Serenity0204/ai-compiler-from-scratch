#include "ch11_schedule/scheduler.h"

#include <algorithm>
#include <limits>

#include "ch01_graph/tensor.h"  // check()
#include "ch06_simulator/simulator.h"
#include "ch10_codegen/dependencies.h"

namespace tnpu {

// ================================================================ graph level

// A set of finished tasks is stored as one bit per task, or as vector<bool> for any size.
using TaskSet = std::vector<bool>;

static bool contains(const std::vector<int>& v, int x) {
  return std::find(v.begin(), v.end(), x) != v.end();
}

// A task is ready when all tasks that produce its inputs are finished.
static bool is_ready(const std::vector<OrderTask>& tasks, const TaskSet& done, int t) {
  for (size_t p = 0; p < tasks.size(); p++) {
    if (!done[p] && contains(tasks[t].inputs, tasks[p].output)) return false;
  }
  return true;
}

// Bytes alive once the tasks in `done` have finished. A value is alive if it exists and
// some unfinished task still reads it.
static int64_t alive_after(const std::vector<OrderTask>& tasks, const std::map<int, int64_t>& size,
                           const std::vector<int>& keep, const TaskSet& done) {
  int64_t total = 0;
  for (const auto& entry : size) {
    int value = entry.first;
    // Graph inputs exist from the start, other values from their first producer on. (The heads
    // of an attention layer all write into the same value, see chapter 19.)
    bool produced = false, exists = false;
    bool needed = contains(keep, value);
    for (size_t t = 0; t < tasks.size(); t++) {
      if (tasks[t].output == value) {
        produced = true;
        if (done[t]) exists = true;
        else needed = true;  // more is still to come
      }
      if (contains(tasks[t].inputs, value) && !done[t]) needed = true;
    }
    if ((exists || !produced) && needed) total += entry.second;
  }
  return total;
}

// Memory that has to be added for the output of task t.
static int64_t new_bytes(const std::vector<OrderTask>& tasks, const std::map<int, int64_t>& size,
                         const TaskSet& done, int t) {
  for (size_t p = 0; p < tasks.size(); p++) {
    if (done[p] && tasks[p].output == tasks[t].output) return 0;  // another producer was faster
  }
  return size.at(tasks[t].output);
}

// The same bookkeeping for large graphs (chapter 21). Instead of looking at every value again
// after every step, it only updates the few values that the step has touched.
class LiveValues {
 public:
  LiveValues(const std::vector<OrderTask>& tasks, const std::map<int, int64_t>& size, const std::vector<int>& keep)
      : tasks_(tasks) {
    for (const auto& entry : size) state_[entry.first].size = entry.second;
    for (int v : keep) state_[v].keep = true;
    for (const OrderTask& t : tasks) {
      state_[t.output].writes_left++;
      state_[t.output].exists = false;  // not before its first producer has run
      for (int v : distinct(t.inputs)) state_[v].reads_left++;
    }
    for (const auto& entry : state_) alive_ += bytes(entry.second);
  }

  int64_t alive() const { return alive_; }
  bool is_ready(int t) const {
    for (int v : tasks_[t].inputs) {
      if (state_.at(v).writes_left > 0) return false;
    }
    return true;
  }
  int64_t new_bytes(int t) const {
    const State& out = state_.at(tasks_[t].output);
    return out.exists ? 0 : out.size;
  }
  // Marks task t as done, or takes that back.
  void run(int t) { update(t, -1); }
  void undo(int t) { update(t, +1); }

 private:
  struct State {
    int64_t size = 0;
    int reads_left = 0, writes_left = 0, writes_done = 0;
    bool exists = true, keep = false;
  };
  static int64_t bytes(const State& s) {
    bool needed = s.keep || s.reads_left > 0 || s.writes_left > 0;
    return s.exists && needed ? s.size : 0;
  }
  static std::vector<int> distinct(std::vector<int> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
  }
  void update(int t, int step) {
    for (int v : distinct(tasks_[t].inputs)) {
      State& s = state_.at(v);
      alive_ -= bytes(s);
      s.reads_left += step;
      alive_ += bytes(s);
    }
    State& out = state_.at(tasks_[t].output);
    alive_ -= bytes(out);
    out.writes_left += step;
    out.writes_done -= step;
    out.exists = out.writes_done > 0;
    alive_ += bytes(out);
  }

  const std::vector<OrderTask>& tasks_;
  std::map<int, State> state_;
  int64_t alive_ = 0;
};

int64_t peak_memory(const std::vector<OrderTask>& tasks, const std::map<int, int64_t>& size,
                    const std::vector<int>& keep, const std::vector<int>& order) {
  LiveValues live(tasks, size, keep);
  int64_t peak = 0;
  for (int t : order) {
    check(live.is_ready(t), "peak_memory: order violates a dependency");
    // While t runs, everything alive before it and its output exist at the same time.
    peak = std::max(peak, live.alive() + live.new_bytes(t));
    live.run(t);
  }
  return peak;
}

static std::vector<int> greedy_order(const std::vector<OrderTask>& tasks,
                                     const std::map<int, int64_t>& size,
                                     const std::vector<int>& keep) {
  std::vector<int> order;
  TaskSet done(tasks.size(), false);
  LiveValues live(tasks, size, keep);
  while (order.size() < tasks.size()) {
    int best = -1;
    int64_t best_alive = 0;
    for (size_t t = 0; t < tasks.size(); t++) {
      if (done[t] || !live.is_ready(static_cast<int>(t))) continue;
      live.run(static_cast<int>(t));  // pretend
      int64_t alive = live.alive();
      live.undo(static_cast<int>(t));
      if (best < 0 || alive < best_alive) {
        best = static_cast<int>(t);
        best_alive = alive;
      }
    }
    check(best >= 0, "order_for_memory: cyclic dependency");
    done[best] = true;
    live.run(best);
    order.push_back(best);
  }
  return order;
}

static std::vector<int> optimal_order(const std::vector<OrderTask>& tasks,
                                      const std::map<int, int64_t>& size,
                                      const std::vector<int>& keep) {
  // best[S] = lowest possible peak when exactly the tasks in bit set S have run.
  // How we got to S does not matter for what comes next, only S itself does: that is
  // why dynamic programming works here.
  int n = static_cast<int>(tasks.size());
  const int64_t kInf = std::numeric_limits<int64_t>::max();
  std::vector<int64_t> best(size_t{1} << n, kInf);
  std::vector<int> last(size_t{1} << n, -1);  // the task that ran last on the best path
  best[0] = 0;

  for (size_t s = 0; s < best.size(); s++) {
    if (best[s] == kInf) continue;  // not reachable
    TaskSet done(n, false);
    for (int t = 0; t < n; t++) done[t] = (s >> t) & 1;
    int64_t alive = alive_after(tasks, size, keep, done);
    for (int t = 0; t < n; t++) {
      if (done[t] || !is_ready(tasks, done, t)) continue;
      int64_t peak = std::max(best[s], alive + new_bytes(tasks, size, done, t));
      size_t next = s | (size_t{1} << t);
      if (peak < best[next]) {
        best[next] = peak;
        last[next] = t;
      }
    }
  }
  std::vector<int> order;
  for (size_t s = best.size() - 1; s != 0; s ^= size_t{1} << last[s]) {
    check(last[s] >= 0, "order_for_memory: cyclic dependency");
    order.push_back(last[s]);
  }
  std::reverse(order.begin(), order.end());
  return order;
}

std::vector<int> order_for_memory(const std::vector<OrderTask>& tasks,
                                  const std::map<int, int64_t>& size,
                                  const std::vector<int>& keep) {
  if (tasks.size() <= 16) return optimal_order(tasks, size, keep);
  // Greedy can be fooled. Keep the order of the program unless greedy is really better.
  std::vector<int> greedy = greedy_order(tasks, size, keep), as_written;
  TaskSet done(tasks.size(), false);
  for (size_t t = 0; t < tasks.size(); t++) {
    if (!is_ready(tasks, done, static_cast<int>(t))) return greedy;
    done[t] = true;
    as_written.push_back(static_cast<int>(t));
  }
  return peak_memory(tasks, size, keep, greedy) < peak_memory(tasks, size, keep, as_written) ? greedy : as_written;
}

// ================================================================ instruction level

const char* sched_mode_name(SchedMode m) {
  switch (m) {
    case SchedMode::Serial: return "serial";
    case SchedMode::InOrder: return "in-order";
    case SchedMode::List: return "list";
  }
  return "?";
}

int insert_waits(std::vector<Instr>& program) {
  std::vector<std::vector<int>> deps = nearest_dependencies(program);
  std::vector<int> position(program.size());  // rank of an instruction within its engine
  std::vector<VectorClock> clocks(program.size());
  std::vector<int> per_engine[kNumEngines];
  int emitted = 0;

  for (size_t j = 0; j < program.size(); j++) {
    int e = engine_of(program[j].op);
    position[j] = static_cast<int>(per_engine[e].size());

    // need[k]: how many instructions of engine k must be finished before j starts.
    int need[kNumEngines] = {0, 0, 0};
    for (int i : deps[j]) {
      int k = engine_of(program[i].op);
      if (k == e) continue;  // same engine: order is automatic
      need[k] = std::max(need[k], position[i] + 1);
    }

    VectorClock& clock = clocks[j];
    auto merge = [&](int engine, int count) {
      const VectorClock& other = clocks[per_engine[engine][count - 1]];
      for (int k = 0; k < kNumEngines; k++) clock.done[k] = std::max(clock.done[k], other.done[k]);
      clock.done[engine] = std::max(clock.done[engine], count);
    };
    // The previous instruction on this engine already guarantees a lot for free.
    if (position[j] > 0) merge(e, position[j]);

    // Take the most recent requirement first: it is the most likely to imply the others.
    while (true) {
      int pick = -1;
      for (int k = 0; k < kNumEngines; k++) {
        if (need[k] <= clock.done[k]) continue;  // already guaranteed
        if (pick < 0 || per_engine[k][need[k] - 1] > per_engine[pick][need[pick] - 1]) pick = k;
      }
      if (pick < 0) break;
      program[j].wait[pick] = need[pick];
      merge(pick, need[pick]);
      emitted++;
    }
    per_engine[e].push_back(static_cast<int>(j));
  }
  return emitted;
}

static std::vector<Instr> list_schedule(const HwConfig& hw, const std::vector<Instr>& program) {
  int n = static_cast<int>(program.size());
  std::vector<std::vector<int>> deps = nearest_dependencies(program);
  std::vector<std::vector<int>> users(n);
  std::vector<int> missing(n);  // dependencies that have not been scheduled yet
  for (int j = 0; j < n; j++) {
    missing[j] = static_cast<int>(deps[j].size());
    for (int i : deps[j]) users[i].push_back(j);
  }

  // priority[i] = length of the longest dependency path from i to the end of the program.
  // Instructions on the critical path get the highest priority.
  std::vector<int64_t> priority(n, 0);
  for (int i = n - 1; i >= 0; i--) {
    for (int u : users[i]) priority[i] = std::max(priority[i], priority[u]);
    priority[i] += instr_cycles(hw, program[i]);
  }

  std::vector<int64_t> ready_at(n, 0);  // when all inputs of i are available
  std::vector<int> ready;               // instructions whose dependencies are all scheduled
  for (int i = 0; i < n; i++) {
    if (missing[i] == 0) ready.push_back(i);
  }
  int64_t engine_free[kNumEngines] = {0, 0, 0};
  std::vector<Instr> result;

  while (static_cast<int>(result.size()) < n) {
    // Among all ready instructions, issue the one that can start earliest.
    // Ties are broken by priority, then by the original order.
    size_t pick = 0;
    int64_t best_start = 0;
    for (size_t r = 0; r < ready.size(); r++) {
      int i = ready[r], best = ready[pick];
      int64_t start = std::max(ready_at[i], engine_free[engine_of(program[i].op)]);
      bool better = start < best_start || (start == best_start && (priority[i] > priority[best] ||
                                                                   (priority[i] == priority[best] && i < best)));
      if (r == 0 || better) {
        pick = r;
        best_start = start;
      }
    }
    int best = ready[pick];
    ready[pick] = ready.back();
    ready.pop_back();
    int64_t end = best_start + instr_cycles(hw, program[best]);
    engine_free[engine_of(program[best].op)] = end;
    result.push_back(program[best]);
    for (int u : users[best]) {
      if (--missing[u] == 0) ready.push_back(u);
      ready_at[u] = std::max(ready_at[u], end);
    }
  }
  return result;
}

std::vector<Instr> schedule_instructions(const HwConfig& hw, const std::vector<Instr>& program,
                                         SchedMode mode) {
  std::vector<Instr> in_order = program;
  if (mode == SchedMode::Serial) {
    // Every instruction waits for everything issued before it.
    int count[kNumEngines] = {0, 0, 0};
    for (Instr& in : in_order) {
      for (int e = 0; e < kNumEngines; e++) in.wait[e] = count[e];
      count[engine_of(in.op)]++;
    }
    return in_order;
  }
  insert_waits(in_order);
  if (mode == SchedMode::InOrder) return in_order;

  std::vector<Instr> reordered = list_schedule(hw, program);
  insert_waits(reordered);
  // List scheduling is a heuristic. Never accept a result worse than the original order.
  bool better = simulate_timing(hw, reordered).total_cycles <= simulate_timing(hw, in_order).total_cycles;
  return better ? reordered : in_order;
}

}  // namespace tnpu
