// svg.h - Draws compiler results as SVG pictures (used by `tnc --emit-svg` and the tutorial).
#pragma once

#include <string>
#include <vector>

#include "ch08_memory/memory_planner.h"
#include "ch06_simulator/simulator.h"

namespace tnpu {

// One row per engine, one bar per instruction.
std::string timeline_svg(const std::string& title, const std::vector<Instr>& program, const SimStats& stats);

// Several timelines above each other on the same time axis, to compare schedules.
struct TimelineRow {
  std::string title;
  const std::vector<Instr>* program;
  const SimStats* stats;
};
std::string timelines_svg(const std::string& title, const std::vector<TimelineRow>& rows);

// Horizontal: time. Vertical: address. One rectangle per block.
struct MemoryPanel {
  std::string title;
  std::vector<MemBlock> blocks;
  int64_t total = 0;
};
std::string memory_svg(const std::string& title, const std::string& time_label,
                       const std::vector<MemoryPanel>& panels);

void write_text_file(const std::string& path, const std::string& text);

}  // namespace tnpu
