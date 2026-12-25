#include "common/svg.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "ch01_graph/tensor.h"  // check()

namespace tnpu {

static const char* kFont =
    "'PingFang SC','Microsoft YaHei','Noto Sans SC','WenQuanYi Zen Hei',sans-serif";
static const char* kEngineColor[kNumEngines] = {"#EA8A0B", "#7C3AED", "#0284C7"};
static const char* kPalette[] = {"#7C3AED", "#0284C7", "#0E9F6E", "#EA8A0B", "#DC2F45",
                                 "#0F766E", "#B7860B", "#64748B", "#BE185D", "#4F46E5"};

static std::string escape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '<') out += "&lt;";
    else if (c == '&') out += "&amp;";
    else out += c;
  }
  return out;
}

static std::string rect(double x, double y, double w, double h, const std::string& fill,
                        const std::string& extra = "") {
  char buf[256];
  std::snprintf(buf, sizeof buf, "<rect x=\"%.2f\" y=\"%.2f\" width=\"%.2f\" height=\"%.2f\" fill=\"%s\" %s/>\n",
                x, y, w, h, fill.c_str(), extra.c_str());
  return buf;
}

static std::string text(double x, double y, const std::string& s, int size, const std::string& color,
                        const std::string& anchor = "start", bool bold = false) {
  std::ostringstream os;
  os << "<text x=\"" << x << "\" y=\"" << y << "\" font-size=\"" << size << "\" fill=\"" << color
     << "\" text-anchor=\"" << anchor << "\"" << (bold ? " font-weight=\"700\"" : "") << ">" << escape(s)
     << "</text>\n";
  return os.str();
}

static std::string document(int w, int h, const std::string& body) {
  std::ostringstream os;
  os << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 " << w << " " << h << "\" width=\"" << w
     << "\" height=\"" << h << "\" font-family=\"" << kFont << "\">\n"
     << rect(1, 1, w - 2, h - 2, "#FFFDF8", "rx=\"16\" stroke=\"#CBD5E1\"") << body << "</svg>\n";
  return os.str();
}

// "31891" -> "31,891"
static std::string with_commas(int64_t v) {
  std::string s = std::to_string(v);
  for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(i, ",");
  return s;
}

std::string timelines_svg(const std::string& title, const std::vector<TimelineRow>& rows) {
  const int kWidth = 1100, kLeft = 84, kRight = 32, kLane = 30, kRowHeight = 3 * kLane + 58;
  double plot = kWidth - kLeft - kRight;
  int64_t longest = 1;
  for (const TimelineRow& r : rows) longest = std::max(longest, r.stats->total_cycles);

  std::string body = text(28, 40, title, 20, "#1E293B", "start", true);
  double y = 64;
  for (const TimelineRow& r : rows) {
    body += text(28, y + 14, r.title, 14, "#1E293B", "start", true);
    body += text(kWidth - kRight, y + 14, with_commas(r.stats->total_cycles) + " cycles", 14, "#1E293B", "end", true);
    y += 24;
    for (int e = 0; e < kNumEngines; e++) {
      body += text(28, y + e * kLane + 18, engine_name(e), 13, kEngineColor[e], "start", true);
      body += rect(kLeft, y + e * kLane, plot, kLane - 4, "#F1F5F9", "rx=\"3\"");
    }
    for (const TraceEvent& t : r.stats->trace) {
      double x0 = kLeft + plot * t.start / longest, w = plot * (t.end - t.start) / longest;
      // Neighbouring groups are drawn in alternating shades. A thin gap separates bars.
      int tag = (*r.program)[t.instr].tag;
      std::string shade = tag % 2 ? "fill-opacity=\"0.55\"" : "";
      body += rect(x0, y + t.engine * kLane + 2, std::max(0.4, w > 2 ? w - 0.6 : w), kLane - 8,
                   kEngineColor[t.engine], shade);
    }
    y += kRowHeight - 24;
  }
  body += text(kLeft, y, "0", 12, "#5B6B82");
  body += text(kWidth - kRight, y, with_commas(longest) + " cycles", 12, "#5B6B82", "end");
  return document(kWidth, static_cast<int>(y) + 20, body);
}

std::string timeline_svg(const std::string& title, const std::vector<Instr>& program, const SimStats& stats) {
  return timelines_svg(title, {{"", &program, &stats}});
}

std::string memory_svg(const std::string& title, const std::string& time_label,
                       const std::vector<MemoryPanel>& panels) {
  const int kWidth = 1100, kTop = 96, kPlotHeight = 340, kGap = 36;
  int count = static_cast<int>(panels.size());
  double panel_width = (kWidth - 64.0 - kGap * (count - 1)) / count;
  int64_t tallest = 1;
  int steps = 1;
  for (const MemoryPanel& p : panels) {
    tallest = std::max(tallest, p.total);
    for (const MemBlock& b : p.blocks) steps = std::max(steps, b.last + 1);
  }

  std::string body = text(28, 40, title, 20, "#1E293B", "start", true);
  for (int i = 0; i < count; i++) {
    const MemoryPanel& p = panels[i];
    double x0 = 32 + i * (panel_width + kGap);
    double bottom = kTop + kPlotHeight;
    body += text(x0, kTop - 14, p.title + "    " + with_commas(p.total) + " B", 15, "#1E293B", "start", true);
    body += rect(x0, kTop, panel_width, kPlotHeight, "#F8FAFC", "stroke=\"#CBD5E1\"");
    double step_width = panel_width / steps;
    for (int s = 0; s < steps; s++) {
      body += text(x0 + (s + 0.5) * step_width, bottom + 18, std::to_string(s), 12, "#5B6B82", "middle");
    }
    body += text(x0 + panel_width / 2, bottom + 38, time_label, 13, "#5B6B82", "middle");
    for (size_t k = 0; k < p.blocks.size(); k++) {
      const MemBlock& b = p.blocks[k];
      double h = std::max(1.0, static_cast<double>(kPlotHeight) * b.size / tallest);
      double y = bottom - static_cast<double>(kPlotHeight) * b.offset / tallest - h;  // address 0 at the bottom
      double x = x0 + b.first * step_width, w = (b.last - b.first + 1) * step_width;
      body += rect(x + 1, y + 0.5, w - 2, std::max(0.6, h - 1), kPalette[k % 10], "rx=\"3\" fill-opacity=\"0.82\"");
      // Rough estimate: 7 px per character at size 12.
      bool fits = h > 15 && w > 7.0 * b.name.size();
      if (fits) body += text(x + w / 2, y + h / 2 + 4, b.name, 12, "white", "middle", true);
    }
    double line = bottom - static_cast<double>(kPlotHeight) * p.total / tallest;
    char buf[200];
    std::snprintf(buf, sizeof buf,
                  "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"#DC2F45\" stroke-width=\"2\" "
                  "stroke-dasharray=\"6 4\"/>\n", x0, line, x0 + panel_width, line);
    body += buf;
  }
  return document(kWidth, kTop + kPlotHeight + 60, body);
}

void write_text_file(const std::string& path, const std::string& content) {
  std::ofstream f(path, std::ios::binary);
  f << content;
  check(f.flush().good(), "cannot write " + path);
}

}  // namespace tnpu
