#include "ch02_import/importer.h"

#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

namespace tnpu {

// ---------------------------------------------------------------- small helpers

static std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> parts;
  std::string part;
  std::istringstream is(s);
  while (std::getline(is, part, sep)) {
    if (!part.empty()) parts.push_back(part);
  }
  return parts;
}

static std::vector<int> parse_ints(const std::string& s) {
  std::vector<int> out;
  for (const std::string& p : split(s, ',')) out.push_back(std::stoi(p));
  return out;
}

static std::string join_ints(const std::vector<int>& v) {
  std::string s;
  for (size_t i = 0; i < v.size(); i++) s += (i ? "," : "") + std::to_string(v[i]);
  return s;
}

static std::string weights_path(const std::string& path) {
  size_t dot = path.rfind(".tgraph");
  check(dot != std::string::npos, "expected a .tgraph file: " + path);
  return path.substr(0, dot) + ".bin";
}

// ---------------------------------------------------------------- .tgraph

Graph load_tgraph(const std::string& path) {
  std::ifstream file(path);
  check(file.good(), "cannot open file: " + path);
  std::vector<uint8_t> blob = read_binary_file(weights_path(path));

  Graph g;
  std::map<std::string, int> symbols;  // value name -> value id
  std::string line;
  int line_no = 0;

  while (std::getline(file, line)) {
    line_no++;
    std::string where = path + ":" + std::to_string(line_no) + ": ";
    std::istringstream is(line);
    std::string keyword;
    is >> keyword;
    if (keyword.empty() || keyword[0] == '#') continue;

    if (keyword == "tgraph") {  // tgraph <version>
      int version = 0;
      is >> version;
      check(version == 1, where + "unsupported version");
    } else if (keyword == "name") {
      is >> g.name;
    } else if (keyword == "input") {  // input <name> <shape>
      std::string name, shape;
      is >> name >> shape;
      symbols[name] = g.add_input(name, parse_ints(shape));
    } else if (keyword == "const") {  // const <name> <shape> <byte offset>
      std::string name, shape;
      size_t offset = 0;
      is >> name >> shape >> offset;
      Tensor t = make_tensor(DType::F32, parse_ints(shape));
      check(offset + t.bytes() <= blob.size(), where + "weight file is too small");
      std::memcpy(t.f32.data(), blob.data() + offset, t.bytes());
      symbols[name] = g.add_constant(name, t);
    } else if (keyword == "node") {  // node <Op> <name> <in1,in2,...> [key=value ...]
      std::string op_text, name, inputs_text, attr;
      is >> op_text >> name >> inputs_text;
      OpKind op;
      check(op_from_name(op_text, op), where + "unknown op " + op_text);
      std::vector<int> inputs;
      for (const std::string& in : split(inputs_text, ',')) {
        check(symbols.count(in) > 0, where + "undefined value " + in);
        inputs.push_back(symbols[in]);
      }
      Attrs attrs;
      while (is >> attr) {
        size_t eq = attr.find('=');
        check(eq != std::string::npos, where + "expected key=value, got " + attr);
        std::string key = attr.substr(0, eq), value = attr.substr(eq + 1);
        if (key == "kernel") attrs.kernel = std::stoi(value);
        else if (key == "stride") attrs.stride = std::stoi(value);
        else if (key == "pad") attrs.pad = std::stoi(value);
        else if (key == "eps") attrs.eps = std::stof(value);
        else if (key == "perm") attrs.perm = parse_ints(value);
        else if (key == "alpha") attrs.alpha = std::stof(value);
        else if (key == "approximate") attrs.approximate = std::stoi(value) != 0;
        else if (key == "axis") attrs.axis = std::stoi(value);
        else if (key == "begin") attrs.begin = std::stoi(value);
        else if (key == "length") attrs.length = std::stoi(value);
        else check(false, where + "unknown attribute " + key);
      }
      symbols[name] = g.add_node(op, name, inputs, attrs);
    } else if (keyword == "output") {
      std::string name;
      is >> name;
      check(symbols.count(name) > 0, where + "undefined output " + name);
      g.outputs.push_back(symbols[name]);
    } else {
      check(false, where + "unknown keyword " + keyword);
    }
  }
  verify(g);
  return g;
}

void save_tgraph(const Graph& g, const std::string& path) {
  std::ofstream text(path);
  std::ofstream bin(weights_path(path), std::ios::binary);
  check(text.good() && bin.good(), "cannot write " + path);
  text << "tgraph 1\nname " << g.name << "\n";
  for (int id : g.inputs) text << "input " << g.values[id].name << " " << join_ints(g.values[id].shape) << "\n";
  size_t offset = 0;
  for (const Value& v : g.values) {
    if (!v.is_const) continue;
    check(v.dtype == DType::F32, "save_tgraph: only f32 graphs can be saved");
    text << "const " << v.name << " " << join_ints(v.shape) << " " << offset << "\n";
    bin.write(reinterpret_cast<const char*>(v.data.f32.data()), v.data.bytes());
    offset += v.data.bytes();
  }
  for (const Node& n : g.nodes) {
    check(n.attrs.layout == Layout::NCHW, "save_tgraph: only NCHW graphs can be saved");
    text << "node " << op_name(n.op) << " " << g.values[n.output].name << " ";
    for (size_t i = 0; i < n.inputs.size(); i++) text << (i ? "," : "") << g.values[n.inputs[i]].name;
    if (n.op == OpKind::Conv2D) text << " stride=" << n.attrs.stride << " pad=" << n.attrs.pad;
    if (n.op == OpKind::MaxPool || n.op == OpKind::AvgPool) {
      text << " kernel=" << n.attrs.kernel << " stride=" << n.attrs.stride << " pad=" << n.attrs.pad;
    }
    if (n.op == OpKind::BatchNorm || n.op == OpKind::LayerNorm) text << " eps=" << n.attrs.eps;
    if (n.op == OpKind::Transpose) text << " perm=" << join_ints(n.attrs.perm);
    if (n.op == OpKind::MatMul) text << " alpha=" << n.attrs.alpha;
    if (n.op == OpKind::Append) text << " axis=" << n.attrs.axis;
    if (n.op == OpKind::Slice) {
      text << " axis=" << n.attrs.axis << " begin=" << n.attrs.begin << " length=" << n.attrs.length;
    }
    if (n.op == OpKind::Gelu && n.attrs.approximate) text << " approximate=1";
    text << "\n";
  }
  for (int id : g.outputs) text << "output " << g.values[id].name << "\n";
}

}  // namespace tnpu
