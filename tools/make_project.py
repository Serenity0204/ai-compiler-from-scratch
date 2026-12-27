"""Writes project/: the code of chapters 1 to 23 as one ordinary C++ project, without the tutorial.

Usage: python tools/make_project.py            writes project/
       python tools/make_project.py --check    fails if project/ is not up to date (used by CI)

steps/ stays the only place where code is edited. This script gives every file its place in src/, adapts
the #includes, and takes the references to chapters out of the comments. The README and the build file
of the project are in tools/project/.
"""
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

LAYOUT = {
    "src/ir": ["ch01_graph/tensor.h", "ch01_graph/tensor.cpp", "ch01_graph/graph.h", "ch01_graph/graph.cpp"],
    "src/frontend": ["ch02_import/importer.h", "ch02_import/importer.cpp", "ch02_import/dataset.h", "ch02_import/dataset.cpp"],
    "src/interpreter": [
        "ch03_interpreter/interpreter.h", "ch03_interpreter/interpreter.cpp", "ch03_interpreter/host_kernels.h",
        "ch03_interpreter/host_kernels.cpp", "ch03_interpreter/parallel.h", "ch05_quantize/interpreter_int8.cpp",
        "ch16_attention/attention_kernels.cpp", "ch18_nonlinear/nonlinear_kernels.cpp"],
    "src/passes": ["ch04_passes/passes.h", "ch04_passes/passes.cpp", "ch19_mini_gpt/move_value_bias.cpp"],
    "src/quantize": [
        "ch05_quantize/quantize.h", "ch05_quantize/quantize.cpp", "ch05_quantize/quant_math.h",
        "ch22_llm_quant/measure_ranges.cpp", "ch18_nonlinear/softmax_i8.cpp", "ch18_nonlinear/layer_norm_i8.cpp"],
    "src/hardware": ["ch06_simulator/isa.h", "ch06_simulator/isa.cpp", "ch06_simulator/simulator.h", "ch06_simulator/simulator.cpp"],
    "src/backend": [
        "ch07_fusion/fusion.h", "ch07_fusion/fusion.cpp", "ch08_memory/memory_planner.h", "ch08_memory/memory_planner.cpp",
        "ch08_memory/views.h", "ch19_mini_gpt/views.cpp", "ch20_kv_cache/append.cpp", "ch09_tiling/tiling.h",
        "ch09_tiling/tiling.cpp", "ch10_codegen/codegen.h", "ch10_codegen/codegen.cpp", "ch10_codegen/dependencies.h",
        "ch10_codegen/dependencies.cpp", "ch21_gpt2/nearest_dependencies.cpp", "ch11_schedule/scheduler.h",
        "ch11_schedule/scheduler.cpp"],
    "src/runtime": ["ch12_runtime/program.h", "ch12_runtime/program.cpp", "ch12_runtime/runtime.h", "ch12_runtime/runtime.cpp"],
    "src/mlir": ["ch13_mlir/mlir_export.h", "ch13_mlir/mlir_export.cpp"],
    "src/compiler": ["ch14_compiler/compiler.h", "ch14_compiler/compiler.cpp"],
    "src/llm": [
        "ch19_mini_gpt/gpt_weights.h", "ch19_mini_gpt/gpt_weights.cpp", "ch19_mini_gpt/gpt_graph.h", "ch19_mini_gpt/gpt_graph.cpp",
        "ch19_mini_gpt/text_generator.h", "ch19_mini_gpt/text_generator.cpp", "ch19_mini_gpt/characters.h",
        "ch20_kv_cache/cached_gpt.h", "ch20_kv_cache/cached_gpt.cpp", "ch21_gpt2/bpe.h", "ch21_gpt2/bpe.cpp", "ch21_gpt2/gpt2.h",
        "ch21_gpt2/cached_interpreter.h", "ch22_llm_quant/center_head.h", "ch22_llm_quant/center_head.cpp",
        "ch22_llm_quant/perplexity.h", "ch22_llm_quant/perplexity.cpp", "ch23_llm_performance/model_shape.h",
        "ch23_llm_performance/model_shape.cpp"],
    "src/reference": [
        "ch15_transformer/tiny_gpt.h", "ch15_transformer/tiny_gpt.cpp", "ch16_attention/attention.h", "ch16_attention/attention.cpp"],
    "src/common": ["common/svg.h", "common/svg.cpp"],
    "apps": ["ch14_compiler/tnc.cpp", "ch12_runtime/tnrun.cpp", "ch23_llm_performance/tngpt.cpp"],
    "scripts": ["ch02_import/export.py", "ch02_import/models.py", "ch21_gpt2/old_checkpoint.py"],
}
RENAMED = {
    "ch02_import/train.py": "scripts/train_mnist.py",
    "ch15_transformer/train.py": "scripts/train_tiny_gpt.py",
    "ch16_attention/train.py": "scripts/train_lookup.py",
    "ch19_mini_gpt/train.py": "scripts/train_mini_gpt.py",
    "ch21_gpt2/download.py": "scripts/download_gpt2.py",
    "ch16_attention/lookup.h": "tests/lookup.h",
    "common/demo_util.h": "tests/test_util.h",
}
PLACE = {step: f"{folder}/{os.path.basename(step)}" for folder, steps in LAYOUT.items() for step in steps}
PLACE.update(RENAMED)

# References to the tutorial. Whatever is left after these replacements is an error.
CHAPTERS = r"[Cc]hapters? \d+(?:(?:, | and | to )\d+)*"
PATTERNS = [
    (rf" \((?:see |added in |since )?{CHAPTERS}\)", ""),
    (rf",? see {CHAPTERS}\b", ""),
    (rf"// (?:Tests for )?{CHAPTERS}[:,] (\w)", lambda m: "// " + m.group(1).upper()),
    (rf"  (?://|#) {CHAPTERS}$", ""),
]
EXACT = {
    "src/ir/graph.h": [
        ("  // Added in chapters 16 to 18, for Transformers:", "  // For Transformers:"),
        ("  // Added in chapter 19. They only describe", "  // These only describe"),
        ("  // Added in chapter 20:", "  // For KV caches:")],
    "src/frontend/importer.h": [("written by export.py and explained in README.md.", "written by scripts/export.py.")],
    "src/interpreter/parallel.h": [("Added in chapter 21, for GPT-2: simulating one", "Needed for GPT-2: simulating one")],
    "src/interpreter/interpreter_int8.cpp": [("// chapter 22: {mult_a", "// {mult_a")],
    "src/quantize/quantize.h": [("---- chapter 22: large language", "---- large language")],
    "src/hardware/isa.h": [
        ("  // Added in chapter 18, all on the VPU:", "  // For Transformers, all on the VPU:"),
        ("// instructions of chapter 18: their table", "// nonlinear instructions: their table"),
        ("use the costs that were measured on the circuit", "use the costs that were measured on an RTL model of the chip")],
    "src/hardware/isa.cpp": [("the circuit in steps/ch30_chip", "an RTL model of the chip")],
    "src/hardware/simulator.h": [("In chapter 30 there is a second one: the real circuit.", "The simulator is one, an RTL model could be another.")],
    "src/backend/tiling.h": [("(views, chapter 19)", "(views)")],
    "src/backend/tiling.cpp": [("one tile longer: see ch09_tiling/README.md", "one tile longer")],
    "src/runtime/program.cpp": [
        ("// 2: instructions of chapter 18. 3: KV cache (20). 4: scales per channel (22)", "// 2: nonlinear instructions. 3: KV cache. 4: scales per channel")],
    "src/backend/views.h": [("views.cpp, where they are needed for the first time.", "views.cpp.")],
    "src/llm/gpt_weights.h": [("described in train.py:", "described in scripts/train_mini_gpt.py:")],
    "src/llm/gpt_graph.h": [("Chapter 20 puts them together in a different way.", "cached_gpt.cpp puts them together in a different way.")],
    "src/llm/cached_gpt.cpp": [("chapter 19 adds it later", "it is added later")],
    "src/llm/gpt2.h": [("See download.py.", "See scripts/download_gpt2.py.")],
    "src/reference/tiny_gpt.h": [("Implemented and explained in chapter 16.", "Implemented in attention.cpp.")],
    "src/common/svg.h": [("(used by `tnc --emit-svg` and the tutorial)", "(used by `tnc --emit-svg`)")],
    "apps/tngpt.cpp": [("The three repairs of chapter 22. Without them,", "One scale per feature, a centered output layer, clipping. Without them,")],
    "scripts/models.py": [("the two demo models", "the two image models")],
    "scripts/train_mnist.py": [("Trains the demo models", "Trains the image models"), ("# small demo set", "# a small sample")],
    "scripts/train_tiny_gpt.py": [("the tiny GPT of chapter 15", "a tiny GPT")],
    "scripts/train_lookup.py": [
        ('sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ch02_import"))\n', ""),
        ("  # noqa: E402", ""), ("import sys\n", "")],
    "scripts/download_gpt2.py": [
        ("the quantized model in chapter 22.", "the quantized model."), ("The format of train.py in chapter 19.", "The format of train_mini_gpt.py."),
        ('os.path.abspath(__file__)), "..", "..")', 'os.path.abspath(__file__)), "..")')],
    "tests/lookup.h": [("The task of this chapter's demo model:", "The task of a small attention model:")],
    "tests/test_util.h": [("demo_util.h - Shared by the demos of chapters 7 to 14.", "test_util.h - Shared by several tests.")],
    "tests/test_attention.cpp": [("is fine since chapter 20 (new", "is fine (new")],
    "tests/test_end_to_end.cpp": [("The README and the lesson videos quote", "The README quotes")],
    "tests/test_nonlinear.cpp": [
        ("same Gelu as chapter 15", "same Gelu as the reference"), ("same LayerNorm as chapter 15", "same LayerNorm as the reference"),
        ("float kernels agree with chapter 15", "float kernels agree with the reference")],
}


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def convert(text, place):
    for old, new in EXACT.get(place, []):
        if text.count(old) == 0:
            sys.exit(f"tools/make_project.py: {place} does not contain '{old}' any more")
        text = text.replace(old, new)
    for step, new in PLACE.items():  # paths in #include, in usage texts and in comments
        text = text.replace("steps/" + step, new)
        text = text.replace(step, re.sub("^(src|tests)/", "", new))
    lines = []
    for line in text.split("\n"):
        for pattern, new in PATTERNS:
            line = re.sub(pattern, new, line)
        lines.append(line)
    text = "\n".join(lines)
    for i, line in enumerate(lines, 1):
        if re.search(r"\b[Cc]hapters?\b|\bch\d\d|steps/|[Tt]utorial|[Ll]esson", line):
            sys.exit(f"tools/make_project.py: still about the tutorial: {place}:{i}: {line.strip()}")
    return text


def only_code(text):
    """C++ without comments, texts, #includes and spaces: exactly this must be the same in steps/ and project/."""
    text = re.sub(r'"(?:[^"\\\n]|\\.)*"|//[^\n]*', lambda m: '""' if m.group()[0] == '"' else "", text)
    return re.sub(r"\s+", " ", re.sub(r"^\s*#include.*$", "", text, flags=re.M))


def build(out):
    tracked = subprocess.run(["git", "ls-files", "-z", "models", "tests", "tools/project", "steps"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.split("\0")
    parts = [("steps/" + step, new) for step, new in PLACE.items()]
    parts += [(f, f) for f in tracked if f.startswith("tests/") and not f.startswith("tests/test_rtl")]
    for source, new in parts:
        original = read(os.path.join(ROOT, source))
        text = convert(original, new)
        if new.endswith((".h", ".cpp")) and only_code(original) != only_code(text):
            sys.exit(f"tools/make_project.py: the code of {new} is not the same as in {source}")
        write(os.path.join(out, new), text.encode())
    for f in tracked:
        if f.startswith(("models/", "tools/project/")):
            with open(os.path.join(ROOT, f), "rb") as data:
                write(os.path.join(out, f.replace("tools/project/", "")), data.read())
    # Nothing may be forgotten: every library file of the chapters 1 to 23 has a place.
    for f in tracked:
        step = f[len("steps/"):]
        library = re.match(r"steps/(common|ch0\d|ch1\d|ch2[0-3])\w*/\w+\.(h|cpp)$", f) and not re.search(r"/(demo|check_mlir)\.cpp$", f)
        if library and step not in PLACE:
            sys.exit(f"tools/make_project.py: {f} has no place in the project")


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def contents(folder):
    result = {}
    for path, folders, names in os.walk(folder):
        folders[:] = [d for d in folders if d not in ("build", "gpt2", "__pycache__")]  # made by using the project
        for name in names:
            with open(os.path.join(path, name), "rb") as f:
                result[os.path.relpath(os.path.join(path, name), folder)] = f.read()
    return result


def main():
    project = os.path.join(ROOT, "project")
    with tempfile.TemporaryDirectory() as out:
        build(out)
        new, old = contents(out), contents(project)
        different = sorted(f for f in new.keys() | old.keys() if new.get(f) != old.get(f))
        if sys.argv[1:] == ["--check"]:
            if different:
                sys.exit("project/ is not up to date. Run: python tools/make_project.py\n  " + "\n  ".join(different))
            print(f"project/ is up to date: {len(new)} files")
            return
        for f in different:
            if f in new:
                write(os.path.join(project, f), new[f])
            else:
                os.remove(os.path.join(project, f))
        print(f"wrote project/: {len(new)} files, {len(different)} changed")


if __name__ == "__main__":
    main()
