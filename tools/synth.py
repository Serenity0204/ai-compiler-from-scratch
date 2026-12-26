"""Synthesizes a circuit: turns SystemVerilog into logic gates and registers with Yosys.

Usage: python tools/synth.py                              all circuits, prints a table
       python tools/synth.py requantize                   one circuit
       python tools/synth.py systolic_array ROWS=2 COLS=2
       python tools/synth.py --netlists <folder> "ch24_rtl_basics relu" ...    also writes the gates as Verilog

Fails if a circuit cannot be built: unknown constructs, latches, wires with two drivers, loops.
Needs a recent Yosys: pip install yowasp-yosys
"""
import concurrent.futures as cf
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SOURCES = sorted(glob.glob(os.path.join(ROOT, "steps", "*", "*.sv")))
MEMORIES = ["sram", "sram_two_ports"]  # blocks that a chip factory delivers: they stay as they are


def find_yosys():
    # Yosys from Ubuntu 24.04 (0.33) does not know arrays such as logic [3:0][7:0], so prefer the other one.
    beside = os.path.join(os.path.dirname(sys.executable), "yowasp-yosys")
    return os.environ.get("YOSYS") or shutil.which("yowasp-yosys") or (beside if os.path.exists(beside) else shutil.which("yosys"))


def synthesize(top, params=(), netlist=None):
    """Returns (number of gates, number of register bits, bytes in memory blocks)."""
    names = {os.path.splitext(os.path.basename(s))[0]: os.path.basename(s) for s in SOURCES}
    commands = ["read_verilog -sv -DSYNTHESIS " + " ".join(f for n, f in names.items() if n not in MEMORIES)]
    if any(n in MEMORIES for n in names):  # -lib: read only the outside, not the contents
        commands.append("read_verilog -sv -lib " + " ".join(f for n, f in names.items() if n in MEMORIES))
    if params:
        commands.append("chparam " + " ".join("-set " + p.replace("=", " ") for p in params) + " " + top)
    commands += [
        f"hierarchy -check -top {top}",
        "proc",
        "select -assert-none t:$dlatch t:$adlatch t:$dlatchsr",  # a latch is always a mistake here
        f"synth -top {top}",
        "check -assert",
        "stat",
    ]
    if netlist:
        # The parameters are part of the module's name now; give it back its own name.
        commands += [f"rename -top {top}", "write_verilog -noattr netlist.v"]
    commands += ["flatten", "delete t:$_*", "write_verilog -noattr memories.v"]  # only the memory blocks are left
    # The YoWASP version sees only the current folder, so everything it needs is copied there.
    with tempfile.TemporaryDirectory() as work:
        for s in SOURCES:
            shutil.copy(s, work)
        done = subprocess.run([find_yosys(), "-p", "; ".join(commands)], cwd=work, capture_output=True, text=True)
        memories = os.path.join(work, "memories.v")
        memories = open(memories).read() if os.path.exists(memories) else ""
        if done.returncode == 0 and netlist:
            shutil.copyfile(os.path.join(work, "netlist.v"), netlist)
    if done.returncode != 0:
        raise RuntimeError(f"{top} (exit code {done.returncode}): " + "\n".join((done.stdout + done.stderr).strip().splitlines()[-4:]))
    # The last block of the last `stat` is the whole design, or the only module.
    report = done.stdout.rsplit("Printing statistics.", 1)[1].split("Executing FLATTEN", 1)[0]
    block = re.split(r"^===.*===$", report, flags=re.M)[-1]
    cells = {name: int(n) for n, name in re.findall(r"^\s+(\d+)\s+(\$_\w+_)$", block, flags=re.M)}
    registers = sum(n for name, n in cells.items() if "DFF" in name)
    size = sum(int(b) * int(w) for b, w in re.findall(r"\.BYTES\((\d+)\),\s*\.WORDS\((\d+)\)", memories))
    return sum(cells.values()) - registers, registers, size


def main():
    if not find_yosys():
        sys.exit("Yosys was not found: pip install yowasp-yosys")
    jobs = []  # (name, module, parameters, file for the gates)
    if sys.argv[1:2] == ["--netlists"]:  # used by CMakeLists.txt: "<folder> <module> [<name> <parameters>]"
        folder = sys.argv[2]
        os.makedirs(folder, exist_ok=True)
        for circuit in sys.argv[3:]:
            _, module, *rest = circuit.split()
            name = rest[0] if rest else module
            jobs.append((name, module, rest[1:], os.path.join(folder, name + ".v")))
    else:
        params = [a for a in sys.argv[1:] if "=" in a]
        modules = [a for a in sys.argv[1:] if "=" not in a] or [os.path.splitext(os.path.basename(s))[0] for s in SOURCES]
        jobs = [(m, m, params, None) for m in modules if m not in MEMORIES]
    # The first run after an installation prepares Yosys itself. Do that once, not in several processes at a time.
    subprocess.run([find_yosys(), "-V"], capture_output=True)
    failed = False
    print(f"{'circuit':18}{'gates':>10}{'register bits':>16}{'memory bytes':>15}")
    with cf.ThreadPoolExecutor(os.cpu_count()) as pool:
        for name, job in [(name, pool.submit(synthesize, module, params, file)) for name, module, params, file in jobs]:
            try:
                gates, registers, memory = job.result()
                print(f"{name:18}{gates:10,}{registers:16,}" + (f"{memory:15,}" if memory else ""), flush=True)
            except RuntimeError as e:
                failed = True
                print(f"FAILED {e}")
    sys.exit(failed)


if __name__ == "__main__":
    main()
