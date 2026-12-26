"""Checks the structure of the tutorial: steps depend only on earlier steps, links are valid."""
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
STEPS = os.path.join(ROOT, "steps")
errors = []

for step in sorted(os.listdir(STEPS)):
    folder = os.path.join(STEPS, step)
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not name.endswith((".h", ".cpp", ".sv", ".md")):
            continue
        text = open(path, encoding="utf-8").read()

        # Library code may include its own and earlier steps. Programs (demos, tools) may use anything.
        is_program = re.search(r"^int main\(", text, re.M) is not None
        if name.endswith((".h", ".cpp")) and step != "common" and not is_program:
            for used in re.findall(r'#include "(\w+)/', text):
                if used > step:
                    errors.append(f"{step}/{name} includes the later step {used}")

        # Circuits contain only what can be built; everything for testing belongs to the C++ side.
        if name.endswith(".sv"):
            code = re.sub(r"//.*", "", text)
            for wrong in re.findall(r"\binitial\b|\$display|\$random|\$finish|#\d+\s*;", code):
                errors.append(f"{step}/{name} uses {wrong}, which is not a circuit")

        if name.endswith(".md"):
            text = re.sub(r"```.*?```", "", text, flags=re.S)
            for link in re.findall(r"\]\(([^)#\s]+)", text):
                if "://" not in link and not os.path.exists(os.path.join(folder, link)):
                    errors.append(f"{step}/{name}: broken link {link}")

for link in re.findall(r"\]\(([^)#\s]+)", open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()):
    if "://" not in link and not os.path.exists(os.path.join(ROOT, link)):
        errors.append(f"README.md: broken link {link}")

print("\n".join(errors) if errors else "all steps are fine")
sys.exit(1 if errors else 0)
