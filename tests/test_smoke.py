"""The whole Gate 0 run on the tiny random model (CPU, a few minutes): every test writes its json and the report;
a second run skips finished tests and rebuilds the same report.
    python tests/test_smoke.py
"""
import os
import shutil
import subprocess
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
runs = os.path.join(root, "runs", "smoke")
shutil.rmtree(runs, ignore_errors=True)
r = subprocess.run([sys.executable, "gate0.py", "--smoke"], cwd=root, capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
for g in ("g1", "g2", "g3", "g4", "g5"):
    assert os.path.exists(os.path.join(runs, "smoke", f"{g}.json")), g
rep = open(os.path.join(runs, "gate0_results.txt"), encoding="utf-8").read()
assert "Verdicts" in rep and "G5a" in rep
print("1. full smoke run: five result files and the report: ok")
r2 = subprocess.run([sys.executable, "gate0.py", "--smoke"], cwd=root, capture_output=True, text=True)
assert r2.returncode == 0, r2.stderr[-3000:]
assert r2.stdout.count("already done") == 5
assert open(os.path.join(runs, "gate0_results.txt"), encoding="utf-8").read() == rep
print("2. a second run skips all five and rebuilds the same report: ok")
