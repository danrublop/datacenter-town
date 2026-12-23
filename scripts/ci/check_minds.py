import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "reverie/backend_server"
tests = sorted([*BACKEND.glob("test_*.py"), *BACKEND.glob("mind/test_*.py"), ROOT / "scripts/ci/check_whisper_plan.py"])
failed = []
for test in tests:
  cwd = BACKEND if BACKEND in test.parents else ROOT
  run = subprocess.run([sys.executable, str(test)], cwd=cwd, capture_output=True, text=True)
  print("ok  " if run.returncode == 0 else "FAIL", test.relative_to(ROOT), flush=True)
  if run.returncode:
    failed.append(test)
    print((run.stdout + run.stderr)[-1500:])
print(f"{len(tests) - len(failed)} of {len(tests)} passed")
sys.exit(bool(failed))
