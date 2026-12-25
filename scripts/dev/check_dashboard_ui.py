"""Random clicks on a throwaway copy of the dashboard: python scripts/dev/check_dashboard_ui.py [run] [time limit]"""
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRONT, BACK = "environment/frontend_server", "reverie/backend_server"
run = sys.argv[1] if len(sys.argv) > 1 else "stg-tom-maya-short2"
limit = sys.argv[2] if len(sys.argv) > 2 else "45s"
box = Path(tempfile.mkdtemp(prefix="dashboard-ui-"))
shutil.copytree(ROOT / FRONT, box / FRONT, ignore=shutil.ignore_patterns("storage", "temp_storage", "logs", "__pycache__"))
shutil.copytree(ROOT / FRONT / "storage" / run, box / FRONT / "storage" / run)
(box / FRONT / "temp_storage").mkdir()
(box / BACK / "logs").mkdir(parents=True)
shutil.copytree(ROOT / BACK / "llm", box / BACK / "llm")
shutil.copytree(ROOT / BACK / "mind", box / BACK / "mind")
shutil.copy(ROOT / BACK / "whisper_plan.py", box / BACK)
with socket.socket() as s:
  s.bind(("127.0.0.1", 0))
  port = s.getsockname()[1]
url = f"http://127.0.0.1:{port}/dashboard#run={run}"
trace = Path(tempfile.gettempdir()) / f"dashboard-ui-{int(time.time())}.bin"
server = subprocess.Popen([sys.executable, "manage.py", "runserver", "--noreload", f"127.0.0.1:{port}"], cwd=box / FRONT,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
  for _ in range(60):
    try:
      urllib.request.urlopen(url, timeout=2).close()
      break
    except OSError:
      time.sleep(0.5)
  else:
    sys.exit("the dashboard copy did not start")
  result = subprocess.run(["bombadil", "browser", "test", "--headless", "--width", "1440", "--height", "900", "--time-limit", limit,
                           "--output-path", str(trace), url])
finally:
  server.terminate()
  server.wait()
  shutil.rmtree(box)
print("trace:", trace)
sys.exit(result.returncode)
