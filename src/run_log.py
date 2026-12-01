"""Small helpers for reproducible runs: every run saves its config and git commit."""
import json
import subprocess
import time
from pathlib import Path


def start_run(out_dir: str, config: dict) -> Path:
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "unknown"
    meta = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": commit, "config": config}
    (p / "run_config.json").write_text(json.dumps(meta, indent=2))
    return p
