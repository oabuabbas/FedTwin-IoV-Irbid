"""Provision Google Colab T4 GPU VM via `colab` CLI, run PEMS08 External Generalization, and download results."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

UPLOAD_FILES = [
    ("src/phase3_federated/train_fedtwin_benchmark.py", "/content/train_fedtwin_benchmark.py"),
    ("src/phase5_q1_upgrades/train_q1_stress_suite.py", "/content/train_q1_stress_suite.py"),
]

DOWNLOAD_FILES = [
    ("/content/phase6_pems08_generalization.json", "outputs/results/phase6_pems08_generalization.json"),
]


def run_cmd(cmd: list[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check, text=True, capture_output=capture)


def provision_session(colab_bin: str, session: str, gpu: str) -> str:
    res = run_cmd([colab_bin, "new", "-s", session, "--gpu", gpu], check=False, capture=True)
    if res.stdout:
        print(res.stdout.strip())
    if res.stderr:
        print(res.stderr.strip(), file=sys.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"Colab GPU '{gpu}' provisioning failed (exit {res.returncode}).")
    return gpu


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PEMS08 External Generalization on Google Colab T4.")
    parser.add_argument("--session", default="irbid-pems08")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()

    colab_bin = shutil.which("colab")
    if not colab_bin:
        raise SystemExit("`colab` CLI not found on PATH.")

    script_path = PROJECT_ROOT / "src" / "phase6_paper" / "run_pems08_generalization_colab.py"
    session_created = False
    try:
        print(f"[1/4] Provisioning Colab session '{args.session}' (GPU={args.gpu})...")
        hw = provision_session(colab_bin, args.session, args.gpu)
        session_created = True
        print(f"      Ready on {hw}.")

        print("[2/4] Uploading FedTwin training modules...")
        for rel_local, remote_path in UPLOAD_FILES:
            run_cmd([colab_bin, "upload", "-s", args.session, str(PROJECT_ROOT / rel_local), remote_path])

        print("[3/4] Running PEMS08 external benchmark on Colab T4...")
        run_cmd([colab_bin, "exec", "-s", args.session, "--timeout", "0", "-f", str(script_path)])

        print("[4/4] Downloading phase6_pems08_generalization.json...")
        for remote_path, rel_local in DOWNLOAD_FILES:
            local_out = PROJECT_ROOT / rel_local
            local_out.parent.mkdir(parents=True, exist_ok=True)
            run_cmd([colab_bin, "download", "-s", args.session, remote_path, str(local_out)])

        print("[OK] PEMS08 generalization results downloaded.")
    finally:
        if session_created and not args.keep:
            print(f"[CLEANUP] Stopping Colab session '{args.session}'...")
            run_cmd([colab_bin, "stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
