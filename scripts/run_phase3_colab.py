"""Provision a Google Colab T4 GPU VM via `colab` CLI, run Phase 3 FedTwin-STGNN benchmark, and download results."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

UPLOAD_FILES = [
    ("data/processed/irbid_qasabah_fedgraph.npz", "/content/irbid_qasabah_fedgraph.npz"),
    ("data/processed/irbid_qasabah_metadata.json", "/content/irbid_qasabah_metadata.json"),
    ("data/processed/irbid_qasabah_cloud_4d.npz", "/content/irbid_qasabah_cloud_4d.npz"),
]

DOWNLOAD_FILES = [
    ("/content/phase3_benchmark_results.json", "outputs/results/phase3_benchmark_results.json"),
    ("/content/pred_speeds_day4.npy", "outputs/results/pred_speeds_day4.npy"),
    ("/content/fedtwin_stgnn_irbid.pt", "outputs/models/fedtwin_stgnn_irbid.pt"),
]


def run_cmd(cmd: list[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check, text=True, capture_output=capture)


def provision_session(colab_bin: str, session: str, gpu: str) -> str:
    if gpu.lower() != "none":
        res = run_cmd([colab_bin, "new", "-s", session, "--gpu", gpu], check=False, capture=True)
        if res.stdout:
            print(res.stdout.strip())
        if res.stderr:
            print(res.stderr.strip(), file=sys.stderr)
        if res.returncode == 0:
            return gpu
        combined = f"{res.stdout}\n{res.stderr}".lower()
        if "401" in combined or "403" in combined or "unauthorized" in combined:
            raise RuntimeError("Colab CLI auth failed (401/403).")
        print(f"[WARN] GPU '{gpu}' unavailable (exit {res.returncode}); falling back to CPU...", flush=True)
    run_cmd([colab_bin, "new", "-s", session], check=True)
    return "CPU"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 FedTwin-STGNN GPU benchmark on Google Colab.")
    parser.add_argument("--session", default="irbid-phase3")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()

    colab_bin = shutil.which("colab")
    if not colab_bin:
        raise SystemExit("`colab` CLI not found on PATH.")

    script_path = PROJECT_ROOT / "src" / "phase3_federated" / "train_fedtwin_benchmark.py"
    for rel_local, _ in UPLOAD_FILES:
        if not (PROJECT_ROOT / rel_local).exists():
            raise FileNotFoundError(f"Missing {rel_local}. Run build_multiday_dataset.py first.")

    session_created = False
    try:
        print(f"[1/4] Provisioning Colab session '{args.session}' (GPU={args.gpu})...")
        hw = provision_session(colab_bin, args.session, args.gpu)
        session_created = True
        print(f"      Ready on {hw}.")

        print("[2/4] Uploading 4-day graph & spatiotemporal dataset bundle...")
        for rel_local, remote_path in UPLOAD_FILES:
            run_cmd([colab_bin, "upload", "-s", args.session, str(PROJECT_ROOT / rel_local), remote_path])

        print("[3/4] Running train_fedtwin_benchmark.py remotely on Colab...")
        run_cmd([colab_bin, "exec", "-s", args.session, "--timeout", "0", "-f", str(script_path)])

        print("[4/4] Downloading benchmark results & Day 4 predictions...")
        for remote_path, rel_local in DOWNLOAD_FILES:
            local_out = PROJECT_ROOT / rel_local
            local_out.parent.mkdir(parents=True, exist_ok=True)
            run_cmd([colab_bin, "download", "-s", args.session, remote_path, str(local_out)])

        print("[OK] Phase 3 GPU benchmark artifacts downloaded to outputs/results/.")
    finally:
        if session_created and not args.keep:
            print(f"[CLEANUP] Stopping Colab session '{args.session}'...")
            run_cmd([colab_bin, "stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
