"""Provision a Google Colab runtime via `colab` CLI, upload Phase 1/2 bundles, run a notebook, and clean up."""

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
    ("data/processed/irbid_qasabah_traffic_timeseries.npz", "/content/irbid_qasabah_traffic_timeseries.npz"),
]


def run_cmd(cmd: list[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    """Execute a subprocess command and stream or capture output."""
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check, text=True, capture_output=capture)


def provision_session(colab_bin: str, session: str, gpu: str) -> str:
    """Create a Colab session with requested GPU, falling back to CPU if GPU quota is unavailable."""
    if gpu.lower() != "none":
        res = run_cmd(
            [colab_bin, "new", "-s", session, "--gpu", gpu],
            check=False,
            capture=True,
        )
        if res.stdout:
            print(res.stdout.strip())
        if res.stderr:
            print(res.stderr.strip(), file=sys.stderr)
        if res.returncode == 0:
            return gpu

        combined = f"{res.stdout}\n{res.stderr}".lower()
        if "401" in combined or "403" in combined or "unauthorized" in combined:
            raise RuntimeError(
                "Colab CLI authentication failed (401/403). Re-authenticate ADC or OAuth2 credentials."
            )
        print(
            f"[WARN] Could not allocate GPU '{gpu}' (exit {res.returncode}); falling back to CPU runtime...",
            flush=True,
        )

    run_cmd([colab_bin, "new", "-s", session], check=True)
    return "CPU"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FedTwin-IoV notebook remotely on Google Colab via CLI.")
    parser.add_argument("--session", default="irbid-fedtwin", help="Colab session name.")
    parser.add_argument("--gpu", default="T4", help="GPU type (T4, L4, A100, etc.) or 'none' for CPU.")
    parser.add_argument(
        "--notebook",
        type=Path,
        default=PROJECT_ROOT / "notebooks" / "01_kaggle_colab_fedstgnn_starter.ipynb",
        help="Local notebook path to execute remotely.",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Keep the Colab VM alive after execution instead of stopping it.",
    )
    args = parser.parse_args()

    colab_bin = shutil.which("colab")
    if not colab_bin:
        raise SystemExit("`colab` CLI not found on PATH. Install via: pip install google-colab-cli")

    nb_path = args.notebook if args.notebook.is_absolute() else (PROJECT_ROOT / args.notebook)
    if not nb_path.exists():
        raise FileNotFoundError(f"Notebook not found: {nb_path}")

    for rel_local, _ in UPLOAD_FILES:
        local_file = PROJECT_ROOT / rel_local
        if not local_file.exists():
            raise FileNotFoundError(f"Missing required data file: {local_file}")

    session_created = False
    try:
        print(f"[1/4] Provisioning Colab session '{args.session}' (requested accelerator: {args.gpu})...")
        allocated = provision_session(colab_bin, args.session, args.gpu)
        session_created = True
        print(f"      Session '{args.session}' ready on {allocated}.")

        print("[2/4] Uploading Phase 1 & Phase 2 data bundles to /content/...")
        for rel_local, remote_path in UPLOAD_FILES:
            local_file = PROJECT_ROOT / rel_local
            run_cmd([colab_bin, "upload", "-s", args.session, str(local_file), remote_path])

        print("[3/4] Verifying uploaded files on Colab VM...")
        run_cmd([colab_bin, "ls", "-s", args.session, "/content"])

        print(f"[4/4] Executing {nb_path.name} remotely on Colab...")
        run_cmd([colab_bin, "exec", "-s", args.session, "-f", str(nb_path)])

        expected_out = nb_path.with_name(f"{nb_path.stem}_output{nb_path.suffix}")
        print(f"[OK] Remote execution finished. Output notebook: {expected_out}")
    finally:
        if session_created and not args.keep:
            print(f"[CLEANUP] Stopping Colab session '{args.session}'...")
            stop_res = run_cmd([colab_bin, "stop", "-s", args.session], check=False)
            if stop_res.returncode != 0:
                print(
                    f"[WARN] `colab stop -s {args.session}` returned {stop_res.returncode}. "
                    "Check `colab sessions` manually.",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    main()
