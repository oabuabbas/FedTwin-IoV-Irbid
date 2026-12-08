"""Collect real-world speed snapshots for Irbid Al-Qasabah traffic probes via TomTom or HERE API."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from dotenv import load_dotenv
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


CSV_FIELDS = [
    "timestamp_utc",
    "timestamp_local",
    "provider",
    "probe_id",
    "zone_id",
    "graph_edge_idx",
    "current_speed_kph",
    "freeflow_speed_kph",
    "congestion_ratio",
    "current_travel_time_s",
    "confidence",
]


def load_probes(probes_path: Path | None = None) -> list[dict[str, Any]]:
    """Load traffic probe coordinates from configs/traffic_probes.json."""
    path = probes_path or (PROJECT_ROOT / "configs" / "traffic_probes.json")
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run select_traffic_probes.py first."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["probes"]


def build_tomtom_request(
    probe: dict[str, Any], api_key: str, depart_at_iso: str | None = None
) -> tuple[str, dict[str, Any]]:
    """Build TomTom Orbis Routing v2 request URL and query parameters for a probe corridor."""
    u_lat = probe.get("u_lat", probe["lat"])
    u_lon = probe.get("u_lon", probe["lon"])
    v_lat = probe.get("v_lat", probe["lat"])
    v_lon = probe.get("v_lon", probe["lon"])
    url = f"https://api.tomtom.com/maps/orbis/routing/calculateRoute/{u_lat},{u_lon}:{v_lat},{v_lon}/json"
    params: dict[str, Any] = {
        "apiVersion": "2",
        "traffic": "live",
        "computeTravelTimeFor": "all",
        "travelMode": "car",
        "key": api_key,
    }
    if depart_at_iso:
        params["departAt"] = depart_at_iso
    return url, params


def build_here_request(probe: dict[str, Any], api_key: str) -> tuple[str, dict[str, Any]]:
    """Build HERE Traffic Flow v7 request URL and query parameters."""
    url = "https://data.traffic.hereapi.com/v7/flow"
    params = {
        "in": f"circle:{probe['lat']},{probe['lon']};r=80",
        "locationReferencing": "none",
        "apiKey": api_key,
    }
    return url, params


def parse_tomtom_response(data: dict[str, Any], probe: dict[str, Any]) -> dict[str, Any]:
    """Normalize TomTom Orbis Routing v2 route summary payload."""
    routes = data.get("routes", [])
    if not routes:
        raise ValueError(f"Empty TomTom Orbis route result for {probe['probe_id']}")
    summary = routes[0].get("summary", {})
    length_m = max(float(summary.get("lengthInMeters", probe["length_m"])), 1.0)
    tt_live = max(float(summary.get("travelTimeInSeconds", 1.0)), 1.0)
    tt_ff = max(float(summary.get("noTrafficTravelTimeInSeconds", tt_live)), 1.0)
    cur_spd = round((length_m / tt_live) * 3.6, 2)
    ff_spd = round((length_m / tt_ff) * 3.6, 2)
    return {
        "current_speed_kph": cur_spd,
        "freeflow_speed_kph": ff_spd,
        "congestion_ratio": round(min(cur_spd / max(ff_spd, 1.0), 1.5), 4),
        "current_travel_time_s": round(tt_live, 2),
        "confidence": 1.0,
    }


def parse_here_response(data: dict[str, Any], probe: dict[str, Any]) -> dict[str, Any]:
    """Normalize HERE Traffic Flow v7 payload."""
    results = data.get("results", [])
    if not results:
        raise ValueError(f"Empty HERE flow result for {probe['probe_id']}")
    flow = results[0].get("currentFlow", {})
    cur_spd_ms = float(flow.get("speed", probe["freeflow_speed_kph"] / 3.6))
    ff_spd_ms = max(float(flow.get("freeFlow", cur_spd_ms)), 0.5)
    cur_spd = cur_spd_ms * 3.6
    ff_spd = ff_spd_ms * 3.6
    cur_tt = probe["length_m"] / max(cur_spd_ms, 0.5)
    conf = float(flow.get("confidence", 0.0))
    return {
        "current_speed_kph": round(cur_spd, 2),
        "freeflow_speed_kph": round(ff_spd, 2),
        "congestion_ratio": round(min(cur_spd / ff_spd, 1.5), 4),
        "current_travel_time_s": round(cur_tt, 2),
        "confidence": round(conf, 3),
    }


def collect_snapshot(
    probes: list[dict[str, Any]],
    provider: str,
    api_key: str,
    out_csv: Path,
    depart_at_iso: str | None = None,
    session: requests.Session | None = None,
    pause_sec: float = 0.0,
) -> int:
    """Query all probes once and append results to CSV."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_csv.exists()

    now_utc = datetime.now(timezone.utc)
    now_local = datetime.now().astimezone()
    ts_utc = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_local = depart_at_iso if depart_at_iso else now_local.strftime("%Y-%m-%dT%H:%M:%S%z")

    http = session or requests.Session()
    rows: list[dict[str, Any]] = []
    for probe in probes:
        if provider == "tomtom":
            url, params = build_tomtom_request(probe, api_key, depart_at_iso=depart_at_iso)
        else:
            url, params = build_here_request(probe, api_key)

        resp = None
        for attempt in range(4):
            resp = http.get(url, params=params, timeout=15)
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < 3:
                wait_s = 1.5 * (2 ** attempt)
                time.sleep(wait_s)
                continue
            break
        assert resp is not None
        resp.raise_for_status()
        payload = resp.json()

        parsed = (
            parse_tomtom_response(payload, probe)
            if provider == "tomtom"
            else parse_here_response(payload, probe)
        )
        rows.append(
            {
                "timestamp_utc": ts_utc,
                "timestamp_local": ts_local,
                "provider": provider,
                "probe_id": probe["probe_id"],
                "zone_id": probe["zone_id"],
                "graph_edge_idx": probe["graph_edge_idx"],
                **parsed,
            }
        )
        if pause_sec > 0:
            time.sleep(pause_sec)

    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)

    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect real traffic speeds for Irbid Al-Qasabah probes.")
    parser.add_argument("--provider", choices=["tomtom", "here"], default="tomtom")
    parser.add_argument("--once", action="store_true", help="Collect a single snapshot and exit.")
    parser.add_argument("--interval-min", type=int, default=15, help="Sampling interval in minutes.")
    parser.add_argument("--duration-hours", type=float, default=24.0, help="Total collection hours.")
    parser.add_argument("--dry-run", action="store_true", help="Validate probes and endpoint formatting only.")
    parser.add_argument(
        "--diurnal-profile-date",
        type=str,
        default=None,
        help="Optional YYYY-MM-DD (Jordan +03:00) to sample all 24h via TomTom Orbis Routing v2 (432 reqs).",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "real_traffic_samples.csv",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    probes = load_probes()

    if args.dry_run:
        sample_url, sample_params = (
            build_tomtom_request(probes[0], "DEMO_KEY")
            if args.provider == "tomtom"
            else build_here_request(probes[0], "DEMO_KEY")
        )
        print(f"[DRY-RUN] Loaded {len(probes)} probes across Irbid Al-Qasabah.")
        print(f"[DRY-RUN] Provider={args.provider} | Sample endpoint: {sample_url}")
        print(f"[DRY-RUN] Sample params (probe {probes[0]['probe_id']}): {sample_params}")
        print(f"[DRY-RUN] Target CSV schema ({len(CSV_FIELDS)} cols): {CSV_FIELDS}")
        return

    env_var = "TOMTOM_API_KEY" if args.provider == "tomtom" else "HERE_API_KEY"
    api_key = os.getenv(env_var, "").strip()
    if not api_key or api_key.startswith("your_"):
        raise SystemExit(
            f"Missing {env_var}. Copy .env.example to .env and set your free-tier API key first."
        )

    if args.diurnal_profile_date:
        if args.provider != "tomtom":
            raise SystemExit("--diurnal-profile-date is supported for --provider tomtom.")
        default_out = PROJECT_ROOT / "data" / "raw" / "real_traffic_samples.csv"
        diurnal_csv = (
            args.out_csv
            if args.out_csv.resolve() != default_out.resolve()
            else PROJECT_ROOT / "data" / "raw" / "tomtom_orbis_diurnal_profile.csv"
        )
        if diurnal_csv.exists():
            diurnal_csv.unlink()
        total_rows = 0
        with requests.Session() as sess:
            for hour in range(24):
                depart_iso = f"{args.diurnal_profile_date}T{hour:02d}:00:00+03:00"
                cnt = collect_snapshot(
                    probes,
                    "tomtom",
                    api_key,
                    diurnal_csv,
                    depart_at_iso=depart_iso,
                    session=sess,
                    pause_sec=0.35,
                )
                total_rows += cnt
                print(f"  [Hour {hour:02d}:00] +{cnt} rows (total={total_rows}/432)", flush=True)
        print(f"Collected {total_rows} 24h diurnal profile readings -> {diurnal_csv}")
        return

    if args.once:
        count = collect_snapshot(probes, args.provider, api_key, args.out_csv)
        print(f"Collected {count} probe readings -> {args.out_csv}")
        return

    total_iters = max(1, int((args.duration_hours * 60) // args.interval_min))
    for step in range(total_iters):
        count = collect_snapshot(probes, args.provider, api_key, args.out_csv)
        print(f"[{step + 1}/{total_iters}] Saved {count} readings -> {args.out_csv}")
        if step + 1 < total_iters:
            time.sleep(args.interval_min * 60)


if __name__ == "__main__":
    main()
