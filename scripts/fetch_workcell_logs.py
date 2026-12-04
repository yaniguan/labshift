"""Download and SHA-256 verify public workcell & Chemputer operation logs into gitignored data/.

Datasets fetched:
  1. Cronin Group Modular Chemputer XDL & Hardware Topologies (`10.5281/zenodo.15080399`, `CC-BY-4.0`)
  2. Self-Driving Lab Gantry & Syringe-Pump Campaign Logs (`10.5281/zenodo.16901298`, `CC-BY-4.0`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from labshift.bench import format_benchmark_table  # noqa: E402
from labshift.operation_log_pipeline import (  # noqa: E402
    benchmark_log_instance,
    parse_chemputer_graph,
    parse_chemputer_xdl,
    parse_sdl_serial_log,
    summarize_operation_log,
    to_labshift_instance,
)


@dataclass(frozen=True)
class ZenodoArtifactSpec:
    """Verified Zenodo artifact specification with pinned SHA-256 digest."""

    record_id: str
    doi: str
    spdx_license: str
    filename: str
    url: str
    sha256: str
    size_bytes: int


ZENODO_WORKCELL_ARTIFACTS: tuple[ZenodoArtifactSpec, ...] = (
    ZenodoArtifactSpec(
        record_id="15080399",
        doi="10.5281/zenodo.15080399",
        spdx_license="CC-BY-4.0",
        filename="Graph_1_No_NMR_No_Chromatography.json",
        url="https://zenodo.org/api/records/15080399/files/Graph_1_No_NMR_No_Chromatography.json/content",
        sha256="2185614e635a4ec1fa48a64bdcb3e9943cbbf4ff1b4b00d28e7e660379728aa6",
        size_bytes=22871,
    ),
    ZenodoArtifactSpec(
        record_id="15080399",
        doi="10.5281/zenodo.15080399",
        spdx_license="CC-BY-4.0",
        filename="Graph_3_Full_Platform.json",
        url="https://zenodo.org/api/records/15080399/files/Graph_3_Full_Platform.json/content",
        sha256="78ac108d11a0994a18083ca8a801fdc89b3f0826aa22cf135ef9bac4894f169b",
        size_bytes=42823,
    ),
    ZenodoArtifactSpec(
        record_id="15080399",
        doi="10.5281/zenodo.15080399",
        spdx_license="CC-BY-4.0",
        filename="XDL_1_4a_Synthesis.xdl",
        url="https://zenodo.org/api/records/15080399/files/XDL_1_4a_Synthesis.xdl/content",
        sha256="4f1c437019509e90ff7f9bcd2eafd996b3d41fafb1816cee17b8748349412c4c",
        size_bytes=13831,
    ),
    ZenodoArtifactSpec(
        record_id="15080399",
        doi="10.5281/zenodo.15080399",
        spdx_license="CC-BY-4.0",
        filename="XDL_2_5ax_Synthesis.xdl",
        url="https://zenodo.org/api/records/15080399/files/XDL_2_5ax_Synthesis.xdl/content",
        sha256="0962725418da5eb023df94e3676a560dc97d9755845da65b1a137c60cabd9374",
        size_bytes=6877,
    ),
    ZenodoArtifactSpec(
        record_id="16901298",
        doi="10.5281/zenodo.16901298",
        spdx_license="CC-BY-4.0",
        filename="Experiment_Data.zip",
        url="https://zenodo.org/api/records/16901298/files/Experiment_Data.zip/content",
        sha256="772f86d5dae80388f03f63b1ec041285fd767b2d21347e74cb5c95b98b23c3c8",
        size_bytes=3031621,
    ),
)


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> None:
    """Verify file SHA-256 digest or raise ValueError (fail-closed)."""
    actual = compute_sha256(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for '{path.name}': expected {expected_sha256}, got {actual}."
        )


def fetch_artifact(
    spec: ZenodoArtifactSpec,
    dest_dir: Path,
    *,
    cache_dir: Path | None = None,
    timeout_s: float = 60.0,
) -> Path:
    """Download (or copy from cache_dir) a Zenodo artifact and verify its SHA-256 digest."""
    record_dir = dest_dir / f"zenodo_{spec.record_id}"
    record_dir.mkdir(parents=True, exist_ok=True)
    target = record_dir / spec.filename

    if target.exists():
        verify_sha256(target, spec.sha256)
        return target

    if cache_dir is not None:
        for candidate in (
            cache_dir / f"{spec.record_id}_{spec.filename}",
            cache_dir / spec.filename,
        ):
            if candidate.exists():
                shutil.copy2(candidate, target)
                verify_sha256(target, spec.sha256)
                return target

    tmp_target = target.with_suffix(target.suffix + ".part")
    req = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "labshift-workcell-logs/0.1"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_target.open("wb") as out_f:
        shutil.copyfileobj(resp, out_f)

    try:
        verify_sha256(tmp_target, spec.sha256)
    except ValueError:
        tmp_target.unlink(missing_ok=True)
        raise

    tmp_target.replace(target)
    return target


def extract_sdl_campaign_logs(zip_path: Path, out_dir: Path) -> list[Path]:
    """Extract `LOG_Campaign*.txt` serial logs from `Experiment_Data.zip`."""
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            basename = Path(member).name
            if basename.startswith("LOG_Campaign") and basename.endswith(".txt"):
                dest = out_dir / basename
                dest.write_bytes(zf.read(member))
                extracted.append(dest)
    return sorted(extracted)


def fetch_all_workcell_logs(
    data_dir: Path,
    *,
    cache_dir: Path | None = None,
) -> dict[str, Path]:
    """Fetch and SHA-256 verify all Zenodo workcell artifacts into `data_dir`."""
    downloaded: dict[str, Path] = {}
    for spec in ZENODO_WORKCELL_ARTIFACTS:
        local_path = fetch_artifact(spec, data_dir, cache_dir=cache_dir)
        downloaded[spec.filename] = local_path
        if spec.filename == "Experiment_Data.zip":
            for log_path in extract_sdl_campaign_logs(local_path, local_path.parent):
                downloaded[log_path.name] = log_path
    return downloaded


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for fetching and benchmarking real Zenodo workcell logs."""
    parser = argparse.ArgumentParser(
        description="Fetch and SHA-256 verify Zenodo Chemputer & SDL operation logs."
    )
    parser.add_argument(
        "--data-dir",
        default=str(REPO_ROOT / "data" / "workcell_logs"),
        help="Target gitignored directory (default: data/workcell_logs).",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional local Zenodo cache directory to seed downloads before network fetch.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Compile fetched Chemputer & SDL logs to labshift Instances and run schedulers.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON manifest and telemetry summary.",
    )
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    files = fetch_all_workcell_logs(data_dir, cache_dir=cache_dir)

    g3 = parse_chemputer_graph(files["Graph_3_Full_Platform.json"])
    xdl_4a = parse_chemputer_xdl(files["XDL_1_4a_Synthesis.xdl"], topology=g3)
    xdl_5ax = parse_chemputer_xdl(files["XDL_2_5ax_Synthesis.xdl"], topology=g3)
    sdl_c1 = parse_sdl_serial_log(files["LOG_Campaign1.txt"])

    summaries = [
        summarize_operation_log(xdl_4a),
        summarize_operation_log(xdl_5ax),
        summarize_operation_log(sdl_c1),
    ]

    bench_payload: list[dict[str, Any]] = []
    if args.benchmark:
        chemputer_inst = to_labshift_instance(
            [xdl_4a, xdl_5ax],
            instance_name="chemputer_zenodo_15080399_pair",
            time_quantum_s=60.0,
            topology=g3,
        )
        sdl_inst = to_labshift_instance(
            sdl_c1,
            instance_name="sdl_zenodo_16901298_campaign1_8runs",
            time_quantum_s=1.0,
            max_jobs=8,
        )
        rows = benchmark_log_instance(chemputer_inst) + benchmark_log_instance(sdl_inst)
        bench_payload = [r.to_dict() for r in rows]
        if not args.json:
            print(format_benchmark_table(rows))

    if args.json:
        print(
            json.dumps(
                {
                    "verified_files": {k: str(v) for k, v in files.items()},
                    "summaries": [s.to_dict() for s in summaries],
                    "benchmark": bench_payload,
                },
                indent=2,
            )
        )
    else:
        for s in summaries:
            print(
                f"Verified {s.log_name} ({s.spdx_license}): "
                f"jobs={s.job_count}, intervals={s.total_intervals}, "
                f"duty_cycle={s.robot_active_duty_cycle:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
