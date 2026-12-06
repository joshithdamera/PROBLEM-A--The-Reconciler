#!/usr/bin/env python3
"""Repeat the shipped run.sh under the strongest available one-core wrapper."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def wrapper() -> tuple[list[str], str]:
    taskset = shutil.which("taskset")
    if taskset:
        return [taskset, "-c", "0"], "taskset -c 0"
    docker = shutil.which("docker")
    if docker:
        return [docker, "run", "--rm", "--cpus=1", "-v", f"{ROOT}:/work", "-w", "/work", "python:3.10-slim"], "docker --cpus=1"
    return [], "unavailable"


def run_once(a_path: Path, b_path: Path, output_path: Path, threads: str = "1") -> dict[str, object]:
    prefix, pinning = wrapper()
    if prefix and prefix[0].endswith("docker"):
        a_rel = a_path.relative_to(ROOT)
        b_rel = b_path.relative_to(ROOT)
        command = prefix[:-1] + ["-v", f"{output_path.parent}:/outputs", prefix[-1], "sh", "-lc", f"PIP_NO_INDEX=1 python -m pip install --no-index --find-links /work/wheels -r requirements.txt >/dev/null && OMP_NUM_THREADS={threads} OPENBLAS_NUM_THREADS={threads} MKL_NUM_THREADS={threads} ./run.sh '{a_rel}' '{b_rel}' '/outputs/{output_path.name}'"]
    else:
        command = prefix + ["./run.sh", str(a_path), str(b_path), str(output_path)]
    environment = os.environ.copy()
    environment.update({"OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads, "MKL_NUM_THREADS": threads})
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=ROOT, env=environment, text=True, capture_output=True, timeout=300)
    seconds = time.perf_counter() - started
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest() if output_path.exists() else ""
    if completed.returncode:
        raise RuntimeError(f"run failed ({completed.returncode}): {completed.stderr[-1000:]}")
    return {"seconds": seconds, "sha256": digest, "pinning": pinning, "threads_requested": threads}


def main() -> int:
    cases = {
        "50k": (ROOT / "register_a.csv", ROOT / "register_b.csv", 5),
        "80k": (ROOT / "stress_data_final" / "a_80000.csv", ROOT / "stress_data_final" / "b_80000.csv", 3),
    }
    results: dict[str, list[dict[str, object]]] = {}
    with tempfile.TemporaryDirectory(prefix="matcher-benchmark-") as directory:
        temp = Path(directory)
        for name, (a_path, b_path, repeats) in cases.items():
            values = []
            for index in range(repeats):
                values.append(run_once(a_path, b_path, temp / f"{name}-{index}.csv"))
            results[name] = values
    report = {
        "platform": os.uname().sysname,
        "taskset_available": shutil.which("taskset") is not None,
        "docker_available": shutil.which("docker") is not None,
        "run_sh_forces_threads": {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        "results": results,
    }
    for name, values in results.items():
        seconds = sorted(float(item["seconds"]) for item in values)
        report[name] = {"median_seconds": seconds[len(seconds) // 2], "worst_seconds": max(seconds), "byte_identical": len({item["sha256"] for item in values}) == 1}
    Path("runtime_benchmark.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = ["# Runtime benchmark", "", f"Platform: {report['platform']}", f"taskset available: {report['taskset_available']}; Docker available: {report['docker_available']}.", "", "| Size | Runs | Median (s) | Worst (s) | Byte-identical | Pinning |", "|---|---:|---:|---:|---|---|"]
    for name, values in results.items():
        lines.append(f"| {name} | {len(values)} | {report[name]['median_seconds']:.2f} | {report[name]['worst_seconds']:.2f} | {report[name]['byte_identical']} | {values[0]['pinning']} |")
    lines.extend(["", "`run.sh` forces all three BLAS/OpenMP thread variables to 1. On a Linux host with taskset or Docker, rerun this script to obtain the required pinned measurements."])
    Path("RUNTIME_BENCHMARK.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
