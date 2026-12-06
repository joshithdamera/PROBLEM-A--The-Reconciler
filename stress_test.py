#!/usr/bin/env python3
"""Generate adversarial register files and exercise the offline pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path


FIELDS = ["record_id", "name", "jurisdiction", "city", "address_line", "incorporated", "registry_ref"]
JURISDICTION_SUFFIX = {
    "DE": "GmbH", "FR": "S.A.", "GB": "Limited", "IN": "Pvt. Ltd.", "US": "LLC", "BR": "S.A.",
}
ACCENTS = str.maketrans({"a": "á", "e": "é", "i": "ï", "o": "ó", "u": "ü", "A": "Á", "E": "É"})


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return [{field: (row.get(field) or "").strip() for field in FIELDS} for row in csv.DictReader(handle)]


def write_rows(path: Path, rows: list[dict[str, str]], encoding: str = "utf-8", bom: bool = False) -> None:
    lines = []
    output = __import__("io").StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = output.getvalue().encode(encoding)
    if bom and encoding == "utf-8":
        data = b"\xef\xbb\xbf" + data
    path.write_bytes(data)


def date_variant(value: str, index: int) -> str:
    digits = "".join(char for char in value if char.isdigit())
    if len(digits) >= 8:
        day, month, year = digits[:2], digits[2:4], digits[-4:]
        return (f"{year}-{month}-{day}" if index % 3 == 0 else
                f"{year}/{month}/{day}" if index % 3 == 1 else
                year)
    if len(digits) == 4:
        return digits
    return value


def perturbed(rows: list[dict[str, str]], seed: int, side: str) -> list[dict[str, str]]:
    rng = random.Random(seed)
    result = []
    for index, source in enumerate(rows):
        row = dict(source)
        name = row["name"]
        if name and index % 7 == 0:
            name = name.swapcase()
        if name and index % 11 == 0:
            name = name.replace("&", "and").replace(".", ",")
        if name and index % 13 == 0:
            suffix = JURISDICTION_SUFFIX.get(row["jurisdiction"], "Limited")
            name = name.rsplit(" ", 1)[0] + " " + suffix
        if name and index % 17 == 0:
            name = name.translate(ACCENTS)
        if name and index % 29 == 0:
            name = "株式会社 " + name
        if name and index % 31 == 0 and len(name) > 5:
            pivot = min(4, len(name) - 2)
            name = name[:pivot] + name[pivot + 1] + name[pivot] + name[pivot + 2:]
        row["name"] = name
        row["incorporated"] = date_variant(row["incorporated"], index)
        if index % 9 == 0:
            row["address_line"] = (row["address_line"] + ", Building A") if row["address_line"] else "Suite, Building A"
        for field, modulo in (("jurisdiction", 19), ("city", 23), ("address_line", 27), ("incorporated", 37), ("registry_ref", 41)):
            if index % modulo == 0:
                row[field] = ""
        if side == "b" and index % 43 == 0:
            row["city"] = row["city"] + " 東京" if row["city"] else "東京"
        result.append(row)
    rng.shuffle(result)
    return result


def scaled(rows: list[dict[str, str]], target: int, prefix: str) -> list[dict[str, str]]:
    if target <= len(rows):
        result = [dict(row) for row in rows[:target]]
        return result
    result = [dict(row) for row in rows]
    for index in range(target - len(rows)):
        row = dict(rows[index % len(rows)])
        row["record_id"] = f"{prefix}{index:07d}"
        # Avoid making the extra rows all collide in structured blocks.
        row["city"] = f"SyntheticCity{index:05d}"
        row["incorporated"] = str(1950 + (index % 75))
        result.append(row)
    return result


def run_case(name: str, a_path: Path, b_path: Path, output: Path, root: Path, timeout: int = 300) -> dict[str, object]:
    taskset = shutil.which("taskset")
    command = ["./run.sh", str(a_path), str(b_path), str(output)]
    pinning = "unavailable"
    if taskset:
        command = [taskset, "-c", "0"] + command
        pinning = "taskset -c 0"
    started = time.perf_counter()
    try:
        completed = subprocess.run(command, cwd=root, text=True, capture_output=True, timeout=timeout)
        status = "ok" if completed.returncode == 0 else "handled_error"
        error = completed.stderr[-500:] if completed.returncode else ""
        traceback = "Traceback (most recent call last)" in (completed.stdout + completed.stderr)
        return {"name": name, "status": status, "returncode": completed.returncode, "seconds": time.perf_counter() - started,
                "pinning": pinning, "traceback": traceback, "stderr_tail": error, "output_bytes": output.stat().st_size if output.exists() else 0}
    except subprocess.TimeoutExpired:
        return {"name": name, "status": "timeout", "returncode": None, "seconds": time.perf_counter() - started,
                "pinning": pinning, "traceback": False, "stderr_tail": "timeout", "output_bytes": 0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, default=Path("register_a.csv"))
    parser.add_argument("--b", type=Path, default=Path("register_b.csv"))
    parser.add_argument("--root", type=Path, default=Path("stress_data"))
    parser.add_argument("--report", type=Path, default=Path("STRESS_REPORT.md"))
    parser.add_argument("--json", type=Path, default=Path("stress_results.json"))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    a_rows, b_rows = read_rows(args.a), read_rows(args.b)
    results: list[dict[str, object]] = []

    noisy_a = perturbed(a_rows, 17, "a")
    noisy_b = perturbed(b_rows, 29, "b")
    write_rows(args.root / "noisy_a.csv", noisy_a, bom=True)
    write_rows(args.root / "noisy_b.csv", noisy_b, bom=True)
    results.append(run_case("50k noisy BOM UTF-8 quoted commas accents", args.root / "noisy_a.csv", args.root / "noisy_b.csv", args.root / "noisy_matches.csv", Path.cwd()))
    first = (args.root / "noisy_matches.csv").read_bytes() if (args.root / "noisy_matches.csv").exists() else b""
    results.append(run_case("50k noisy deterministic repeat", args.root / "noisy_a.csv", args.root / "noisy_b.csv", args.root / "noisy_matches_2.csv", Path.cwd()))
    second = (args.root / "noisy_matches_2.csv").read_bytes() if (args.root / "noisy_matches_2.csv").exists() else b""

    for target in (30_000, 80_000):
        a_scaled = scaled(a_rows, target, "A_SYN_")
        b_scaled = scaled(b_rows, target, "B_SYN_")
        write_rows(args.root / f"a_{target}.csv", a_scaled)
        write_rows(args.root / f"b_{target}.csv", b_scaled)
        results.append(run_case(f"{target // 1000}k scaled", args.root / f"a_{target}.csv", args.root / f"b_{target}.csv", args.root / f"matches_{target}.csv", Path.cwd(), timeout=600))

    small_a, small_b = a_rows[:200], b_rows[:200]
    latin_a = [dict(row, name=("Café " + row["name"]) if row["name"] else row["name"]) for row in small_a]
    latin_b = [dict(row, name=("Société " + row["name"]) if row["name"] else row["name"]) for row in small_b]
    write_rows(args.root / "latin1_a.csv", latin_a, encoding="latin-1")
    write_rows(args.root / "latin1_b.csv", latin_b, encoding="latin-1")
    results.append(run_case("Latin-1 odd encoding", args.root / "latin1_a.csv", args.root / "latin1_b.csv", args.root / "latin1_matches.csv", Path.cwd(), timeout=120))
    write_rows(args.root / "utf16_a.csv", small_a, encoding="utf-16")
    write_rows(args.root / "utf16_b.csv", small_b, encoding="utf-16")
    results.append(run_case("UTF-16 odd encoding", args.root / "utf16_a.csv", args.root / "utf16_b.csv", args.root / "utf16_matches.csv", Path.cwd(), timeout=120))

    (args.root / "empty.csv").write_bytes(b"")
    results.append(run_case("empty input graceful rejection", args.root / "empty.csv", args.root / "empty.csv", args.root / "empty_matches.csv", Path.cwd(), timeout=30))
    malformed_header = "record_id,name,jurisdiction,city,address_line,incorporated,registry_ref\n"
    (args.root / "malformed.csv").write_text(malformed_header + "A1,\"unclosed\n", encoding="utf-8")
    results.append(run_case("malformed input graceful rejection", args.root / "malformed.csv", args.root / "malformed.csv", args.root / "malformed_matches.csv", Path.cwd(), timeout=30))

    results[1]["deterministic_byte_match"] = first == second
    args.json.write_text(json.dumps({"taskset_available": shutil.which("taskset") is not None, "results": results}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = ["# Stress-test report", "", f"Taskset pinning available: {shutil.which('taskset') is not None}.", "", "| Case | Status | Seconds | Pinning | Traceback | Output bytes |", "|---|---|---:|---|---|---:|"]
    for item in results:
        lines.append(f"| {item['name']} | {item['status']} | {float(item['seconds']):.2f} | {item['pinning']} | {item['traceback']} | {item['output_bytes']} |")
    lines.extend(["", f"Noisy repeated output byte-identical: {first == second}.", "", "Malformed and empty inputs are expected to be reported as handled errors (nonzero exit without a traceback); valid encoding variants should be `ok`."])
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"taskset_available": shutil.which("taskset") is not None, "results": results}, indent=2, sort_keys=True))
    return 0 if all(not item["traceback"] and item["status"] != "timeout" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
