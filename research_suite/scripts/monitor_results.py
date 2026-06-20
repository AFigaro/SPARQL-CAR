#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: monitor_results.py <results.json>")

    path = Path(sys.argv[1])
    if not path.exists():
        raise SystemExit(f"Results file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit("Results JSON must be a list")

    processed = len(data)
    statuses = Counter(item.get("status", "<missing>") for item in data)
    pred_ok = sum(1 for item in data if item.get("pred_execute_ok") is True)
    match = sum(1 for item in data if item.get("match") is True)
    mean_f1 = 0.0
    if processed:
        mean_f1 = sum((item.get("metrics") or {}).get("set_F", 0.0) for item in data) / processed

    print(f"file: {path}")
    print(f"processed: {processed}")
    print(f"pred_execute_ok: {pred_ok}")
    print(f"exact_matches: {match}")
    print(f"mean_set_F1_so_far: {mean_f1:.4f}")
    print("status_counts:")
    for status, count in sorted(statuses.items()):
        print(f"  {status}: {count}")

    if processed:
        last = data[-1]
        print("last_item:")
        print(f"  id: {last.get('id')}")
        print(f"  status: {last.get('status')}")
        print(f"  pred_execute_ok: {last.get('pred_execute_ok')}")
        print(f"  set_F: {(last.get('metrics') or {}).get('set_F', 0.0):.4f}")


if __name__ == "__main__":
    main()
