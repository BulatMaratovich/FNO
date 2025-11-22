"""Aggregate results JSON files into a single summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def load_result(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    data.setdefault("source", str(path))
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate results into a single JSON list.")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory with individual result JSON files.")
    parser.add_argument("--output", type=str, default="results/summary.json", help="Output JSON path.")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    entries: List[Dict[str, Any]] = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            entries.append(load_result(path))
        except json.JSONDecodeError:
            continue

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(entries, handle, indent=2)
    print(f"Wrote summary with {len(entries)} entries to {output_path}")


if __name__ == "__main__":
    main()
