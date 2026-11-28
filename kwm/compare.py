"""Turn several results/<run>/<suite>.json files into one Markdown table.

    python -m kwm.compare results/kwm_pusht/*/plan.json results/dino_wm_pusht/*/plan.json
    python -m kwm.compare --keys success_rate state_dist results/**/plan.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _scalars(result: dict) -> dict[str, float]:
    return {k: v for k, v in result.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def table(paths: list[Path], keys: list[str] | None = None) -> str:
    rows = []
    for p in paths:
        payload = json.loads(Path(p).read_text())
        rows.append((payload["run"], payload["suite"], _scalars(payload["result"])))
    if keys is None:
        keys = sorted({k for _, _, r in rows for k in r})
    head = "| run | suite | " + " | ".join(keys) + " |"
    sep = "| --- | --- | " + " | ".join("---" for _ in keys) + " |"
    body = ["| " + " | ".join([run, suite] + [f"{r[k]:.4g}" if k in r else "" for k in keys]) + " |"
            for run, suite, r in rows]
    return "\n".join([head, sep, *body])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--keys", nargs="*", default=None)
    args = ap.parse_args(argv)
    print(table(args.paths, args.keys))


if __name__ == "__main__":
    main()
