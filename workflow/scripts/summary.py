"""Make sure every expected km cell has a successful final report."""

import sys, json
from collections import Counter
from pathlib import Path
import yaml


def summary(root):
    first = next(root.glob("*/result.json"))
    a = yaml.safe_load((first.parent / "config.yaml").read_text())["aoi"]
    ref = json.loads(first.read_text())
    counts = Counter()
    missing = []
    for y in range(a["ymin"] // 1000, a["ymax"] // 1000):
        for x in range(a["xmin"] // 1000, a["xmax"] // 1000):
            tile = f"{x}-{y}"
            report = root / tile / "result.json"
            if not report.exists():
                missing.append(tile)
                continue
            r = json.loads(report.read_text())
            if (
                r["tile"] != tile
                or r["mode"] != "full"
                or any(r[k] != ref[k] for k in ("config_sha256", "code_sha256", "gaps"))
                or sum(r["counts"].values()) != 1600
            ):
                raise ValueError(tile)
            counts.update(r["counts"])
    print("25 m", dict(counts), "missing tasks", missing)
    if missing:
        raise SystemExit(1)
    print("COMPLETE", root)


if __name__ == "__main__":
    summary(Path(sys.argv[1]))
