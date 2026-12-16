#!/bin/bash
#SBATCH --job-name=bodenmaske
#SBATCH --partition=earth-5
#SBATCH --cpus-per-task=6
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --chdir=/cfs/earth/scratch/troxlflo/BA
#SBATCH --output=/cfs/earth/scratch/troxlflo/BA/logs/bodenmaske_%j.out
#SBATCH --error=/cfs/earth/scratch/troxlflo/BA/logs/bodenmaske_%j.err
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=/cfs/earth/scratch/troxlflo/BA/data
input=${1:-$base/processed/solothurn_parallel_full_so_v1}
output="$base/qa/$(basename "$input")_bodenmaske_v1_${SLURM_JOB_ID}"
/cfs/earth/scratch/troxlflo/.conda/envs/ba_lidar/bin/python -u - "$input" "$output" <<'PY'
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

source, target = map(Path, sys.argv[1:])
size = 16384
low, high = -0.20, 0.50


def check(condition, message):
    if not condition:
        raise ValueError(str(message))


def process(part):
    report = json.loads((part / "result.json").read_text())
    east, north = (int(v) * 1000 for v in report["tile"].split("-"))
    grid = {}
    for chunk in report["chunks"]:
        left = east + 100 * (chunk % 10)
        bottom = north + 100 * (chunk // 10)
        for dx in range(0, 100, 25):
            for dy in range(0, 100, 25):
                grid[left + dx, bottom + dy] = "no_source"
    check(len(grid) == 400, part)
    if report["status"] != "no_source":
        with (part / "tiles.csv").open(newline="") as stream:
            states = {(int(r["xmin"]), int(r["ymin"])): r["status"]
                      for r in csv.DictReader(stream)}
        check(states.keys() == grid.keys(), part)
        grid = states
    from collections import Counter
    check(Counter(grid.values()) == report["counts"], part)
    masks = {}
    rows = []
    for (x, y), status in sorted(grid.items()):
        total = kept = percent = None
        if status == "sampled":
            key = f"tile_{x}_{y}"
            path = part / "data" / (key + ".npz")
            with np.load(path, allow_pickle=False) as tile:
                check(int(tile["xmin"]) == x and int(tile["ymin"]) == y, path)
                features = tile["features"]
                check(features.shape == (size, 10) and features.dtype == np.float32, path)
                height = features[:, 2]
                mask = np.isfinite(height) & (height >= low) & (height <= high)
            masks[key] = mask
            total = size
            kept = int(mask.sum())
            percent = round(100 * kept / size, 4)
            status = "bodennah" if kept else "kein_bodennaher_punkt"
        wkt = f"POLYGON (({x} {y},{x+25} {y},{x+25} {y+25},{x} {y+25},{x} {y}))"
        rows.append((x, y, part.name, status, total, kept, percent, wkt))
    archive = target / (part.name + ".npz")
    np.savez_compressed(archive, **masks)
    with np.load(archive, allow_pickle=False) as saved:
        check(set(saved.files) == set(masks), archive)
        for key, mask in masks.items():
            check(np.array_equal(saved[key], mask), key)
    return rows


def main():
    parts = sorted(p.parent for p in source.glob("*_part[0-3]/result.json"))
    check(parts, source)
    if source.name == "solothurn_parallel_full_so_v1":
        check(len(parts) == 408, "Teilgebiete fehlen")
    target.mkdir(parents=True, exist_ok=False)
    print("Ziel", target)
    seen = set()
    sampled = empty = remaining = 0
    temp = target / "tiles_25m.csv.tmp"
    with temp.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["xmin", "ymin", "teilgebiet", "status", "vorher",
                         "bodennah", "anteil_pct", "wkt"])
        with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
            for index, rows in enumerate(pool.map(process, parts), 1):
                for row in rows:
                    check(row[:2] not in seen, row[:2])
                    seen.add(row[:2])
                    if row[4] is not None:
                        sampled += 1
                        remaining += row[5]
                        empty += int(row[5] == 0)
                writer.writerows(rows)
                print(f"{index}/{len(parts)} Teilgebiete")
    if source.name == "solothurn_parallel_full_so_v1":
        check(sampled == 155173 and len(seen) == 163200, "Tile-Zahl abweichend")
    summary = dict(source=str(source), parts=len(parts), tiles=len(seen), sampled=sampled,
                   height_inclusive_m=[low, high], entries_before=sampled * size,
                   entries_after=remaining, sampled_tiles_without_near_ground=empty,
                   percent=100 * remaining / (sampled * size) if sampled else None)
    temp.rename(target / "tiles_25m.csv")
    (target / "bericht.json").write_text(json.dumps(summary, indent=2))
    print(summary)
    print("COMPLETE", target)


if __name__ == "__main__":
    main()
PY
