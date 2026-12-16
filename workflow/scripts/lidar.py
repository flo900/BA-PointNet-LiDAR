"""Unlabelled LiDAR features for rectangular, kilometre-aligned LV95 areas."""

import argparse
import csv
import re
import shutil
from pathlib import Path

import numpy as np
import yaml
from laspy import CopcReader
from laspy.copc import Bounds
from scipy.spatial import cKDTree

KEYS = ("x", "y", "intensity", "return_num", "num_returns", "scan_angle")
CLASSES = (2, 3, 6, 9, 17, 26)  # original LAS codes eligible in the old rules


def inventory(directory):
    files = {}
    for p in sorted(Path(directory).glob("*.copc.laz")):
        match = re.search(r"_(\d+)-(\d+)_2056_", p.name)
        if not match:
            raise ValueError(f"Unbekannter Dateiname {p}")
        key = tuple(map(int, match.groups()))
        if key in files:
            raise ValueError(f"Doppelte Kachel {key}")
        files[key] = p
    return files


def read(path, x, y, pad):
    lo = np.array([x - pad, y - pad])
    hi = np.array([x + 100 + pad, y + 100 + pad])
    with CopcReader.open(path) as reader:
        pts = reader.query(bounds=Bounds(mins=lo, maxs=hi))
    xx, yy = np.asarray(pts.x), np.asarray(pts.y)
    keep = (xx >= lo[0]) & (xx < hi[0]) & (yy >= lo[1]) & (yy < hi[1])
    fields = (
        xx,
        yy,
        pts.intensity,
        pts.return_number,
        pts.number_of_returns,
        pts.scan_angle,
        pts.z,
        pts.classification,
    )
    return {k: np.asarray(v)[keep] for k, v in zip(KEYS + ("z", "las"), fields)}


def chunk(files, key, x, y, pad, k):
    raw = read(files[key], x, y, 0)
    mask = np.isin(raw["las"], CLASSES)
    data = {a: v[mask] for a, v in raw.items()}
    ground, missing = [], []
    for i in range((x - pad) // 1000, (x + 99 + pad) // 1000 + 1):
        for j in range((y - pad) // 1000, (y + 99 + pad) // 1000 + 1):
            if (i, j) not in files:
                missing.append(f"{i}-{j}")
                continue
            d = read(files[i, j], x, y, pad)
            ground.append(
                np.column_stack([d[a][d["las"] == 2] for a in ("x", "y", "z")])
            )
    g = np.concatenate(ground)
    if len(g) < k:
        data["height_agl_m"] = np.full(mask.sum(), np.nan, dtype="f4")
    else:
        xy = np.column_stack((data["x"], data["y"]))
        dist, idx = cKDTree(g[:, :2]).query(xy, k=k)
        w = 1.0 / np.maximum(dist, 0.01)
        h = data["z"] - (g[idx, 2] * w).sum(1) / w.sum(1)
        data["height_agl_m"] = h.astype("f4")
    return data, raw, len(g), "|".join(missing)


def compare(d, path):
    # Group by the six shared raw attributes, including duplicate observations.
    with np.load(path, allow_pickle=False) as old:

        def keys(a):
            return np.rec.fromarrays([a[k].astype("f8") for k in KEYS], names=KEYS)

        a, b = keys(d), keys(old)
        order = np.argsort(a)
        left = np.searchsorted(a[order], b)
        right = np.searchsorted(a[order], b, side="right")
        unique = right - left == 1
        current = d["height_agl_m"][order[left[unique]]]
        prior = old["height_agl_m"][unique]
        same = np.isclose(current, prior, atol=1e-5, rtol=0, equal_nan=True)
        return dict(
            old_points=len(b),
            matched=int(unique.sum()),
            ambiguous=int((right - left > 1).sum()),
            absent=int((right == left).sum()),
            height_mismatch=int((~same).sum()),
        )


def sample(d, ids, tx, ty, n, rng):
    chosen = rng.choice(ids, n, replace=False) if len(ids) > n else ids.copy()
    if len(ids) < n:
        chosen = np.concatenate([chosen, rng.choice(ids, n - len(ids), replace=True)])
    rng.shuffle(chosen)
    f = np.column_stack(
        [
            d["x"][chosen] - tx,
            d["y"][chosen] - ty,
            d["height_agl_m"][chosen],
            *[d[a][chosen] for a in KEYS[2:]],
        ]
    ).astype("f4")
    if not np.isfinite(f).all() or not ((f[:, :2] >= 0) & (f[:, :2] < 25)).all():
        raise ValueError("Ungültige Features")
    return f, chosen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tile", required=True, help="LV95 km, z.B. 2691-1232")
    p.add_argument("--chunks", nargs="+", type=int, default=list(range(100)))
    p.add_argument("--compare", action="store_true")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    files = inventory(cfg["lidar"]["directory"])
    key = tuple(map(int, args.tile.split("-")))
    if (
        key not in files
        or len(set(args.chunks)) != len(args.chunks)
        or not all(0 <= i < 100 for i in args.chunks)
    ):
        p.error("Kachel fehlt oder ungültige Chunk-Liste")
    x0, y0 = [v * 1000 for v in key]
    a = cfg["aoi"]
    if not (
        a["xmin"] <= x0 < x0 + 1000 <= a["xmax"]
        and a["ymin"] <= y0 < y0 + 1000 <= a["ymax"]
    ):
        p.error("Kachel ausserhalb des Perimeters")
    t = cfg["tiling"]
    n, seed = int(t["points_per_tile"]), int(t.get("seed", 42))
    pad, k = [int(cfg["ground_height"][v]) for v in ("buffer_m", "k_neighbors")]
    if (t["tile_size_m"], n, pad, k) != (25, 16384, 25, 8):
        p.error("Parameter weichen vom Modell ab")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, out / "config.yaml")
    tasks = []
    checks = []
    for cid in args.chunks:
        x, y = x0 + 100 * (cid % 10), y0 + 100 * (cid // 10)
        d, raw, ng, gaps = chunk(files, key, x, y, pad, k)
        # The bottom edge has no containing pixel in a north-up, AOI-clipped VRT.
        edge = np.zeros(len(d["x"]), dtype=bool)
        if cfg["images"].get("exclude_south_edge", False):
            edge = d["y"] == a["ymin"]
        check = dict(
            chunk=cid,
            south_edge_excluded=int(edge.sum()),
            raw=len(raw["x"]),
            kept=len(d["x"]),
            ground=ng,
            missing_neighbours=gaps,
        )
        if args.compare:
            paths = list(
                Path(cfg["output"]["intermediate"]).glob(
                    f"tile_*_{args.tile}/chunk_{cid:03d}.npz"
                )
            )
            if len(paths) != 1:
                raise ValueError(
                    f"Alter Vergleichschunk fehlt oder mehrfach vorhanden: {cid}, {paths}"
                )
            check.update(compare(d, paths[0]))
        print(check, flush=True)
        checks.append(check)
        ids = ((d["y"] - y) // 25 * 4 + (d["x"] - x) // 25).astype(int)
        for i in range(16):
            tx, ty = x + 25 * (i % 4), y + 25 * (i // 4)
            rows = np.flatnonzero((ids == i) & ~edge)
            size = len(rows)
            state = (
                "empty"
                if not size
                else (
                    "no_ground"
                    if ng < k
                    else "below_minimum" if size < 4000 else "sampled"
                )
            )
            name = ""
            if state == "sampled":
                rng = np.random.default_rng(np.random.SeedSequence([seed, tx, ty]))
                f, sel = sample(d, rows, tx, ty, n, rng)
                name = f"tile_{tx}_{ty}.npz"
                np.savez_compressed(
                    out / name,
                    features=f,
                    source_indices=sel,
                    las_class=d["las"][sel],
                    xmin=tx,
                    ymin=ty,
                    chunk_id=cid,
                )
            tasks.append(
                dict(
                    chunk=cid,
                    xmin=tx,
                    ymin=ty,
                    points=size,
                    status=state,
                    sample_file=name,
                    repeated=max(0, n - size) if name else 0,
                    unsampled=max(0, size - n) if name else size,
                )
            )
    for name, rows in [("tiles", tasks), ("chunks", checks)]:
        with (out / (name + ".csv")).open("w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    count = sum(bool(r["sample_file"]) for r in tasks)
    print(f"Tiles gesampelt: {count}/{len(tasks)}")
    if args.compare and (
        not count
        or any(not c["matched"] or c["absent"] or c["height_mismatch"] for c in checks)
    ):
        raise RuntimeError("Vergleich prüfen, siehe chunks.csv")
    print("LIDAR_OK", out)


if __name__ == "__main__":
    main()
