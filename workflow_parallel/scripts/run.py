"""Orchestrate the two ZHAW Python environments, one km tile per array task."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from lidar import inventory

HERE = Path(__file__).resolve().parent


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def verify(ref, dest):
    paths = sorted(ref.glob("tile_*.npz"))
    require(
        paths
        and [p.name for p in paths] == sorted(p.name for p in dest.glob("tile_*.npz")),
        "Pilot tile sets differ",
    )
    for p in paths:
        with np.load(p, allow_pickle=False) as old, np.load(
            dest / p.name, allow_pickle=False
        ) as new:
            require(set(old.files) == set(new.files), p.name)
            for k in old.files:
                a, b = old[k], new[k]
                require(
                    a.dtype == b.dtype
                    and a.shape == b.shape
                    and a.tobytes() == b.tobytes(),
                    f"Pilot mismatch {p.name} {k}",
                )
    return len(paths)


def execute(cfg_path, rgb_python, mode, batch=None):
    cfg = yaml.safe_load(cfg_path.read_text())
    a = cfg["aoi"]
    require(
        all(a[k] % 1000 == 0 for k in ("xmin", "xmax", "ymin", "ymax")),
        "Expected km-aligned rectangle",
    )
    keys = [
        f"{x}-{y}"
        for y in range(a["ymin"] // 1000, a["ymax"] // 1000)
        for x in range(a["xmin"] // 1000, a["xmax"] // 1000)
    ]
    files = inventory(cfg["lidar"]["directory"])
    available = {f"{x}-{y}" for x, y in files}
    gaps = sorted(set(keys) - available)
    im = cfg["images"]
    require(Path(im["rgb"]).is_dir() and Path(im["nir"]).is_file(), "Check image paths")
    if mode == "pilot":
        tile = cfg["pilot"]["tile"]
        chunks = cfg["pilot"]["chunks"]
        require(
            tile in keys and tile in available and chunks,
            "Pilot tile or chunks missing",
        )
        runid = os.environ.get("SLURM_JOB_ID", "local")
    else:
        require(
            gaps == sorted(cfg.get("allowed_missing", [])), f"Unexpected gaps: {gaps}"
        )
        if cfg.get("qa_report"):
            qa = Path(cfg["qa_report"])
            report = json.loads(qa.read_text())
            prev = yaml.safe_load((qa.parent / "config.yaml").read_text())
            require(
                all(
                    prev[k] == cfg[k]
                    for k in ("aoi", "lidar", "tiling", "ground_height")
                ),
                "QA configuration mismatch",
            )
            require(
                not report["errors"]
                and report["read_ok"] == report["expected"] == len(files)
                and not report["extra_files"]
                and sorted(report["missing_aoi"]) == gaps
                and not report["unknown_crs"]
                and not report["outside_nominal_tile"],
                "Review QA report before full run",
            )
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
        require(0 <= index < len(keys)*4, "Array index outside configured area")
        require(batch and all(c.isalnum() or c in "-_" for c in batch), "Specify batch name")
        tile = keys[index//4]
        first = (index%4)*25
        chunks = list(range(first,first+25))
        runid = batch
    root = Path(cfg["output_root"]) / f"{cfg['name']}_parallel_{mode}_{runid}"
    part = tile if mode=="pilot" else f"{tile}_part{index%4}"
    root.mkdir(parents=True,exist_ok=True)
    final_dir=root/part
    config_hash=hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    code_hash={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.glob("*.py")}
    if final_dir.exists():
        old=json.loads((final_dir/"result.json").read_text())
        require(old["config_sha256"]==config_hash and old["code_sha256"]==code_hash,"Run version changed")
        print("ALREADY COMPLETE",final_dir)
        return
    dest=Path(tempfile.mkdtemp(prefix=f".{part}_",dir=root))
    shutil.copyfile(cfg_path, dest / "config.yaml")
    result = dict(
        tile=tile,
        mode=mode,
        gaps=gaps,
        chunks=chunks,
        config_sha256=hashlib.sha256((dest / "config.yaml").read_bytes()).hexdigest(),
        code_sha256={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in HERE.glob("*.py")
        },
    )
    print("START", tile, dest, flush=True)
    if tile in gaps:
        result.update(status="no_source", counts={"no_source": len(chunks)*16}, samples=0)
    else:
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            base = Path(temp) / "lidar"
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(HERE / "lidar.py"),
                    "--config",
                    str(dest / "config.yaml"),
                    "--out",
                    str(base),
                    "--tile",
                    tile,
                    "--chunks",
                    *map(str, chunks),
                ],
                check=True,
            )
            for name in ("chunks.csv", "tiles.csv"):
                shutil.copyfile(base / name, dest / name)
            with (dest / "tiles.csv").open() as f:
                counts = Counter(r["status"] for r in csv.DictReader(f))
            require(sum(counts.values()) == len(chunks) * 16, "Tile count mismatch")
            result.update(counts=dict(counts), samples=0, status="no_eligible_tiles")
            if counts["sampled"]:
                final = dest / "data"
                env = os.environ.copy()
                for k in (
                    "PROJ_LIB",
                    "PROJ_DATA",
                    "GDAL_DATA",
                    "PYTHONPATH",
                    "PYTHONHOME",
                ):
                    env.pop(k, None)
                subprocess.run(
                    [
                        str(rgb_python),
                        "-u",
                        str(HERE / "images.py"),
                        "--source",
                        str(base),
                        "--out",
                        str(final),
                        "--rgb",
                        im["rgb"],
                        "--year",
                        str(im["year"]),
                        "--nir",
                        im["nir"],
                        "--expected",
                        str(counts["sampled"]),
                    ],
                    env=env,
                    check=True,
                )
                info = json.loads((final / "bericht.json").read_text())
                result.update(
                    status="processed",
                    samples=info["samples"],
                    verified_rgb=info["verified_rgb"],
                    verified_nir=info["verified_nir"],
                    verified_lidar=info["verified_lidar"],
                )
                if mode == "pilot" and cfg["pilot"].get("reference"):
                    result["identical_reference_tiles"] = verify(
                        Path(cfg["pilot"]["reference"]), final
                    )
            elif mode == "pilot":
                raise RuntimeError("No eligible pilot tiles. See tiles.csv")
    txt = json.dumps(result, indent=2)
    (dest / "result.json").write_text(txt + "\n")
    print(txt, flush=True)
    dest.rename(final_dir)
    print("COMPLETE", final_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument("--rgb-python", type=Path, required=True)
    p.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    p.add_argument("--batch")
    args = p.parse_args()
    execute(args.config.resolve(), args.rgb_python, args.mode,args.batch)
