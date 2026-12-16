"""Use synthetic point reads and real raster I/O to exercise both run modes."""

import os, sys, subprocess, tempfile
from unittest.mock import patch
from pathlib import Path
import numpy as np
import rasterio, yaml
from rasterio.transform import from_origin
import lidar, run, summary

original = subprocess.run


def simulate(cmd, **kw):
    if cmd[2].endswith("lidar.py"):
        v = np.arange(5000)
        raw = dict(
            x=2691200 + (v % 100) * 0.2,
            y=1232400 + (v // 100) * 0.2,
            z=np.where(v < 4500, 400.0, 402.0),
            las=np.where(v < 4500, 2, 3),
            intensity=v,
            return_num=v * 0 + 1,
            num_returns=v * 0 + 1,
            scan_angle=-v,
        )
        with patch.object(
            lidar,
            "read",
            side_effect=lambda path, x, y, pad: (
                raw
                if (x, y) == (2691200, 1232400)
                else {k: v[:0] for k, v in raw.items()}
            ),
        ), patch.object(sys, "argv", cmd[2:]):
            lidar.main()
        return
    return original(cmd, **kw)


with tempfile.TemporaryDirectory() as folder, patch.object(subprocess, "run", simulate):
    d = Path(folder)
    (d / "a_2691-1232_2056_5728.copc.laz").touch()
    cfg = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs/waedenswil.yaml").read_text()
    )
    cfg["aoi"] = dict(xmin=2691000, xmax=2692000, ymin=1232000, ymax=1233000)
    cfg["lidar"]["directory"] = cfg["output_root"] = cfg["images"]["rgb"] = folder
    cfg["images"]["nir"] = str(d / "nir.tif")
    cfg["pilot"] = dict(tile="2691-1232", chunks=[42])
    for name, count, dtype in [
        ("swissimage-dop10_2025_2691-1232_0.1_2056.tif", 3, "uint8"),
        ("nir.tif", 4, "uint16"),
    ]:
        with rasterio.open(
            d / name,
            "w",
            driver="GTiff",
            width=250,
            height=251,
            count=count,
            dtype=dtype,
            crs="EPSG:2056",
            transform=from_origin(2691200, 1232425, 0.1, 0.1),
        ) as dst:
            dst.write(np.ones((count, 251, 250), dtype=dtype))
    for i in (1, 2):
        os.environ["SLURM_JOB_ID"] = str(i)
        path = d / "cfg.yaml"
        path.write_text(yaml.safe_dump(cfg))
        run.execute(path, sys.executable, "pilot")
        cfg["pilot"]["reference"] = str(d / "waedenswil_parallel_pilot_1/2691-1232/data")
    os.environ.update(
        SLURM_ARRAY_TASK_ID="0",
        SLURM_ARRAY_TASK_COUNT="1",
        SLURM_ARRAY_TASK_MIN="0",
        SLURM_ARRAY_TASK_MAX="0",
        SLURM_ARRAY_JOB_ID="3",
    )
    for task in (0,1,2):
        os.environ["SLURM_ARRAY_TASK_ID"]=str(task)
        run.execute(path,sys.executable,"full","demo")
    root=d/"waedenswil_parallel_full_demo"
    assert summary.summary(root,path)==[3]
    run.execute(path,sys.executable,"full","demo")
    os.environ["SLURM_ARRAY_TASK_ID"]="3"
    run.execute(path,sys.executable,"full","demo")
    assert summary.summary(root,path)==[]
