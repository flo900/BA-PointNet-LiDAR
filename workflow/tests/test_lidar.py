"""Local smoke test with artificial points. Does not test COPC decoding."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import yaml
import lidar as m


def run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "a_2691-1232_2056_5728.copc.laz").touch()
        old = root / "tile_02_2691-1232"
        old.mkdir()
        cfg = dict(
            images={},
            aoi=dict(xmin=2691000, xmax=2693000, ymin=1231000, ymax=1233000),
            lidar=dict(directory=tmp),
            tiling=dict(tile_size_m=25, points_per_tile=16384),
            ground_height=dict(buffer_m=25, k_neighbors=8),
            output=dict(intermediate=tmp),
        )
        (root / "c.yaml").write_text(yaml.safe_dump(cfg))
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
        np.savez(
            old / "chunk_042.npz",
            **{k: raw[k] for k in m.KEYS},
            height_agl_m=raw["z"] - 400
        )
        args = [
            "pilot",
            "--config",
            str(root / "c.yaml"),
            "--out",
            str(root / "run"),
            "--tile",
            "2691-1232",
            "--chunks",
            "42",
            "--compare",
        ]
        with patch.object(m, "read", return_value=raw), patch.object(sys, "argv", args):
            m.main()
        with np.load(next((root / "run").glob("*.npz"))) as a:
            assert a["features"].shape == (16384, 7)
            assert len(np.unique(a["source_indices"])) == 5000
            assert np.allclose(
                a["features"][:, 2], raw["z"][a["source_indices"]] - 400, atol=1e-5
            )
        raw["las"][:] = 3
        with patch.object(m, "read", return_value=raw):
            d, _, ng, _ = m.chunk(
                {(2691, 1232): None}, (2691, 1232), 2691200, 1232400, 25, 8
            )
            assert ng == 0 and np.isnan(d["height_agl_m"]).all()


if __name__ == "__main__":
    run()
