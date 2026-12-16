from tempfile import TemporaryDirectory
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
from images import run, nir_values

with TemporaryDirectory() as folder:
    d = Path(folder)
    x, y = 2691000, 1232000
    f = np.zeros((16384, 7), "f4")
    f[1::2, :2] = 24.99
    name = f"tile_{x}_{y}.npz"
    np.savez(d / name, features=f, xmin=x, ymin=y, source_indices=np.arange(len(f)))
    (d / "tiles.csv").write_text(
        f"xmin,ymin,status,sample_file\n{x},{y},sampled,{name}\n"
    )
    for key, top, value in [("2691-1231", y, 0), ("2691-1232", y + 25, 255)]:
        with rasterio.open(
            d / f"swissimage-dop10_2025_{key}_0.1_2056.tif",
            "w",
            driver="GTiff",
            crs="EPSG:2056",
            transform=from_origin(x, top, 0.1, 0.1),
            count=3,
            height=250,
            width=250,
            dtype="uint8",
            photometric="RGB",
        ) as dst:
            dst.write(np.full((3, 250, 250), value, "u1"))
    with rasterio.open(
        d / "nir.tif",
        "w",
        driver="GTiff",
        crs="EPSG:2056",
        transform=from_origin(x, y + 25, 0.25, 0.25),
        count=4,
        height=101,
        width=100,
        dtype="uint16",
    ) as dst:
        z = np.full((4, 101, 100), 23, "u2")
        z[0, 0, 99] = 65000
        z[0, 100, 0] = 0
        dst.write(z)
    run(
        SimpleNamespace(
            source=d, out=d / "out", rgb=d, year=2025, nir=d / "nir.tif", expected=1
        )
    )
    with np.load(d / "out" / name) as a:
        assert (
            a["features"].shape == (16384, 10) and (a["features"][::2, 7:] == 0).all()
        )
        assert (a["features"][1::2, 7:] == 1).all()
        assert (a["nir"][::2] == 0).all() and (a["nir"][1::2] == 65000).all()
    with rasterio.open(d / "nir.tif", "r+") as dst:
        dst.write_mask(np.zeros((101, 100), "uint8"))
    with rasterio.open(d / "nir.tif") as src:
        try:
            nir_values(src, np.array([x]), np.array([y]))
        except RuntimeError as exc:
            assert "Masked" in str(exc)
        else:
            raise AssertionError("Missing mask check")
    print("TEST OK")
