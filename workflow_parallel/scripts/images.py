"""Add RGB and raw NIR to label-free LiDAR tiles, preserving sample order."""

import argparse
import csv
import json
import shutil
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.enums import ColorInterp

FEATURES = [
    "x_local_m",
    "y_local_m",
    "height_agl_m",
    "intensity",
    "return_num",
    "num_returns",
    "scan_angle",
]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sample_rgb(features, row, get_raster):
    xy = features[:, :2].astype(np.float64)
    require(np.isfinite(features).all(), "Nicht-endliche Eingabefeatures")
    require(((xy >= 0) & (xy < 25)).all(), "Lokale XY ausserhalb [0, 25)")
    x = xy[:, 0] + float(row["xmin"])
    y = xy[:, 1] + float(row["ymin"])

    # Raster: linker Rand inklusive, unterer Rand exklusive.
    tile_x = np.floor(x / 1000).astype(np.int64)
    tile_y = (np.ceil(y / 1000) - 1).astype(np.int64)
    keys = np.column_stack((tile_x, tile_y))
    rgb = np.empty((len(x), 3), dtype=np.float32)

    for tx, ty in np.unique(keys, axis=0):
        take = (tile_x == tx) & (tile_y == ty)
        raster = get_raster(f"{tx}-{ty}")
        rgb[take] = read_pixels(x[take], y[take], raster)
    return rgb


def read_pixels(x, y, raster):
    rr, cc = rasterio.transform.rowcol(raster.transform, x, y)
    rr, cc = np.asarray(rr), np.asarray(cc)
    require(
        ((rr >= 0) & (rr < raster.height) & (cc >= 0) & (cc < raster.width)).all(),
        "Punkte ausserhalb Orthofoto",
    )
    r0, r1 = int(rr.min()), int(rr.max()) + 1
    c0, c1 = int(cc.min()), int(cc.max()) + 1
    image = raster.read(
        (1, 2, 3),
        window=Window(c0, r0, c1 - c0, r1 - r0),
        masked=True,
    )
    selected = image[:, rr - r0, cc - c0].T
    require(not np.ma.getmaskarray(selected).any(), "Ungueltige Bildpixel")
    return np.asarray(selected, dtype=np.float32) / np.float32(255)


def check_image(src, rgb):
    t = src.transform
    require(src.crs == rasterio.crs.CRS.from_epsg(2056), f"CRS: {src.name}")
    require(t.a > 0 and t.e < 0 and t.b == t.d == 0, "Expected north-up raster")
    if rgb:
        require(
            src.dtypes == ("uint8",) * 3
            and src.colorinterp
            == (ColorInterp.red, ColorInterp.green, ColorInterp.blue),
            "Expected 8-bit RGB",
        )
        require(np.allclose(src.res, (0.1, 0.1)), "Unexpected RGB resolution")
    else:
        require(
            src.count == 4 and src.dtypes[0] == "uint16", "Expected RS, band 1 uint16"
        )
        require(src.scales[0] == 1 and src.offsets[0] == 0, "Unexpected NIR scale")


def nir_values(src, x, y):
    r, c = map(np.asarray, rasterio.transform.rowcol(src.transform, x, y))
    require(
        (r >= 0).all()
        and (r < src.height).all()
        and (c >= 0).all()
        and (c < src.width).all(),
        "Outside NIR raster",
    )
    top, left = int(r.min()), int(c.min())
    win = Window(left, top, int(c.max()) - left + 1, int(r.max()) - top + 1)
    values = src.read(1, window=win, masked=True)[r - top, c - left]
    require(not np.ma.getmaskarray(values).any(), "Masked NIR sample")
    return np.asarray(values, dtype=np.uint16)


class ChunkNIR:
    """Reuse one native-resolution masked NIR window across adjacent 25 m tiles."""
    def __init__(self, src):
        self.src = src
        self.key = None

    def sample(self, tx, ty, x, y):
        key = tx // 100 * 100, ty // 100 * 100
        if key != self.key:
            west, south = key
            north_row, west_col = self.src.index(west, south + 100)
            south_row, east_col = self.src.index(west + 100, south)
            self.top, self.left = max(0, north_row-1), max(0, west_col-1)
            bottom = min(self.src.height, south_row+2)
            right = min(self.src.width, east_col+2)
            require(bottom>self.top and right>self.left, "Outside NIR raster")
            self.values = self.src.read(1, window=Window(self.left,self.top,
                right-self.left,bottom-self.top), masked=True)
            self.key = key
        rr, cc = map(np.asarray, rasterio.transform.rowcol(self.src.transform,x,y))
        rr, cc = rr-self.top, cc-self.left
        require(((rr>=0)&(rr<self.values.shape[0])&(cc>=0)&(cc<self.values.shape[1])).all(),
                "Sample outside NIR window")
        val = self.values[rr,cc]
        require(not np.ma.getmaskarray(val).any(), "Masked NIR sample")
        return np.asarray(val,dtype=np.uint16)


def run(a):
    with (a.source / "tiles.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    chosen = [r for r in rows if r["status"] == "sampled"]
    require(
        chosen and len({r["sample_file"] for r in chosen}) == len(chosen),
        "No samples or duplicate filenames",
    )
    if a.expected:
        require(len(chosen) == a.expected, "Unexpected sample count")
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(a.source / "tiles.csv", out / "tiles.csv")
    shutil.copyfile(__file__, out / "export_source.py")
    report = dict(
        source=str(a.source),
        rgb_dir=str(a.rgb),
        year=a.year,
        nir=str(a.nir),
        features=FEATURES + ["red", "green", "blue"],
        nir_band=1,
        nir_dtype="uint16",
        rgb_divisor=255,
        nir_divisor_at_model_input=5913,
        samples=0,
        verified_rgb=0,
        verified_nir=0,
        verified_lidar=0,
        tiles=0,
    )
    hist = np.zeros(65536, dtype=np.int64)
    with ExitStack() as stack:
        rs = stack.enter_context(rasterio.open(a.nir))
        check_image(rs, False)
        cache = ChunkNIR(rs)
        sources = {}

        def get(key):
            if key not in sources:
                path = a.rgb / f"swissimage-dop10_{a.year}_{key}_0.1_2056.tif"
                src = stack.enter_context(rasterio.open(path))
                check_image(src, True)
                sources[key] = src
            return sources[key]

        for num, row in enumerate(chosen, 1):
            name = row["sample_file"]
            tx, ty = int(row["xmin"]), int(row["ymin"])
            require(name == f"tile_{tx}_{ty}.npz", "Tile filename mismatch")
            with np.load(a.source / name, allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files}
            f = arrays["features"]
            require(
                f.shape == (16384, 7) and f.dtype == np.float32, "Invalid LiDAR array"
            )
            require(
                int(arrays["xmin"]) == tx and int(arrays["ymin"]) == ty,
                "Origin mismatch",
            )
            require("nir" not in arrays, "NIR already present")
            x, y = f[:, :2].astype(np.float64).T
            x, y = x + tx, y + ty
            try:
                rgb = sample_rgb(f, row, get)
                new_chunk = cache.key != (tx // 100 * 100, ty // 100 * 100)
                nir = cache.sample(tx, ty, x, y)
            except Exception as exc:
                raise RuntimeError(f"{name}: {exc}") from exc
            # Independent point reads, including both ends of the saved array.
            controls = np.linspace(0, len(f) - 1, 17, dtype=int)
            for i in controls:
                key = f"{int(x[i]//1000)}-{int(np.ceil(y[i]/1000))-1}"
                pixel = next(get(key).sample([(x[i], y[i])]))
                require(
                    np.array_equal(pixel.astype("f4") / np.float32(255), rgb[i]),
                    "RGB mismatch",
                )
            if new_chunk:
                i = controls[len(controls)//2]
                value = next(rs.sample([(x[i], y[i])], indexes=[1]))[0]
                require(value == nir[i], "NIR mismatch")
                report["verified_nir"] += 1
            arrays["features"] = np.column_stack((f, rgb))
            arrays["nir"] = nir
            np.savez_compressed(out / name, **arrays)
            with np.load(out / name, allow_pickle=False) as saved:
                for k, v in arrays.items():
                    require(
                        saved[k].dtype == v.dtype and np.array_equal(saved[k], v),
                        f"{name}: {k}",
                    )
                require(
                    saved["features"][:, :7].tobytes() == f.tobytes(), "LiDAR changed"
                )
            hist += np.bincount(nir, minlength=65536)
            report["samples"] += len(f)
            report["verified_lidar"] += len(f)
            report["verified_rgb"] += len(controls)
            report["tiles"] += 1
            print(f"{num}/{len(chosen)} {name}", flush=True)
        report["rgb_files"] = sorted(str(s.name) for s in sources.values())
    report["nir_min_max"] = np.flatnonzero(hist)[[0, -1]].tolist()
    report["nir_above_5913"] = int(hist[5914:].sum())
    txt = json.dumps(report, indent=2)
    (out / "bericht.json").write_text(txt + "\n")
    print(txt)
    print("IMAGES_OK", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("source", "out", "rgb", "nir"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--expected", type=int)
    run(p.parse_args())
