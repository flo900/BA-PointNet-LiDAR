import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from evaluate_manual_test_models_v1 import NAMES, digest, require, transform_inputs

repo = Path(__file__).resolve().parents[1]
root = Path("/cfs/earth/scratch/troxlflo/BA")
part = root / "data/processed/solothurn_parallel_full_so_v1/2561-1187_part1"
out = root / "data/qa" / ("inferenz_pilot_so_" + os.environ["SLURM_JOB_ID"])
runs = [
    "train_split_B_b24_1065610",
    "rgb_search_v1_1077691_5",
    "paired_gravel_v2_1147219_1",
]

manifest = json.loads((repo / "scripts/manual_test_modelle_manifest_v1.json").read_text())
source = repo / "src/PointnetPP/pointnet2_aerial_optimized.py"
require(digest(source) == manifest["model_source_sha256"], "Modellarchitektur verändert")
sys.path.insert(0, str(source.parent))
from pointnet2_aerial_optimized import PointNet2AerialSSG

files = sorted((part / "data").glob("tile_*.npz"))
expected = json.loads((part / "result.json").read_text())["counts"].get("sampled", 0)
require(len(files) == expected and expected > 0, "Pilot-Tiles fehlen")
require(torch.cuda.is_available(), "CUDA nicht verfügbar")
out.mkdir(exist_ok=False)
torch.manual_seed(42)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

models = []
for run in runs:
    item, = [m for m in manifest["models"] if m["run"] == run]
    folder = root / "runs" / run
    checkpoint = folder / "best_checkpoint.pth"
    require(digest(checkpoint) == item["checkpoint_sha256"], f"Checkpoint verändert: {run}")
    require(digest(folder / "config.json") == item["config_sha256"], f"Konfiguration verändert: {run}")
    saved = torch.load(checkpoint, map_location="cpu")
    require(saved["config"] == item["config"] and saved["epoch"] == item["selected_epoch"], run)
    model = PointNet2AerialSSG(
        num_classes=item["num_classes"], input_channels=item["features"] - 3,
        use_xyz=True, dropout=item["config"]["dropout"],
    )
    model.load_state_dict(saved["model_state_dict"], strict=True)
    models.append((item, model.cuda().eval()))
    print("Modell geladen:", run, flush=True)

start = time.monotonic()
with torch.no_grad():
    for offset in range(0, len(files), 4):
        group = files[offset:offset + 4]
        features, bands = [], []
        for tile in group:
            with np.load(tile, allow_pickle=False) as data:
                f, n = data["features"], data["nir"]
                require(f.shape == (16384, 10) and f.dtype == np.float32, tile.name)
                require(n.shape == (16384,) and n.dtype == np.uint16, tile.name)
                require(((f[:, 7:] >= 0) & (f[:, 7:] <= 1)).all(), "RGB ausserhalb [0,1]")
                features.append(f)
                bands.append(n)

        rgb, nir = np.stack(features), np.stack(bands)
        predictions = {}
        for item, model in models:
            x = transform_inputs(rgb, nir, item)
            logits = model(torch.from_numpy(x).cuda())
            require(tuple(logits.shape) == (len(group), item["num_classes"], 16384),
                    "Unerwartete Ausgabedimension")
            require(torch.isfinite(logits).all().item(), "Ungültige Modellwerte")
            predictions[item["run"]] = logits.argmax(1).cpu().numpy().astype("int8")

        for i, tile in enumerate(group):
            np.savez_compressed(out / tile.name, **{k: v[i] for k, v in predictions.items()})
        print(f"{offset + len(group)}/{len(files)} Tiles", flush=True)

report = dict(source=str(part), tiles=len(files), seconds_batches=time.monotonic() - start,
              classes=NAMES, gpu=torch.cuda.get_device_name(),
              models={m["run"]: m["checkpoint_sha256"] for m, _ in models})
(out / "bericht.json").write_text(json.dumps(report, indent=2))
print("COMPLETE", out)
