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


from tempfile import TemporaryDirectory

shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
require(shard in (0, 1), "Unerwartete Array-ID")
require(torch.cuda.is_available(), "CUDA nicht verfügbar")

source = root / "data/processed/solothurn_parallel_full_so_v1"
target = root / "data/processed/solothurn_inferenz_so_v1"
target.mkdir(parents=True, exist_ok=True)
parts = sorted(p.parent for p in source.glob("*_part[0-3]/result.json"))
require(len(parts) == 408, "Erwartet: 408 Preprocessing-Teilgebiete")

def tile_count(part):
    result = json.loads((part / "result.json").read_text())
    return int(result["counts"].get("sampled", 0))

counts = {p: tile_count(p) for p in parts}
require(sum(counts.values()) == 155173, "Gesamtzahl der Tiles stimmt nicht")

# Grosse Teilgebiete zuerst auf die jeweils kleinere Arbeitslast verteilen.
groups = [[], []]
loads = [0, 0]
for part in sorted(parts, key=lambda p: (-counts[p], p.name)):
    slot = min(range(2), key=lambda i: (loads[i], len(groups[i]), i))
    groups[slot].append(part)
    loads[slot] += counts[part]

print("GPU-Gruppe", shard, "Teilgebiete", len(groups[shard]),
      "Tiles", loads[shard], flush=True)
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


for index, part in enumerate(groups[shard], 1):
    final = target / part.name
    expected = counts[part]
    if final.exists():
        report = json.loads((final / "bericht.json").read_text())
        require(report["source"] == str(part) and report["tiles"] == expected
                and report["models"] == {m["run"]: m["checkpoint_sha256"] for m, _ in models}
                and len(list(final.glob("tile_*.npz"))) == expected,
                f"Vorhandenes Ergebnis unvollständig: {part.name}")
        print("Bereits fertig:", part.name, flush=True)
        continue

    files = sorted((part / "data").glob("tile_*.npz"))
    require(len(files) == expected, f"Fehlende Eingaben: {part.name}")
    with TemporaryDirectory(dir=target, prefix=f".{part.name}_") as tmp:
        out = Path(tmp) / "result"
        out.mkdir()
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

        out.rename(final)
    print(f"Teilgebiet {index}/{len(groups[shard])} fertig: {part.name}", flush=True)

print("COMPLETE GPU-Gruppe", shard, "Tiles", loads[shard], flush=True)
