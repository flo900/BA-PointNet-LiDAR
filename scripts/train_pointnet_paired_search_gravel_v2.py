"""Matched RGB / RGB+NIR parameter grid on gravel_labels_v2; no test evaluation."""

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "PointnetPP"))
from lidar_dataloader import (
    LiDARTileDataset,
    Compose,
    RandomRotation,
    RandomJitter,
    RandomScale,
)
from pointnet2_aerial_optimized import PointNet2AerialSSG, DiceLoss

CLASS_NAMES = ["water", "tree_canopy", "low_vegetation", "impervious", "buildings", "unsealed_surface"]


# Fixed format-based constants, not statistics fitted on validation or test data.
ATTRIBUTE_SCALING = {
    "version": "las_format6_fixed_scaling_v1",
    "intensity_divisor": 65535.0,
    "return_num_divisor": 15.0,
    "num_returns_divisor": 15.0,
    "scan_angle_divisor": 30000.0,
    "xyz": "unchanged metres",
    "rgb": "unchanged; already divided by 255",
    "clipping": False,
    "zero_returns": "preserved; no imputation",
}


class ScaleLidarAttributes:
    """Change units only on the tensor copy returned by the dataloader."""

    def __call__(self, features, labels):
        attributes = features[:, 3:7]
        lower = attributes.new_tensor([0.0, 0.0, 0.0, -30000.0])
        upper = attributes.new_tensor([65535.0, 15.0, 15.0, 30000.0])
        if not bool(torch.isfinite(features).all()) or not bool(
            ((attributes >= lower) & (attributes <= upper)).all()
        ):
            raise ValueError("Input attributes outside the documented format bounds")
        divisors = attributes.new_tensor([65535.0, 15.0, 15.0, 30000.0])
        features[:, 3:7] = attributes / divisors
        return features, labels


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def atomic_save(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def metrics(cm):
    cm = cm.double()
    tp = cm.diag()
    actual, predicted = cm.sum(1), cm.sum(0)
    union = actual + predicted - tp
    iou = torch.where(union > 0, tp / union.clamp_min(1), torch.zeros_like(tp))
    f1 = 2 * tp / (actual + predicted).clamp_min(1)
    return dict(
        accuracy=float(tp.sum() / cm.sum().clamp_min(1)),
        mean_iou=float(iou.mean()),
        macro_f1=float(f1.mean()),
        iou=iou.tolist(),
        f1=f1.tolist(),
        confusion_matrix=cm.long().tolist(),
    )


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class OverlayDataset(LiDARTileDataset):
    def __init__(self, data_dir, split, overlay_dir, transform=None):
        super().__init__(data_dir, split, transform)
        original = self.labels
        self.labels = np.load(Path(overlay_dir) / f"{split}_labels.npy", mmap_mode="r", allow_pickle=False)
        if self.labels.shape != original.shape or self.labels.dtype != np.int64:
            raise ValueError("Overlay shape/dtype differs")
        changed = 0
        for i in range(len(original)):
            old, new = original[i], self.labels[i]
            different = old != new
            if not bool(((new >= 0) & (new < 6)).all()):
                raise ValueError("Invalid overlay labels")
            if not bool((np.isin(old[different], [2, 3]) & (new[different] == 5)).all()):
                raise ValueError("Unexpected overlay transition")
            changed += int(different.sum())
        info = json.loads((Path(overlay_dir) / "overlay_metadata.json").read_text())
        if changed != info["splits"][split]["changed_entries"]:
            raise ValueError("Overlay change count differs")
        self.num_classes = 6
        self.metadata = dict(self.metadata, num_classes=6, classes=dict(enumerate(CLASS_NAMES)))


class NirOverlayDataset(OverlayDataset):
    def __init__(self, data_dir, split, overlay_dir, nir_dir, divisor, transform=None):
        super().__init__(data_dir, split, overlay_dir, transform=None)
        self.nir = np.load(Path(nir_dir) / f"{split}_nir.npy", mmap_mode="r", allow_pickle=False)
        if self.nir.shape != self.features.shape[:2] or self.nir.dtype != np.uint16:
            raise ValueError("NIR sidecar shape/type differs")
        self.divisor = float(divisor)
        self.transform = transform
        self.num_features = 11

    def __getitem__(self, idx):
        features = torch.from_numpy(self.features[idx].copy()).float()
        nir = torch.from_numpy(self.nir[idx].astype(np.float32)).unsqueeze(1) / self.divisor
        features = torch.cat((features, nir), dim=1)
        labels = torch.from_numpy(self.labels[idx].copy()).long()
        if self.transform is not None:
            features, labels = self.transform(features, labels)
        return features, labels


def validate_additional_labels(old, new, split, expected_entries, expected_tiles):
    if old.shape != new.shape or old.dtype != np.int64 or new.dtype != np.int64:
        raise ValueError("Additional overlay shape/type differs")
    count = tiles = 0
    for i in range(len(old)):
        changed = old[i] != new[i]
        if split == "val" and changed.any():
            raise ValueError("Validation labels were changed")
        if not (np.isin(old[i][changed], [2, 3]) & (new[i][changed] == 5)).all():
            raise ValueError("Additional transition must be lowveg/impervious to unsealed")
        count += int(changed.sum())
        tiles += int(changed.any())
    if count != expected_entries or tiles != expected_tiles:
        raise ValueError("Additional overlay counts differ")


def search_variant(task_id):
    if not 0 <= task_id < 24:
        raise ValueError("Search task ID must be 0..23")
    variants = [dict(impervious_weight=w, max_lr=lr, unsealed_weight=u)
                for w in (0.4, 0.6, 0.8)
                for lr in (0.001, 0.0005)
                for u in (0.4, 0.8)]
    return ("rgb" if task_id % 2 == 0 else "rgb_nir"), task_id // 2, variants[task_id // 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--overlay-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nir-dir", required=True)
    parser.add_argument("--comparison-run-dir", required=True)
    parser.add_argument(
        "--baseline-run-dir",
        required=True,
        help="Read-only baseline run used to verify training settings.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stop-after",
        type=int,
        default=0,
        help="Stop after this many additional complete epochs; 0 means no limit.",
    )
    parser.add_argument("--resume", help="Trusted checkpoint created by this script.")
    args = parser.parse_args()
    modality, variant_id, variant = search_variant(args.task_id)
    use_nir = modality == "rgb_nir"
    if (
        min(args.epochs, args.batch_size, args.patience) < 1
        or min(args.num_workers, args.stop_after) < 0
    ):
        raise ValueError("Invalid positive/nonnegative arguments.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required: submit the SLURM job.")
    torch.set_num_threads(4)
    data, output = Path(args.data_dir).resolve(), Path(args.output_dir).resolve()
    metadata = json.loads((data / "metadata.json").read_text())
    if metadata.get("spatial_split", {}).get("variant") != "B":
        raise ValueError("Expected spatial split B.")
    if tuple(
        metadata[k] for k in ("points_per_tile", "num_features", "num_classes")
    ) != (16384, 10, 5):
        raise ValueError("Expected 16384 points, ten features, five classes.")
    expected_features = [
        "x_local_m",
        "y_local_m",
        "height_agl_m",
        "intensity",
        "return_num",
        "num_returns",
        "scan_angle",
        "red",
        "green",
        "blue",
    ]
    if (
        metadata.get("complete") is not True
        or metadata.get("features") != expected_features
    ):
        raise ValueError(
            "Expected complete RGB-v1 dataset in the documented feature order."
        )
    if metadata.get("rgb", {}).get("visibility_mask") is not False:
        raise ValueError("RGB v1 must not contain a visibility mask.")
    for split in ("train", "val", "test"):
        checks = metadata.get("verification", {}).get(split, {})
        if not (
            checks.get("original_features_bit_identical")
            and checks.get("class_counts_identical")
        ):
            raise ValueError(f"Missing successful export verification for {split}.")
    baseline = Path(args.baseline_run_dir).resolve()
    if output == baseline or baseline in output.parents or output in baseline.parents:
        raise ValueError("Baseline and RGB output must be separate directories.")
    if output == data or data in output.parents or output in data.parents:
        raise ValueError("Training output and input data must be separate directories.")
    baseline_config_file = baseline / "config.json"
    baseline_config_bytes = baseline_config_file.read_bytes()
    baseline_config = json.loads(baseline_config_bytes)["config"]
    for split in ("train", "val"):
        for suffix in ("features", "labels"):
            if not (data / f"{split}_{suffix}.npy").is_file():
                raise FileNotFoundError(data / f"{split}_{suffix}.npy")
    if args.resume:
        if Path(args.resume).resolve().parent != output:
            raise ValueError("Resume into the original output directory.")
        if not (output / "history.csv").is_file():
            raise FileNotFoundError(output / "history.csv")
    else:
        if output.exists():
            raise FileExistsError(output)

    overlay_dir = Path(args.overlay_dir).resolve()
    if output == overlay_dir or overlay_dir in output.parents or output in overlay_dir.parents:
        raise ValueError("Output overlaps overlay")
    overlay = json.loads((overlay_dir / "overlay_metadata.json").read_text())
    if not overlay.get("complete") or Path(overlay["source_dir"]).resolve() != data:
        raise ValueError("Incomplete overlay or wrong source")
    if [overlay["classes"][str(i)] for i in range(6)] != CLASS_NAMES:
        raise ValueError("Overlay class order differs")
    for split in ("train", "val"):
        checks = overlay["splits"][split]
        for path, expected in [
            (data / f"{split}_labels.npy", checks["source_labels_sha256"]),
            (overlay_dir / f"{split}_labels.npy", checks["output_labels_sha256"]),
            (data / f"{split}_tiles.csv", checks["manifest_sha256"]),
        ]:
            if file_digest(path) != expected:
                raise ValueError(f"Overlay/input checksum differs: {path}")
    if overlay.get("version") != "gravel_labels_v2" or overlay.get("test_used") is not False:
        raise ValueError("Expected verified gravel v2 overlay")
    previous_overlay_dir = Path(overlay["previous_overlay_dir"]).resolve()
    if file_digest(previous_overlay_dir / "overlay_metadata.json") != overlay["previous_overlay_metadata_sha256"]:
        raise ValueError("Previous overlay metadata changed")
    previous_overlay = json.loads((previous_overlay_dir / "overlay_metadata.json").read_text())
    if not previous_overlay.get("complete") or Path(previous_overlay["source_dir"]).resolve() != data:
        raise ValueError("Wrong previous overlay source")
    if file_digest(data / "train_features.npy") != overlay["splits"]["train"]["source_features_sha256"]:
        raise ValueError("Gravel correction features changed")
    for split in ("train", "val"):
        previous_path = previous_overlay_dir / f"{split}_labels.npy"
        if file_digest(previous_path) != previous_overlay["splits"][split]["output_labels_sha256"]:
            raise ValueError("Previous labels changed")
        old_labels = np.load(previous_path, mmap_mode="r", allow_pickle=False)
        new_labels = np.load(overlay_dir / f"{split}_labels.npy", mmap_mode="r", allow_pickle=False)
        validate_additional_labels(old_labels, new_labels, split,
                                   overlay["splits"][split]["additional_changed_entries"],
                                   overlay["splits"][split]["additional_changed_tiles"])
        if split == "val" and file_digest(previous_path) != overlay["splits"][split]["output_labels_sha256"]:
            raise ValueError("Validation overlay must be byte-identical to v1")
    nir_dir = Path(args.nir_dir).resolve()
    nir_metadata_path = nir_dir / "metadata.json"
    nir_metadata = json.loads(nir_metadata_path.read_text())
    if output == nir_dir or nir_dir in output.parents or output in nir_dir.parents:
        raise ValueError("Output overlaps NIR input")
    if (nir_metadata.get("complete") is not True
        or Path(nir_metadata["source_dir"]).resolve() != data
        or nir_metadata.get("band") != 1
        or nir_metadata.get("test_processed") is not False):
        raise ValueError("Unexpected NIR provenance")
    if file_digest(data / "metadata.json") != nir_metadata["source_metadata_sha256"]:
        raise ValueError("NIR source metadata differs")
    divisor = float(nir_metadata["recommended_training_divisor"])
    if not np.isfinite(divisor) or divisor <= 0:
        raise ValueError("Invalid NIR divisor")
    for split in ("train", "val"):
        checks = nir_metadata["splits"][split]
        for path, expected in [
            (data / f"{split}_features.npy", checks["source_features_sha256"]),
            (data / f"{split}_tiles.csv", checks["tiles_sha256"]),
            (nir_dir / f"{split}_nir.npy", checks["nir_sha256"]),
        ]:
            if file_digest(path) != expected:
                raise ValueError(f"NIR input checksum differs: {path}")
    comparison = Path(args.comparison_run_dir).resolve()
    if output == comparison or comparison in output.parents or output in comparison.parents:
        raise ValueError("Output overlaps comparison run")
    comparison_bytes = (comparison / "config.json").read_bytes()
    comparison_config = json.loads(comparison_bytes)["config"]
    source_metadata = metadata
    metadata = json.loads(json.dumps(metadata))
    metadata.update(num_classes=6, classes={str(i): n for i, n in enumerate(CLASS_NAMES)})
    metadata["source_metadata"] = source_metadata
    metadata["label_overlay"] = overlay
    if use_nir:
        metadata["nir_export"] = nir_metadata
    metadata.update(num_features=11 if use_nir else 10, features=expected_features + (["nir"] if use_nir else []))
    metadata["class_counts"] = {s: overlay["splits"][s]["class_counts"] for s in ("train", "val")}
    metadata["verification"] = {"note": "See source_metadata for original export verification; labels now use overlay."}

    config = dict(
        data_dir=str(data),
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        patience=args.patience,
        seed=args.seed,
        lr=1e-3,
        weight_decay=5e-5,
        dropout=0.6,
        class_weights=[2.0, 0.6, 0.2, 0.4, 0.45, 0.4],
        loss="focal(gamma=2) + 0.2 * dice",
        augmentation=dict(
            rotation=180, jitter_sigma=0.02, jitter_clip=0.05, scale=[0.8, 1.2]
        ),
    )
    if baseline_config.get("class_weights") != [2.0, 0.6, 0.2, 0.4, 0.45]:
        raise ValueError("Unexpected original class weights")
    for key, value in config.items():
        if key not in ("data_dir", "class_weights") and baseline_config.get(key) != value:
            raise ValueError(
                f"RGB/baseline setting differs: {key}: "
                f"{value!r} vs {baseline_config.get(key)!r}. Inspect before training."
            )
    for key, value in config.items():
        if comparison_config.get(key) != value:
            raise ValueError(f"Six-class comparison setting differs: {key}")
    if (comparison_config.get("overlay_dir") != str(previous_overlay_dir)
        or comparison_config.get("overlay_metadata_sha256") != overlay["previous_overlay_metadata_sha256"]
        or comparison_config.get("sampling") != "uniform tiles; no oversampling"):
        raise ValueError("Comparison labels or sampling differ")
    config.update(
        experiment="paired_search_gravel_v2",
        modality=modality,
        overlay_dir=str(overlay_dir),
        overlay_metadata_sha256=file_digest(overlay_dir / "overlay_metadata.json"),
        num_classes=6,
        sampling="uniform tiles; no oversampling",
        checkpoint_selection="lowest validation loss",
        attribute_scaling=ATTRIBUTE_SCALING,
        num_features=11 if use_nir else 10,
        model_input_channels=8 if use_nir else 7,
        nir_dir=str(nir_dir) if use_nir else None,
        nir_divisor=divisor if use_nir else None,
        nir_clipping=False,
        nir_metadata_sha256=file_digest(nir_metadata_path),
        comparison_run_dir=str(comparison),
        comparison_config_sha256=hashlib.sha256(comparison_bytes).hexdigest(),
        baseline_run_dir=str(baseline),
        baseline_config_sha256=hashlib.sha256(baseline_config_bytes).hexdigest(),
        rgb_normalization="already divided by 255 in exported data",
        fresh_initialization=True,
    )
    # Settings above verify the old fixed references; apply only the predefined search parameters here.
    config["lr"] = variant["max_lr"]
    config["class_weights"][3] = variant["impervious_weight"]
    config["class_weights"][5] = variant["unsealed_weight"]
    config.update(search_task=args.task_id, search_variant_id=variant_id, search_variant=variant)
    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)
    seed_all(args.seed)
    augmentation = Compose(
        [
            RandomRotation(max_angle=180),
            RandomJitter(sigma=0.02, clip=0.05),
            RandomScale(scale_low=0.8, scale_high=1.2),
        ]
    )
    transforms = {"train": Compose([ScaleLidarAttributes(), augmentation]), "val": ScaleLidarAttributes()}
    datasets = {
        split: (NirOverlayDataset(str(data), split, overlay_dir, nir_dir, divisor, transforms[split])
                if use_nir else OverlayDataset(str(data), split, overlay_dir, transforms[split]))
        for split in ("train", "val")
    }
    generators = {s: torch.Generator() for s in datasets}
    loaders = {}
    for split, dataset in datasets.items():
        n = metadata["split_sizes"][split]
        if dataset.features.shape != (n, 16384, 10) or dataset.labels.shape != (
            n,
            16384,
        ):
            raise ValueError(f"Unexpected {split} shapes.")
        if dataset.features.dtype != np.float32 or dataset.labels.dtype != np.int64:
            raise ValueError(f"Unexpected {split} dtypes.")
        loaders[split] = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=split == "train",
            drop_last=False,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=generators[split],
        )
    model = PointNet2AerialSSG(
        num_classes=6, input_channels=config["model_input_channels"], use_xyz=True, dropout=0.6
    ).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=variant["max_lr"], weight_decay=5e-5)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=variant["max_lr"],
        epochs=args.epochs,
        steps_per_epoch=len(loaders["train"]),
        pct_start=0.1,
        div_factor=25.0,
        final_div_factor=1e4,
    )
    alpha = torch.tensor(config["class_weights"], device="cuda")
    dice_fn = DiceLoss()
    start, best, bad_epochs = 0, float("inf"), 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu")
        if saved["config"] != config or saved["metadata"] != metadata:
            raise ValueError(
                "Resume configuration/data metadata differ from checkpoint."
            )
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        start, best, bad_epochs = (
            saved["epoch"],
            saved["best_val_loss"],
            saved["bad_epochs"],
        )
        with (output / "history.csv").open(newline="") as f:
            history = list(csv.DictReader(f))
        if not history or int(history[-1]["epoch"]) != start:
            raise ValueError("History/checkpoint mismatch: inspect before resuming.")
    else:
        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
            ).strip()
            status = subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=REPO, text=True
            )
        except (OSError, subprocess.CalledProcessError):
            revision, status = "unknown", "unknown"
        (output / "config.json").write_text(
            json.dumps(
                dict(
                    config=config,
                    metadata=metadata,
                    git_commit=revision,
                    git_status=status,
                    torch=torch.__version__,
                    cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0),
                    test_data_used=False,
                    metric_note="Sampled entries include repeated points; macro metrics average six classes; not directly comparable to five-class mIoU.",
                ),
                indent=2,
            )
        )
        sources = {
            "train_pointnet_paired_search_gravel_v2_source.py": Path(__file__),
            "lidar_dataloader_source.py": REPO
            / "src"
            / "PointnetPP"
            / "lidar_dataloader.py",
            "pointnet2_aerial_optimized_source.py": REPO
            / "src"
            / "PointnetPP"
            / "pointnet2_aerial_optimized.py",
        }
        source_hashes = {}
        for name, path in sources.items():
            content = path.read_bytes()
            (output / name).write_bytes(content)
            source_hashes[name] = hashlib.sha256(content).hexdigest()
        (output / "source_hashes.json").write_text(json.dumps(source_hashes, indent=2))
        (output / "baseline_config_reference.json").write_bytes(baseline_config_bytes)
        (output / "comparison_config_reference.json").write_bytes(comparison_bytes)
    print(
        f"{modality}: task={args.task_id}, variant={variant}; NIR divisor={config['nir_divisor']}; no oversampling.",
        flush=True,
    )
    print(json.dumps(ATTRIBUTE_SCALING, indent=2), flush=True)
    print(
        f"GPU: {torch.cuda.get_device_name(0)}; train batches: {len(loaders['train'])}",
        flush=True,
    )
    print("Full train/val epochs; test data are not loaded.", flush=True)
    if start >= args.epochs or bad_epochs >= args.patience:
        print("Run already finished or early stopping reached.", flush=True)
        return
    for epoch in range(start, args.epochs):
        tick = time.perf_counter()
        seed_all(args.seed + epoch)
        for i, generator in enumerate(generators.values()):
            generator.manual_seed(args.seed + epoch * 2 + i)
        torch.cuda.reset_peak_memory_stats()
        results = {}
        for split in ("train", "val"):
            training = split == "train"
            model.train(training)
            cm = torch.zeros(6, 6, dtype=torch.int64, device="cuda")
            total_loss, tiles = 0.0, 0
            for step, (features, labels) in enumerate(loaders[split], 1):
                features, labels = features.cuda(non_blocking=True), labels.cuda(
                    non_blocking=True
                )
                if (
                    not torch.isfinite(features).all()
                    or not ((labels >= 0) & (labels < 6)).all()
                ):
                    raise ValueError(f"Invalid input in {split}, batch {step}.")
                if training:
                    optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(training):
                    logits = model(features)
                    ce = F.cross_entropy(logits, labels, reduction="none")
                    focal = (alpha[labels] * (1 - torch.exp(-ce)).pow(2) * ce).mean()
                    loss = focal + 0.2 * dice_fn(logits, labels)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite loss.")
                    if training:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), 1.0, error_if_nonfinite=True
                        )
                        optimizer.step()
                        scheduler.step()
                total_loss += loss.item() * features.shape[0]
                tiles += features.shape[0]
                predictions = logits.detach().argmax(1)
                cm += torch.bincount(
                    (labels * 6 + predictions).reshape(-1), minlength=36
                ).reshape(6, 6)
                if step % 50 == 0 or step == len(loaders[split]):
                    print(
                        f"epoch {epoch+1}/{args.epochs} {split} {step}/{len(loaders[split])} loss={total_loss/tiles:.6f}",
                        flush=True,
                    )
            results[split] = dict(loss=total_loss / tiles, **metrics(cm.cpu()))
        val_loss = results["val"]["loss"]
        improved = val_loss < best
        best, bad_epochs = (val_loss, 0) if improved else (best, bad_epochs + 1)
        row = dict(
            epoch=epoch + 1,
            train_loss=results["train"]["loss"],
            val_loss=val_loss,
            train_accuracy=results["train"]["accuracy"],
            val_accuracy=results["val"]["accuracy"],
            val_mean_iou=results["val"]["mean_iou"],
            val_macro_f1=results["val"]["macro_f1"],
            lr=optimizer.param_groups[0]["lr"],
            seconds=time.perf_counter() - tick,
            peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3,
        )
        state = dict(
            epoch=epoch + 1,
            config=config,
            metadata=metadata,
            model_state_dict=model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict(),
            best_val_loss=best,
            bad_epochs=bad_epochs,
        )
        if improved:
            atomic_save(state, output / "best_checkpoint.pth")
        atomic_save(state, output / "last_checkpoint.pth")
        with (output / "history.csv").open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if epoch == 0:
                writer.writeheader()
            writer.writerow(row)
        (output / f"metrics_epoch_{epoch+1:03d}.json").write_text(
            json.dumps(
                dict(
                    epoch=epoch + 1,
                    classes=CLASS_NAMES,
                    results=results,
                    **{"summary": row},
                ),
                indent=2,
            )
        )
        print(f"UNSEALED: IoU={results['val']['iou'][5]:.4f} F1={results['val']['f1'][5]:.4f}", flush=True)
        print(
            f"EPOCH {epoch+1}: train={row['train_loss']:.6f} val={val_loss:.6f} "
            f"val mIoU={row['val_mean_iou']:.4f} time={row['seconds']:.1f}s "
            f"GPU={row['peak_gpu_gib']:.2f}GiB best={best:.6f}",
            flush=True,
        )
        if bad_epochs >= args.patience:
            print("EARLY STOPPING", flush=True)
            break
        if args.stop_after and epoch + 1 - start >= args.stop_after:
            print(
                "PLANNED PAUSE: resume from last_checkpoint.pth with the same configuration.",
                flush=True,
            )
            break
    (output / "completion.json").write_text(json.dumps(dict(
        complete=(epoch + 1 == args.epochs or bad_epochs >= args.patience),
        modality=modality, search_task=args.task_id, search_variant_id=variant_id, search_variant=variant, last_epoch=epoch+1, early_stopping=bad_epochs >= args.patience,
        overlay_metadata_sha256=config["overlay_metadata_sha256"], test_used=False), indent=2))
    print("TRAINING/VALIDATION FINISHED; test evaluation remains separate.", flush=True)


if __name__ == "__main__":
    main()
