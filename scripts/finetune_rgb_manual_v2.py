"""Fine-tuning pilot v2: readable version of the previously proposed experiment.

Starts from RGB v1 epoch 48. Uses ONLY eight training tiles containing 9617
corrected sampled entries. No additional training tiles are loaded. Existing
features and their scaling remain unchanged; no test arrays are loaded.

Only convolution parameters in fc_layer are trained; all BatchNorm and the
backbone stay frozen. Training: half balanced corrections, half unchanged points.
Validation: original focal + Dice loss, plus the existing manual validation mask.
Best epoch: highest manual validation accuracy, then lowest full validation loss.
Epoch zero is eligible; an apparent gain on these three areas is not a final test.

Requires evaluate_manual_open_gardens_v1.py in the same scripts directory.
All results go to a new directory. Existing datasets/checkpoints are read only.
"""

import argparse, csv, json, random, time, shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import evaluate_manual_open_gardens_v1 as reference_utils
from pointnet2_aerial_optimized import PointNet2AerialSSG


def loss_fn(logits, target, alpha):
    """Original focal + Dice loss, retained for validation comparability."""
    cross_entropy = F.cross_entropy(logits, target, reduction="none")
    focal = (
        alpha[target] * (1 - torch.exp(-cross_entropy)).pow(2) * cross_entropy
    ).mean()
    probabilities = logits.softmax(-1)
    one_hot_targets = F.one_hot(target, 5).float()
    dice = (
        1
        - (
            (2 * (probabilities * one_hot_targets).sum(0) + 1)
            / (probabilities.sum(0) + one_hot_targets.sum(0) + 1)
        ).mean()
    )
    return focal + 0.2 * dice


def scores(confusion_matrix):
    """Summarise a reference-row / prediction-column confusion matrix."""
    confusion_matrix = np.asarray(confusion_matrix, dtype=np.int64)
    true_positives = np.diag(confusion_matrix)
    union = confusion_matrix.sum(0) + confusion_matrix.sum(1) - true_positives
    class_iou = np.divide(
        true_positives, union, out=np.full(5, np.nan), where=union > 0
    )
    return dict(
        n=int(confusion_matrix.sum()),
        accuracy=(
            float(true_positives.sum() / confusion_matrix.sum())
            if confusion_matrix.sum()
            else None
        ),
        mean_iou=float(np.nanmean(class_iou)),
        iou=[float(v) if np.isfinite(v) else None for v in class_iou],
        confusion_matrix=confusion_matrix.tolist(),
    )


def balanced_training_loss(logits, labels, corrected_mask):
    """Give corrections and unchanged examples equal influence on this update.

    Corrections to grass and corrections to impervious each contribute equally
    when both occur in a batch. The other half retains existing automatic labels
    on unchanged points of these same eight tiles. These labels can be imperfect.
    """
    point_logits = logits.transpose(1, 2)
    class_losses = []
    for class_id in (2, 3):
        selected_points = corrected_mask & (labels == class_id)
        if bool(selected_points.any()):
            class_losses.append(
                F.cross_entropy(point_logits[selected_points], labels[selected_points])
            )
    unchanged_mask = ~corrected_mask
    reference_utils.require(
        bool(class_losses) and bool(unchanged_mask.any()),
        "Empty correction/replay group",
    )
    correction_loss = torch.stack(class_losses).mean()
    unchanged_loss = F.cross_entropy(
        point_logits[unchanged_mask], labels[unchanged_mask]
    )
    return 0.5 * correction_loss + 0.5 * unchanged_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for supervised_count in [
        "data-dir",
        "parent-data",
        "parent-checkpoint",
        "diagnosis-dir",
        "reference",
        "output-dir",
    ]:
        parser.add_argument("--" + supervised_count, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.0001)
    args = parser.parse_args()
    reference_utils.require(torch.cuda.is_available(), "GPU required")
    torch.set_num_threads(4)
    reference_utils.require(not args.output_dir.exists(), "Output exists")
    for input_directory in [
        args.data_dir,
        args.parent_data,
        args.parent_checkpoint.parent,
        args.diagnosis_dir,
        args.reference.parent,
    ]:
        input_directory = input_directory.resolve()
        output_directory = args.output_dir.resolve()
        reference_utils.require(
            output_directory != input_directory
            and input_directory not in output_directory.parents
            and (output_directory not in input_directory.parents),
            "Output overlaps input",
        )
    # Reproducible pilot; data sampling and model start are fixed.
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Verify the corrected dataset, original checkpoint and reference hashes.
    dataset_metadata = json.loads((args.data_dir / "metadata.json").read_text())
    parent_metadata = json.loads((args.parent_data / "metadata.json").read_text())
    correction_metadata = dataset_metadata["label_correction"]
    diagnosis_metadata = json.loads((args.diagnosis_dir / "metadata.json").read_text())
    reference_utils.require(
        dataset_metadata["complete"]
        and correction_metadata["changed_sample_entries"] == 9617,
        "Unexpected corrections",
    )
    reference_utils.require(
        reference_utils.digest(args.reference)
        == diagnosis_metadata["reference_sha256"]
        == correction_metadata["reference_sha256"],
        "Reference mismatch",
    )
    reference_utils.require(
        reference_utils.digest(args.data_dir / "train_labels.npy")
        == correction_metadata["train_labels_sha256"],
        "Corrected labels changed",
    )
    parent_checkpoint = torch.load(args.parent_checkpoint, map_location="cpu")
    reference_utils.require(
        parent_checkpoint["epoch"] == 48
        and parent_checkpoint["config"]["batch_size"] == 24
        and (parent_checkpoint["config"].get("experiment") == "rgb_v1"),
        "Wrong starting model",
    )
    reference_utils.require(
        parent_checkpoint["metadata"] == parent_metadata
        and Path(parent_checkpoint["config"]["data_dir"]).resolve()
        == args.parent_data.resolve(),
        "Parent data mismatch",
    )
    source_hashes = json.loads(
        (args.parent_checkpoint.parent / "source_hashes.json").read_text()
    )
    reference_utils.require(
        reference_utils.digest(
            reference_utils.REPO / "src/PointnetPP/pointnet2_aerial_optimized.py"
        )
        == source_hashes["pointnet2_aerial_optimized_source.py"],
        "Model source mismatch",
    )
    for name in [
        "train_features.npy",
        "val_features.npy",
        "val_labels.npy",
        "val_tiles.csv",
    ]:
        h = correction_metadata["source_sha256"][name]
        reference_utils.require(
            reference_utils.digest(args.data_dir / name)
            == h
            == reference_utils.digest(args.parent_data / name),
            "Features/validation differ: " + name,
        )
    all_training_features = np.load(
        args.data_dir / "train_features.npy", mmap_mode="r", allow_pickle=False
    )
    all_training_labels = np.load(
        args.data_dir / "train_labels.npy", mmap_mode="r", allow_pickle=False
    )
    original = np.load(
        args.parent_data / "train_labels.npy", mmap_mode="r", allow_pickle=False
    )
    changes = reference_utils.read_rows(args.data_dir / "label_changes.csv")
    corrected_tile_indices = sorted({int(row["array_index"]) for row in changes})
    reference_utils.require(
        len(changes) == 9617 and len(corrected_tile_indices) == 8,
        "Unexpected corrected tile count",
    )
    tile_positions = {
        idx: position for position, idx in enumerate(corrected_tile_indices)
    }
    # Load only the eight corrected tiles, keeping the full point context.
    training_features = np.stack(
        [all_training_features[tile_index] for tile_index in corrected_tile_indices]
    )
    training_labels = np.stack(
        [all_training_labels[tile_index] for tile_index in corrected_tile_indices]
    )
    correction_mask = np.zeros(training_labels.shape, bool)
    for row in changes:
        tile_index, point_index = (
            int(row["array_index"]),
            int(row["sample_point_index"]),
        )
        position = tile_positions[tile_index]
        reference_utils.require(
            not correction_mask[position, point_index], "Duplicate correction"
        )
        correction_mask[position, point_index] = True
        reference_utils.require(
            int(original[tile_index, point_index]) == int(row["old_label"])
            and int(training_labels[position, point_index]) == int(row["new_label"]),
            "Correction mismatch",
        )
        reference_utils.require(
            {int(row["old_label"]), int(row["new_label"])} == {2, 3}
            and -0.25 <= float(training_features[position, point_index, 2]) <= 0.25,
            "Correction violates rule",
        )
    for position, tile_index in enumerate(corrected_tile_indices):
        reference_utils.require(
            np.array_equal(
                correction_mask[position],
                original[tile_index] != training_labels[position],
            ),
            "Unexpected modified labels",
        )
    # Validation stays separate: automatic labels plus three manual areas.
    validation_features = np.load(
        args.data_dir / "val_features.npy", mmap_mode="r", allow_pickle=False
    )
    validation_labels = np.load(
        args.data_dir / "val_labels.npy", mmap_mode="r", allow_pickle=False
    )
    validation_tiles = reference_utils.read_rows(args.data_dir / "val_tiles.csv")
    lookup = {
        (float(row["xmin"]), float(row["ymin"])): int(row["array_index"])
        for row in validation_tiles
    }
    polygons = reference_utils.read_gpkg(args.reference, "referenz_eindeutig")
    manual = {}
    for area in diagnosis_metadata["selected_tiles"]:
        if area["split"] != "val":
            continue
        tile_index = lookup[float(area["xmin"]), float(area["ymin"])]
        area_id = str(area["gebiet_id"])
        absolute_x = validation_features[tile_index, :, 0].astype(np.float64) + float(
            area["xmin"]
        )
        absolute_y = validation_features[tile_index, :, 1].astype(np.float64) + float(
            area["ymin"]
        )
        truth = np.full(16384, -1, np.int64)
        edges = np.zeros(16384, bool)
        count = np.zeros(16384, int)
        for props, geom in polygons:
            if str(props["gebiet_id"]) != area_id or props["klasse"] not in (
                "low_vegetation",
                "impervious",
            ):
                continue
            inside_polygon, on_boundary = reference_utils.inside_geom(
                absolute_x, absolute_y, geom
            )
            edges |= on_boundary
            count += inside_polygon
            truth[inside_polygon] = reference_utils.NAMES.index(props["klasse"])
        truth[edges | (count > 1)] = -1
        manual[tile_index] = (area_id, truth)
    reference_utils.require(
        len(manual) == 3
        and sum(
            (
                int((manual_labels >= 0).sum())
                for area_name, manual_labels in manual.values()
            )
        )
        == 41652,
        "Manual validation mask differs",
    )
    # Freeze the backbone; train only the final convolutions, never BatchNorm.
    model = PointNet2AerialSSG(
        num_classes=5,
        input_channels=7,
        use_xyz=True,
        dropout=parent_checkpoint["config"]["dropout"],
    ).cuda()
    model.load_state_dict(parent_checkpoint["model_state_dict"], strict=True)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc_layer.parameters():
        param.requires_grad = True
    frozen_state = {
        position: v.detach().cpu().clone()
        for position, v in model.state_dict().items()
        if not position.startswith("fc_layer.")
    }
    batchnorm_layers = [
        m
        for m in model.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
    ]
    for m in batchnorm_layers:
        for param in m.parameters():
            param.requires_grad = False
    batchnorm_states = [
        {position: v.detach().cpu().clone() for position, v in m.state_dict().items()}
        for m in batchnorm_layers
    ]
    optimizer = torch.optim.AdamW(
        [v for v in model.parameters() if v.requires_grad],
        lr=args.lr,
        weight_decay=parent_checkpoint["config"]["weight_decay"],
    )
    alpha = torch.tensor(parent_checkpoint["config"]["class_weights"], device="cuda")
    # Create a new run folder and preserve configuration and source snapshots.
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    config = dict(
        experiment="rgb_manual_finetune_v2",
        epochs=args.epochs,
        lr=args.lr,
        seed=seed,
        batch_size=2,
        dropout=parent_checkpoint["config"]["dropout"],
        weight_decay=parent_checkpoint["config"]["weight_decay"],
        augmentation=False,
        bn_statistics_and_affine_frozen=True,
        loss="train: 0.5 class-balanced corrected CE + 0.5 unchanged-point CE; validation: original focal+dice",
        trainable="fc_layer convolution weights only; all BatchNorm frozen",
        replay="unchanged points within the same eight corrected training tiles",
        selection="highest manual-val accuracy; tie lower full-val loss; epoch0 eligible",
        parent_checkpoint=str(args.parent_checkpoint.resolve()),
        parent_sha256=reference_utils.digest(args.parent_checkpoint),
        data_dir=str(args.data_dir.resolve()),
        classes=reference_utils.NAMES,
        manual_val_entries=41652,
        corrected_train_entries=9617,
        limitations=[
            "Eight targeted training tiles; small pilot; repeated entries included.",
            "Validation for selection is not independent test evidence.",
            "Manual polygons 2025 versus LiDAR 2024; no visibility filter.",
            "Unchanged replay labels are automatic and may contain errors.",
            "No test data loaded. Replay limited to eight training tiles; no new manual annotation.",
        ],
    )
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for path, name in [
        (Path(__file__), "training_source.py"),
        (Path(reference_utils.__file__), "evaluation_helper_source.py"),
        (
            reference_utils.REPO / "src/PointnetPP/pointnet2_aerial_optimized.py",
            "model_source.py",
        ),
        (args.data_dir / "label_changes.csv", "label_changes.csv"),
        (args.reference, "manual_reference_used.gpkg"),
    ]:
        shutil.copyfile(path, output / name)
    (output / "data_metadata.json").write_text(
        json.dumps(dataset_metadata, indent=2) + "\n"
    )

    @torch.no_grad()
    def evaluate():
        model.eval()
        confusion_matrix = np.zeros((5, 5), np.int64)
        manual_confusion_matrix = confusion_matrix.copy()
        loss = 0.0
        point_count = 0
        areas = {}
        for start in range(0, len(validation_features), 24):
            features = torch.from_numpy(
                validation_features[start : start + 24].copy()
            ).cuda()
            target = torch.from_numpy(
                validation_labels[start : start + 24].copy()
            ).cuda()
            logits = model(features)
            reference_utils.require(
                bool(torch.isfinite(logits).all()), "Invalid validation logits"
            )
            loss += (
                float(
                    loss_fn(
                        logits.transpose(1, 2).reshape(-1, 5), target.reshape(-1), alpha
                    )
                )
                * target.numel()
            )
            point_count += target.numel()
            pred = logits.argmax(1).cpu().numpy()
            truth = target.cpu().numpy()
            confusion_matrix += np.bincount(
                (truth * 5 + pred).reshape(-1), minlength=25
            ).reshape(5, 5)
            for position, point_predictions in enumerate(pred):
                tile_index = start + position
                if tile_index in manual:
                    area_id, manual_labels = manual[tile_index]
                    keep = manual_labels >= 0
                    area_confusion_matrix = np.bincount(
                        manual_labels[keep] * 5 + point_predictions[keep], minlength=25
                    ).reshape(5, 5)
                    manual_confusion_matrix += area_confusion_matrix
                    areas[area_id] = scores(area_confusion_matrix)
        return dict(
            full_val=dict(loss=loss / point_count, **scores(confusion_matrix)),
            manual_val=scores(manual_confusion_matrix),
            manual_areas=areas,
        )

    best = None
    history = []
    # Epoch zero measures the untouched starting model before any update.
    for epoch in range(args.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss = None
        if epoch:
            model.eval()
            model.fc_layer.train()
            for m in batchnorm_layers:
                m.eval()
            order = np.random.default_rng(seed + epoch).permutation(
                len(corrected_tile_indices)
            )
            weighted_training_loss = 0.0
            supervised_count = 0
            for start in range(0, len(order), 2):
                batch = order[start : start + 2]
                features = torch.from_numpy(training_features[batch].copy()).cuda()
                target = torch.from_numpy(training_labels[batch].copy()).cuda()
                selected = torch.from_numpy(correction_mask[batch].copy()).cuda()
                optimizer.zero_grad(set_to_none=True)
                logits = model(features)
                loss = balanced_training_loss(logits, target, selected)
                reference_utils.require(
                    bool(torch.isfinite(loss)), "Invalid training loss"
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                weighted_training_loss += float(loss) * int(selected.sum())
                supervised_count += int(selected.sum())
            train_loss = weighted_training_loss / supervised_count
        result = evaluate()
        for m, state in zip(batchnorm_layers, batchnorm_states):
            reference_utils.require(
                all(
                    (
                        torch.equal(m.state_dict()[position].cpu(), v)
                        for position, v in state.items()
                    )
                ),
                "BatchNorm changed",
            )
        reference_utils.require(
            all(
                (
                    torch.equal(model.state_dict()[position].cpu(), v)
                    for position, v in frozen_state.items()
                )
            ),
            "Frozen backbone changed",
        )
        if epoch == 0:
            reference_utils.require(
                abs(result["manual_val"]["accuracy"] - 0.8176077979448766) < 0.0001,
                "Epoch0 differs from prior RGB diagnosis; do not interpret fine-tuning",
            )
        key = (result["manual_val"]["accuracy"], -result["full_val"]["loss"])
        improved = best is None or key > best
        if improved:
            best = key
            best_epoch = epoch
        row = dict(
            epoch=epoch,
            train_balanced_replay_loss=train_loss,
            manual_val_accuracy=result["manual_val"]["accuracy"],
            full_val_accuracy=result["full_val"]["accuracy"],
            full_val_mean_iou=result["full_val"]["mean_iou"],
            full_val_loss=result["full_val"]["loss"],
            seconds=time.perf_counter() - epoch_start,
        )
        history.append(row)
        (output / f"metrics_epoch_{epoch:03d}.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        state = dict(
            epoch=epoch,
            config=config,
            metadata=dataset_metadata,
            model_state_dict=model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(),
            parent_epoch=48,
            results=result,
        )
        torch.save(state, output / "last_checkpoint.pth")
        if improved:
            torch.save(state, output / "best_checkpoint.pth")
        with (output / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        print(
            f"EPOCH {epoch}/{args.epochs}: manual val={row['manual_val_accuracy']:.2%}; full val mIoU={row['full_val_mean_iou']:.4f}; best={best_epoch}; time={row['seconds']:.1f}s",
            flush=True,
        )
    reference_utils.require(
        reference_utils.digest(args.parent_checkpoint) == config["parent_sha256"],
        "Parent checkpoint changed",
    )
    (output / "summary.json").write_text(
        json.dumps(
            dict(
                complete=True,
                best_epoch=best_epoch,
                epoch0=history[0],
                selected=history[best_epoch],
                note="Epoch0 may remain best. Review full-validation per-class IoU for degradation; no test evaluation.",
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        "FINE-TUNING ABGESCHLOSSEN; Original unveraendert. Beste Epoche:",
        best_epoch,
        flush=True,
    )
    print(output)


if __name__ == "__main__":
    main()
