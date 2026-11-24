"""Normalized RGB permutation diagnosis; no training and no test data.

RGB triplets are shuffled WITHIN each validation tile, preserving that tile's
colour distribution and channel relationships. This tests dependence on the
point-to-colour assignment, not dependence on overall tile colour/context.
Three fixed seeds show variability; this is not a causal feature importance score.
Requires evaluate_manual_open_gardens_v1.py alongside this file.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import evaluate_manual_open_gardens_v1 as reference_utils
from pointnet2_aerial_optimized import PointNet2AerialSSG
import train_pointnet_rgb_normalized_v1 as training_source
from train_pointnet_rgb_normalized_v1 import ScaleLidarAttributes, ATTRIBUTE_SCALING


def metrics(matrix):
    """Reference rows, prediction columns; include errors into all five classes."""
    true_positive = np.diag(matrix)
    union = matrix.sum(0) + matrix.sum(1) - true_positive
    recall = np.divide(
        true_positive, matrix.sum(1), out=np.zeros(5, float), where=matrix.sum(1) > 0
    )
    iou = np.divide(true_positive, union, out=np.zeros(5, float), where=union > 0)
    return dict(
        n=int(matrix.sum()),
        accuracy=float(true_positive.sum() / matrix.sum()),
        recall=recall.tolist(),
        iou=iou.tolist(),
        mean_iou=float(iou.mean()),
        confusion_matrix=matrix.tolist(),
    )


def manual_masks(features, tiles, diagnosis, reference_path):
    """Recreate exactly the prior three manual validation masks."""
    polygons = reference_utils.read_gpkg(reference_path, "referenz_eindeutig")
    lookup = {
        (float(row["xmin"]), float(row["ymin"])): int(row["array_index"])
        for row in tiles
    }
    masks = {}
    for area in diagnosis["selected_tiles"]:
        if area["split"] != "val":
            continue
        index = lookup[float(area["xmin"]), float(area["ymin"])]
        x = features[index, :, 0].astype(np.float64) + float(area["xmin"])
        y = features[index, :, 1].astype(np.float64) + float(area["ymin"])
        truth = np.full(features.shape[1], -1, np.int64)
        boundaries = np.zeros(len(truth), bool)
        matches = np.zeros(len(truth), int)
        for properties, geometry in polygons:
            if str(properties["gebiet_id"]) != str(area["gebiet_id"]) or properties[
                "klasse"
            ] not in ("low_vegetation", "impervious"):
                continue
            inside, boundary = reference_utils.inside_geom(x, y, geometry)
            boundaries |= boundary
            matches += inside
            truth[inside] = reference_utils.NAMES.index(properties["klasse"])
        truth[boundaries | (matches > 1)] = -1
        masks[index] = (str(area["gebiet_id"]), truth)
    reference_utils.require(
        len(masks) == 3
        and sum(int((truth >= 0).sum()) for _, truth in masks.values()) == 41652,
        "Manual mask differs",
    )
    return masks


@torch.no_grad()
def evaluate(
    model, features, labels, masks, batch_size, seed=None, original_predictions=None
):
    """Shuffle only copies in memory; source memory maps are read only."""
    automatic_matrix = np.zeros((5, 5), np.int64)
    manual_matrix = automatic_matrix.copy()
    area_results = {}
    predictions = np.empty(labels.shape, np.int8)
    for start in range(0, len(features), batch_size):
        batch = features[start : start + batch_size].copy()
        if seed is not None:
            for offset in range(len(batch)):
                rng = np.random.default_rng(
                    np.random.SeedSequence([seed, start + offset])
                )
                permutation = rng.permutation(batch.shape[1])
                batch[offset, :, 7:10] = batch[offset, permutation, 7:10].copy()
        # The training transform accepts a single tile; never alter input files.
        points = torch.from_numpy(batch)
        for tile in points:
            ScaleLidarAttributes()(tile, None)
        logits = model(points.cuda())
        reference_utils.require(bool(torch.isfinite(logits).all()), "Invalid logits")
        predicted = logits.argmax(1).cpu().numpy()
        predictions[start : start + len(batch)] = predicted
        truth = labels[start : start + len(batch)]
        automatic_matrix += np.bincount(
            (truth * 5 + predicted).reshape(-1), minlength=25
        ).reshape(5, 5)
        for offset, point_predictions in enumerate(predicted):
            index = start + offset
            if index in masks:
                area_id, manual_truth = masks[index]
                included = manual_truth >= 0
                matrix = np.bincount(
                    manual_truth[included] * 5 + point_predictions[included],
                    minlength=25,
                ).reshape(5, 5)
                manual_matrix += matrix
                area_results[area_id] = metrics(matrix)
        if start // batch_size % 10 == 0 or start + len(batch) == len(features):
            print(
                f"seed={seed}: {start+len(batch)}/{len(features)} validation tiles",
                flush=True,
            )
    result = dict(
        automatic_validation=metrics(automatic_matrix),
        manual_validation=metrics(manual_matrix),
        manual_areas=area_results,
    )
    if original_predictions is not None:
        result["changed_prediction_fraction"] = float(
            (predictions != original_predictions).mean()
        )
    return result, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "checkpoint", "diagnosis-dir", "reference", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    reference_utils.require(torch.cuda.is_available(), "GPU required")
    reference_utils.require(args.batch_size > 0, "Invalid batch size")
    for source in (
        args.data_dir,
        args.checkpoint.parent,
        args.diagnosis_dir,
        args.reference.parent,
    ):
        output, source = args.output_dir.resolve(), source.resolve()
        reference_utils.require(
            output != source
            and source not in output.parents
            and output not in source.parents,
            "Output overlaps input",
        )
    reference_utils.require(not args.output_dir.exists(), "Output already exists")
    metadata = json.loads((args.data_dir / "metadata.json").read_text())
    checkpoint_hash = reference_utils.digest(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    reference_utils.require(
        checkpoint["epoch"] == 32
        and checkpoint["config"].get("experiment") == "rgb_normalized_v1"
        and checkpoint["metadata"] == metadata,
        "Wrong checkpoint/data",
    )
    source_hashes = json.loads(
        (args.checkpoint.parent / "source_hashes.json").read_text()
    )
    reference_utils.require(
        reference_utils.digest(
            reference_utils.REPO / "src/PointnetPP/pointnet2_aerial_optimized.py"
        )
        == source_hashes["pointnet2_aerial_optimized_source.py"],
        "Model source differs",
    )
    reference_utils.require(
        checkpoint["config"]["attribute_scaling"] == ATTRIBUTE_SCALING,
        "Normalization differs from checkpoint",
    )
    reference_utils.require(
        reference_utils.digest(Path(training_source.__file__))
        == source_hashes["train_pointnet_rgb_normalized_v1_source.py"],
        "Training transform source differs",
    )
    reference_utils.require(
        metadata["features"][-3:] == ["red", "green", "blue"]
        and metadata["num_features"] == 10,
        "Unexpected feature order",
    )
    diagnosis = json.loads((args.diagnosis_dir / "metadata.json").read_text())
    reference_utils.require(
        reference_utils.digest(args.reference) == diagnosis["reference_sha256"],
        "Manual reference differs",
    )
    features = np.load(
        args.data_dir / "val_features.npy", mmap_mode="r", allow_pickle=False
    )
    labels = np.load(
        args.data_dir / "val_labels.npy", mmap_mode="r", allow_pickle=False
    )
    reference_utils.require(
        features.shape == (912, 16384, 10) and labels.shape == (912, 16384),
        "Unexpected validation shape",
    )
    masks = manual_masks(
        features,
        reference_utils.read_rows(args.data_dir / "val_tiles.csv"),
        diagnosis,
        args.reference,
    )
    model = PointNet2AerialSSG(
        num_classes=5, input_channels=7, dropout=checkpoint["config"]["dropout"]
    ).cuda()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results = dict(
        classes=reference_utils.NAMES,
        checkpoint_sha256=checkpoint_hash,
        checkpoint_epoch=32,
        attribute_scaling=ATTRIBUTE_SCALING,
        reference_sha256=diagnosis["reference_sha256"],
        protocol=__doc__,
        test_data_used=False,
        complete=False,
    )
    shutil.copyfile(Path(__file__), args.output_dir / "diagnosis_source.py")
    shutil.copyfile(
        Path(reference_utils.__file__), args.output_dir / "reference_helper_source.py"
    )
    (args.output_dir / "config.json").write_text(
        json.dumps({key: str(value) for key, value in vars(args).items()}, indent=2)
    )
    results["original"], original = evaluate(
        model, features, labels, masks, args.batch_size
    )
    reference_utils.require(
        abs(results["original"]["manual_validation"]["accuracy"] - 0.8444)
        < 0.0001,
        "Starting result differs; do not interpret permutation",
    )
    shutil.copyfile(Path(training_source.__file__), args.output_dir / "training_transform_source.py")
    print(f"Original normalized RGB: manual={results['original']['manual_validation']['accuracy']:.2%}", flush=True)
    results["permutations"] = []
    for seed in (42, 43, 44):
        result, _ = evaluate(
            model, features, labels, masks, args.batch_size, seed, original
        )
        result["seed"] = seed
        result["manual_accuracy_change_pp"] = 100 * (
            result["manual_validation"]["accuracy"]
            - results["original"]["manual_validation"]["accuracy"]
        )
        results["permutations"].append(result)
        (args.output_dir / "results.json").write_text(json.dumps(results, indent=2))
        print(
            f"RGB shuffle seed {seed}: manual={result['manual_validation']['accuracy']:.2%}; change={result['manual_accuracy_change_pp']:+.3f} pp; changed predictions={result['changed_prediction_fraction']:.2%}",
            flush=True,
        )
    reference_utils.require(
        reference_utils.digest(args.checkpoint) == checkpoint_hash, "Checkpoint changed"
    )
    results["complete"] = True
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(
        "RGB DIAGNOSIS COMPLETED; no training. Manual metrics concern low vegetation/impervious only.",
        flush=True,
    )
    print(args.output_dir, flush=True)


if __name__ == "__main__":
    main()
