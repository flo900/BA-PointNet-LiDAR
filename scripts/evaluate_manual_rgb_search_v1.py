"""Compare RGB v1, normalized RGB and normalized RGB with parameter search against the SAME manual pilot entries.

Uses the saved inclusion mask and predictions from manual_rgb_normalized_v1_1077677.
All 12 selected tiles are inferred, but only manual low_vegetation/impervious
entries are scored. Nine tiles belong to training, three to validation.
No training, no test arrays, no new reference interpretation or height filter.
Repeated sampled entries remain included, exactly as in the earlier evaluation.
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import evaluate_manual_open_gardens_v1 as reference_utils
from train_pointnet_rgb_normalized_search_v1 import ATTRIBUTE_SCALING, ScaleLidarAttributes
from pointnet2_aerial_optimized import PointNet2AerialSSG


def summarize(matrix):
    """Manual reference in rows; predictions in columns, in documented order."""
    total = int(matrix.sum())
    precision, iou = {}, {}
    for c in (2, 3):
        tp = int(matrix[c, c])
        predicted = int(matrix[:, c].sum())
        union = int(matrix[c].sum()) + predicted - tp
        precision[reference_utils.NAMES[c]] = tp / predicted if predicted else None
        iou[reference_utils.NAMES[c]] = tp / union if union else None
    return {
        "precision": precision,
        "iou": iou,
        "n": total,
        "accuracy": float(np.trace(matrix) / total) if total else None,
        "recall": {
            reference_utils.NAMES[c]: (
                float(matrix[c, c] / matrix[c].sum()) if matrix[c].sum() else None
            )
            for c in (2, 3)
        },
        "confusion_matrix": matrix.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "data-dir",
        "checkpoint",
        "previous-evaluation",
        "reference",
        "output-dir",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    reference_utils.require(torch.cuda.is_available(), "Submit GPU job")
    reference_utils.require(not args.output_dir.exists(), "Output already exists")
    for protected in (
        args.data_dir,
        args.checkpoint.parent,
        args.previous_evaluation,
        args.reference.parent,
    ):
        output, protected = args.output_dir.resolve(), protected.resolve()
        reference_utils.require(
            output != protected
            and protected not in output.parents
            and output not in protected.parents,
            "Output overlaps input",
        )
    metadata = json.loads((args.data_dir / "metadata.json").read_text())
    previous = json.loads((args.previous_evaluation / "metadata.json").read_text())
    checkpoint_hash = reference_utils.digest(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    reference_utils.require(
        checkpoint["config"]["experiment"] == "rgb_normalized_search_v1"
        and checkpoint["config"]["checkpoint_selection"] == "lowest validation loss; ranking selected checkpoints by impervious IoU",
        "Wrong model",
    )
    reference_utils.require(
        checkpoint["metadata"] == metadata
        and Path(checkpoint["config"]["data_dir"]).resolve() == args.data_dir.resolve(),
        "Model/data mismatch",
    )
    reference_utils.require(
        checkpoint["config"]["attribute_scaling"] == ATTRIBUTE_SCALING,
        "Normalization differs from training",
    )
    hashes = json.loads((args.checkpoint.parent / "source_hashes.json").read_text())
    import train_pointnet_rgb_normalized_search_v1 as training_source

    reference_utils.require(
        reference_utils.digest(Path(training_source.__file__))
        == hashes["train_pointnet_rgb_normalized_search_v1_source.py"],
        "Training transform source changed",
    )
    reference_utils.require(
        reference_utils.digest(
            reference_utils.REPO / "src/PointnetPP/pointnet2_aerial_optimized.py"
        )
        == hashes["pointnet2_aerial_optimized_source.py"],
        "Model source changed",
    )
    reference_utils.require(
        reference_utils.digest(args.reference) == previous["reference_sha256"],
        "Manual reference changed",
    )
    csv_path = args.previous_evaluation / "comparison_points.csv"
    rows = reference_utils.read_rows(csv_path)
    reference_utils.require(
        len(rows) == 12 * 16384,
        "Previous point count differs",
    )
    selected = previous["selected_tiles"]
    reference_utils.require(
        len(selected) == 12 and all(t["split"] in ("train", "val") for t in selected),
        "Unexpected selected areas",
    )
    by_area = {str(tile["gebiet_id"]): tile for tile in selected}
    row_groups = {area: [] for area in by_area}
    for row in rows:
        row_groups[row["gebiet_id"]].append(row)
    model = PointNet2AerialSSG(
        num_classes=5,
        input_channels=7,
        use_xyz=True,
        dropout=checkpoint["config"]["dropout"],
    ).cuda()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    print(f"Search checkpoint: {args.checkpoint}; epoch={checkpoint['epoch']}; config={checkpoint['config']}", flush=True)
    transform = ScaleLidarAttributes()
    matrices = {}
    arrays = {}
    for area_id, tile in by_area.items():
        split = tile["split"]
        if split not in arrays:
            manifest = reference_utils.read_rows(args.data_dir / f"{split}_tiles.csv")
            arrays[split] = (
                np.load(
                    args.data_dir / f"{split}_features.npy",
                    mmap_mode="r",
                    allow_pickle=False,
                ),
                np.load(
                    args.data_dir / f"{split}_labels.npy",
                    mmap_mode="r",
                    allow_pickle=False,
                ),
                manifest,
            )
        features, labels, manifest = arrays[split]
        index = int(tile["array_index"])
        entry = manifest[index]
        reference_utils.require(
            int(entry["array_index"]) == index
            and float(entry["xmin"]) == float(tile["xmin"])
            and float(entry["ymin"]) == float(tile["ymin"]),
            "Tile manifest mismatch",
        )
        area_rows = row_groups[area_id]
        reference_utils.require(
            len(area_rows) == 16384
            and [int(r["sample_point_index"]) for r in area_rows] == list(range(16384)),
            "Previous entry order differs",
        )
        for point_index, row in enumerate(area_rows):
            reference_utils.require(
                row["split"] == split
                and row["automatic_class"]
                == reference_utils.NAMES[int(labels[index, point_index])],
                "Point labels/split differ",
            )
            reference_utils.require(
                abs(
                    float(row["x_lv95"])
                    - (float(tile["xmin"]) + float(features[index, point_index, 0]))
                )
                < 1e-6
                and abs(
                    float(row["y_lv95"])
                    - (float(tile["ymin"]) + float(features[index, point_index, 1]))
                )
                < 1e-6,
                "Point coordinates differ",
            )
        points = torch.from_numpy(features[index].copy())
        points, _ = transform(points, None)
        with torch.no_grad():
            logits = model(points.unsqueeze(0).cuda())
            reference_utils.require(
                bool(torch.isfinite(logits).all()), "Invalid logits"
            )
            predictions = logits.argmax(1)[0].cpu().numpy()
        for point_index, row in enumerate(area_rows):
            row["search_predicted_class"] = reference_utils.NAMES[
                int(predictions[point_index])
            ]
            if row["included"] != "1":
                continue
            truth = reference_utils.NAMES.index(row["manual_class"])
            reference_utils.require(truth in (2, 3), "Unexpected manual class")
            for group in ("all", split, "gebiet_" + area_id):
                for method, column in [
                    ("automatic_labels", "automatic_class"),
                    ("baseline", "baseline_predicted_class"),
                    ("rgb", "rgb_predicted_class"),
                    ("rgb_normalized", "normalized_predicted_class"),
                    ("rgb_search", "search_predicted_class"),
                ]:
                    matrix = matrices.setdefault(
                        (group, method), np.zeros((5, 5), np.int64)
                    )
                    matrix[truth, reference_utils.NAMES.index(row[column])] += 1
        print(f"Gebiet {area_id}: {split}, normalized predictions complete", flush=True)
    reference_utils.require(
        int(matrices["all", "rgb_normalized"].sum()) == 128103,
        "Included entries differ",
    )
    old_results = json.loads((args.previous_evaluation / "results.json").read_text())
    for group in ("all", "train", "val"):
        for method in ("automatic_labels", "baseline", "rgb", "rgb_normalized"):
            reference_utils.require(
                matrices[group, method].tolist()
                == old_results[group][method]["confusion_matrix"],
                "Prior comparison results differ",
            )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results = {}
    metric_rows = []
    for (group, method), matrix in matrices.items():
        result = summarize(matrix)
        results.setdefault(group, {})[method] = result
        metric_rows.append(
            dict(
                group=group,
                method=method,
                n=result["n"],
                accuracy=result["accuracy"],
                recall_low_vegetation=result["recall"]["low_vegetation"],
                recall_impervious=result["recall"]["impervious"],
                precision_impervious=result["precision"]["impervious"],
                iou_impervious=result["iou"]["impervious"],
            )
        )
    with (args.output_dir / "comparison_points.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=2))
    (args.output_dir / "metadata.json").write_text(
        json.dumps(
            dict(
                complete=True,
                checkpoint_epoch=int(checkpoint["epoch"]),
                checkpoint_sha256=checkpoint_hash,
                checkpoint_config=checkpoint["config"],
                attribute_scaling=ATTRIBUTE_SCALING,
                previous_evaluation=str(args.previous_evaluation),
                previous_points_sha256=reference_utils.digest(csv_path),
                reference_sha256=previous["reference_sha256"],
                classes=reference_utils.NAMES,
                selected_tiles=selected,
                limitations=__doc__,
                arguments={k: str(v) for k, v in vars(args).items()},
            ),
            indent=2,
        )
    )
    for source, name in [
        (Path(__file__), "evaluation_source.py"),
        (Path(training_source.__file__), "training_transform_source.py"),
        (Path(reference_utils.__file__), "reference_helper_source.py"),
    ]:
        shutil.copyfile(source, args.output_dir / name)
    reference_utils.require(
        reference_utils.digest(args.checkpoint) == checkpoint_hash, "Checkpoint changed"
    )
    def pct(value):
        return "NA" if value is None else f"{value:.2%}"

    for group in ("train", "val"):
        for method in ("rgb", "rgb_normalized", "rgb_search"):
            result = results[group][method]
            print(
                f"{group} / {method}: n={result['n']}, agreement={result['accuracy']:.2%}; low vegetation recall={result['recall']['low_vegetation']:.2%}; impervious recall={result['recall']['impervious']:.2%}; impervious precision={pct(result['precision']['impervious'])}; impervious IoU={pct(result['iou']['impervious'])}",
                flush=True,
            )
    print(
        "MANUAL RGB SEARCH EVALUATION COMPLETED; development comparison, not independent test accuracy.",
        flush=True,
    )
    print(args.output_dir, flush=True)


if __name__ == "__main__":
    main()
