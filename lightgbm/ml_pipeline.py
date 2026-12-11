"""Standalone machine-learning pipeline for Vision Pro gesture classification.

Pipeline:
CSV files -> filtering -> gesture grouping -> interpolation -> head-relative
coordinates -> feature extraction -> subject-level LOSO evaluation -> final model
training and export.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier


GROUP_COLUMNS = [
    "subject_id",
    "session_id",
    "sign_label",
    "attempt_id",
    "window_id",
]
HEAD_POSITION_COLUMNS = ["head_x", "head_y", "head_z"]
HEAD_QUATERNION_COLUMNS = ["head_qx", "head_qy", "head_qz", "head_qw"]
META_COLUMNS = [
    "subject_id",
    "session_id",
    "sign_label",
    "gesture_id",
    "n_frames",
]


def coordinate_columns(frame: pd.DataFrame) -> list[str]:
    """Return bilateral hand coordinate columns in their original x/y/z order."""
    columns = [
        column
        for column in frame.columns
        if column.startswith(("L_", "R_")) and column.endswith(("_x", "_y", "_z"))
    ]
    if not columns or len(columns) % 3:
        raise ValueError("Hand coordinate columns were not found in x/y/z triplets.")

    for index in range(0, len(columns), 3):
        triplet = columns[index : index + 3]
        prefixes = [name.rsplit("_", 1)[0] for name in triplet]
        suffixes = [name.rsplit("_", 1)[1] for name in triplet]
        if len(set(prefixes)) != 1 or suffixes != ["x", "y", "z"]:
            raise ValueError(f"Invalid coordinate triplet: {triplet}")
    return columns


def load_frames(data_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load CSVs and keep only non-warm-up frames marked for use."""
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    required = set(GROUP_COLUMNS + ["frame_index"])
    usable_frames: list[pd.DataFrame] = []
    skipped_files: list[str] = []

    for csv_path in csv_files:
        frame = pd.read_csv(csv_path, low_memory=False)
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{csv_path.name} is missing columns: {missing}")

        if "is_warmup" in frame.columns:
            frame = frame.loc[frame["is_warmup"] == 0]
        if "kept" in frame.columns:
            frame = frame.loc[frame["kept"] == 1]

        if frame.empty:
            skipped_files.append(csv_path.name)
            continue

        frame = frame.copy()
        frame["source_file"] = csv_path.name
        usable_frames.append(frame)

    if not usable_frames:
        raise ValueError("No eligible frames remained after filtering.")

    combined = pd.concat(usable_frames, ignore_index=True)
    combined["gesture_id"] = combined[GROUP_COLUMNS].astype(str).agg("|".join, axis=1)
    return combined, skipped_files


def quaternion_rotation_matrices(
    quaternions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert x/y/z/w quaternions to head-to-world rotation matrices."""
    quaternions = quaternions.astype(float, copy=True)
    norms = np.linalg.norm(quaternions, axis=1)
    valid = np.isfinite(quaternions).all(axis=1) & (norms > 1e-12)
    quaternions[valid] /= norms[valid, None]

    x, y, z, w = quaternions.T
    matrices = np.empty((len(quaternions), 3, 3), dtype=float)
    matrices[:, 0, 0] = 1 - 2 * (y * y + z * z)
    matrices[:, 0, 1] = 2 * (x * y - z * w)
    matrices[:, 0, 2] = 2 * (x * z + y * w)
    matrices[:, 1, 0] = 2 * (x * y + z * w)
    matrices[:, 1, 1] = 1 - 2 * (x * x + z * z)
    matrices[:, 1, 2] = 2 * (y * z - x * w)
    matrices[:, 2, 0] = 2 * (x * z - y * w)
    matrices[:, 2, 1] = 2 * (y * z + x * w)
    matrices[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return matrices, valid


def transform_to_head_coordinates(
    frame: pd.DataFrame,
    coordinates: list[str],
) -> pd.DataFrame:
    """Express world-space hand positions relative to the head pose."""
    required = HEAD_POSITION_COLUMNS + HEAD_QUATERNION_COLUMNS
    if not all(column in frame.columns for column in required):
        raise ValueError("Head position or quaternion columns are missing.")

    result = frame.copy()
    hand_points = result[coordinates].to_numpy(dtype=float).reshape(len(result), -1, 3)
    head_position = result[HEAD_POSITION_COLUMNS].to_numpy(dtype=float)
    head_quaternion = result[HEAD_QUATERNION_COLUMNS].to_numpy(dtype=float)
    rotation, valid_quaternion = quaternion_rotation_matrices(head_quaternion)
    valid = valid_quaternion & np.isfinite(head_position).all(axis=1)

    if not valid.all():
        raise ValueError(f"{int((~valid).sum())} frames have an invalid head pose.")

    relative = hand_points - head_position[:, None, :]
    head_space = np.einsum("npi,nij->npj", relative, rotation)
    result.loc[:, coordinates] = head_space.reshape(len(result), -1)
    return result


def preprocess_frames(
    frame: pd.DataFrame,
    coordinates: list[str],
) -> pd.DataFrame:
    """Sort, interpolate, and transform every gesture independently."""
    frame = frame.copy()
    frame.loc[:, coordinates] = frame[coordinates].replace([np.inf, -np.inf], np.nan)
    processed: list[pd.DataFrame] = []

    for _, gesture in frame.groupby("gesture_id", sort=False):
        gesture = gesture.sort_values("frame_index").copy()
        gesture.loc[:, coordinates] = gesture[coordinates].interpolate(
            method="linear",
            axis=0,
            limit_direction="both",
        )
        gesture = transform_to_head_coordinates(gesture, coordinates)
        processed.append(gesture)

    return pd.concat(processed, ignore_index=True)


def safe_stat(values: np.ndarray, operation: str) -> np.ndarray:
    """Apply a column-wise statistic while preserving all-missing columns."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        operations = {
            "mean": np.nanmean,
            "std": np.nanstd,
            "min": np.nanmin,
            "max": np.nanmax,
        }
        return operations[operation](values, axis=0)


def sequence_statistics(values: np.ndarray) -> dict[str, np.ndarray]:
    """Calculate basic and motion statistics for a multivariate sequence."""
    differences = np.diff(values, axis=0)
    minimum = safe_stat(values, "min")
    maximum = safe_stat(values, "max")

    if len(differences):
        diff_mean = safe_stat(differences, "mean")
        diff_std = safe_stat(differences, "std")
        diff_abs_mean = safe_stat(np.abs(differences), "mean")
        movement_sum = np.nansum(np.abs(differences), axis=0)
    else:
        empty = np.full(values.shape[1], np.nan)
        diff_mean = diff_std = diff_abs_mean = movement_sum = empty

    return {
        "mean": safe_stat(values, "mean"),
        "std": safe_stat(values, "std"),
        "min": minimum,
        "max": maximum,
        "range": maximum - minimum,
        "start": values[0],
        "end": values[-1],
        "delta": values[-1] - values[0],
        "diff_mean": diff_mean,
        "diff_std": diff_std,
        "diff_abs_mean": diff_abs_mean,
        "movement_sum": movement_sum,
    }


def derived_distances(gesture: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Return wrist-to-wrist and head-to-wrist distance sequences."""
    left_columns = ["L_wrist_x", "L_wrist_y", "L_wrist_z"]
    right_columns = ["R_wrist_x", "R_wrist_y", "R_wrist_z"]
    if not all(column in gesture.columns for column in left_columns + right_columns):
        return np.empty((len(gesture), 0)), []

    left = gesture[left_columns].to_numpy(dtype=float)
    right = gesture[right_columns].to_numpy(dtype=float)
    values = np.column_stack(
        [
            np.linalg.norm(left - right, axis=1),
            np.linalg.norm(left, axis=1),
            np.linalg.norm(right, axis=1),
        ]
    )
    names = [
        "distance_wrist_to_wrist",
        "distance_head_to_left_wrist",
        "distance_head_to_right_wrist",
    ]
    return values, names


def extract_features(
    frame: pd.DataFrame,
    coordinates: list[str],
) -> dict[str, pd.DataFrame]:
    """Create one basic and one motion feature row per gesture."""
    basic_rows: list[dict[str, Any]] = []
    motion_rows: list[dict[str, Any]] = []

    for gesture_id, gesture in frame.groupby("gesture_id", sort=False):
        labels = gesture["sign_label"].astype(str).unique()
        if len(labels) != 1:
            raise ValueError(f"Gesture {gesture_id} contains multiple labels.")

        metadata = {
            "subject_id": str(gesture["subject_id"].iloc[0]),
            "session_id": str(gesture["session_id"].iloc[0]),
            "sign_label": labels[0],
            "gesture_id": gesture_id,
            "n_frames": len(gesture),
        }
        trajectory = gesture[coordinates].to_numpy(dtype=float)
        statistics = sequence_statistics(trajectory)
        basic = dict(metadata)
        motion = dict(metadata)

        for statistic in ("mean", "std"):
            for name, value in zip(coordinates, statistics[statistic], strict=True):
                basic[f"{name}__{statistic}"] = value
                motion[f"{name}__{statistic}"] = value

        for statistic in (
            "min",
            "max",
            "range",
            "start",
            "end",
            "delta",
            "diff_mean",
            "diff_std",
            "diff_abs_mean",
            "movement_sum",
        ):
            for name, value in zip(coordinates, statistics[statistic], strict=True):
                motion[f"{name}__{statistic}"] = value

        distances, distance_names = derived_distances(gesture)
        if distance_names:
            distance_statistics = sequence_statistics(distances)
            for statistic, values in distance_statistics.items():
                for name, value in zip(distance_names, values, strict=True):
                    motion[f"{name}__{statistic}"] = value

        basic_rows.append(basic)
        motion_rows.append(motion)

    return {
        "basic": pd.DataFrame(basic_rows),
        "motion": pd.DataFrame(motion_rows),
    }


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column not in META_COLUMNS]


def model_parameters(random_state: int, n_classes: int) -> dict[str, dict[str, Any]]:
    """Return fixed model settings used for the four-way comparison."""
    return {
        "xgboost": {
            "objective": "multi:softprob",
            "num_class": n_classes,
            "n_estimators": 180,
            "max_depth": 4,
            "learning_rate": 0.04,
            "subsample": 0.85,
            "colsample_bytree": 0.75,
            "min_child_weight": 3,
            "reg_lambda": 2.0,
            "random_state": random_state,
            "eval_metric": "mlogloss",
            "n_jobs": 4,
        },
        "lightgbm": {
            "objective": "multiclass",
            "num_class": n_classes,
            "n_estimators": 180,
            "learning_rate": 0.04,
            "num_leaves": 15,
            "max_depth": 5,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "min_child_samples": 15,
            "reg_lambda": 1.0,
            "random_state": random_state,
            "verbosity": -1,
            "n_jobs": 4,
        },
    }


def build_estimator(model_name: str, parameters: dict[str, Any]) -> Pipeline:
    """Keep fold-local median imputation and classification in one estimator."""
    classifier = (
        XGBClassifier(**parameters)
        if model_name == "xgboost"
        else LGBMClassifier(**parameters)
    )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("classifier", classifier),
        ]
    )


def evaluate_loso(
    model_name: str,
    feature_set: str,
    features: pd.DataFrame,
    encoder: LabelEncoder,
    parameters: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate one model/feature combination with subject-level LOSO."""
    columns = feature_columns(features)
    x = features[columns]
    y = encoder.transform(features["sign_label"].astype(str))
    groups = features["subject_id"].astype(str).to_numpy()
    splitter = LeaveOneGroupOut()
    oof_predictions = np.empty(len(features), dtype=int)
    fold_rows: list[dict[str, Any]] = []

    for fold, (train_index, test_index) in enumerate(
        splitter.split(x, y, groups),
        start=1,
    ):
        train_subjects = set(groups[train_index])
        test_subjects = set(groups[test_index])
        train_gestures = set(features.iloc[train_index]["gesture_id"])
        test_gestures = set(features.iloc[test_index]["gesture_id"])
        if train_subjects & test_subjects or train_gestures & test_gestures:
            raise AssertionError("LOSO leakage detected.")

        estimator = build_estimator(model_name, parameters)
        estimator.fit(x.iloc[train_index], y[train_index])
        predicted = estimator.predict(x.iloc[test_index]).astype(int)
        oof_predictions[test_index] = predicted

        fold_rows.append(
            {
                "model": model_name,
                "feature_set": feature_set,
                "fold": fold,
                "test_subject": next(iter(test_subjects)),
                "n_train": len(train_index),
                "n_test": len(test_index),
                "accuracy": accuracy_score(y[test_index], predicted),
                "macro_f1": f1_score(
                    y[test_index],
                    predicted,
                    average="macro",
                    zero_division=0,
                ),
            }
        )

    summary = {
        "model": model_name,
        "feature_set": feature_set,
        "accuracy": accuracy_score(y, oof_predictions),
        "macro_precision": precision_score(
            y,
            oof_predictions,
            average="macro",
            zero_division=0,
        ),
        "macro_recall": recall_score(
            y,
            oof_predictions,
            average="macro",
            zero_division=0,
        ),
        "macro_f1": f1_score(
            y,
            oof_predictions,
            average="macro",
            zero_division=0,
        ),
    }
    prediction_rows = [
        {
            "model": model_name,
            "feature_set": feature_set,
            "gesture_id": features.iloc[index]["gesture_id"],
            "subject_id": features.iloc[index]["subject_id"],
            "true_label": encoder.inverse_transform([y[index]])[0],
            "predicted_label": encoder.inverse_transform([oof_predictions[index]])[0],
        }
        for index in range(len(features))
    ]
    return summary, fold_rows, prediction_rows


def run_pipeline(
    data_dir: Path,
    output_dir: Path,
    random_state: int = 42,
) -> pd.DataFrame:
    """Run preprocessing, LOSO model comparison, and final model training."""
    output_dir.mkdir(parents=True, exist_ok=True)
    frames, skipped_files = load_frames(data_dir)
    coordinates = coordinate_columns(frames)
    prepared = preprocess_frames(frames, coordinates)
    feature_sets = extract_features(prepared, coordinates)

    encoder = LabelEncoder().fit(feature_sets["basic"]["sign_label"].astype(str))
    parameter_sets = model_parameters(random_state, len(encoder.classes_))
    summaries: list[dict[str, Any]] = []
    all_fold_rows: list[dict[str, Any]] = []
    all_prediction_rows: list[dict[str, Any]] = []

    for model_name in ("xgboost", "lightgbm"):
        for feature_set in ("basic", "motion"):
            summary, folds, predictions = evaluate_loso(
                model_name,
                feature_set,
                feature_sets[feature_set],
                encoder,
                parameter_sets[model_name],
            )
            summaries.append(summary)
            all_fold_rows.extend(folds)
            all_prediction_rows.extend(predictions)

    comparison = (
        pd.DataFrame(summaries)
        .sort_values(["macro_f1", "accuracy"], ascending=False)
        .reset_index(drop=True)
    )
    fold_metrics = pd.DataFrame(all_fold_rows)
    predictions = pd.DataFrame(all_prediction_rows)
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)
    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    predictions.to_csv(output_dir / "oof_predictions.csv", index=False)

    best = comparison.iloc[0]
    best_feature_set = str(best["feature_set"])
    best_model_name = str(best["model"])
    best_features = feature_sets[best_feature_set]
    best_columns = feature_columns(best_features)
    final_estimator = build_estimator(
        best_model_name,
        parameter_sets[best_model_name],
    )
    final_estimator.fit(
        best_features[best_columns],
        encoder.transform(best_features["sign_label"].astype(str)),
    )

    model_bundle = {
        "model": final_estimator,
        "label_encoder": encoder,
        "feature_columns": best_columns,
        "feature_set": best_feature_set,
        "model_name": best_model_name,
    }
    joblib.dump(model_bundle, output_dir / "best_model.joblib")

    best_predictions = predictions.loc[
        (predictions["model"] == best_model_name)
        & (predictions["feature_set"] == best_feature_set)
    ]
    matrix = confusion_matrix(
        best_predictions["true_label"],
        best_predictions["predicted_label"],
        labels=encoder.classes_,
    )
    pd.DataFrame(
        matrix,
        index=encoder.classes_,
        columns=encoder.classes_,
    ).to_csv(output_dir / "best_confusion_matrix.csv")

    print(f"Eligible frames: {len(prepared):,}")
    print(f"Gestures: {len(best_features):,}")
    print(f"Subjects: {best_features['subject_id'].nunique()}")
    print(f"Skipped CSVs: {skipped_files or 'none'}")
    print("\nLOSO model comparison:")
    print(comparison.to_string(index=False))
    print(f"\nSaved outputs to: {output_dir.resolve()}")
    return comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Vision Pro gesture-classification pipeline."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "ml_output",
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run_pipeline(
        data_dir=arguments.data_dir,
        output_dir=arguments.output_dir,
        random_state=arguments.random_state,
    )
