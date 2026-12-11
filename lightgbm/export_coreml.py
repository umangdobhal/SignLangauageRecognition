"""Convert the LightGBM sign classifier to a Core ML tree ensemble.

Mirrors cnn/export_coreml.py in spirit: the Core ML graph does only the model,
and Swift owns preprocessing. Produces two artifacts in SignLanguageRecorder/:

  SignLGBM.mlpackage - Core ML classifier (input: 324 "basic" features,
                         output: classLabel / classLabel_probs over 6 signs)
  sign_lgbm_norm.json     - class order, coordinate layout, and the 324 median
                         values used for imputation (applied in Swift).

The saved best_model.joblib is a Pipeline(imputer=median, model=LGBMClassifier).
Median imputation is intentionally NOT baked into the Core ML graph: Swift fills
never-tracked coordinates with these medians before feeding the model, so the
tree ensemble only ever sees finite inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# sklearn LabelEncoder sorts labels; class index i -> CLASSES[i].
# Confirmed against best_confusion_matrix.csv (alphabetical header).
CLASSES = ["Hello", "Help", "No", "Rest", "ThankYou", "Yes"]


def build_tree_ensemble(booster_dump: dict, num_features: int):
    """Translate a LightGBM multiclass dump into a Core ML TreeEnsembleClassifier."""
    from coremltools.models import datatypes
    from coremltools.models.tree_ensemble import TreeEnsembleClassifier

    num_class = int(booster_dump["num_class"])
    trees = booster_dump["tree_info"]

    ensemble = TreeEnsembleClassifier(
        features=[("features", datatypes.Array(num_features))],
        class_labels=CLASSES,
        output_features="classLabel",
    )
    ensemble.set_default_prediction_value([0.0] * num_class)
    ensemble.set_post_evaluation_transform("Classification_SoftMax")

    for tree_id, tree in enumerate(trees):
        target_class = tree_id % num_class  # LightGBM round-major class ordering
        counter = {"id": 0}

        def add(node: dict) -> int:
            node_id = counter["id"]
            counter["id"] += 1
            if "leaf_value" in node:
                ensemble.add_leaf_node(
                    tree_id, node_id, {target_class: float(node["leaf_value"])}
                )
                return node_id
            # LightGBM internal node: feature <= threshold -> left_child.
            assert node["decision_type"] == "<=", node["decision_type"]
            true_id = add(node["left_child"])
            false_id = add(node["right_child"])
            ensemble.add_branch_node(
                tree_id,
                node_id,
                int(node["split_feature"]),
                float(node["threshold"]),
                "BranchOnValueLessThanEqual",
                true_id,
                false_id,
            )
            return node_id

        add(tree["tree_structure"])

    return ensemble


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=HERE / "best_model.joblib")
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "SignLanguageRecorder"
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import coremltools as ct

    pipeline = joblib.load(args.model)
    imputer = pipeline.named_steps["imputer"]
    clf = pipeline.named_steps["model"]
    medians = np.asarray(imputer.statistics_, dtype=np.float64)
    num_features = int(clf.n_features_in_)
    assert medians.shape[0] == num_features, (medians.shape, num_features)
    assert list(clf.classes_) == list(range(len(CLASSES))), clf.classes_

    dump = clf.booster_.dump_model()
    assert int(dump["num_class"]) == len(CLASSES), dump["num_class"]

    ensemble = build_tree_ensemble(dump, num_features)
    mlmodel = ct.models.MLModel(ensemble.spec)
    mlmodel.short_description = (
        "LightGBM sign-language classifier (324 basic features)."
    )
    mlpackage = args.out_dir / "SignLGBM.mlpackage"
    mlmodel.save(str(mlpackage))
    print(f"[1] saved {mlpackage}")

    # Parity: Core ML vs the LightGBM step on finite (already-imputed) inputs.
    predict_key = (
        mlmodel.get_spec().description.predictedProbabilitiesName
        or "classLabel_probs"
    )
    rng = np.random.default_rng(0)
    max_prob_delta = 0.0
    argmax_mismatch = 0
    for _ in range(50):
        x = rng.normal(size=num_features).astype(np.float64)
        ref = clf.predict_proba(x.reshape(1, -1))[0]
        out = mlmodel.predict({"features": x.astype(np.float32)})
        cm = np.array([out[predict_key][c] for c in CLASSES])
        max_prob_delta = max(max_prob_delta, float(np.max(np.abs(ref - cm))))
        argmax_mismatch += int(ref.argmax() != cm.argmax())
    print(
        f"[2] parity over 50 random inputs: argmax mismatches={argmax_mismatch}, "
        f"max prob delta={max_prob_delta:.2e}"
    )
    assert argmax_mismatch == 0, "Core ML and LightGBM disagree on argmax"
    assert max_prob_delta < 1e-4, "probability drift too large"

    norm = {
        "classes": CLASSES,
        "feature_set": "basic",
        "coord_features": num_features // 2,  # 162 coords; [means..., stds...]
        "feature_layout": "162 coordinate means, then 162 coordinate stds",
        "coreml_input_name": "features",
        "medians": medians.tolist(),
        "note": (
            "Swift computes per-coordinate mean/std over the window in the head "
            "frame; coordinates never tracked in the window are filled with the "
            "matching median before Core ML."
        ),
    }
    (args.out_dir / "sign_lgbm_norm.json").write_text(json.dumps(norm, indent=2) + "\n")
    print(f"[3] saved {args.out_dir / 'sign_lgbm_norm.json'}")


if __name__ == "__main__":
    main()
