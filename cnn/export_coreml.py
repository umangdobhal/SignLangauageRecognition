"""Convert the pickled TemporalCNN to a Core ML .mlpackage for on-device use.

Phase 1 of the Vision Pro real-time deployment. Produces three artifacts next to
the input pickle:

  SignCNN.mlpackage    - the Core ML classifier (input: normalized 90x164 window)
  sign_cnn_norm.json   - coord mean/std + class order + layout, applied in Swift
  sign_cnn_golden.json - one real window (raw frames, normalized input, probs) for
                        Swift preprocessing/inference parity tests

Normalization is intentionally NOT baked into the Core ML graph: Python zeroes
untracked (NaN) joints *after* standardizing, so Swift must own that step. The
exported model therefore expects an already-normalized (1, 90, 164) float array.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lstm_cnn import (  # noqa: E402
    HEAD_POS,
    HEAD_QUAT,
    SIGNS,
    TARGET_FRAMES,
    TemporalCNN,
    fix_length,
    interpolate_coordinates,
    to_head_frame,
)

ROOT = Path(__file__).resolve().parents[1]


class ClassifierWrapper(nn.Module):
    """TemporalCNN with a softmax head so Core ML emits class probabilities.

    Input is the fully-normalized window (N, T, 164); output is (N, 6) probs.
    """

    def __init__(self, model: TemporalCNN) -> None:
        super().__init__()
        self.model = model

    def forward(self, window: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(window), dim=1)


def load_model(pkl_path: Path) -> tuple[ClassifierWrapper, dict]:
    with open(pkl_path, "rb") as handle:
        payload = __import__("pickle").load(handle)
    model = TemporalCNN(payload["input_features"], payload["num_classes"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return ClassifierWrapper(model).eval(), payload


def normalize(coords: np.ndarray, tracking: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Reproduce normalize_fold at inference: standardize coords, zero NaNs, append masks."""
    scaled = (coords - mean) / std
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
    return np.concatenate([scaled, tracking.astype(np.float64)], axis=1).astype(np.float32)


def first_window(data_dir: Path) -> dict:
    """Read one kept, non-warm-up window straight from a CSV, keeping raw frames."""
    import pandas as pd

    path = sorted(data_dir.glob("*.csv"))[1]  # S02: a cleanly separable subject
    frame = pd.read_csv(path)
    coord_cols = [
        name for name in frame.columns
        if (name.startswith("L_") or name.startswith("R_")) and name.endswith(("_x", "_y", "_z"))
    ]
    kept = frame[(frame["is_warmup"] == 0) & (frame["kept"] == 1)]
    (subject, session, window), group = next(iter(kept.groupby(["subject_id", "session_id", "window_id"], sort=True)))
    group = group.sort_values("frame_index")

    joints = group[coord_cols].to_numpy(dtype=np.float64)
    head_pos = group[HEAD_POS].to_numpy(dtype=np.float64)
    head_quat = group[HEAD_QUAT].to_numpy(dtype=np.float64)
    tracking = group[["left_hand_tracked", "right_hand_tracked"]].to_numpy(dtype=np.float64)

    coords = interpolate_coordinates(to_head_frame(joints, head_pos, head_quat))
    coords = fix_length(coords, TARGET_FRAMES)
    tracking_fixed = fix_length(tracking, TARGET_FRAMES, pad_value=np.zeros(2))

    return {
        "source": f"{subject}/{session}/{window} in {path.name}",
        "label": str(group["sign_label"].iloc[0]),
        "coord_cols": coord_cols,
        "raw_joints": joints,          # (N, 162) world-space, NaN where untracked
        "raw_head_pos": head_pos,      # (N, 3)
        "raw_head_quat": head_quat,    # (N, 4) x,y,z,w
        "raw_tracking": tracking,      # (N, 2)
        "coords_headframe": coords,    # (90, 162) unnormalized head-frame coords
        "tracking_fixed": tracking_fixed,  # (90, 2)
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", type=Path, default=ROOT / "results" / "cnn" / "sign_cnn.pkl")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "Data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "cnn")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    wrapper, payload = load_model(args.pkl)
    mean = np.asarray(payload["coord_mean"], dtype=np.float64).reshape(1, -1)  # (1, 162)
    std = np.asarray(payload["coord_std"], dtype=np.float64).reshape(1, -1)

    # Step 1 verify: deterministic logits on a fixed random window.
    torch.manual_seed(0)
    probe = torch.randn(1, TARGET_FRAMES, payload["input_features"])
    with torch.no_grad():
        p1 = wrapper(probe)
        p2 = wrapper(probe)
    assert torch.allclose(p1, p2), "wrapper is non-deterministic"
    print(f"[1] model rebuilt: {payload['input_features']} features, {payload['num_classes']} classes, softmax OK")

    # Step 3: trace + convert.
    import coremltools as ct

    traced = torch.jit.trace(wrapper, probe)
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="window", shape=(1, TARGET_FRAMES, payload["input_features"]), dtype=np.float32)],
        classifier_config=ct.ClassifierConfig(class_labels=list(SIGNS)),
        minimum_deployment_target=ct.target.iOS17,
        compute_units=ct.ComputeUnit.ALL,
    )
    mlmodel.short_description = "TemporalCNN sign-language classifier (90x164 normalized window)."
    mlpackage = args.out_dir / "SignCNN.mlpackage"
    mlmodel.save(str(mlpackage))
    print(f"[3] saved {mlpackage}")

    # Step 3 verify: Core ML argmax matches PyTorch on random windows.
    predict_key = mlmodel.get_spec().description.predictedProbabilitiesName or "classLabel_probs"
    mism = 0
    for seed in range(10):
        torch.manual_seed(100 + seed)
        w = torch.randn(1, TARGET_FRAMES, payload["input_features"])
        with torch.no_grad():
            torch_probs = wrapper(w)[0].numpy()
        cm = mlmodel.predict({"window": w.numpy()})
        cm_probs = np.array([cm[predict_key][s] for s in SIGNS])
        if int(torch_probs.argmax()) != int(cm_probs.argmax()):
            mism += 1
        max_delta = float(np.max(np.abs(torch_probs - cm_probs)))
    print(f"[3] parity over 10 random windows: argmax mismatches={mism}, last max prob delta={max_delta:.2e}")
    assert mism == 0, "Core ML and PyTorch disagree on argmax"

    # Step 2/4: export normalization sidecar for Swift.
    norm = {
        "classes": list(SIGNS),
        "target_frames": TARGET_FRAMES,
        "input_features": int(payload["input_features"]),
        "coord_features": int(mean.shape[1]),
        "feature_layout": payload["feature_layout"],
        "preprocessing": payload["preprocessing"],
        "coord_mean": mean.reshape(-1).tolist(),
        "coord_std": std.reshape(-1).tolist(),
        "coreml_input_name": "window",
        "note": "Swift applies (coord-mean)/std, zeroes NaN/untracked, appends 2 masks -> feed to Core ML.",
    }
    (args.out_dir / "sign_cnn_norm.json").write_text(json.dumps(norm, indent=2) + "\n")
    print(f"[2] saved {args.out_dir / 'sign_cnn_norm.json'}")

    # Step 4: golden window for Swift parity tests.
    win = first_window(args.data_dir)
    coreml_input = normalize(win["coords_headframe"], win["tracking_fixed"], mean, std)  # (90,164)
    with torch.no_grad():
        golden_probs = wrapper(torch.from_numpy(coreml_input[None]))[0].numpy()
    golden = {
        "source": win["source"],
        "true_label": win["label"],
        "predicted_label": SIGNS[int(golden_probs.argmax())],
        "n_raw_frames": int(win["raw_joints"].shape[0]),
        "coord_cols": win["coord_cols"],
        "raw_joints": np.nan_to_num(win["raw_joints"], nan=0.0).tolist(),
        "raw_joints_nan_mask": np.isnan(win["raw_joints"]).astype(int).tolist(),
        "raw_head_pos": win["raw_head_pos"].tolist(),
        "raw_head_quat": win["raw_head_quat"].tolist(),
        "raw_tracking": win["raw_tracking"].astype(int).tolist(),
        "coreml_input": coreml_input.tolist(),
        "probs": {s: float(p) for s, p in zip(SIGNS, golden_probs)},
    }
    (args.out_dir / "sign_cnn_golden.json").write_text(json.dumps(golden) + "\n")
    print(f"[4] saved {args.out_dir / 'sign_cnn_golden.json'} "
          f"(source {win['source']}, true={win['label']}, pred={golden['predicted_label']})")


if __name__ == "__main__":
    main()
