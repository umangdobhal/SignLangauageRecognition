//
//  LGBMPreprocessor.swift
//  SignLanguageRecorder
//
//  Turns a window of hand-tracking frames into the 324 "basic" features the
//  LightGBM Core ML model expects. Mirrors lightgbm/ml_pipeline.py:
//  head-relative coords -> linear interpolation over time -> per-coordinate
//  mean and std over the window. Coordinates never tracked in the window are
//  NaN after aggregation and are filled with the training median (as the
//  Python pipeline's SimpleImputer(strategy="median") did before LightGBM).
//
//  Reuses SignPreprocessor's head-frame coordinate layout and column
//  interpolation so both models see coordinates in the same order; only the
//  aggregation and imputation differ. Computation and output are in Double, to
//  match the Core ML model's double-typed input.
//

import Foundation
import simd

nonisolated struct LGBMPreprocessor {
    /// 324 training medians: [162 coordinate-mean medians, 162 coordinate-std
    /// medians], in the same order the feature vector is emitted.
    let medians: [Double]

    static let coordCount = SignPreprocessor.coordCount   // 162
    static let featureCount = 2 * coordCount              // 324: means then stds

    /// Flat feature vector of length 324, ready to copy into an MLMultiArray of
    /// shape (324): index c is coordinate c's mean, index 162 + c its std.
    func features(from frames: [HandFrame]) -> [Double] {
        let n = frames.count

        // 1. Head-frame coords per frame (nil where untracked / no head pose).
        var coords: [[Double?]] = frames.map { Self.headFrameCoords($0) }

        // 2. Interpolate each coordinate column across time (same as training).
        for c in 0..<Self.coordCount {
            let filled = SignPreprocessor.interpolateColumn((0..<n).map { coords[$0][c] })
            for f in 0..<n { coords[f][c] = filled[f] }
        }

        // 3. Per-coordinate NaN-aware mean and population std (np.nanmean /
        //    np.nanstd, ddof=0). After interpolation a column is either fully
        //    valid or fully nil; a fully-nil column falls back to the median.
        var out = [Double](repeating: 0, count: Self.featureCount)
        for c in 0..<Self.coordCount {
            var values = [Double]()
            values.reserveCapacity(n)
            for f in 0..<n {
                if let v = coords[f][c], v.isFinite { values.append(v) }
            }

            let meanIndex = c
            let stdIndex = Self.coordCount + c

            if values.isEmpty {
                out[meanIndex] = medians[meanIndex]
                out[stdIndex] = medians[stdIndex]
                continue
            }

            let mean = values.reduce(0, +) / Double(values.count)
            let variance = values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) }
                / Double(values.count)
            out[meanIndex] = mean
            out[stdIndex] = variance.squareRoot()
        }
        return out
    }

    /// World joints expressed in the head frame, in SignPreprocessor's column
    /// order (left joints then right joints). Untracked hands / missing head
    /// stay nil so interpolation can fill them.
    private static func headFrameCoords(_ frame: HandFrame) -> [Double?] {
        var out = [Double?](repeating: nil, count: coordCount)
        guard let headPos = frame.headPosition, let headQuat = frame.headOrientation
        else { return out }

        let inverse = headQuat.normalized.inverse

        func fill(_ hand: [SIMD3<Double>]?, offset: Int) {
            guard let hand else { return }
            for (joint, point) in hand.enumerated() {
                let v = inverse.act(point - headPos)
                out[offset + joint * 3 + 0] = v.x
                out[offset + joint * 3 + 1] = v.y
                out[offset + joint * 3 + 2] = v.z
            }
        }
        fill(frame.left, offset: 0)
        fill(frame.right, offset: SignPreprocessor.jointsPerHand * 3)
        return out
    }
}
