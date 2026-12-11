//
//  SignPreprocessor.swift
//  SignLanguageRecorder
//
//  Turns a window of hand-tracking frames into the exact (targetFrames x 164)
//  input the SignCNN Core ML model expects. This mirrors, byte-for-byte, the
//  Python preprocessing in cnn/lstm_cnn.py (to_head_frame -> interpolate ->
//  fix_length -> standardize -> append 2 tracking masks). Kept ARKit-free so it
//  is unit-testable; the recorder adapts FrameSample into HandFrame.
//
//  Computation is done in Double to match Python's float64 intermediates; only
//  the final feature vector is emitted as Float for the MLMultiArray.
//

import Foundation
import simd

/// One frame's raw inputs, world-space. A hand is `nil` when untracked.
/// `nonisolated` so it can be built off the main actor and cross into the
/// inference actor (the module defaults to MainActor isolation).
nonisolated struct HandFrame {
    var left: [SIMD3<Double>]?     // 27 joints in JointDefinitions order
    var right: [SIMD3<Double>]?    // 27 joints
    var headPosition: SIMD3<Double>?
    var headOrientation: simd_quatd?
}

nonisolated struct SignPreprocessor {
    let coordMean: [Double]        // 162
    let coordStd: [Double]         // 162
    let targetFrames: Int          // 90

    static let jointsPerHand = 27
    static let coordCount = 2 * jointsPerHand * 3   // 162
    static let featureCount = coordCount + 2        // 164

    /// Flat, frame-major feature buffer of length `targetFrames * 164`
    /// (index = frame * 164 + feature), ready to copy into an MLMultiArray
    /// of shape (1, targetFrames, 164).
    func window(from frames: [HandFrame]) -> [Float] {
        let n = frames.count

        // 1. Head-frame coords per frame: (n x 162), nil where untracked/no head.
        var coords: [[Double?]] = frames.map { headFrameCoords($0) }

        // 2. Interpolate each coordinate column across time (linear interior,
        //    nearest-value at the leading/trailing edges; all-nil stays nil).
        for c in 0..<Self.coordCount {
            let filled = Self.interpolateColumn((0..<n).map { coords[$0][c] })
            for f in 0..<n { coords[f][c] = filled[f] }
        }

        // 3. Tracking masks per frame (independent of coord NaNs).
        let masks: [(Double, Double)] = frames.map {
            (($0.left != nil) ? 1.0 : 0.0, ($0.right != nil) ? 1.0 : 0.0)
        }

        // 4. Fix length: truncate to first `targetFrames`, or pad coords with the
        //    last frame and masks with zeros.
        var out = [Float](repeating: 0, count: targetFrames * Self.featureCount)
        for f in 0..<targetFrames {
            let src = min(f, n - 1)                 // pad by repeating the last frame
            let coordRow = (f < n) ? coords[f] : coords[src]
            let mask = (f < n) ? masks[f] : (0.0, 0.0)   // pad masks with zeros

            let base = f * Self.featureCount
            // 5. Standardize coords; NaN / non-finite -> 0 (matches nan_to_num).
            for c in 0..<Self.coordCount {
                let raw = coordRow[c]
                var z = 0.0
                if let raw, coordStd[c] != 0 {
                    z = (raw - coordMean[c]) / coordStd[c]
                    if !z.isFinite { z = 0 }
                }
                out[base + c] = Float(z)
            }
            out[base + Self.coordCount] = Float(mask.0)
            out[base + Self.coordCount + 1] = Float(mask.1)
        }
        return out
    }

    // MARK: - Steps

    /// World joints expressed in the head frame: rotate (point - headPos) by the
    /// inverse head orientation. Untracked hands / missing head stay `nil` (NaN).
    private func headFrameCoords(_ frame: HandFrame) -> [Double?] {
        var out = [Double?](repeating: nil, count: Self.coordCount)
        guard let headPos = frame.headPosition, let headQuat = frame.headOrientation
        else { return out }

        let inverse = headQuat.normalized.inverse

        func fill(_ hand: [SIMD3<Double>]?, offset: Int) {
            guard let hand else { return }         // leave nil -> interpolated later
            for (joint, point) in hand.enumerated() {
                let v = inverse.act(point - headPos)
                out[offset + joint * 3 + 0] = v.x
                out[offset + joint * 3 + 1] = v.y
                out[offset + joint * 3 + 2] = v.z
            }
        }
        fill(frame.left, offset: 0)
        fill(frame.right, offset: Self.jointsPerHand * 3)   // right starts at 81
        return out
    }

    /// pandas `.interpolate(limit_direction="both")`: linear between valid
    /// samples, nearest-value fill before the first / after the last valid.
    static func interpolateColumn(_ values: [Double?]) -> [Double?] {
        let valid = values.indices.filter { values[$0] != nil }
        guard let first = valid.first, let last = valid.last else { return values }

        var out = values
        // Leading / trailing edges -> nearest valid value.
        for i in 0..<first { out[i] = values[first] }
        for i in (last + 1)..<values.count { out[i] = values[last] }
        // Interior gaps -> linear interpolation between bracketing valid samples.
        for k in 0..<(valid.count - 1) {
            let a = valid[k], b = valid[k + 1]
            if b == a + 1 { continue }
            let va = values[a]!, vb = values[b]!
            let span = Double(b - a)
            for i in (a + 1)..<b {
                let t = Double(i - a) / span
                out[i] = va + (vb - va) * t
            }
        }
        return out
    }
}
