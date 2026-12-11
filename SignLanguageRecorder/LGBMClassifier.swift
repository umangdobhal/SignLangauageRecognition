//
//  LGBMClassifier.swift
//  SignLanguageRecorder
//
//  Real-time recognition with the LightGBM Core ML model. Structured
//  like SignClassifier (the CNN) so both can run side by side on the same
//  frame stream, but it aggregates a rolling window into 324 "basic" features
//  instead of feeding a fixed-length sequence.
//
//  Display-only: the CNN's SignClassifier owns speech so the two models never talk
//  over each other. The recorder feeds frames via `ingest(_:)`; this never
//  touches the recording/CSV path.
//

import CoreML
import Foundation
import simd

/// Runs preprocessing + Core ML off the main actor (raw `MLModel`, so inference
/// genuinely leaves the MainActor). Only value types cross in/out.
private actor LGBMInferenceEngine {
    private let model: MLModel
    private let preprocessor: LGBMPreprocessor

    init(modelURL: URL, preprocessor: LGBMPreprocessor) throws {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .all
        self.model = try MLModel(contentsOf: modelURL, configuration: configuration)
        self.preprocessor = preprocessor
    }

    func infer(_ frames: [HandFrame]) -> (label: String, confidence: Double)? {
        let features = preprocessor.features(from: frames)   // [Double], 324
        guard let array = try? MLMultiArray(
            shape: [NSNumber(value: LGBMPreprocessor.featureCount)],
            dataType: .double
        ) else { return nil }

        features.withUnsafeBufferPointer { src in
            let dst = array.dataPointer.bindMemory(to: Double.self, capacity: features.count)
            dst.update(from: src.baseAddress!, count: features.count)
        }

        guard
            let input = try? MLDictionaryFeatureProvider(dictionary: ["features": array]),
            let output = try? model.prediction(from: input),
            let label = output.featureValue(for: "classLabel")?.stringValue
        else { return nil }

        let probabilities = output.featureValue(for: "classProbability")?.dictionaryValue
        let confidence = (probabilities?[label] as? NSNumber)?.doubleValue ?? 0
        return (label, confidence)
    }
}

@MainActor
@Observable
final class LGBMClassifier {

    // MARK: - Output state (observed by the UI)

    private(set) var recognizedText: String?
    private(set) var lastLabel: String?
    private(set) var lastConfidence: Double = 0
    private(set) var isActive = false

    // MARK: - Tuning (mirrors SignClassifier for a fair side-by-side)

    private let inferenceStride = 5
    private let confidenceThreshold = 0.60
    private let restLabel = "Rest"
    /// Rolling window length. The model trained on whole gestures; ~3 s at 30 Hz
    /// matches the CNN's window so both models see the same context.
    private let windowSize = 90

    // MARK: - Model

    private let engine: LGBMInferenceEngine

    // MARK: - Rolling window

    private var buffer: [HandFrame] = []
    private var framesSinceInference = 0
    private var isInferring = false

    private init(engine: LGBMInferenceEngine) {
        self.engine = engine
    }

    /// Loads the bundled model + median sidecar. Returns nil if either is
    /// missing or malformed.
    static func make() -> LGBMClassifier? {
        guard
            let url = Bundle.main.url(forResource: "sign_lgbm_norm", withExtension: "json"),
            let data = try? Data(contentsOf: url),
            let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let medians = (json["medians"] as? [Any])?.compactMap({ ($0 as? NSNumber)?.doubleValue }),
            medians.count == LGBMPreprocessor.featureCount,
            let modelURL = Bundle.main.url(forResource: "SignLGBM", withExtension: "mlmodelc"),
            let engine = try? LGBMInferenceEngine(
                modelURL: modelURL,
                preprocessor: LGBMPreprocessor(medians: medians)
            )
        else { return nil }

        return LGBMClassifier(engine: engine)
    }

    // MARK: - Control

    func start() {
        buffer.removeAll(keepingCapacity: true)
        framesSinceInference = 0
        recognizedText = nil
        lastLabel = nil
        isActive = true
    }

    func stop() {
        isActive = false
        buffer.removeAll(keepingCapacity: true)
        recognizedText = nil
    }

    /// Feed one frame from the sampling loop. Cheap; heavy work is deferred.
    func ingest(_ sample: FrameSample) {
        guard isActive else { return }

        buffer.append(Self.handFrame(from: sample))
        if buffer.count > windowSize {
            buffer.removeFirst(buffer.count - windowSize)
        }

        framesSinceInference += 1
        guard buffer.count == windowSize,
              framesSinceInference >= inferenceStride,
              !isInferring
        else { return }

        framesSinceInference = 0
        isInferring = true
        let window = buffer

        Task { [engine] in
            let result = await engine.infer(window)
            self.apply(result)
        }
    }

    // MARK: - Result gating

    private func apply(_ result: (label: String, confidence: Double)?) {
        isInferring = false
        guard isActive, let result else { return }

        lastLabel = result.label
        lastConfidence = result.confidence

        if result.label != restLabel, result.confidence >= confidenceThreshold {
            recognizedText = Self.displayName(result.label)
        } else {
            recognizedText = nil
        }
    }

    // MARK: - Adapters

    private static func handFrame(from sample: FrameSample) -> HandFrame {
        func toDouble(_ joints: [SIMD3<Float>]?) -> [SIMD3<Double>]? {
            joints.map { $0.map { SIMD3<Double>(Double($0.x), Double($0.y), Double($0.z)) } }
        }
        return HandFrame(
            left: toDouble(sample.left),
            right: toDouble(sample.right),
            headPosition: sample.headPosition.map { SIMD3<Double>(Double($0.x), Double($0.y), Double($0.z)) },
            headOrientation: sample.headOrientation.map {
                simd_quatd(ix: Double($0.imag.x), iy: Double($0.imag.y), iz: Double($0.imag.z), r: Double($0.real))
            }
        )
    }

    private static func displayName(_ label: String) -> String {
        label == "ThankYou" ? "Thank You" : label
    }
}
