//
//  SignClassifier.swift
//  SignLanguageRecorder
//
//  Real-time recognition: keeps a rolling window of the most recent frames,
//  runs the SignCNN Core ML model off the main actor every few frames, and gates
//  the result with a confidence threshold and the `Rest` (idle) class so it only
//  surfaces a confident sign.
//
//  Self-contained: the recorder feeds it frames via `ingest(_:)`. It never
//  touches the recording/CSV path.
//

import CoreML
import Foundation
import simd

/// Runs preprocessing + Core ML off the main actor. Uses the raw `MLModel` API
/// (a framework type, not bound to the module's MainActor default) so inference
/// genuinely runs on this actor; only value types cross in/out.
private actor InferenceEngine {
    private let model: MLModel
    private let preprocessor: SignPreprocessor

    /// Loads the compiled model off `modelURL`. Throws if it cannot be opened.
    init(modelURL: URL, preprocessor: SignPreprocessor) throws {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .all
        self.model = try MLModel(contentsOf: modelURL, configuration: configuration)
        self.preprocessor = preprocessor
    }

    func infer(_ frames: [HandFrame]) -> (label: String, confidence: Double)? {
        let features = preprocessor.window(from: frames)   // [Float], targetFrames * 164
        guard let array = try? MLMultiArray(
            shape: [1, NSNumber(value: preprocessor.targetFrames), NSNumber(value: SignPreprocessor.featureCount)],
            dataType: .float32
        ) else { return nil }

        features.withUnsafeBufferPointer { src in
            let dst = array.dataPointer.bindMemory(to: Float.self, capacity: features.count)
            dst.update(from: src.baseAddress!, count: features.count)
        }

        guard
            let input = try? MLDictionaryFeatureProvider(dictionary: ["window": array]),
            let output = try? model.prediction(from: input),
            let label = output.featureValue(for: "classLabel")?.stringValue
        else { return nil }

        let probabilities = output.featureValue(for: "classLabel_probs")?.dictionaryValue
        let confidence = (probabilities?[label] as? NSNumber)?.doubleValue ?? 0
        return (label, confidence)
    }
}

@MainActor
@Observable
final class SignClassifier {

    // MARK: - Output state (observed by the UI)

    /// The gated result to display/speak; `nil` while idle, resting, or unsure.
    private(set) var recognizedText: String?
    /// The raw top class every inference, including `Rest` (for debugging/telemetry).
    private(set) var lastLabel: String?
    private(set) var lastConfidence: Double = 0
    private(set) var isActive = false
    private(set) var statusMessage = "Classifier ready."

    /// Speak recognized signs aloud.
    var speechEnabled = true

    // MARK: - Tuning

    /// Run inference once every this many ingested frames (~30 Hz / 5 = 6 Hz).
    private let inferenceStride = 5
    /// Below this top-class probability the result is suppressed.
    private let confidenceThreshold = 0.60
    private let restLabel = "Rest"

    // MARK: - Model

    private let engine: InferenceEngine
    private let windowSize: Int

    // MARK: - Rolling window

    private var buffer: [HandFrame] = []
    private var framesSinceInference = 0
    private var isInferring = false

    private let announcer = SpeechAnnouncer()
    /// Last spoken sign; cleared on Rest so re-signing it speaks again.
    private var lastSpoken: String?

    private init(engine: InferenceEngine, windowSize: Int) {
        self.engine = engine
        self.windowSize = windowSize
    }

    /// Loads the bundled model + normalization sidecar. Returns nil if either is
    /// missing or malformed.
    static func make() -> SignClassifier? {
        guard
            let url = Bundle.main.url(forResource: "sign_cnn_norm", withExtension: "json"),
            let data = try? Data(contentsOf: url),
            let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let mean = (json["coord_mean"] as? [Any])?.compactMap({ ($0 as? NSNumber)?.doubleValue }),
            let std = (json["coord_std"] as? [Any])?.compactMap({ ($0 as? NSNumber)?.doubleValue }),
            mean.count == SignPreprocessor.coordCount,
            std.count == SignPreprocessor.coordCount
        else { return nil }

        let target = (json["target_frames"] as? NSNumber)?.intValue ?? 90

        guard
            let modelURL = Bundle.main.url(forResource: "SignCNN", withExtension: "mlmodelc"),
            let engine = try? InferenceEngine(
                modelURL: modelURL,
                preprocessor: SignPreprocessor(coordMean: mean, coordStd: std, targetFrames: target)
            )
        else { return nil }

        return SignClassifier(engine: engine, windowSize: target)
    }

    // MARK: - Control

    func start() {
        buffer.removeAll(keepingCapacity: true)
        framesSinceInference = 0
        recognizedText = nil
        lastLabel = nil
        lastSpoken = nil
        isActive = true
        statusMessage = "Recognizing…"
    }

    func stop() {
        isActive = false
        buffer.removeAll(keepingCapacity: true)
        recognizedText = nil
        lastSpoken = nil
        announcer.stop()
        statusMessage = "Recognition stopped."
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
        let window = buffer   // value-type snapshot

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
            let name = Self.displayName(result.label)
            recognizedText = name
            if name != lastSpoken {
                if speechEnabled { announcer.speak(name) }
                lastSpoken = name          // updated even when muted, to avoid a burst on unmute
            }
        } else {
            recognizedText = nil
            lastSpoken = nil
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
