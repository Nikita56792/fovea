import Foundation
import CoreML
import CoreVideo
import simd
import FoveaCore
import FoveaGeometry

// MARK: - Gaze Prediction & Model Kind

/// Gaze estimation backend / fusion mode.
public enum GazeModelKind: String, Codable, Sendable, CaseIterable, Hashable {
    case uniGazeB16
    case mobileOneS0
    case geometricIrisOnly
    case hybridFusion
}

/// Neural or geometric gaze prediction in Normalized Camera Space (NCS).
///
/// Convention (`docs/GEOMETRY.md §5`):
/// `g_n = (-cos(pitch) * sin(yaw), -sin(pitch), -cos(pitch) * cos(yaw))`
public struct GazePrediction: Sendable, Equatable, Codable {
    public let pitch: Radians
    public let yaw: Radians
    /// Heteroscedastic 1σ uncertainty in pitch (degrees).
    public let sigmaPitch: Degrees
    /// Heteroscedastic 1σ uncertainty in yaw (degrees).
    public let sigmaYaw: Degrees
    /// Overall prediction confidence in `[0, 1]`.
    public let confidence: Double
    public let modelKind: GazeModelKind
    public let inferenceTimeMs: Double

    public init(
        pitch: Radians,
        yaw: Radians,
        sigmaPitch: Degrees,
        sigmaYaw: Degrees,
        confidence: Double,
        modelKind: GazeModelKind,
        inferenceTimeMs: Double
    ) {
        self.pitch = pitch
        self.yaw = yaw
        self.sigmaPitch = sigmaPitch
        self.sigmaYaw = sigmaYaw
        self.confidence = min(max(confidence, 0.0), 1.0)
        self.modelKind = modelKind
        self.inferenceTimeMs = inferenceTimeMs
    }

    /// Combined isotropic angular 1σ uncertainty (RMS of pitch and yaw σ).
    public var combinedSigma: Degrees {
        Degrees(hypot(sigmaPitch.value, sigmaYaw.value) / sqrt(2.0))
    }

    /// Unit 3D gaze vector in Normalized Camera Space (`docs/GEOMETRY.md §5`).
    public var normalizedGazeDirection: SIMD3<Double> {
        let p = pitch.value
        let y = yaw.value
        let cp = cos(p)
        return simd_normalize(SIMD3<Double>(
            -cp * sin(y),
            -sin(p),
            -cp * cos(y)
        ))
    }
}

public enum GazeNetError: Error, LocalizedError, Sendable {
    case missingInputSpec(String)
    case missingOutputTensor(String)
    case invalidOutputCount(expected: Int, actual: Int)
    case noGazeModelLoaded

    public var errorDescription: String? {
        switch self {
        case .missingInputSpec(let model):
            return "\(model) has no valid input specification"
        case .missingOutputTensor(let detail):
            return "Gaze model missing expected output tensor: \(detail)"
        case .invalidOutputCount(let expected, let actual):
            return "Gaze output tensor element count mismatch: expected at least \(expected), got \(actual)"
        case .noGazeModelLoaded:
            return "No Core ML gaze estimation model is loaded in VisionEngine"
        }
    }
}

// MARK: - UniGaze ViT-B/16 Runner

/// Runs `UniGazeB16.mlpackage` on a `224×224` Zhang-normalized face crop (`CVPixelBuffer` or
/// ImageNet-normalized `MLMultiArray` depending on `modelDescription`), outputting `[pitch, yaw]`
/// in radians with quality-scaled uncertainty `σ`.
public final class UniGazeRunner: @unchecked Sendable {
    public static let defaultInputSize: Int = 224

    public let loadedModel: LoadedModel
    public let normalizer: MetalNormalizer
    public let baseSigmaDegrees: Degrees

    private let inputSpec: ModelInputSpec
    private let outputName: String
    private let yawFirst: Bool
    private let outputInDegrees: Bool
    private let channelNorm: ChannelNormalization

    public init(
        loadedModel: LoadedModel,
        normalizer: MetalNormalizer,
        baseSigmaDegrees: Degrees = Degrees(1.8)
    ) throws {
        self.loadedModel = loadedModel
        self.normalizer = normalizer
        self.baseSigmaDegrees = baseSigmaDegrees

        let insp = loadedModel.inspection
        guard let inSpec = insp.input(preferredName: loadedModel.entry?.inputName) else {
            throw GazeNetError.missingInputSpec("UniGazeB16")
        }
        self.inputSpec = inSpec

        let outSpec = insp.output(containingSubstring: "gaze")
            ?? insp.outputs.first(where: { $0.elementCount == 2 })
            ?? insp.outputs.first
        guard let outSpec else {
            throw GazeNetError.missingOutputTensor("gaze [1, 2]")
        }
        self.outputName = outSpec.name

        let conv = loadedModel.entry?.convention
        let orderStr = (conv?.angleOrder ?? conv?.label ?? "pitch_yaw").lowercased()
        self.yawFirst = orderStr.hasPrefix("yaw")
        let unitsStr = (conv?.units ?? "radians").lowercased()
        self.outputInDegrees = unitsStr.hasPrefix("deg")

        if let m = conv?.mean, m.count == 3, let s = conv?.std, s.count == 3 {
            self.channelNorm = ChannelNormalization(
                scale: 1.0 / 255.0,
                mean: SIMD3<Float>(Float(m[0]), Float(m[1]), Float(m[2])),
                std: SIMD3<Float>(Float(s[0]), Float(s[1]), Float(s[2]))
            )
        } else {
            self.channelNorm = .imageNet
        }
    }

    /// Predicts normalized gaze `(pitch, yaw)` from a `224×224` Zhang-normalized face crop.
    public func predict(
        normalizedCrop: CVPixelBuffer,
        faceConfidence: Double = 1.0,
        sharpness: Double? = nil
    ) throws -> GazePrediction {
        let timer = StageTimer()
        let prepared = try prepareCrop(normalizedCrop)
        let featureValue = try makeInputFeature(from: prepared)

        let output = try loadedModel.predict(features: [inputSpec.name: featureValue])
        guard let array = output.featureValue(for: outputName)?.multiArrayValue else {
            throw GazeNetError.missingOutputTensor(outputName)
        }

        let values = MLMultiArrayIO.readDoubles(array)
        guard values.count >= 2 else {
            throw GazeNetError.invalidOutputCount(expected: 2, actual: values.count)
        }

        let rawPitch = yawFirst ? values[1] : values[0]
        let rawYaw = yawFirst ? values[0] : values[1]
        let pitch = outputInDegrees ? Degrees(rawPitch).radians : Radians(rawPitch)
        let yaw = outputInDegrees ? Degrees(rawYaw).radians : Radians(rawYaw)

        // Scale base uncertainty inversely with face confidence and crop sharpness.
        let measuredSharpness = sharpness ?? normalizer.measureCropQuality(prepared).sharpness
        let sharpFactor = Self.sharpnessUncertaintyMultiplier(measuredSharpness)
        let clampedConf = min(max(faceConfidence, 0.05), 1.0)
        let confFactor = 1.0 / sqrt(clampedConf)
        let sigmaDeg = min(max(baseSigmaDegrees.value * sharpFactor * confFactor, 1.0), 15.0)
        let effectiveConfidence = min(max(clampedConf / sharpFactor, 0.0), 1.0)

        return GazePrediction(
            pitch: pitch,
            yaw: yaw,
            sigmaPitch: Degrees(sigmaDeg),
            sigmaYaw: Degrees(sigmaDeg),
            confidence: effectiveConfidence,
            modelKind: .uniGazeB16,
            inferenceTimeMs: timer.elapsed.milliseconds
        )
    }

    private func prepareCrop(_ crop: CVPixelBuffer) throws -> CVPixelBuffer {
        let expected = inputSpec.imageSize ?? (Self.defaultInputSize, Self.defaultInputSize)
        if CVPixelBufferGetWidth(crop) == expected.width && CVPixelBufferGetHeight(crop) == expected.height {
            return crop
        }
        let w = Double(CVPixelBufferGetWidth(crop))
        let h = Double(CVPixelBufferGetHeight(crop))
        return try normalizer.cropRotatedROI(
            from: crop,
            centerX: w * 0.5,
            centerY: h * 0.5,
            size: max(w, h),
            rotationRad: 0.0,
            outputWidth: expected.width,
            outputHeight: expected.height
        )
    }

    private func makeInputFeature(from crop: CVPixelBuffer) throws -> MLFeatureValue {
        switch inputSpec.kind {
        case .image:
            return MLFeatureValue(pixelBuffer: crop)
        case .multiArray(_, let dataType):
            let layout: TensorChannelLayout = inputSpec.isChannelsLast ? .nhwc : .nchw
            let arr = try normalizer.extractRGBPlanarBuffer(
                from: crop,
                normalization: channelNorm,
                dataType: dataType,
                layout: layout
            )
            return MLFeatureValue(multiArray: arr)
        case .other:
            throw GazeNetError.missingInputSpec("UniGazeB16")
        }
    }

    fileprivate static func sharpnessUncertaintyMultiplier(_ sharpness: Double) -> Double {
        // Typical crisp 224x224 face crop has Laplacian variance ~0.002..0.02; motion-blurred < 0.0005.
        let reference = 0.0015
        guard sharpness > 1e-9 else { return 2.5 }
        if sharpness >= reference { return 1.0 }
        return min(sqrt(reference / sharpness), 2.5)
    }
}

// MARK: - MobileOne-S0 Binned Gaze Runner (MIT)

/// Runs `MobileOneGaze.mlpackage` (MIT-licensed, L2CS-style 90 bins × 4° − 180°).
///
/// Applies numerically stable softmax to `yaw_logits` and `pitch_logits` to extract BOTH:
/// - expected continuous angle `μ = Σ p_i · θ_i`
/// - **true heteroscedastic uncertainty** `σ = sqrt(Σ p_i · (θ_i − μ)²)` directly from the
///   predicted discrete probability distribution!
public final class MobileOneGazeRunner: @unchecked Sendable {
    public static let defaultInputSize: Int = 224
    public static let defaultBinCount: Int = 90
    public static let defaultBinWidthDegrees: Double = 4.0
    public static let defaultOffsetDegrees: Double = -180.0

    public let loadedModel: LoadedModel
    public let normalizer: MetalNormalizer
    public let binWidthDegrees: Double
    public let offsetDegrees: Double

    private let inputSpec: ModelInputSpec
    private let yawOutputName: String
    private let pitchOutputName: String
    private let channelNorm: ChannelNormalization

    public init(
        loadedModel: LoadedModel,
        normalizer: MetalNormalizer
    ) throws {
        self.loadedModel = loadedModel
        self.normalizer = normalizer

        let insp = loadedModel.inspection
        guard let inSpec = insp.input(preferredName: loadedModel.entry?.inputName) else {
            throw GazeNetError.missingInputSpec("MobileOneGaze")
        }
        self.inputSpec = inSpec

        let conv = loadedModel.entry?.convention
        self.binWidthDegrees = conv?.binWidthDegrees ?? Self.defaultBinWidthDegrees
        self.offsetDegrees = conv?.binOffsetDegrees ?? Self.defaultOffsetDegrees

        // Identify yaw_logits and pitch_logits outputs flexibly.
        let yawOut = insp.output(containingSubstring: "yaw")?.name
            ?? loadedModel.entry?.outputNames.first(where: { $0.lowercased().contains("yaw") })
            ?? insp.outputs.first?.name
        let pitchOut = insp.output(containingSubstring: "pitch")?.name
            ?? loadedModel.entry?.outputNames.first(where: { $0.lowercased().contains("pitch") })
            ?? insp.outputs.first(where: { $0.name != yawOut })?.name

        guard let yawOut, let pitchOut else {
            throw GazeNetError.missingOutputTensor("yaw_logits & pitch_logits")
        }
        self.yawOutputName = yawOut
        self.pitchOutputName = pitchOut

        if let m = conv?.mean, m.count == 3, let s = conv?.std, s.count == 3 {
            self.channelNorm = ChannelNormalization(
                scale: 1.0 / 255.0,
                mean: SIMD3<Float>(Float(m[0]), Float(m[1]), Float(m[2])),
                std: SIMD3<Float>(Float(s[0]), Float(s[1]), Float(s[2]))
            )
        } else {
            self.channelNorm = .imageNet
        }
    }

    /// Pure deterministic bin-distribution decoder: softmax → `(expectedAngle, sigma, normalizedEntropy)`.
    ///
    /// - `θ_i = Double(i) * binWidthDegrees + offsetDegrees`
    /// - `μ = Σ p_i · θ_i`
    /// - `σ = sqrt(Σ p_i · (θ_i − μ)²)`
    public static func decodeBinDistribution(
        logits: [Double],
        binWidthDegrees: Double = defaultBinWidthDegrees,
        offsetDegrees: Double = defaultOffsetDegrees
    ) -> (angle: Radians, sigma: Degrees, normalizedEntropy: Double) {
        let n = logits.count
        guard n > 0 else {
            return (Radians(0), Degrees(45), 1.0)
        }

        // Numerically stable softmax.
        var maxLogit = -Double.infinity
        for z in logits where z > maxLogit { maxLogit = z }

        var probs = [Double](repeating: 0, count: n)
        var sumExp = 0.0
        for i in 0..<n {
            let e = exp(logits[i] - maxLogit)
            probs[i] = e
            sumExp += e
        }
        let invSum = 1.0 / max(sumExp, 1e-30)

        var meanDeg = 0.0
        var entropy = 0.0
        for i in 0..<n {
            let p = probs[i] * invSum
            probs[i] = p
            let theta = Double(i) * binWidthDegrees + offsetDegrees
            meanDeg += p * theta
            if p > 1e-15 {
                entropy -= p * log(p)
            }
        }

        var varianceDeg2 = 0.0
        for i in 0..<n {
            let theta = Double(i) * binWidthDegrees + offsetDegrees
            let diff = theta - meanDeg
            varianceDeg2 += probs[i] * diff * diff
        }

        let sigmaDeg = max(sqrt(max(varianceDeg2, 0.0)), 0.5)
        let maxEntropy = log(Double(max(n, 2)))
        let normEntropy = min(max(entropy / maxEntropy, 0.0), 1.0)

        return (Degrees(meanDeg).radians, Degrees(sigmaDeg), normEntropy)
    }

    /// Predicts normalized gaze `(pitch, yaw)` and true distribution-derived `(sigmaPitch, sigmaYaw)`.
    public func predict(
        normalizedCrop: CVPixelBuffer,
        faceConfidence: Double = 1.0
    ) throws -> GazePrediction {
        let timer = StageTimer()
        let prepared = try prepareCrop(normalizedCrop)
        let featureValue = try makeInputFeature(from: prepared)

        let output = try loadedModel.predict(features: [inputSpec.name: featureValue])
        guard let yawArray = output.featureValue(for: yawOutputName)?.multiArrayValue else {
            throw GazeNetError.missingOutputTensor(yawOutputName)
        }
        guard let pitchArray = output.featureValue(for: pitchOutputName)?.multiArrayValue else {
            throw GazeNetError.missingOutputTensor(pitchOutputName)
        }

        let yawLogits = MLMultiArrayIO.readDoubles(yawArray)
        let pitchLogits = MLMultiArrayIO.readDoubles(pitchArray)
        guard !yawLogits.isEmpty, !pitchLogits.isEmpty else {
            throw GazeNetError.invalidOutputCount(expected: Self.defaultBinCount, actual: min(yawLogits.count, pitchLogits.count))
        }

        let yawDecoded = Self.decodeBinDistribution(
            logits: yawLogits,
            binWidthDegrees: binWidthDegrees,
            offsetDegrees: offsetDegrees
        )
        let pitchDecoded = Self.decodeBinDistribution(
            logits: pitchLogits,
            binWidthDegrees: binWidthDegrees,
            offsetDegrees: offsetDegrees
        )

        let meanEntropy = 0.5 * (yawDecoded.normalizedEntropy + pitchDecoded.normalizedEntropy)
        let distConfidence = min(max(1.0 - meanEntropy, 0.0), 1.0)
        let combinedConfidence = min(max(faceConfidence, 0.0), 1.0) * distConfidence

        return GazePrediction(
            pitch: pitchDecoded.angle,
            yaw: yawDecoded.angle,
            sigmaPitch: pitchDecoded.sigma,
            sigmaYaw: yawDecoded.sigma,
            confidence: combinedConfidence,
            modelKind: .mobileOneS0,
            inferenceTimeMs: timer.elapsed.milliseconds
        )
    }

    private func prepareCrop(_ crop: CVPixelBuffer) throws -> CVPixelBuffer {
        let expected = inputSpec.imageSize ?? (Self.defaultInputSize, Self.defaultInputSize)
        if CVPixelBufferGetWidth(crop) == expected.width && CVPixelBufferGetHeight(crop) == expected.height {
            return crop
        }
        let w = Double(CVPixelBufferGetWidth(crop))
        let h = Double(CVPixelBufferGetHeight(crop))
        return try normalizer.cropRotatedROI(
            from: crop,
            centerX: w * 0.5,
            centerY: h * 0.5,
            size: max(w, h),
            rotationRad: 0.0,
            outputWidth: expected.width,
            outputHeight: expected.height
        )
    }

    private func makeInputFeature(from crop: CVPixelBuffer) throws -> MLFeatureValue {
        switch inputSpec.kind {
        case .image:
            return MLFeatureValue(pixelBuffer: crop)
        case .multiArray(_, let dataType):
            let layout: TensorChannelLayout = inputSpec.isChannelsLast ? .nhwc : .nchw
            let arr = try normalizer.extractRGBPlanarBuffer(
                from: crop,
                normalization: channelNorm,
                dataType: dataType,
                layout: layout
            )
            return MLFeatureValue(multiArray: arr)
        case .other:
            throw GazeNetError.missingInputSpec("MobileOneGaze")
        }
    }
}

// MARK: - Stage Timings & Unified Vision Engine

/// Per-stage latency telemetry (milliseconds) for real-time profiling and HUD diagnostics.
public struct StageTiming: Sendable, Equatable, Codable {
    public var detectMs: Double
    public var landmarkMs: Double
    public var blendshapeMs: Double
    public var normalizeMs: Double
    public var gazeMs: Double

    public init(
        detectMs: Double = 0,
        landmarkMs: Double = 0,
        blendshapeMs: Double = 0,
        normalizeMs: Double = 0,
        gazeMs: Double = 0
    ) {
        self.detectMs = detectMs
        self.landmarkMs = landmarkMs
        self.blendshapeMs = blendshapeMs
        self.normalizeMs = normalizeMs
        self.gazeMs = gazeMs
    }

    public var totalMs: Double {
        detectMs + landmarkMs + blendshapeMs + normalizeMs + gazeMs
    }
}

/// Complete output produced by `VisionEngine` for a single camera frame.
public struct VisionFrameOutput: @unchecked Sendable {
    public let detection: FaceDetection?
    public let landmarks: FaceLandmarksResult?
    public let normalizedFaceCrop: CVPixelBuffer?
    public let gaze: GazePrediction?
    public let timing: StageTiming

    public init(
        detection: FaceDetection?,
        landmarks: FaceLandmarksResult?,
        normalizedFaceCrop: CVPixelBuffer?,
        gaze: GazePrediction?,
        timing: StageTiming
    ) {
        self.detection = detection
        self.landmarks = landmarks
        self.normalizedFaceCrop = normalizedFaceCrop
        self.gaze = gaze
        self.timing = timing
    }
}

/// Thread-safe unified runtime engine coordinating `ModelRegistry`, `MetalNormalizer`,
/// `BlazeFaceRunner`, `FaceLandmarkerRunner`, `UniGazeRunner`, and `MobileOneGazeRunner`.
public final class VisionEngine: @unchecked Sendable {
    public let registry: ModelRegistry
    public let normalizer: MetalNormalizer

    private let lock = NSLock()
    private var _preferredGazeModel: GazeModelKind
    private let enableVisionFallback: Bool

    private var _blazeFace: BlazeFaceRunner?
    private var _visionFallback: AppleVisionFaceDetector?
    private var _landmarker: FaceLandmarkerRunner?
    private var _uniGaze: UniGazeRunner?
    private var _mobileOneGaze: MobileOneGazeRunner?

    public var preferredGazeModel: GazeModelKind {
        get { lock.withLock { _preferredGazeModel } }
        set { lock.withLock { _preferredGazeModel = newValue } }
    }

    public var hasLandmarker: Bool { lock.withLock { _landmarker != nil } }
    public var hasUniGaze: Bool { lock.withLock { _uniGaze != nil } }
    public var hasMobileOneGaze: Bool { lock.withLock { _mobileOneGaze != nil } }
    public var activeGazeModelKind: GazeModelKind? {
        lock.withLock {
            switch _preferredGazeModel {
            case .uniGazeB16:
                if _uniGaze != nil { return .uniGazeB16 }
                if _mobileOneGaze != nil { return .mobileOneS0 }
                return nil
            case .mobileOneS0:
                if _mobileOneGaze != nil { return .mobileOneS0 }
                if _uniGaze != nil { return .uniGazeB16 }
                return nil
            case .geometricIrisOnly:
                return .geometricIrisOnly
            case .hybridFusion:
                if _uniGaze != nil { return .uniGazeB16 }
                if _mobileOneGaze != nil { return .mobileOneS0 }
                return .geometricIrisOnly
            }
        }
    }

    public init(
        registry: ModelRegistry,
        normalizer: MetalNormalizer = MetalNormalizer(),
        preferredGazeModel: GazeModelKind = .uniGazeB16,
        enableVisionFallback: Bool = true
    ) {
        self.registry = registry
        self.normalizer = normalizer
        self._preferredGazeModel = preferredGazeModel
        self.enableVisionFallback = enableVisionFallback
        self._visionFallback = enableVisionFallback ? AppleVisionFaceDetector() : nil
    }

    /// Loads all available Core ML models from `registry`, builds their runners,
    /// and optionally warms them up (2 dummy inferences each).
    public func loadAvailableModels(warmUp: Bool = true) throws {
        let loaded = try registry.loadAllAvailable()
        if warmUp {
            try registry.warmUp(iterations: 2)
        }

        let blaze: BlazeFaceRunner? = try loaded[.faceDetector].map {
            try BlazeFaceRunner(loadedModel: $0, normalizer: normalizer)
        }
        let fallback = enableVisionFallback ? AppleVisionFaceDetector() : nil
        if warmUp, blaze == nil {
            fallback?.warmUp()
        }

        let landmarker: FaceLandmarkerRunner? = try loaded[.faceLandmarker].map {
            try FaceLandmarkerRunner(
                landmarkerModel: $0,
                blendshapesModel: loaded[.faceBlendshapes],
                detector: blaze,
                fallbackDetector: fallback,
                normalizer: normalizer
            )
        }

        let uniGaze: UniGazeRunner? = try loaded[.gazeUniGaze].map {
            try UniGazeRunner(loadedModel: $0, normalizer: normalizer)
        }
        let mobileOne: MobileOneGazeRunner? = try loaded[.gazeMobileOne].map {
            try MobileOneGazeRunner(loadedModel: $0, normalizer: normalizer)
        }

        lock.withLock {
            _blazeFace = blaze
            _visionFallback = fallback
            _landmarker = landmarker
            _uniGaze = uniGaze
            _mobileOneGaze = mobileOne
        }
    }

    /// Resets stabilized face ROI tracking so the next frame performs full-frame detection.
    public func resetTracking() {
        let landmarker = lock.withLock { _landmarker }
        landmarker?.resetTracking()
    }

    /// Stage 1+2+3: Face detection (when needed) + 478 FaceLandmarks + 52 FaceBlendshapes.
    public func detectAndTrackLandmarks(in pixelBuffer: CVPixelBuffer) throws -> FaceLandmarkerRunner.StepResult {
        let (landmarker, blaze, fallback) = lock.withLock {
            (_landmarker, _blazeFace, _visionFallback)
        }

        if let landmarker {
            return try landmarker.process(pixelBuffer: pixelBuffer)
        }

        // If FaceLandmarker is unavailable, still provide face detection via BlazeFace or Vision.
        let timer = StageTimer()
        let detection: FaceDetection?
        if let blaze {
            detection = try blaze.detect(in: pixelBuffer).first
        } else if let fallback {
            detection = try fallback.detect(in: pixelBuffer).first
        } else {
            detection = nil
        }
        return FaceLandmarkerRunner.StepResult(
            detection: detection,
            landmarks: nil,
            detectMs: timer.elapsed.milliseconds,
            landmarkMs: 0,
            blendshapeMs: 0
        )
    }

    /// Stage 4+5: Zhang perspective normalization on Metal GPU + GazeNet inference.
    ///
    /// Pass the 3×3 inverse homography `W_inv` (from `W = K_n · S · R_n · K⁻¹`) produced by `FoveaGeometry`.
    public func normalizeAndPredictGaze(
        from pixelBuffer: CVPixelBuffer,
        inverseHomography: simd_double3x3,
        outputSize: Int = 224,
        photometric: PhotometricConfig = .default,
        faceConfidence: Double = 1.0,
        preferredModel: GazeModelKind? = nil
    ) throws -> (prediction: GazePrediction, normalizedCrop: CVPixelBuffer, normalizeMs: Double, gazeMs: Double) {
        let normTimer = StageTimer()
        let crop = try normalizer.warpPerspectiveNormalize(
            from: pixelBuffer,
            inverseHomography: inverseHomography,
            outputWidth: outputSize,
            outputHeight: outputSize,
            photometric: photometric
        )
        let normalizeMs = normTimer.elapsed.milliseconds

        let prediction = try predictGaze(
            fromNormalizedCrop: crop,
            faceConfidence: faceConfidence,
            preferredModel: preferredModel
        )
        return (prediction, crop, normalizeMs, prediction.inferenceTimeMs)
    }

    /// Runs gaze inference directly on an already-normalized `224×224` BGRA crop.
    public func predictGaze(
        fromNormalizedCrop crop: CVPixelBuffer,
        faceConfidence: Double = 1.0,
        preferredModel: GazeModelKind? = nil
    ) throws -> GazePrediction {
        let (pref, uni, mobileOne) = lock.withLock {
            (preferredModel ?? _preferredGazeModel, _uniGaze, _mobileOneGaze)
        }

        switch pref {
        case .uniGazeB16, .hybridFusion:
            if let uni {
                return try uni.predict(normalizedCrop: crop, faceConfidence: faceConfidence)
            }
            if let mobileOne {
                return try mobileOne.predict(normalizedCrop: crop, faceConfidence: faceConfidence)
            }
            throw GazeNetError.noGazeModelLoaded

        case .mobileOneS0:
            if let mobileOne {
                return try mobileOne.predict(normalizedCrop: crop, faceConfidence: faceConfidence)
            }
            if let uni {
                return try uni.predict(normalizedCrop: crop, faceConfidence: faceConfidence)
            }
            throw GazeNetError.noGazeModelLoaded

        case .geometricIrisOnly:
            throw GazeNetError.noGazeModelLoaded
        }
    }

    /// Runs the full vision pipeline on a camera frame with complete `StageTiming`.
    ///
    /// - Parameters:
    ///   - pixelBuffer: Live camera frame (`32BGRA` or bi-planar YUV).
    ///   - homographyProvider: Closure that computes the Zhang 2018 inverse homography `W_inv`
    ///     from `FaceLandmarksResult` (e.g. via `FoveaGeometry` PnP + `GazeNormalizer`).
    ///     If omitted or returning `nil`, falls back to an aligned face ROI crop from `landmarks.normalizedROI`.
    ///   - photometric: Photometric exposure stabilization configuration.
    public func processFrame(
        _ pixelBuffer: CVPixelBuffer,
        homographyProvider: ((FaceLandmarksResult) -> simd_double3x3?)? = nil,
        photometric: PhotometricConfig = .default
    ) throws -> VisionFrameOutput {
        let step = try detectAndTrackLandmarks(in: pixelBuffer)
        var timing = StageTiming(
            detectMs: step.detectMs,
            landmarkMs: step.landmarkMs,
            blendshapeMs: step.blendshapeMs
        )

        guard let landmarks = step.landmarks else {
            return VisionFrameOutput(
                detection: step.detection,
                landmarks: nil,
                normalizedFaceCrop: nil,
                gaze: nil,
                timing: timing
            )
        }

        let hasGazeBackend = lock.withLock {
            _preferredGazeModel != .geometricIrisOnly && (_uniGaze != nil || _mobileOneGaze != nil)
        }
        guard hasGazeBackend else {
            return VisionFrameOutput(
                detection: step.detection,
                landmarks: landmarks,
                normalizedFaceCrop: nil,
                gaze: nil,
                timing: timing
            )
        }

        let normTimer = StageTimer()
        let normalizedCrop: CVPixelBuffer
        if let invH = homographyProvider?(landmarks) {
            normalizedCrop = try normalizer.warpPerspectiveNormalize(
                from: pixelBuffer,
                inverseHomography: invH,
                outputWidth: 224,
                outputHeight: 224,
                photometric: photometric
            )
        } else {
            let roi = landmarks.normalizedROI
            normalizedCrop = try normalizer.cropRotatedROI(
                from: pixelBuffer,
                centerX: roi.centerX,
                centerY: roi.centerY,
                size: roi.size,
                rotationRad: roi.rotationRad,
                outputWidth: 224,
                outputHeight: 224
            )
        }
        timing.normalizeMs = normTimer.elapsed.milliseconds

        let gaze = try predictGaze(
            fromNormalizedCrop: normalizedCrop,
            faceConfidence: landmarks.presenceScore
        )
        timing.gazeMs = gaze.inferenceTimeMs

        return VisionFrameOutput(
            detection: step.detection,
            landmarks: landmarks,
            normalizedFaceCrop: normalizedCrop,
            gaze: gaze,
            timing: timing
        )
    }
}
