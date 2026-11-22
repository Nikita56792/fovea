import Foundation
import CoreML
import CoreVideo
import Vision
import simd
import FoveaCore

// MARK: - Face Detection Result

/// Single face detection in normalized `[0, 1]` source-frame coordinates (top-left origin).
///
/// Keypoints follow the exact MediaPipe BlazeFace 6-point ordering:
/// - `0`: right eye (subject's right eye, left side in non-mirrored camera image)
/// - `1`: left eye (subject's left eye, right side in non-mirrored camera image)
/// - `2`: nose tip
/// - `3`: mouth center
/// - `4`: right ear tragion
/// - `5`: left ear tragion
public struct FaceDetection: Sendable, Equatable {
    /// Bounding box in normalized `[0, 1]` source-frame coordinates (origin top-left).
    public var boundingBox: CGRect
    /// 6 MediaPipe facial keypoints in normalized `[0, 1]` source-frame coordinates.
    public var keypoints: [SIMD2<Double>]
    /// Detection confidence score in `[0, 1]`.
    public var score: Double

    public init(boundingBox: CGRect, keypoints: [SIMD2<Double>], score: Double) {
        self.boundingBox = boundingBox
        self.keypoints = keypoints
        self.score = score
    }

    public var rightEye: SIMD2<Double>? { keypoints.count > 0 ? keypoints[0] : nil }
    public var leftEye: SIMD2<Double>? { keypoints.count > 1 ? keypoints[1] : nil }
    public var noseTip: SIMD2<Double>? { keypoints.count > 2 ? keypoints[2] : nil }
    public var mouthCenter: SIMD2<Double>? { keypoints.count > 3 ? keypoints[3] : nil }
    public var rightEarTragion: SIMD2<Double>? { keypoints.count > 4 ? keypoints[4] : nil }
    public var leftEarTragion: SIMD2<Double>? { keypoints.count > 5 ? keypoints[5] : nil }

    /// Eye-line rotation in radians (clockwise in image coordinates) to align eyes horizontally.
    public func eyeRotationRadians(imageWidth: Int, imageHeight: Int) -> Double {
        guard let re = rightEye, let le = leftEye else { return 0.0 }
        let dx = (le.x - re.x) * Double(imageWidth)
        let dy = (le.y - re.y) * Double(imageHeight)
        return atan2(dy, dx)
    }
}

/// Single SSD anchor in MediaPipe BlazeFace normalized `[0, 1]` input coordinates.
public struct BlazeFaceAnchor: Sendable, Equatable {
    public let xCenter: Double
    public let yCenter: Double
    public let width: Double
    public let height: Double

    public init(xCenter: Double, yCenter: Double, width: Double = 1.0, height: Double = 1.0) {
        self.xCenter = xCenter
        self.yCenter = yCenter
        self.width = width
        self.height = height
    }
}

public enum BlazeFaceError: Error, LocalizedError, Sendable {
    case missingInputSpec
    case missingOutputTensor(String)
    case invalidTensorCount(expected: Int, actual: Int)

    public var errorDescription: String? {
        switch self {
        case .missingInputSpec:
            return "BlazeFace Core ML model has no valid input description"
        case .missingOutputTensor(let name):
            return "BlazeFace model output missing expected tensor: \(name)"
        case .invalidTensorCount(let expected, let actual):
            return "BlazeFace tensor element count mismatch: expected \(expected), got \(actual)"
        }
    }
}

// MARK: - BlazeFace Short-Range Runner (896 Anchors)

/// Runs MediaPipe BlazeFace Short-Range (`128×128`) on Core ML with exact 896-anchor
/// decoding and MediaPipe weighted IoU Non-Max Suppression.
public final class BlazeFaceRunner: @unchecked Sendable {
    public static let inputSize: Int = 128
    public static let anchorCount: Int = 896
    public static let regressorStride: Int = 16
    public static let keypointCount: Int = 6

    public let loadedModel: LoadedModel
    public let normalizer: MetalNormalizer
    public let anchors: [BlazeFaceAnchor]
    public let minScore: Double
    public let minSuppressionThreshold: Double
    public let maxDetections: Int

    private let inputSpec: ModelInputSpec
    private let regressorOutputName: String
    private let classificatorOutputName: String

    public init(
        loadedModel: LoadedModel,
        normalizer: MetalNormalizer,
        minScore: Double = 0.55,
        minSuppressionThreshold: Double = 0.30,
        maxDetections: Int = 4
    ) throws {
        self.loadedModel = loadedModel
        self.normalizer = normalizer
        self.anchors = Self.generateShortRangeAnchors()
        self.minScore = minScore
        self.minSuppressionThreshold = minSuppressionThreshold
        self.maxDetections = maxDetections

        let inspection = loadedModel.inspection
        guard let inSpec = inspection.input(preferredName: loadedModel.entry?.inputName) else {
            throw BlazeFaceError.missingInputSpec
        }
        self.inputSpec = inSpec

        // Identify regressors [1, 896, 16] (=14336) and classificators [1, 896, 1] (=896)
        // flexibly by shape or name so converted Core ML models work regardless of op naming.
        let regName = inspection.output(containingSubstring: "reg")?.name
            ?? inspection.outputs.first(where: { $0.elementCount == Self.anchorCount * Self.regressorStride })?.name
            ?? inspection.outputs.first(where: { $0.shape.last == Self.regressorStride })?.name
            ?? loadedModel.entry?.outputNames.first
        let clsName = inspection.output(containingSubstring: "class")?.name
            ?? inspection.output(containingSubstring: "score")?.name
            ?? inspection.outputs.first(where: { $0.elementCount == Self.anchorCount && $0.name != regName })?.name
            ?? inspection.outputs.first(where: { $0.name != regName })?.name
            ?? (loadedModel.entry?.outputNames.dropFirst().first)

        guard let regName else {
            throw BlazeFaceError.missingOutputTensor("regressors [1, 896, 16]")
        }
        guard let clsName else {
            throw BlazeFaceError.missingOutputTensor("classificators [1, 896, 1]")
        }
        self.regressorOutputName = regName
        self.classificatorOutputName = clsName
    }

    // MARK: - Exact MediaPipe 896-Anchor Generator

    /// Generates the exact 896 SSD anchors for MediaPipe BlazeFace Short-Range (`128×128`):
    /// - Layer 0: `16×16` grid (stride 8, offset 0.5), 2 anchors/cell → `512` anchors
    /// - Layer 1: `8×8` grid (stride 16, offset 0.5), 6 anchors/cell → `384` anchors
    /// - Total = `896` anchors (`fixed_anchor_size = true`, `w = h = 1.0`).
    public static func generateShortRangeAnchors() -> [BlazeFaceAnchor] {
        var anchors: [BlazeFaceAnchor] = []
        anchors.reserveCapacity(anchorCount)

        // Layer 0: stride 8 → 16x16 grid, 2 anchors per cell (512 anchors)
        let grid0 = 16
        for y in 0..<grid0 {
            let cy = (Double(y) + 0.5) / Double(grid0)
            for x in 0..<grid0 {
                let cx = (Double(x) + 0.5) / Double(grid0)
                for _ in 0..<2 {
                    anchors.append(BlazeFaceAnchor(xCenter: cx, yCenter: cy, width: 1.0, height: 1.0))
                }
            }
        }

        // Layer 1 (grouped strides 16, 16, 16): 8x8 grid, 6 anchors per cell (384 anchors)
        let grid1 = 8
        for y in 0..<grid1 {
            let cy = (Double(y) + 0.5) / Double(grid1)
            for x in 0..<grid1 {
                let cx = (Double(x) + 0.5) / Double(grid1)
                for _ in 0..<6 {
                    anchors.append(BlazeFaceAnchor(xCenter: cx, yCenter: cy, width: 1.0, height: 1.0))
                }
            }
        }

        return anchors
    }

    // MARK: - Inference

    /// Runs BlazeFace detection on a camera `CVPixelBuffer`, returning faces sorted by descending score.
    public func detect(in pixelBuffer: CVPixelBuffer) throws -> [FaceDetection] {
        let targetSize = inputSpec.imageSize?.width ?? Self.inputSize
        let letterboxed = try normalizer.letterboxSquare(from: pixelBuffer, outputSize: targetSize)

        let featureValue: MLFeatureValue
        switch inputSpec.kind {
        case .image:
            featureValue = MLFeatureValue(pixelBuffer: letterboxed.pixelBuffer)
        case .multiArray(_, let dataType):
            let layout: TensorChannelLayout = inputSpec.isChannelsLast ? .nhwc : .nchw
            let array = try normalizer.extractRGBPlanarBuffer(
                from: letterboxed.pixelBuffer,
                normalization: .minusOneToOne,
                dataType: dataType,
                layout: layout
            )
            featureValue = MLFeatureValue(multiArray: array)
        case .other:
            throw BlazeFaceError.missingInputSpec
        }

        let output = try loadedModel.predict(features: [inputSpec.name: featureValue])
        guard let regArray = output.featureValue(for: regressorOutputName)?.multiArrayValue else {
            throw BlazeFaceError.missingOutputTensor(regressorOutputName)
        }
        guard let clsArray = output.featureValue(for: classificatorOutputName)?.multiArrayValue else {
            throw BlazeFaceError.missingOutputTensor(classificatorOutputName)
        }

        let regFloats = MLMultiArrayIO.readFloats(regArray)
        let clsFloats = MLMultiArrayIO.readFloats(clsArray)

        return try Self.decodeDetections(
            regressors: regFloats,
            classificators: clsFloats,
            anchors: anchors,
            scale: Double(targetSize),
            letterboxPadX: letterboxed.padX,
            letterboxPadY: letterboxed.padY,
            minScore: minScore,
            minSuppressionThreshold: minSuppressionThreshold,
            maxDetections: maxDetections
        )
    }

    // MARK: - Anchor Decoding & Weighted IoU NMS

    private struct RawCandidate {
        var xmin: Double
        var ymin: Double
        var xmax: Double
        var ymax: Double
        var keypoints: [SIMD2<Double>]
        var score: Double
    }

    /// Pure deterministic BlazeFace decoder + MediaPipe weighted IoU NMS.
    ///
    /// Decodes `regressors [1, 896, 16]` (`dx, dy, dw, dh` + 6 × `(kx, ky)` divided by `128.0`)
    /// and `classificators [1, 896, 1]` (sigmoid score), suppresses overlaps with weighted NMS,
    /// and removes letterbox padding to return normalized `[0, 1]` source-frame coordinates.
    public static func decodeDetections(
        regressors: [Float],
        classificators: [Float],
        anchors: [BlazeFaceAnchor] = generateShortRangeAnchors(),
        scale: Double = 128.0,
        letterboxPadX: Double = 0.0,
        letterboxPadY: Double = 0.0,
        minScore: Double = 0.55,
        minSuppressionThreshold: Double = 0.30,
        maxDetections: Int = 4
    ) throws -> [FaceDetection] {
        let expectedReg = anchors.count * regressorStride
        guard regressors.count >= expectedReg else {
            throw BlazeFaceError.invalidTensorCount(expected: expectedReg, actual: regressors.count)
        }
        guard classificators.count >= anchors.count else {
            throw BlazeFaceError.invalidTensorCount(expected: anchors.count, actual: classificators.count)
        }

        let invScale = 1.0 / scale
        var candidates: [RawCandidate] = []
        candidates.reserveCapacity(32)

        for i in 0..<anchors.count {
            let rawLogit = Double(classificators[i])
            let clampedLogit = min(max(rawLogit, -100.0), 100.0)
            let score = 1.0 / (1.0 + exp(-clampedLogit))
            guard score >= minScore else { continue }

            let anchor = anchors[i]
            let offset = i * regressorStride

            // MediaPipe reverse_output_order = true → XYWH layout.
            let xCenter = Double(regressors[offset + 0]) * invScale * anchor.width + anchor.xCenter
            let yCenter = Double(regressors[offset + 1]) * invScale * anchor.height + anchor.yCenter
            let w = Double(regressors[offset + 2]) * invScale * anchor.width
            let h = Double(regressors[offset + 3]) * invScale * anchor.height
            guard w > 0, h > 0 else { continue }

            let xmin = xCenter - w * 0.5
            let ymin = yCenter - h * 0.5
            let xmax = xCenter + w * 0.5
            let ymax = yCenter + h * 0.5

            var kps: [SIMD2<Double>] = []
            kps.reserveCapacity(keypointCount)
            for k in 0..<keypointCount {
                let kOff = offset + 4 + k * 2
                let kx = Double(regressors[kOff + 0]) * invScale * anchor.width + anchor.xCenter
                let ky = Double(regressors[kOff + 1]) * invScale * anchor.height + anchor.yCenter
                kps.append(SIMD2<Double>(kx, ky))
            }

            candidates.append(RawCandidate(
                xmin: xmin,
                ymin: ymin,
                xmax: xmax,
                ymax: ymax,
                keypoints: kps,
                score: score
            ))
        }

        guard !candidates.isEmpty else { return [] }

        // Weighted IoU Non-Max Suppression (exact MediaPipe WeightedNonMaxSuppression).
        var remaining = candidates.sorted { $0.score > $1.score }
        var fused: [RawCandidate] = []
        fused.reserveCapacity(min(maxDetections, remaining.count))

        while !remaining.isEmpty && fused.count < maxDetections {
            let best = remaining[0]
            var overlapping: [RawCandidate] = []
            var kept: [RawCandidate] = []
            kept.reserveCapacity(remaining.count)

            for item in remaining {
                if intersectionOverUnion(best, item) > minSuppressionThreshold {
                    overlapping.append(item)
                } else {
                    kept.append(item)
                }
            }

            if !overlapping.isEmpty {
                var totalWeight = 0.0
                var wXMin = 0.0, wYMin = 0.0, wXMax = 0.0, wYMax = 0.0
                var wKps = [SIMD2<Double>](repeating: .zero, count: keypointCount)

                for c in overlapping {
                    let s = c.score
                    totalWeight += s
                    wXMin += c.xmin * s
                    wYMin += c.ymin * s
                    wXMax += c.xmax * s
                    wYMax += c.ymax * s
                    for k in 0..<keypointCount {
                        wKps[k] += c.keypoints[k] * s
                    }
                }

                let invW = 1.0 / max(totalWeight, 1e-12)
                for k in 0..<keypointCount {
                    wKps[k] *= invW
                }

                fused.append(RawCandidate(
                    xmin: wXMin * invW,
                    ymin: wYMin * invW,
                    xmax: wXMax * invW,
                    ymax: wYMax * invW,
                    keypoints: wKps,
                    score: best.score
                ))
            }

            if kept.count == remaining.count { break }
            remaining = kept
        }

        // Remove letterbox padding to recover normalized [0, 1] source-frame coordinates.
        let validW = max(1.0 - 2.0 * letterboxPadX, 1e-6)
        let validH = max(1.0 - 2.0 * letterboxPadY, 1e-6)

        return fused.map { c in
            let x0 = (c.xmin - letterboxPadX) / validW
            let y0 = (c.ymin - letterboxPadY) / validH
            let x1 = (c.xmax - letterboxPadX) / validW
            let y1 = (c.ymax - letterboxPadY) / validH
            let clampedX0 = min(max(x0, 0.0), 1.0)
            let clampedY0 = min(max(y0, 0.0), 1.0)
            let clampedX1 = min(max(x1, clampedX0), 1.0)
            let clampedY1 = min(max(y1, clampedY0), 1.0)

            let unpaddedKps = c.keypoints.map { kp in
                SIMD2<Double>(
                    (kp.x - letterboxPadX) / validW,
                    (kp.y - letterboxPadY) / validH
                )
            }
            return FaceDetection(
                boundingBox: CGRect(
                    x: clampedX0,
                    y: clampedY0,
                    width: clampedX1 - clampedX0,
                    height: clampedY1 - clampedY0
                ),
                keypoints: unpaddedKps,
                score: c.score
            )
        }
    }

    @inline(__always)
    private static func intersectionOverUnion(_ a: RawCandidate, _ b: RawCandidate) -> Double {
        let interX0 = max(a.xmin, b.xmin)
        let interY0 = max(a.ymin, b.ymin)
        let interX1 = min(a.xmax, b.xmax)
        let interY1 = min(a.ymax, b.ymax)
        let interW = max(0.0, interX1 - interX0)
        let interH = max(0.0, interY1 - interY0)
        let interArea = interW * interH
        if interArea <= 0 { return 0.0 }
        let areaA = max(0.0, a.xmax - a.xmin) * max(0.0, a.ymax - a.ymin)
        let areaB = max(0.0, b.xmax - b.xmin) * max(0.0, b.ymax - b.ymin)
        let unionArea = areaA + areaB - interArea
        return unionArea > 1e-12 ? (interArea / unionArea) : 0.0
    }
}

// MARK: - Zero-Model Apple Vision Fallback Detector

/// Zero-model fallback face detector backed by Apple's `VNDetectFaceRectanglesRequest`.
///
/// Converts Vision's bottom-left normalized bounding boxes into Fovea's top-left `[0, 1]`
/// convention and synthesizes approximate 6 BlazeFace keypoints (incorporating Vision's
/// `roll` angle when available) so downstream `FaceROITracker` runs seamlessly without
/// `BlazeFace.mlpackage`.
public final class AppleVisionFaceDetector: @unchecked Sendable {
    public let minConfidence: Double

    public init(minConfidence: Double = 0.5) {
        self.minConfidence = minConfidence
    }

    /// Runs a tiny dummy Vision request to pre-warm Core ML / Espresso JIT overhead.
    public func warmUp() {
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            64,
            64,
            kCVPixelFormatType_32BGRA,
            nil,
            &pb
        )
        if status == kCVReturnSuccess, let buffer = pb {
            _ = try? detect(in: buffer)
        }
    }

    /// Detects faces in `pixelBuffer`, returning results sorted by descending confidence / area.
    public func detect(in pixelBuffer: CVPixelBuffer) throws -> [FaceDetection] {
        let request = VNDetectFaceRectanglesRequest()
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        try handler.perform([request])

        let observations = request.results ?? []
        guard !observations.isEmpty else { return [] }

        let detections: [FaceDetection] = observations.compactMap { obs in
            let conf = Double(obs.confidence)
            guard conf >= minConfidence else { return nil }

            // Vision boundingBox uses bottom-left normalized origin; flip Y to top-left origin.
            let vb = obs.boundingBox
            let x = Double(vb.origin.x)
            let w = Double(vb.size.width)
            let h = Double(vb.size.height)
            let y = 1.0 - Double(vb.origin.y) - h
            let rect = CGRect(x: x, y: y, width: w, height: h)

            // Vision `roll` is counter-clockwise in radians (around camera +Z); negate for clockwise image angle.
            let rollRad = -(obs.roll?.doubleValue ?? 0.0)
            let cx = x + w * 0.5
            let cy = y + h * 0.5
            let cosR = cos(rollRad)
            let sinR = sin(rollRad)

            func rotated(_ rx: Double, _ ry: Double) -> SIMD2<Double> {
                let dx = rx * w
                let dy = ry * h
                return SIMD2<Double>(
                    cx + cosR * dx - sinR * dy,
                    cy + sinR * dx + cosR * dy
                )
            }

            // Approximate canonical 6 MediaPipe keypoints relative to face box center:
            // rightEye, leftEye, noseTip, mouthCenter, rightEar, leftEar
            let keypoints: [SIMD2<Double>] = [
                rotated(-0.19, -0.14),
                rotated(+0.19, -0.14),
                rotated( 0.00, +0.04),
                rotated( 0.00, +0.24),
                rotated(-0.46, -0.04),
                rotated(+0.46, -0.04)
            ]

            return FaceDetection(boundingBox: rect, keypoints: keypoints, score: conf)
        }

        return detections.sorted { lhs, rhs in
            if abs(lhs.score - rhs.score) > 0.05 { return lhs.score > rhs.score }
            let areaL = Double(lhs.boundingBox.width * lhs.boundingBox.height)
            let areaR = Double(rhs.boundingBox.width * rhs.boundingBox.height)
            return areaL > areaR
        }
    }
}
