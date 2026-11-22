import Testing
import Foundation
import CoreGraphics
import CoreVideo
import CoreML
import CryptoKit
import simd
import FoveaCore
import FoveaGeometry
import FoveaVision

// MARK: - Helpers

private func fillIOSurfaceBGRA(
    _ buffer: CVPixelBuffer,
    generator: (_ x: Int, _ y: Int) -> (r: UInt8, g: UInt8, b: UInt8)
) throws {
    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    let base = try #require(CVPixelBufferGetBaseAddress(buffer)).assumingMemoryBound(to: UInt8.self)
    let w = CVPixelBufferGetWidth(buffer)
    let h = CVPixelBufferGetHeight(buffer)
    let bpr = CVPixelBufferGetBytesPerRow(buffer)
    for y in 0..<h {
        let row = base + y * bpr
        for x in 0..<w {
            let c = generator(x, y)
            let off = x * 4
            row[off + 0] = c.b
            row[off + 1] = c.g
            row[off + 2] = c.r
            row[off + 3] = 255
        }
    }
}

private func readRGB(_ buffer: CVPixelBuffer, x: Int, y: Int) throws -> (r: UInt8, g: UInt8, b: UInt8) {
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    let base = try #require(CVPixelBufferGetBaseAddress(buffer)).assumingMemoryBound(to: UInt8.self)
    let bpr = CVPixelBufferGetBytesPerRow(buffer)
    let off = y * bpr + x * 4
    return (r: base[off + 2], g: base[off + 1], b: base[off + 0])
}

// MARK: - 1. MetalNormalizer

@Suite("MetalNormalizer")
struct MetalNormalizerTests {

    @Test("warpPerspectiveNormalize handles identity, non-trivial homography, and photometric gain")
    func warpPerspectiveIdentityAndHomography() throws {
        // Test default normalizer (GPU on Apple Silicon) and verify CPU fallback parity too
        for preferGPU in [true, false] {
            let normalizer = MetalNormalizer(preferGPU: preferGPU)
            let src = try normalizer.allocatePixelBuffer(width: 128, height: 128)
            #expect(CVPixelBufferGetIOSurface(src) != nil, "Allocated buffer must be IOSurface-backed")

            // 4 distinct color quadrants: TL=Red, TR=Green, BL=Blue, BR=Yellow
            try fillIOSurfaceBGRA(src) { x, y in
                switch (x < 64, y < 64) {
                case (true, true):   return (220, 30, 30)
                case (false, true):  return (30, 220, 30)
                case (true, false):  return (30, 30, 220)
                case (false, false): return (220, 220, 30)
                }
            }

            // 1. Identity warp (photometric disabled) preserves all quadrants accurately
            let idOut = try normalizer.warpPerspectiveNormalize(
                from: src,
                inverseHomography: matrix_identity_double3x3,
                outputWidth: 128,
                outputHeight: 128,
                photometric: .disabled
            )
            let tl = try readRGB(idOut, x: 20, y: 20)
            let tr = try readRGB(idOut, x: 100, y: 20)
            let bl = try readRGB(idOut, x: 20, y: 100)
            let br = try readRGB(idOut, x: 100, y: 100)
            #expect(abs(Int(tl.r) - 220) <= 2 && abs(Int(tl.g) - 30) <= 2)
            #expect(abs(Int(tr.g) - 220) <= 2 && abs(Int(tr.r) - 30) <= 2)
            #expect(abs(Int(bl.b) - 220) <= 2 && abs(Int(bl.r) - 30) <= 2)
            #expect(abs(Int(br.r) - 220) <= 2 && abs(Int(br.g) - 220) <= 2)

            // 2. Non-trivial homography: 2x zoom into bottom-right quadrant (sx = 64 + 0.5*ox, sy = 64 + 0.5*oy)
            let zoomBR = simd_double3x3(
                SIMD3(0.5, 0.0, 0.0),
                SIMD3(0.0, 0.5, 0.0),
                SIMD3(64.0, 64.0, 1.0)
            )
            let zoomed = try normalizer.warpPerspectiveNormalize(
                from: src,
                inverseHomography: zoomBR,
                outputWidth: 64,
                outputHeight: 64,
                photometric: .disabled
            )
            let zCenter = try readRGB(zoomed, x: 32, y: 32)
            #expect(abs(Int(zCenter.r) - 220) <= 2 && abs(Int(zCenter.g) - 220) <= 2 && abs(Int(zCenter.b) - 30) <= 2)
        }

        // 3. Photometric exposure stabilization lifts a dark image toward targetLuminance
        let normalizer = MetalNormalizer(preferGPU: true)
        let dark = try normalizer.allocatePixelBuffer(width: 128, height: 128)
        try fillIOSurfaceBGRA(dark) { _, _ in (45, 45, 45) }
        let stabilized = try normalizer.warpPerspectiveNormalize(
            from: dark,
            inverseHomography: matrix_identity_double3x3,
            outputWidth: 128,
            outputHeight: 128,
            photometric: .default
        )
        let darkQual = normalizer.measureCropQuality(dark)
        let stabQual = normalizer.measureCropQuality(stabilized)
        #expect(stabQual.brightness > darkQual.brightness + 0.10)
    }

    @Test("cropRotatedROI accurately extracts rotated square crops matching FaceROI inverse")
    func cropRotatedROI() throws {
        let normalizer = MetalNormalizer(preferGPU: true)
        let src = try normalizer.allocatePixelBuffer(width: 256, height: 256)

        // Place a bright red block at (+40, 0) from (128, 128) and bright green block at (0, +40)
        try fillIOSurfaceBGRA(src) { x, y in
            if abs(x - 168) <= 10 && abs(y - 128) <= 10 { return (240, 10, 10) }
            if abs(x - 128) <= 10 && abs(y - 168) <= 10 { return (10, 240, 10) }
            return (20, 20, 20)
        }

        // Rotate +90° clockwise: source (128, 168) maps to right side of crop (+40, 0),
        // and source (168, 128) maps to top side of crop (0, -40)
        let crop = try normalizer.cropRotatedROI(
            from: src,
            centerX: 128.0,
            centerY: 128.0,
            size: 128.0,
            rotationRad: .pi / 2.0,
            outputWidth: 128,
            outputHeight: 128
        )
        let rightPixel = try readRGB(crop, x: 64 + 40, y: 64)
        let topPixel = try readRGB(crop, x: 64, y: 64 - 40)
        #expect(rightPixel.g > 200 && rightPixel.r < 40, "Green marker should rotate to right side of crop")
        #expect(topPixel.r > 200 && topPixel.g < 40, "Red marker should rotate to top side of crop")

        // Verify FaceROI.projectNormalizedLandmark is exact algebraic inverse
        let roi = FaceROI(centerX: 128, centerY: 128, size: 128, rotationRad: .pi / 2.0)
        let backGreen = roi.projectNormalizedLandmark(SIMD3((64.0 + 40.0) / 128.0, 0.5, 0.0))
        near(backGreen.x, 128.0, 1e-6)
        near(backGreen.y, 168.0, 1e-6)
    }

    @Test("extractRGBPlanarBuffer produces exact NCHW/NHWC Float32 and Float16 normalized tensors")
    func extractRGBPlanarBuffer() throws {
        let normalizer = MetalNormalizer(preferGPU: true)
        let src = try normalizer.allocatePixelBuffer(width: 32, height: 24)
        try fillIOSurfaceBGRA(src) { _, _ in (204, 102, 51) } // R=0.8, G=0.4, B=0.2

        // 1. NCHW Float32 [0, 1]
        let nchw = try normalizer.extractRGBPlanarBuffer(
            from: src,
            normalization: .zeroToOne,
            dataType: .float32,
            layout: .nchw
        )
        #expect(nchw.shape.map(\.intValue) == [1, 3, 24, 32])
        let nchwVals = MLMultiArrayIO.readFloats(nchw)
        let plane = 24 * 32
        near(Double(nchwVals[0]), 204.0 / 255.0, 1e-3)
        near(Double(nchwVals[plane]), 102.0 / 255.0, 1e-3)
        near(Double(nchwVals[2 * plane]), 51.0 / 255.0, 1e-3)

        // 2. NHWC Float32 ImageNet
        let nhwc = try normalizer.extractRGBPlanarBuffer(
            from: src,
            normalization: .imageNet,
            dataType: .float32,
            layout: .nhwc
        )
        #expect(nhwc.shape.map(\.intValue) == [1, 24, 32, 3])
        let nhwcVals = MLMultiArrayIO.readFloats(nhwc)
        near(Double(nhwcVals[0]), (0.8 - 0.485) / 0.229, 1e-2)
        near(Double(nhwcVals[1]), (0.4 - 0.456) / 0.224, 1e-2)
        near(Double(nhwcVals[2]), (0.2 - 0.406) / 0.225, 1e-2)

        // 3. NCHW Float16 [-1, 1]
        let f16 = try normalizer.extractRGBPlanarBuffer(
            from: src,
            normalization: .minusOneToOne,
            dataType: .float16,
            layout: .nchw
        )
        #expect(f16.dataType == .float16)
        let f16Vals = MLMultiArrayIO.readFloats(f16)
        near(Double(f16Vals[0]), 0.6, 1e-2)
        near(Double(f16Vals[plane]), -0.2, 1e-2)
        near(Double(f16Vals[2 * plane]), -0.6, 1e-2)
    }

    @Test("measureCropQuality distinguishes sharp vs flat/blurry crops and measures brightness")
    func measureCropQuality() throws {
        let normalizer = MetalNormalizer(preferGPU: true)
        let sharp = try normalizer.allocatePixelBuffer(width: 224, height: 224)
        let flat = try normalizer.allocatePixelBuffer(width: 224, height: 224)
        try fillIOSurfaceBGRA(sharp) { x, y in
            let v: UInt8 = (((x / 4) + (y / 4)) % 2 == 0) ? 230 : 30
            return (v, v, v)
        }
        try fillIOSurfaceBGRA(flat) { _, _ in (128, 128, 128) }

        let qSharp = normalizer.measureCropQuality(sharp)
        let qFlat = normalizer.measureCropQuality(flat)
        #expect(qSharp.sharpness > 0.05)
        near(qFlat.sharpness, 0.0, 1e-6)
        near(qFlat.brightness, 128.0 / 255.0, 0.02)
    }
}

// MARK: - 2. BlazeFaceRunner

@Suite("BlazeFaceRunner Anchor Generation, Decoding & NMS")
struct BlazeFaceRunnerTests {

    @Test("Generates exact 896 short-range SSD anchors (512 + 384)")
    func anchorGeneration() {
        let anchors = BlazeFaceRunner.generateShortRangeAnchors()
        #expect(anchors.count == 896)

        // Layer 0: 16x16 grid x 2 anchors/cell = 512
        near(anchors[0].xCenter, 0.5 / 16.0, 1e-12)
        near(anchors[0].yCenter, 0.5 / 16.0, 1e-12)
        near(anchors[1].xCenter, 0.5 / 16.0, 1e-12)
        near(anchors[511].xCenter, 15.5 / 16.0, 1e-12)
        near(anchors[511].yCenter, 15.5 / 16.0, 1e-12)

        // Layer 1: 8x8 grid x 6 anchors/cell = 384
        near(anchors[512].xCenter, 0.5 / 8.0, 1e-12)
        near(anchors[512].yCenter, 0.5 / 8.0, 1e-12)
        near(anchors[517].xCenter, 0.5 / 8.0, 1e-12)
        near(anchors[895].xCenter, 7.5 / 8.0, 1e-12)
        near(anchors[895].yCenter, 7.5 / 8.0, 1e-12)

        for a in anchors {
            near(a.width, 1.0, 1e-12)
            near(a.height, 1.0, 1e-12)
        }
    }

    @Test("Synthetic regressor/score decoding, weighted NMS, and letterbox unpadding")
    func decodingWeightedNMSAndLetterbox() throws {
        let anchors = BlazeFaceRunner.generateShortRangeAnchors()
        let scale = 128.0
        var regs = [Float](repeating: 0, count: anchors.count * 16)
        var scores = [Float](repeating: -10.0, count: anchors.count)

        func setDetection(
            anchorIndex i: Int,
            logit: Float,
            cx: Double, cy: Double, w: Double, h: Double,
            kps: [SIMD2<Double>]
        ) {
            let a = anchors[i]
            scores[i] = logit
            let off = i * 16
            regs[off + 0] = Float((cx - a.xCenter) * scale)
            regs[off + 1] = Float((cy - a.yCenter) * scale)
            regs[off + 2] = Float(w * scale)
            regs[off + 3] = Float(h * scale)
            for k in 0..<6 {
                regs[off + 4 + k * 2 + 0] = Float((kps[k].x - a.xCenter) * scale)
                regs[off + 4 + k * 2 + 1] = Float((kps[k].y - a.yCenter) * scale)
            }
        }

        let kpsA: [SIMD2<Double>] = [
            SIMD2(0.45, 0.46), SIMD2(0.55, 0.46), SIMD2(0.50, 0.51),
            SIMD2(0.50, 0.56), SIMD2(0.41, 0.50), SIMD2(0.59, 0.50),
        ]
        let kpsB: [SIMD2<Double>] = kpsA.map { $0 + SIMD2(0.02, 0.0) }
        let kpsFar: [SIMD2<Double>] = [
            SIMD2(0.13, 0.46), SIMD2(0.17, 0.46), SIMD2(0.15, 0.50),
            SIMD2(0.15, 0.54), SIMD2(0.11, 0.50), SIMD2(0.19, 0.50),
        ]

        // Two heavily overlapping detections around (0.50, 0.50) -> fused via weighted NMS
        setDetection(anchorIndex: 512, logit: 4.0, cx: 0.50, cy: 0.50, w: 0.20, h: 0.20, kps: kpsA)
        setDetection(anchorIndex: 513, logit: 1.0, cx: 0.52, cy: 0.50, w: 0.20, h: 0.20, kps: kpsB)
        // One distant non-overlapping face at (0.15, 0.50) -> kept separately
        setDetection(anchorIndex: 600, logit: 2.0, cx: 0.15, cy: 0.50, w: 0.12, h: 0.12, kps: kpsFar)

        let detections = try BlazeFaceRunner.decodeDetections(
            regressors: regs,
            classificators: scores,
            anchors: anchors,
            scale: scale,
            letterboxPadX: 0.0,
            letterboxPadY: 0.0
        )
        #expect(detections.count == 2)
        // Sorted by descending score
        #expect(detections[0].score > detections[1].score)

        // Weighted average center for fused detection 0
        let s1 = 1.0 / (1.0 + exp(-4.0))
        let s2 = 1.0 / (1.0 + exp(-1.0))
        let expectedCenterX = (0.50 * s1 + 0.52 * s2) / (s1 + s2)
        near(Double(detections[0].boundingBox.midX), expectedCenterX, 1e-4, "Weighted NMS center X")
        near(Double(detections[1].boundingBox.midX), 0.15, 1e-4)

        // Letterbox unpadding for 16:9 (1920x1080 -> padY = 0.21875)
        let padY = (1.0 - 1080.0 / 1920.0) * 0.5
        let unpadded = try BlazeFaceRunner.decodeDetections(
            regressors: regs,
            classificators: scores,
            anchors: anchors,
            scale: scale,
            letterboxPadX: 0.0,
            letterboxPadY: padY
        )
        #expect(unpadded.count == 2)
        // Center y = 0.5 stays 0.5, while height stretches by 1 / (1 - 2*padY) = 1920/1080
        near(Double(unpadded[0].boundingBox.midY), 0.5, 1e-4)
        near(Double(unpadded[0].boundingBox.height), 0.20 * (1920.0 / 1080.0), 1e-4)
    }
}

// MARK: - 3. FaceBlendshapes

@Suite("FaceBlendshapes Integrity")
struct FaceBlendshapesTests {

    @Test("Exact 146 landmark subset indices, 52 category names, and named properties")
    func subsetIndicesAndNamedProperties() {
        let subset = FaceBlendshapes.landmarkSubsetIndices
        #expect(subset.count == 146)
        #expect(Set(subset).count == 146)
        #expect(subset == subset.sorted())
        #expect(subset.first == 0)
        #expect(subset.last == 477)
        for irisIdx in 468...477 {
            #expect(subset.contains(irisIdx), "Iris index \(irisIdx) must be included in 146 subset")
        }

        let names = FaceBlendshapes.categoryNames
        #expect(names.count == 52)
        #expect(Set(names).count == 52)
        #expect(names[0] == "_neutral")
        #expect(names[3] == "browInnerUp")
        #expect(names[9] == "eyeBlinkLeft")
        #expect(names[10] == "eyeBlinkRight")
        #expect(names[25] == "jawOpen")
        #expect(names[44] == "mouthSmileLeft")
        #expect(names[45] == "mouthSmileRight")
        #expect(names[51] == "noseSneerRight")

        // Populate unique values and verify all named properties & subscript agree
        let scores = (0..<52).map { Double($0) / 51.0 }
        let bs = FaceBlendshapes(scores: scores)
        #expect(bs.allScores.count == 52)
        #expect(bs.asDictionary.count == 52)

        near(bs.neutral, 0.0, 1e-12)
        near(bs.browInnerUp, bs["browInnerUp"] ?? -1, 1e-12)
        near(bs.browInnerUp, 3.0 / 51.0, 1e-12)
        near(bs.eyeBlinkLeft, bs["eyeBlinkLeft"] ?? -1, 1e-12)
        near(bs.eyeBlinkLeft, 9.0 / 51.0, 1e-12)
        near(bs.eyeBlinkRight, bs["eyeBlinkRight"] ?? -1, 1e-12)
        near(bs.eyeBlinkRight, 10.0 / 51.0, 1e-12)
        near(bs.jawOpen, bs["jawOpen"] ?? -1, 1e-12)
        near(bs.jawOpen, 25.0 / 51.0, 1e-12)
        near(bs.mouthSmileLeft, 44.0 / 51.0, 1e-12)
        near(bs.mouthSmileRight, 45.0 / 51.0, 1e-12)
        #expect(!bs.isBlinking(threshold: 0.5))

        var blinkingScores = [Double](repeating: 0, count: 52)
        blinkingScores[9] = 1.4 // clamps to 1.0
        let blinking = FaceBlendshapes(scores: blinkingScores)
        near(blinking.eyeBlinkLeft, 1.0, 1e-12)
        #expect(blinking.isBlinking(threshold: 0.5))

        // Verify 146x2 = 292 float tensor extraction order
        let dummyLandmarks = (0..<478).map { SIMD3<Double>(Double($0), Double($0) * 2.0, 0.0) }
        let tensor = FaceLandmarkerRunner.extractBlendshapeInputTensorData(
            from: dummyLandmarks,
            imageWidth: 1000,
            imageHeight: 1000
        )
        #expect(tensor.count == 292)
        near(Double(tensor[0]), 0.0, 1e-6)
        near(Double(tensor[290]), 477.0, 1e-6)
        near(Double(tensor[291]), 954.0, 1e-6)
    }
}

// MARK: - 4. FaceROITracker

@Suite("FaceROITracker")
struct FaceROITrackerTests {

    private func syntheticLandmarks(centerX: Double, centerY: Double, halfSize: Double = 80.0) -> [SIMD3<Double>] {
        var pts = [SIMD3<Double>](repeating: SIMD3(centerX, centerY, 0), count: 478)
        pts[0] = SIMD3(centerX - halfSize, centerY - halfSize, 0)
        pts[1] = SIMD3(centerX + halfSize, centerY + halfSize, 0)
        // Eye corners 33 (left in image) -> 263 (right in image) horizontal
        pts[33] = SIMD3(centerX - 35, centerY - 10, 0)
        pts[263] = SIMD3(centerX + 35, centerY - 10, 0)
        return pts
    }

    @Test("Motion-adaptive smoothing + 30-frame and low-presence redetection cadence")
    func smoothingAndRedetectCadence() throws {
        var tracker = FaceROITracker(redetectInterval: 30, minPresenceScore: 0.65)
        #expect(tracker.needsRedetection)

        let det = FaceDetection(
            boundingBox: CGRect(x: 0.4, y: 0.3, width: 0.2, height: 0.25),
            keypoints: [
                SIMD2(0.46, 0.38), SIMD2(0.54, 0.38), SIMD2(0.50, 0.43),
                SIMD2(0.50, 0.49), SIMD2(0.41, 0.42), SIMD2(0.59, 0.42),
            ],
            score: 0.96
        )
        let initROI = tracker.update(fromDetection: det, imageWidth: 1000, imageHeight: 800)
        #expect(tracker.framesSinceDetection == 0)
        // Note: lastPresenceScore starts at 0 until first landmark update; verify landmark flow sets presence high
        let lmBase = syntheticLandmarks(centerX: initROI.centerX, centerY: initROI.centerY, halfSize: 100)
        let r1Opt = tracker.update(fromLandmarks: lmBase, presenceScore: 0.95)
        let r1 = try #require(r1Opt)
        #expect(!tracker.needsRedetection)
        #expect(tracker.framesSinceDetection == 1)

        // Small jitter (+2 px): low alpha ≈ baseAlpha (0.25) dampens jitter strongly
        let lmSmall = syntheticLandmarks(centerX: r1.centerX + 2.0, centerY: r1.centerY, halfSize: 100)
        let rSmallOpt = tracker.update(fromLandmarks: lmSmall, presenceScore: 0.95)
        let rSmall = try #require(rSmallOpt)
        let smallStepRatio = (rSmall.centerX - r1.centerX) / 2.0
        #expect(smallStepRatio < 0.35, "Small jitter should use tight alpha, got \(smallStepRatio)")

        // Large head jump (+120 px): high alpha ramps near maxAlpha (0.88)
        let lmJump = syntheticLandmarks(centerX: rSmall.centerX + 120.0, centerY: rSmall.centerY, halfSize: 100)
        let rJumpOpt = tracker.update(fromLandmarks: lmJump, presenceScore: 0.95)
        let rJump = try #require(rJumpOpt)
        let largeStepRatio = (rJump.centerX - rSmall.centerX) / 120.0
        #expect(largeStepRatio > 0.75, "Fast motion should ramp alpha toward maxAlpha, got \(largeStepRatio)")

        // 30-frame periodic redetection cadence
        _ = tracker.update(fromDetection: det, imageWidth: 1000, imageHeight: 800)
        for frame in 1...29 {
            _ = tracker.update(fromLandmarks: lmBase, presenceScore: 0.95)
            #expect(tracker.framesSinceDetection == frame)
            #expect(!tracker.needsRedetection)
        }
        _ = tracker.update(fromLandmarks: lmBase, presenceScore: 0.95)
        #expect(tracker.framesSinceDetection == 30)
        #expect(tracker.needsRedetection, "30th frame must trigger periodic redetection")

        // Acknowledging healthy landmark tracking resets counter WITHOUT perturbing currentROI
        let roiBeforeAck = tracker.currentROI
        tracker.acknowledgeHealthyTracking()
        #expect(tracker.framesSinceDetection == 0)
        #expect(!tracker.needsRedetection)
        #expect(tracker.currentROI == roiBeforeAck, "Healthy landmark ROI must not be shifted by periodic counter rollover")

        // Low-presence drop triggers immediate redetection
        _ = tracker.update(fromDetection: det, imageWidth: 1000, imageHeight: 800)
        _ = tracker.update(fromLandmarks: lmBase, presenceScore: 0.95)
        #expect(!tracker.needsRedetection)

        let lost = tracker.update(fromLandmarks: lmBase, presenceScore: 0.30)
        #expect(lost == nil)
        #expect(tracker.currentROI == nil)
        #expect(tracker.needsRedetection)
    }
}

// MARK: - 5. MobileOneGazeRunner

@Suite("MobileOneGazeRunner 90-Bin Softmax & Heteroscedastic σ")
struct MobileOneGazeRunnerTests {

    @Test("Sharp peak gives accurate expectation & small σ; flat distribution gives large σ & entropy ≈ 1")
    func binDistributionDecoding() {
        // 1. Sharp peak at bin 45 -> 45 * 4 - 180 = 0°
        var sharpZero = [Double](repeating: 0.0, count: 90)
        sharpZero[45] = 20.0
        let resZero = MobileOneGazeRunner.decodeBinDistribution(logits: sharpZero)
        near(resZero.angle.degrees.value, 0.0, 1e-3)
        #expect(resZero.sigma.value <= 1.0)
        #expect(resZero.normalizedEntropy < 0.05)

        // 2. Two-bin split peak at bin 50 (+20°) and bin 51 (+24°) -> expectation +22°, σ ≈ 2°
        var splitPeak = [Double](repeating: -20.0, count: 90)
        splitPeak[50] = 10.0
        splitPeak[51] = 10.0
        let resSplit = MobileOneGazeRunner.decodeBinDistribution(logits: splitPeak)
        near(resSplit.angle.degrees.value, 22.0, 1e-3)
        near(resSplit.sigma.value, 2.0, 0.05)

        // 3. Flat/uniform distribution -> large σ (~103.9°) and normalized entropy == 1.0
        let flat = [Double](repeating: 0.0, count: 90)
        let resFlat = MobileOneGazeRunner.decodeBinDistribution(logits: flat)
        #expect(resFlat.sigma.value > 90.0, "Flat distribution must yield large uncertainty, got \(resFlat.sigma.value)°")
        near(resFlat.normalizedEntropy, 1.0, 1e-6)
        #expect(resFlat.sigma.value > resZero.sigma.value * 50.0)

        // 4. Numerical stability with large shifted logits (+1000)
        let shifted = sharpZero.map { $0 + 1000.0 }
        let resShifted = MobileOneGazeRunner.decodeBinDistribution(logits: shifted)
        near(resShifted.angle.degrees.value, resZero.angle.degrees.value, 1e-9)
        near(resShifted.sigma.value, resZero.sigma.value, 1e-9)
    }
}

// MARK: - 6. ModelManifest & SHA-256 Verification

@Suite("ModelManifest & SHA-256 Verification")
struct ModelManifestTests {

    @Test("Decodes manifest JSON with slot aliases and structured/string conventions")
    func manifestJSONDecoding() throws {
        let json = """
        {
          "schemaVersion": 1,
          "models": [
            {
              "slot": "face_detector",
              "name": "BlazeFace Short-Range",
              "filename": "BlazeFace.mlpackage",
              "version": "1.0.0",
              "license": "Apache-2.0",
              "sha256": "abc123",
              "inputName": "image",
              "inputType": "image",
              "inputShape": [1, 3, 128, 128],
              "outputNames": ["regressors", "classificators"],
              "convention": "xywh_896_anchors"
            },
            {
              "slot": "gazeMobileOne",
              "name": "MobileOne-S0 Gaze",
              "filename": "MobileOneGaze.mlpackage",
              "version": "1.2.0",
              "license": "MIT",
              "sha256": "def456",
              "inputName": "input",
              "inputType": "multiArray",
              "inputShape": [1, 3, 224, 224],
              "outputNames": ["yaw_logits", "pitch_logits"],
              "convention": {
                "angleOrder": "yaw_pitch",
                "units": "degrees",
                "binCount": 90,
                "binWidthDegrees": 4.0,
                "binOffsetDegrees": -180.0,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225]
              }
            }
          ]
        }
        """
        let manifest = try JSONDecoder().decode(ModelManifest.self, from: Data(json.utf8))
        #expect(manifest.schemaVersion == 1)
        #expect(manifest.models.count == 2)

        let det = try #require(manifest.entry(for: .faceDetector))
        #expect(det.filename == "BlazeFace.mlpackage")
        #expect(det.convention?.label == "xywh_896_anchors")

        let gaze = try #require(manifest.entry(for: .gazeMobileOne))
        #expect(gaze.convention?.binCount == 90)
        near(gaze.convention?.binWidthDegrees ?? 0, 4.0, 1e-9)
        near(gaze.convention?.binOffsetDegrees ?? 0, -180.0, 1e-9)
        #expect(gaze.convention?.mean == [0.485, 0.456, 0.406])
    }

    @Test("contentSHA256 matches CryptoKit SHA256 and detects tampering under strict ChecksumPolicy")
    func sha256VerificationAndStrictPolicy() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("fovea-manifest-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        // 1. Single-file SHA-256 matches CryptoKit directly
        let payload = Data("Fovea CoreML verification payload 2026".utf8)
        let singleFile = tempDir.appendingPathComponent("weights.bin")
        try payload.write(to: singleFile)
        let expectedHex = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        let computedHex = try ModelRegistry.contentSHA256(at: singleFile)
        #expect(computedHex == expectedHex)

        // 2. Directory (.mlpackage) SHA-256 is deterministic and sensitive to single-byte mutation
        let pkgDir = tempDir.appendingPathComponent("BlazeFace.mlpackage", isDirectory: true)
        try FileManager.default.createDirectory(at: pkgDir, withIntermediateDirectories: true)
        let fileA = pkgDir.appendingPathComponent("Manifest.json")
        let fileB = pkgDir.appendingPathComponent("weights.bin")
        try Data("{\"v\":1}".utf8).write(to: fileA)
        try Data([1, 2, 3, 4]).write(to: fileB)

        let hash1 = try ModelRegistry.contentSHA256(at: pkgDir)
        let hash2 = try ModelRegistry.contentSHA256(at: pkgDir)
        #expect(hash1 == hash2)
        #expect(hash1.count == 64)

        try Data([1, 2, 3, 5]).write(to: fileB)
        let hashMutated = try ModelRegistry.contentSHA256(at: pkgDir)
        #expect(hashMutated != hash1)

        // 3. ModelRegistry strict checksum policy rejects mismatch before CoreML compilation
        let manifest = ModelManifest(models: [
            ModelEntry(
                slot: .faceDetector,
                name: "BlazeFace",
                filename: "BlazeFace.mlpackage",
                sha256: String(repeating: "0", count: 64)
            )
        ])
        let registry = ModelRegistry(
            uncheckedModelsDirectory: tempDir,
            compiledCacheDirectory: tempDir.appendingPathComponent("cache", isDirectory: true),
            checksumPolicy: .strict,
            manifest: manifest
        )
        #expect(throws: ModelRegistryError.self) {
            _ = try registry.load(slot: .faceDetector)
        }
    }
}
