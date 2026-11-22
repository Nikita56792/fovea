import Foundation
import CoreML
import CoreVideo
import CoreImage
import Metal
import Accelerate
import simd
import os
import FoveaCore

// MARK: - Configuration & Output Types

/// Photometric exposure stabilization applied inside `warpPerspectiveNormalize`.
///
/// macOS webcams lack manual exposure lock (`docs/HARDWARE_FINDINGS.md §4`), causing
/// sudden auto-exposure shifts whenever screen brightness changes. Soft gain/bias
/// stabilization pulls warped face crop mean luminance toward `targetLuminance`
/// without clipping highlights.
public struct PhotometricConfig: Sendable, Equatable, Codable {
    public var enabled: Bool
    /// Desired mean linear luminance in `[0, 1]` (default 0.48).
    public var targetLuminance: Float
    /// Maximum multiplicative exposure gain.
    public var maxGain: Float
    /// Minimum multiplicative exposure gain.
    public var minGain: Float
    /// Blend strength in `[0, 1]` between raw luminance (0) and full correction (1).
    public var blendStrength: Float
    /// Maximum additive luminance bias clamp.
    public var biasClamp: Float

    public init(
        enabled: Bool = true,
        targetLuminance: Float = 0.48,
        maxGain: Float = 1.85,
        minGain: Float = 0.55,
        blendStrength: Float = 0.70,
        biasClamp: Float = 0.12
    ) {
        self.enabled = enabled
        self.targetLuminance = targetLuminance
        self.maxGain = maxGain
        self.minGain = minGain
        self.blendStrength = blendStrength
        self.biasClamp = biasClamp
    }

    public static let `default` = PhotometricConfig()
    public static let disabled = PhotometricConfig(enabled: false)
}

/// Per-channel normalization for RGB `MLMultiArray` extraction:
/// `out_c = (pixel_u8 * scale - mean[c]) / std[c]`.
public struct ChannelNormalization: Sendable, Equatable {
    public var scale: Float
    public var mean: SIMD3<Float>
    public var std: SIMD3<Float>

    public init(
        scale: Float = 1.0 / 255.0,
        mean: SIMD3<Float> = .zero,
        std: SIMD3<Float> = SIMD3<Float>(1, 1, 1)
    ) {
        self.scale = scale
        self.mean = mean
        self.std = std
    }

    /// `[0, 1]` RGB float scaling (MediaPipe FaceLandmarker).
    public static let zeroToOne = ChannelNormalization(
        scale: 1.0 / 255.0,
        mean: SIMD3<Float>(0, 0, 0),
        std: SIMD3<Float>(1, 1, 1)
    )

    /// `[-1, 1]` RGB float scaling (MediaPipe BlazeFace).
    public static let minusOneToOne = ChannelNormalization(
        scale: 1.0 / 255.0,
        mean: SIMD3<Float>(0.5, 0.5, 0.5),
        std: SIMD3<Float>(0.5, 0.5, 0.5)
    )

    /// Standard ImageNet normalization (UniGaze, MobileOneGaze).
    public static let imageNet = ChannelNormalization(
        scale: 1.0 / 255.0,
        mean: SIMD3<Float>(0.485, 0.456, 0.406),
        std: SIMD3<Float>(0.229, 0.224, 0.225)
    )
}

/// Tensor memory layout for RGB extraction into `MLMultiArray`.
public enum TensorChannelLayout: Sendable, Equatable {
    /// `[1, 3, H, W]` (PyTorch / Core ML standard).
    case nchw
    /// `[1, H, W, 3]` (TFLite channels-last).
    case nhwc
}

/// Result of letterboxing a rectangular camera frame into a square buffer.
public struct LetterboxedFrame: @unchecked Sendable {
    public let pixelBuffer: CVPixelBuffer
    /// Normalized horizontal padding fraction on each side (`0` when `width >= height`).
    public let padX: Double
    /// Normalized vertical padding fraction on each side (`0` when `height >= width`).
    public let padY: Double
    public let sourceWidth: Int
    public let sourceHeight: Int
    public let outputSize: Int
}

public enum MetalNormalizerError: Error, LocalizedError, Sendable {
    case pixelBufferCreationFailed(Int, Int, CVReturn)
    case unsupportedPixelFormat(OSType)
    case textureCreationFailed(CVReturn)
    case commandBufferFailed(String)
    case multiArrayAllocationFailed(String)

    public var errorDescription: String? {
        switch self {
        case .pixelBufferCreationFailed(let w, let h, let status):
            return "Failed to allocate \(w)x\(h) BGRA CVPixelBuffer (status \(status))"
        case .unsupportedPixelFormat(let format):
            return "Unsupported CVPixelBuffer pixel format: \(format)"
        case .textureCreationFailed(let status):
            return "CVMetalTextureCache failed to bind texture (status \(status))"
        case .commandBufferFailed(let detail):
            return "Metal command execution failed: \(detail)"
        case .multiArrayAllocationFailed(let detail):
            return "Failed to allocate MLMultiArray: \(detail)"
        }
    }
}

// MARK: - Metal Uniform Structs (Explicit C Layout)

private struct WarpUniforms {
    var col0: SIMD4<Float>
    var col1: SIMD4<Float>
    var col2: SIMD4<Float>
    var outWidth: UInt32
    var outHeight: UInt32
    var srcWidth: UInt32
    var srcHeight: UInt32
    var targetLuminance: Float
    var minGain: Float
    var maxGain: Float
    var blendStrength: Float
    var biasClamp: Float
    var enablePhotometric: UInt32
    var _pad0: UInt32 = 0
    var _pad1: UInt32 = 0
}

private struct PhotometricStats {
    var meanLuma: Float
    var gain: Float
    var bias: Float
    var _pad: Float
}

private struct CropROIUniforms {
    var centerX: Float
    var centerY: Float
    var size: Float
    var cosAngle: Float
    var sinAngle: Float
    var outWidth: UInt32
    var outHeight: UInt32
    var srcWidth: UInt32
    var srcHeight: UInt32
    var _pad0: UInt32 = 0
    var _pad1: UInt32 = 0
    var _pad2: UInt32 = 0
}

private struct ExtractUniforms {
    var scale: Float
    var meanR: Float
    var meanG: Float
    var meanB: Float
    var invStdR: Float
    var invStdG: Float
    var invStdB: Float
    var width: UInt32
    var height: UInt32
    var isNHWC: UInt32
    var _pad0: UInt32 = 0
    var _pad1: UInt32 = 0
}

// MARK: - Embedded Metal Shading Language (Zero-Xcode-Build-Phase)

private let foveaMetalShaderSource = """
#include <metal_stdlib>
using namespace metal;

struct WarpUniforms {
    float4 col0;
    float4 col1;
    float4 col2;
    uint outWidth;
    uint outHeight;
    uint srcWidth;
    uint srcHeight;
    float targetLuminance;
    float minGain;
    float maxGain;
    float blendStrength;
    float biasClamp;
    uint enablePhotometric;
    uint _pad0;
    uint _pad1;
};

struct PhotometricStats {
    float meanLuma;
    float gain;
    float bias;
    float _pad;
};

struct CropROIUniforms {
    float centerX;
    float centerY;
    float size;
    float cosAngle;
    float sinAngle;
    uint outWidth;
    uint outHeight;
    uint srcWidth;
    uint srcHeight;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct ExtractUniforms {
    float scale;
    float meanR;
    float meanG;
    float meanB;
    float invStdR;
    float invStdG;
    float invStdB;
    uint width;
    uint height;
    uint isNHWC;
    uint _pad0;
    uint _pad1;
};

// Samples a sparse 16x16 grid across the warped output crop in a single 256-thread
// workgroup to compute mean Rec.709 luminance and photometric gain/bias in ~0.02 ms.
kernel void sampleWarpedLuminance(
    texture2d<float, access::sample> srcTex [[texture(0)]],
    constant WarpUniforms& u [[buffer(0)]],
    device PhotometricStats* stats [[buffer(1)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint linearTid [[thread_index_in_threadgroup]]
) {
    threadgroup float lumaSum[256];
    threadgroup float validSum[256];

    float ox = ((float(tid.x) + 0.5f) / 16.0f) * float(u.outWidth) - 0.5f;
    float oy = ((float(tid.y) + 0.5f) / 16.0f) * float(u.outHeight) - 0.5f;

    float3 h = u.col0.xyz * ox + u.col1.xyz * oy + u.col2.xyz;
    float invW = (abs(h.z) > 1e-7f) ? (1.0f / h.z) : 0.0f;
    float sx = h.x * invW;
    float sy = h.y * invW;

    float luma = 0.0f;
    float valid = 0.0f;
    if (invW != 0.0f && sx >= 0.0f && sy >= 0.0f && sx < float(u.srcWidth) && sy < float(u.srcHeight)) {
        constexpr sampler s(coord::pixel, filter::linear, address::clamp_to_edge);
        float4 c = srcTex.sample(s, float2(sx + 0.5f, sy + 0.5f));
        // BGRA texture reads as RGBA in Metal (.r = R, .g = G, .b = B).
        luma = dot(c.rgb, float3(0.2126f, 0.7152f, 0.0722f));
        valid = 1.0f;
    }

    lumaSum[linearTid] = luma;
    validSum[linearTid] = valid;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (linearTid < stride) {
            lumaSum[linearTid] += lumaSum[linearTid + stride];
            validSum[linearTid] += validSum[linearTid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (linearTid == 0) {
        float count = max(validSum[0], 1.0f);
        float meanLuma = lumaSum[0] / count;
        if (u.enablePhotometric != 0 && validSum[0] >= 16.0f && meanLuma > 0.02f) {
            float rawGain = u.targetLuminance / max(meanLuma, 0.05f);
            float blendedGain = mix(1.0f, rawGain, clamp(u.blendStrength, 0.0f, 1.0f));
            float gain = clamp(blendedGain, u.minGain, u.maxGain);
            float residual = u.targetLuminance - meanLuma * gain;
            float bias = clamp(residual * 0.25f, -u.biasClamp, u.biasClamp);
            stats->meanLuma = meanLuma;
            stats->gain = gain;
            stats->bias = bias;
            stats->_pad = 0.0f;
        } else {
            stats->meanLuma = meanLuma;
            stats->gain = 1.0f;
            stats->bias = 0.0f;
            stats->_pad = 0.0f;
        }
    }
}

// Perspective warp via inverse homography W_inv with bilinear sampling and optional
// soft photometric stabilization. Pixel center convention: integer (x, y) is center
// of pixel (x, y), matching OpenCV warpPerspective and K_n * S * R_n * K^-1.
kernel void warpPerspectiveNormalize(
    texture2d<float, access::sample> srcTex [[texture(0)]],
    texture2d<float, access::write> dstTex [[texture(1)]],
    constant WarpUniforms& u [[buffer(0)]],
    const device PhotometricStats* stats [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.outWidth || gid.y >= u.outHeight) {
        return;
    }

    float ox = float(gid.x);
    float oy = float(gid.y);
    float3 h = u.col0.xyz * ox + u.col1.xyz * oy + u.col2.xyz;

    float4 outColor = float4(0.0f, 0.0f, 0.0f, 1.0f);
    if (abs(h.z) > 1e-7f) {
        float sx = h.x / h.z;
        float sy = h.y / h.z;
        if (sx >= -0.5f && sy >= -0.5f && sx <= float(u.srcWidth) - 0.5f && sy <= float(u.srcHeight) - 0.5f) {
            constexpr sampler s(coord::pixel, filter::linear, address::clamp_to_zero);
            float4 sampled = srcTex.sample(s, float2(sx + 0.5f, sy + 0.5f));
            float3 rgb = sampled.rgb;
            if (u.enablePhotometric != 0) {
                rgb = clamp(rgb * stats->gain + stats->bias, 0.0f, 1.0f);
            }
            outColor = float4(rgb, 1.0f);
        }
    }

    dstTex.write(outColor, gid);
}

// Extracts an eye-aligned rotated square ROI (or centered letterboxed square when rotation=0)
// directly from full camera BGRA texture into an output BGRA texture.
kernel void cropRotatedROI(
    texture2d<float, access::sample> srcTex [[texture(0)]],
    texture2d<float, access::write> dstTex [[texture(1)]],
    constant CropROIUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.outWidth || gid.y >= u.outHeight) {
        return;
    }

    float nx = (float(gid.x) + 0.5f) / float(u.outWidth) - 0.5f;
    float ny = (float(gid.y) + 0.5f) / float(u.outHeight) - 0.5f;
    float dx = nx * u.size;
    float dy = ny * u.size;

    float sx = u.centerX + u.cosAngle * dx - u.sinAngle * dy;
    float sy = u.centerY + u.sinAngle * dx + u.cosAngle * dy;

    float4 outColor = float4(0.0f, 0.0f, 0.0f, 1.0f);
    if (sx >= 0.0f && sy >= 0.0f && sx < float(u.srcWidth) && sy < float(u.srcHeight)) {
        constexpr sampler s(coord::pixel, filter::linear, address::clamp_to_edge);
        float4 sampled = srcTex.sample(s, float2(sx, sy));
        outColor = float4(sampled.rgb, 1.0f);
    }

    dstTex.write(outColor, gid);
}

// Extracts normalized RGB Float32 tensor (NCHW or NHWC) directly from a BGRA Metal texture.
kernel void extractRGBFloat32(
    texture2d<float, access::read> srcTex [[texture(0)]],
    device float* outBuf [[buffer(0)]],
    constant ExtractUniforms& u [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }

    float4 c = srcTex.read(gid);
    // Metal texture reads BGRA8Unorm in [0, 1] already divided by 255.
    float rawScale = u.scale * 255.0f;
    float r = (c.r * rawScale - u.meanR) * u.invStdR;
    float g = (c.g * rawScale - u.meanG) * u.invStdG;
    float b = (c.b * rawScale - u.meanB) * u.invStdB;

    uint pixelIndex = gid.y * u.width + gid.x;
    if (u.isNHWC != 0) {
        uint base = pixelIndex * 3u;
        outBuf[base + 0u] = r;
        outBuf[base + 1u] = g;
        outBuf[base + 2u] = b;
    } else {
        uint planeSize = u.width * u.height;
        outBuf[0u * planeSize + pixelIndex] = r;
        outBuf[1u * planeSize + pixelIndex] = g;
        outBuf[2u * planeSize + pixelIndex] = b;
    }
}

// Extracts normalized RGB Float16 tensor (NCHW or NHWC) directly from a BGRA Metal texture.
kernel void extractRGBFloat16(
    texture2d<float, access::read> srcTex [[texture(0)]],
    device half* outBuf [[buffer(0)]],
    constant ExtractUniforms& u [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }

    float4 c = srcTex.read(gid);
    float rawScale = u.scale * 255.0f;
    half r = half((c.r * rawScale - u.meanR) * u.invStdR);
    half g = half((c.g * rawScale - u.meanG) * u.invStdG);
    half b = half((c.b * rawScale - u.meanB) * u.invStdB);

    uint pixelIndex = gid.y * u.width + gid.x;
    if (u.isNHWC != 0) {
        uint base = pixelIndex * 3u;
        outBuf[base + 0u] = r;
        outBuf[base + 1u] = g;
        outBuf[base + 2u] = b;
    } else {
        uint planeSize = u.width * u.height;
        outBuf[0u * planeSize + pixelIndex] = r;
        outBuf[1u * planeSize + pixelIndex] = g;
        outBuf[2u * planeSize + pixelIndex] = b;
    }
}
"""

// MARK: - Metal Normalizer

/// Zero-Xcode-build-phase Metal GPU image normalizer and ROI extractor with automatic CPU fallback.
///
/// Compiles its embedded MSL compute kernels at runtime via `device.makeLibrary(source:options:)`
/// and binds `IOSurface`-backed `CVPixelBuffer`s directly via `CVMetalTextureCache` for
/// zero-copy GPU execution (< 0.5 ms per Zhang perspective warp, < 0.2 ms per rotated ROI crop).
public final class MetalNormalizer: @unchecked Sendable {

    private struct PoolKey: Hashable {
        let width: Int
        let height: Int
    }

    /// True when Metal GPU pipelines compiled cleanly and GPU acceleration is active.
    public let isUsingGPU: Bool

    private let lock = NSLock()
    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let warpPipeline: MTLComputePipelineState?
    private let lumaPipeline: MTLComputePipelineState?
    private let cropPipeline: MTLComputePipelineState?
    private let extractF32Pipeline: MTLComputePipelineState?
    private let extractF16Pipeline: MTLComputePipelineState?
    private var textureCache: CVMetalTextureCache?
    private var statsBuffer: MTLBuffer?
    private var scratchExtractBuffer: MTLBuffer?
    private var scratchExtractCapacity: Int = 0
    private var pixelBufferPools: [PoolKey: CVPixelBufferPool] = [:]
    private let ciContext: CIContext

    /// Initializes the normalizer. Pass `preferGPU: false` in tests to exercise the CPU fallback path.
    public init(preferGPU: Bool = true) {
        self.ciContext = CIContext(options: [.useSoftwareRenderer: false])

        guard preferGPU,
              let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            self.device = nil
            self.commandQueue = nil
            self.warpPipeline = nil
            self.lumaPipeline = nil
            self.cropPipeline = nil
            self.extractF32Pipeline = nil
            self.extractF16Pipeline = nil
            self.textureCache = nil
            self.statsBuffer = nil
            self.isUsingGPU = false
            Log.vision.info("MetalNormalizer initialized in CPU fallback mode")
            return
        }

        do {
            let options = MTLCompileOptions()
            options.fastMathEnabled = true
            let library = try dev.makeLibrary(source: foveaMetalShaderSource, options: options)

            guard let warpFn = library.makeFunction(name: "warpPerspectiveNormalize"),
                  let lumaFn = library.makeFunction(name: "sampleWarpedLuminance"),
                  let cropFn = library.makeFunction(name: "cropRotatedROI"),
                  let f32Fn = library.makeFunction(name: "extractRGBFloat32"),
                  let f16Fn = library.makeFunction(name: "extractRGBFloat16") else {
                throw MetalNormalizerError.commandBufferFailed("Missing MSL kernel function")
            }

            let warpPSO = try dev.makeComputePipelineState(function: warpFn)
            let lumaPSO = try dev.makeComputePipelineState(function: lumaFn)
            let cropPSO = try dev.makeComputePipelineState(function: cropFn)
            let f32PSO = try dev.makeComputePipelineState(function: f32Fn)
            let f16PSO = try dev.makeComputePipelineState(function: f16Fn)

            var cache: CVMetalTextureCache?
            let cacheStatus = CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, dev, nil, &cache)
            guard cacheStatus == kCVReturnSuccess, let validCache = cache else {
                throw MetalNormalizerError.textureCreationFailed(cacheStatus)
            }

            let statsBuf = dev.makeBuffer(
                length: MemoryLayout<PhotometricStats>.stride,
                options: .storageModeShared
            )

            self.device = dev
            self.commandQueue = queue
            self.warpPipeline = warpPSO
            self.lumaPipeline = lumaPSO
            self.cropPipeline = cropPSO
            self.extractF32Pipeline = f32PSO
            self.extractF16Pipeline = f16PSO
            self.textureCache = validCache
            self.statsBuffer = statsBuf
            self.isUsingGPU = true
            Log.vision.info("MetalNormalizer initialized on GPU: \(dev.name, privacy: .public)")
        } catch {
            self.device = nil
            self.commandQueue = nil
            self.warpPipeline = nil
            self.lumaPipeline = nil
            self.cropPipeline = nil
            self.extractF32Pipeline = nil
            self.extractF16Pipeline = nil
            self.textureCache = nil
            self.statsBuffer = nil
            self.isUsingGPU = false
            Log.vision.warning("Metal shader compile failed, falling back to CPU: \(error.localizedDescription, privacy: .public)")
        }
    }

    // MARK: - 1. Perspective Normalization Warp (Zhang 2018)

    /// Warps a full camera `CVPixelBuffer` into an `IOSurface`-backed `outputWidth × outputHeight`
    /// BGRA `CVPixelBuffer` using inverse homography `inverseHomography` (`W⁻¹`, mapping output
    /// pixel `(x, y, 1)` to source pixel `(sx/sw, sy/sw)`), with optional soft photometric
    /// exposure stabilization.
    public func warpPerspectiveNormalize(
        from source: CVPixelBuffer,
        inverseHomography WInv: simd_double3x3,
        outputWidth: Int = 224,
        outputHeight: Int = 224,
        photometric: PhotometricConfig = .default
    ) throws -> CVPixelBuffer {
        let bgraSource = try ensureBGRA(source)
        let destination = try allocatePixelBuffer(width: outputWidth, height: outputHeight)

        if isUsingGPU,
           let queue = commandQueue,
           let warpPSO = warpPipeline,
           let lumaPSO = lumaPipeline,
           let statsBuf = statsBuffer {
            return try lock.withLock {
                try warpGPU(
                    source: bgraSource,
                    destination: destination,
                    WInv: WInv,
                    outputWidth: outputWidth,
                    outputHeight: outputHeight,
                    photometric: photometric,
                    queue: queue,
                    warpPSO: warpPSO,
                    lumaPSO: lumaPSO,
                    statsBuf: statsBuf
                )
            }
        }

        return warpCPU(
            source: bgraSource,
            destination: destination,
            WInv: WInv,
            outputWidth: outputWidth,
            outputHeight: outputHeight,
            photometric: photometric
        )
    }

    private func warpGPU(
        source: CVPixelBuffer,
        destination: CVPixelBuffer,
        WInv: simd_double3x3,
        outputWidth: Int,
        outputHeight: Int,
        photometric: PhotometricConfig,
        queue: MTLCommandQueue,
        warpPSO: MTLComputePipelineState,
        lumaPSO: MTLComputePipelineState,
        statsBuf: MTLBuffer
    ) throws -> CVPixelBuffer {
        let srcWidth = CVPixelBufferGetWidth(source)
        let srcHeight = CVPixelBufferGetHeight(source)
        let (srcCVTex, srcTex) = try bindTexture(pixelBuffer: source, usage: .shaderRead)
        let (dstCVTex, dstTex) = try bindTexture(pixelBuffer: destination, usage: .shaderWrite)
        defer { _ = (srcCVTex, dstCVTex) }

        var uniforms = WarpUniforms(
            col0: SIMD4<Float>(Float(WInv.columns.0.x), Float(WInv.columns.0.y), Float(WInv.columns.0.z), 0),
            col1: SIMD4<Float>(Float(WInv.columns.1.x), Float(WInv.columns.1.y), Float(WInv.columns.1.z), 0),
            col2: SIMD4<Float>(Float(WInv.columns.2.x), Float(WInv.columns.2.y), Float(WInv.columns.2.z), 0),
            outWidth: UInt32(outputWidth),
            outHeight: UInt32(outputHeight),
            srcWidth: UInt32(srcWidth),
            srcHeight: UInt32(srcHeight),
            targetLuminance: photometric.targetLuminance,
            minGain: photometric.minGain,
            maxGain: photometric.maxGain,
            blendStrength: photometric.blendStrength,
            biasClamp: photometric.biasClamp,
            enablePhotometric: photometric.enabled ? 1 : 0
        )

        guard let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw MetalNormalizerError.commandBufferFailed("Could not create Metal command buffer/encoder")
        }

        if photometric.enabled {
            enc.setComputePipelineState(lumaPSO)
            enc.setTexture(srcTex, index: 0)
            enc.setBytes(&uniforms, length: MemoryLayout<WarpUniforms>.stride, index: 0)
            enc.setBuffer(statsBuf, offset: 0, index: 1)
            enc.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
            )
            enc.memoryBarrier(scope: .buffers)
        } else {
            let ptr = statsBuf.contents().assumingMemoryBound(to: PhotometricStats.self)
            ptr.pointee = PhotometricStats(meanLuma: 0.5, gain: 1.0, bias: 0.0, _pad: 0.0)
        }

        enc.setComputePipelineState(warpPSO)
        enc.setTexture(srcTex, index: 0)
        enc.setTexture(dstTex, index: 1)
        enc.setBytes(&uniforms, length: MemoryLayout<WarpUniforms>.stride, index: 0)
        enc.setBuffer(statsBuf, offset: 0, index: 1)
        dispatch2D(encoder: enc, pipeline: warpPSO, width: outputWidth, height: outputHeight)
        enc.endEncoding()

        cmd.commit()
        cmd.waitUntilCompleted()
        if let err = cmd.error {
            throw MetalNormalizerError.commandBufferFailed(err.localizedDescription)
        }
        return destination
    }

    private func warpCPU(
        source: CVPixelBuffer,
        destination: CVPixelBuffer,
        WInv: simd_double3x3,
        outputWidth: Int,
        outputHeight: Int,
        photometric: PhotometricConfig
    ) -> CVPixelBuffer {
        CVPixelBufferLockBaseAddress(source, .readOnly)
        CVPixelBufferLockBaseAddress(destination, [])
        defer {
            CVPixelBufferUnlockBaseAddress(destination, [])
            CVPixelBufferUnlockBaseAddress(source, .readOnly)
        }

        guard let srcBase = CVPixelBufferGetBaseAddress(source)?.assumingMemoryBound(to: UInt8.self),
              let dstBase = CVPixelBufferGetBaseAddress(destination)?.assumingMemoryBound(to: UInt8.self) else {
            return destination
        }

        let srcW = CVPixelBufferGetWidth(source)
        let srcH = CVPixelBufferGetHeight(source)
        let srcStride = CVPixelBufferGetBytesPerRow(source)
        let dstStride = CVPixelBufferGetBytesPerRow(destination)

        // Pass 1: sparse 16x16 photometric luminance estimate
        var gain: Float = 1.0
        var bias: Float = 0.0
        if photometric.enabled {
            var lumaSum: Float = 0
            var validCount = 0
            for gy in 0..<16 {
                let oy = (Double(gy) + 0.5) / 16.0 * Double(outputHeight) - 0.5
                for gx in 0..<16 {
                    let ox = (Double(gx) + 0.5) / 16.0 * Double(outputWidth) - 0.5
                    let h = WInv * SIMD3<Double>(ox, oy, 1.0)
                    guard abs(h.z) > 1e-7 else { continue }
                    let sx = h.x / h.z
                    let sy = h.y / h.z
                    guard sx >= 0, sy >= 0, sx < Double(srcW), sy < Double(srcH) else { continue }
                    let rgb = sampleBilinearBGR(srcBase, width: srcW, height: srcH, stride: srcStride, x: sx, y: sy)
                    lumaSum += 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z
                    validCount += 1
                }
            }
            if validCount >= 16 {
                let meanLuma = lumaSum / Float(validCount)
                if meanLuma > 0.02 {
                    let rawGain = photometric.targetLuminance / max(meanLuma, 0.05)
                    let blend = min(max(photometric.blendStrength, 0), 1)
                    let blendedGain = 1.0 + (rawGain - 1.0) * blend
                    gain = min(max(blendedGain, photometric.minGain), photometric.maxGain)
                    let residual = photometric.targetLuminance - meanLuma * gain
                    bias = min(max(residual * 0.25, -photometric.biasClamp), photometric.biasClamp)
                }
            }
        }

        // Pass 2: perspective bilinear warp
        for oy in 0..<outputHeight {
            let dstRow = dstBase + oy * dstStride
            let doy = Double(oy)
            for ox in 0..<outputWidth {
                let h = WInv * SIMD3<Double>(Double(ox), doy, 1.0)
                let dstIdx = ox * 4
                if abs(h.z) > 1e-7 {
                    let sx = h.x / h.z
                    let sy = h.y / h.z
                    if sx >= -0.5 && sy >= -0.5 && sx <= Double(srcW) - 0.5 && sy <= Double(srcH) - 0.5 {
                        var rgb = sampleBilinearBGR(srcBase, width: srcW, height: srcH, stride: srcStride, x: sx, y: sy)
                        if photometric.enabled {
                            rgb = SIMD3<Float>(
                                min(max(rgb.x * gain + bias, 0), 1),
                                min(max(rgb.y * gain + bias, 0), 1),
                                min(max(rgb.z * gain + bias, 0), 1)
                            )
                        }
                        dstRow[dstIdx + 0] = UInt8(min(max((rgb.z * 255.0).rounded(), 0), 255))
                        dstRow[dstIdx + 1] = UInt8(min(max((rgb.y * 255.0).rounded(), 0), 255))
                        dstRow[dstIdx + 2] = UInt8(min(max((rgb.x * 255.0).rounded(), 0), 255))
                        dstRow[dstIdx + 3] = 255
                        continue
                    }
                }
                dstRow[dstIdx + 0] = 0
                dstRow[dstIdx + 1] = 0
                dstRow[dstIdx + 2] = 0
                dstRow[dstIdx + 3] = 255
            }
        }

        return destination
    }

    // MARK: - 2. Rotated ROI Crop & Letterboxing

    /// Extracts a rotated square ROI `(centerX, centerY, size, rotationRad)` from `source`
    /// into an `IOSurface`-backed `outputWidth × outputHeight` BGRA `CVPixelBuffer`.
    ///
    /// Convention matches MediaPipe `LandmarkProjectionCalculator`:
    /// `rotationRad > 0` rotates clockwise in top-left image coordinates so an eye-line
    /// angled at `atan2(leftEye.y - rightEye.y, leftEye.x - rightEye.x)` becomes horizontal
    /// in the extracted crop.
    public func cropRotatedROI(
        from source: CVPixelBuffer,
        centerX: Double,
        centerY: Double,
        size: Double,
        rotationRad: Double,
        outputWidth: Int = 256,
        outputHeight: Int = 256
    ) throws -> CVPixelBuffer {
        let bgraSource = try ensureBGRA(source)
        let destination = try allocatePixelBuffer(width: outputWidth, height: outputHeight)
        let safeSize = max(size, 1.0)

        if isUsingGPU, let queue = commandQueue, let cropPSO = cropPipeline {
            return try lock.withLock {
                let srcWidth = CVPixelBufferGetWidth(bgraSource)
                let srcHeight = CVPixelBufferGetHeight(bgraSource)
                let (srcCVTex, srcTex) = try bindTexture(pixelBuffer: bgraSource, usage: .shaderRead)
                let (dstCVTex, dstTex) = try bindTexture(pixelBuffer: destination, usage: .shaderWrite)
                defer { _ = (srcCVTex, dstCVTex) }

                var uniforms = CropROIUniforms(
                    centerX: Float(centerX),
                    centerY: Float(centerY),
                    size: Float(safeSize),
                    cosAngle: Float(cos(rotationRad)),
                    sinAngle: Float(sin(rotationRad)),
                    outWidth: UInt32(outputWidth),
                    outHeight: UInt32(outputHeight),
                    srcWidth: UInt32(srcWidth),
                    srcHeight: UInt32(srcHeight)
                )

                guard let cmd = queue.makeCommandBuffer(),
                      let enc = cmd.makeComputeCommandEncoder() else {
                    throw MetalNormalizerError.commandBufferFailed("Could not create Metal command buffer/encoder")
                }

                enc.setComputePipelineState(cropPSO)
                enc.setTexture(srcTex, index: 0)
                enc.setTexture(dstTex, index: 1)
                enc.setBytes(&uniforms, length: MemoryLayout<CropROIUniforms>.stride, index: 0)
                dispatch2D(encoder: enc, pipeline: cropPSO, width: outputWidth, height: outputHeight)
                enc.endEncoding()

                cmd.commit()
                cmd.waitUntilCompleted()
                if let err = cmd.error {
                    throw MetalNormalizerError.commandBufferFailed(err.localizedDescription)
                }
                return destination
            }
        }

        return cropROICPU(
            source: bgraSource,
            destination: destination,
            centerX: centerX,
            centerY: centerY,
            size: safeSize,
            rotationRad: rotationRad,
            outputWidth: outputWidth,
            outputHeight: outputHeight
        )
    }

    /// Preserves aspect ratio by fitting the full camera frame centered into a square
    /// `outputSize × outputSize` BGRA buffer with black letterbox bars (BlazeFace 128×128).
    public func letterboxSquare(
        from source: CVPixelBuffer,
        outputSize: Int = 128
    ) throws -> LetterboxedFrame {
        let srcW = CVPixelBufferGetWidth(source)
        let srcH = CVPixelBufferGetHeight(source)
        let maxDim = Double(max(srcW, srcH))
        let padX = (1.0 - Double(srcW) / maxDim) * 0.5
        let padY = (1.0 - Double(srcH) / maxDim) * 0.5

        let pb = try cropRotatedROI(
            from: source,
            centerX: Double(srcW) * 0.5,
            centerY: Double(srcH) * 0.5,
            size: maxDim,
            rotationRad: 0.0,
            outputWidth: outputSize,
            outputHeight: outputSize
        )
        return LetterboxedFrame(
            pixelBuffer: pb,
            padX: padX,
            padY: padY,
            sourceWidth: srcW,
            sourceHeight: srcH,
            outputSize: outputSize
        )
    }

    private func cropROICPU(
        source: CVPixelBuffer,
        destination: CVPixelBuffer,
        centerX: Double,
        centerY: Double,
        size: Double,
        rotationRad: Double,
        outputWidth: Int,
        outputHeight: Int
    ) -> CVPixelBuffer {
        CVPixelBufferLockBaseAddress(source, .readOnly)
        CVPixelBufferLockBaseAddress(destination, [])
        defer {
            CVPixelBufferUnlockBaseAddress(destination, [])
            CVPixelBufferUnlockBaseAddress(source, .readOnly)
        }

        guard let srcBase = CVPixelBufferGetBaseAddress(source)?.assumingMemoryBound(to: UInt8.self),
              let dstBase = CVPixelBufferGetBaseAddress(destination)?.assumingMemoryBound(to: UInt8.self) else {
            return destination
        }

        let srcW = CVPixelBufferGetWidth(source)
        let srcH = CVPixelBufferGetHeight(source)
        let srcStride = CVPixelBufferGetBytesPerRow(source)
        let dstStride = CVPixelBufferGetBytesPerRow(destination)
        let cosA = cos(rotationRad)
        let sinA = sin(rotationRad)
        let invOutW = 1.0 / Double(outputWidth)
        let invOutH = 1.0 / Double(outputHeight)

        for oy in 0..<outputHeight {
            let dstRow = dstBase + oy * dstStride
            let ny = (Double(oy) + 0.5) * invOutH - 0.5
            let dy = ny * size
            for ox in 0..<outputWidth {
                let nx = (Double(ox) + 0.5) * invOutW - 0.5
                let dx = nx * size
                let sx = centerX + cosA * dx - sinA * dy - 0.5
                let sy = centerY + sinA * dx + cosA * dy - 0.5
                let dstIdx = ox * 4

                if sx >= -0.5 && sy >= -0.5 && sx < Double(srcW) - 0.5 && sy < Double(srcH) - 0.5 {
                    let rgb = sampleBilinearBGR(srcBase, width: srcW, height: srcH, stride: srcStride, x: sx, y: sy)
                    dstRow[dstIdx + 0] = UInt8(min(max((rgb.z * 255.0).rounded(), 0), 255))
                    dstRow[dstIdx + 1] = UInt8(min(max((rgb.y * 255.0).rounded(), 0), 255))
                    dstRow[dstIdx + 2] = UInt8(min(max((rgb.x * 255.0).rounded(), 0), 255))
                    dstRow[dstIdx + 3] = 255
                } else {
                    dstRow[dstIdx + 0] = 0
                    dstRow[dstIdx + 1] = 0
                    dstRow[dstIdx + 2] = 0
                    dstRow[dstIdx + 3] = 255
                }
            }
        }
        return destination
    }

    // MARK: - 3. RGB Planar / NHWC MLMultiArray Extraction

    /// Extracts a BGRA `CVPixelBuffer` directly into a normalized `Float32` or `Float16`
    /// `MLMultiArray` in either planar CHW (`[1, 3, H, W]`) or channels-last NHWC (`[1, H, W, 3]`) layout.
    public func extractRGBPlanarBuffer(
        from source: CVPixelBuffer,
        normalization: ChannelNormalization = .imageNet,
        dataType: MLMultiArrayDataType = .float32,
        layout: TensorChannelLayout = .nchw
    ) throws -> MLMultiArray {
        let bgraSource = try ensureBGRA(source)
        let width = CVPixelBufferGetWidth(bgraSource)
        let height = CVPixelBufferGetHeight(bgraSource)

        let shape: [NSNumber] = (layout == .nchw)
            ? [1, 3, NSNumber(value: height), NSNumber(value: width)]
            : [1, NSNumber(value: height), NSNumber(value: width), 3]

        let resolvedType: MLMultiArrayDataType = (dataType == .float16) ? .float16 : .float32
        let multiArray: MLMultiArray
        do {
            multiArray = try MLMultiArray(shape: shape, dataType: resolvedType)
        } catch {
            throw MetalNormalizerError.multiArrayAllocationFailed(error.localizedDescription)
        }

        let isContiguous = MLMultiArrayIO.isContiguousRowMajor(multiArray)
        if isUsingGPU && isContiguous,
           let dev = device,
           let queue = commandQueue,
           let pso = (resolvedType == .float16 ? extractF16Pipeline : extractF32Pipeline) {
            try lock.withLock {
                let (srcCVTex, srcTex) = try bindTexture(pixelBuffer: bgraSource, usage: .shaderRead)
                defer { _ = srcCVTex }

                let elemBytes = (resolvedType == .float16) ? 2 : 4
                let byteCount = 3 * width * height * elemBytes
                let outBuf = try sharedScratchBuffer(device: dev, minByteCount: byteCount)

                var uniforms = ExtractUniforms(
                    scale: normalization.scale,
                    meanR: normalization.mean.x,
                    meanG: normalization.mean.y,
                    meanB: normalization.mean.z,
                    invStdR: 1.0 / max(normalization.std.x, 1e-6),
                    invStdG: 1.0 / max(normalization.std.y, 1e-6),
                    invStdB: 1.0 / max(normalization.std.z, 1e-6),
                    width: UInt32(width),
                    height: UInt32(height),
                    isNHWC: (layout == .nhwc) ? 1 : 0
                )

                guard let cmd = queue.makeCommandBuffer(),
                      let enc = cmd.makeComputeCommandEncoder() else {
                    throw MetalNormalizerError.commandBufferFailed("Could not create Metal command buffer/encoder")
                }

                enc.setComputePipelineState(pso)
                enc.setTexture(srcTex, index: 0)
                enc.setBuffer(outBuf, offset: 0, index: 0)
                enc.setBytes(&uniforms, length: MemoryLayout<ExtractUniforms>.stride, index: 1)
                dispatch2D(encoder: enc, pipeline: pso, width: width, height: height)
                enc.endEncoding()

                cmd.commit()
                cmd.waitUntilCompleted()
                if let err = cmd.error {
                    throw MetalNormalizerError.commandBufferFailed(err.localizedDescription)
                }

                memcpy(multiArray.dataPointer, outBuf.contents(), byteCount)
            }
            return multiArray
        }

        // CPU fallback (also handles non-contiguous strides cleanly)
        extractRGBCPU(
            source: bgraSource,
            into: multiArray,
            normalization: normalization,
            layout: layout
        )
        return multiArray
    }

    private func extractRGBCPU(
        source: CVPixelBuffer,
        into multiArray: MLMultiArray,
        normalization: ChannelNormalization,
        layout: TensorChannelLayout
    ) {
        CVPixelBufferLockBaseAddress(source, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(source, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(source)?.assumingMemoryBound(to: UInt8.self) else { return }

        let width = CVPixelBufferGetWidth(source)
        let height = CVPixelBufferGetHeight(source)
        let stride = CVPixelBufferGetBytesPerRow(source)
        let planeSize = width * height
        let invStdR = 1.0 / max(normalization.std.x, 1e-6)
        let invStdG = 1.0 / max(normalization.std.y, 1e-6)
        let invStdB = 1.0 / max(normalization.std.z, 1e-6)

        var floats = [Float](repeating: 0, count: 3 * planeSize)
        floats.withUnsafeMutableBufferPointer { dst in
            for y in 0..<height {
                let row = base + y * stride
                let rowOffset = y * width
                for x in 0..<width {
                    let i = x * 4
                    let b = (Float(row[i + 0]) * normalization.scale - normalization.mean.z) * invStdB
                    let g = (Float(row[i + 1]) * normalization.scale - normalization.mean.y) * invStdG
                    let r = (Float(row[i + 2]) * normalization.scale - normalization.mean.x) * invStdR
                    let p = rowOffset + x
                    if layout == .nhwc {
                        let baseIdx = p * 3
                        dst[baseIdx + 0] = r
                        dst[baseIdx + 1] = g
                        dst[baseIdx + 2] = b
                    } else {
                        dst[0 * planeSize + p] = r
                        dst[1 * planeSize + p] = g
                        dst[2 * planeSize + p] = b
                    }
                }
            }
        }
        MLMultiArrayIO.writeFloats(floats, into: multiArray)
    }

    // MARK: - Sharpness & Brightness Diagnostics

    /// Fast image quality estimate (Laplacian variance sharpness + mean Rec.709 luminance)
    /// computed on a subsampled stride of a BGRA crop for dynamic gaze uncertainty scaling.
    public func measureCropQuality(_ pixelBuffer: CVPixelBuffer) -> (sharpness: Double, brightness: Double) {
        guard let bgra = try? ensureBGRA(pixelBuffer) else { return (0, 0.5) }
        CVPixelBufferLockBaseAddress(bgra, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(bgra, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(bgra)?.assumingMemoryBound(to: UInt8.self) else {
            return (0, 0.5)
        }
        let w = CVPixelBufferGetWidth(bgra)
        let h = CVPixelBufferGetHeight(bgra)
        let rowStride = CVPixelBufferGetBytesPerRow(bgra)
        guard w > 4, h > 4 else { return (0, 0.5) }

        let step = max(1, min(w, h) / 64)
        var lumaSum = 0.0
        var lapSum = 0.0
        var count = 0

        @inline(__always)
        func lumaAt(_ x: Int, _ y: Int) -> Double {
            let p = base + y * rowStride + x * 4
            let b = Double(p[0])
            let g = Double(p[1])
            let r = Double(p[2])
            return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
        }

        var y = step
        while y < h - step {
            var x = step
            while x < w - step {
                let c = lumaAt(x, y)
                let lap = 4.0 * c - lumaAt(x - step, y) - lumaAt(x + step, y) - lumaAt(x, y - step) - lumaAt(x, y + step)
                lumaSum += c
                lapSum += lap * lap
                count += 1
                x += step
            }
            y += step
        }

        guard count > 0 else { return (0, 0.5) }
        return (sharpness: lapSum / Double(count), brightness: lumaSum / Double(count))
    }

    // MARK: - Buffer Pools & Metal Helpers

    /// Allocates an `IOSurface`-backed, Metal-compatible `32BGRA` `CVPixelBuffer` from an internal pool.
    public func allocatePixelBuffer(width: Int, height: Int) throws -> CVPixelBuffer {
        let pool: CVPixelBufferPool = try lock.withLock {
            let key = PoolKey(width: width, height: height)
            if let existing = pixelBufferPools[key] {
                return existing
            }
            let poolAttrs: [CFString: Any] = [
                kCVPixelBufferPoolMinimumBufferCountKey: 4
            ]
            let pbAttrs: [CFString: Any] = [
                kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey: width,
                kCVPixelBufferHeightKey: height,
                kCVPixelBufferMetalCompatibilityKey: true,
                kCVPixelBufferCGImageCompatibilityKey: true,
                kCVPixelBufferCGBitmapContextCompatibilityKey: true,
                kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]
            ]
            var created: CVPixelBufferPool?
            let status = CVPixelBufferPoolCreate(
                kCFAllocatorDefault,
                poolAttrs as CFDictionary,
                pbAttrs as CFDictionary,
                &created
            )
            guard status == kCVReturnSuccess, let validPool = created else {
                throw MetalNormalizerError.pixelBufferCreationFailed(width, height, status)
            }
            pixelBufferPools[key] = validPool
            return validPool
        }

        var buffer: CVPixelBuffer?
        let status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &buffer)
        guard status == kCVReturnSuccess, let validBuffer = buffer else {
            throw MetalNormalizerError.pixelBufferCreationFailed(width, height, status)
        }
        return validBuffer
    }

    /// Converts non-BGRA buffers (e.g. camera NV12 `420f`/`420v`) into an `IOSurface`-backed BGRA buffer.
    private func ensureBGRA(_ pixelBuffer: CVPixelBuffer) throws -> CVPixelBuffer {
        let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
        if format == kCVPixelFormatType_32BGRA && CVPixelBufferGetIOSurface(pixelBuffer) != nil {
            return pixelBuffer
        }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let out = try allocatePixelBuffer(width: width, height: height)

        if format == kCVPixelFormatType_32BGRA {
            // Copy non-IOSurface BGRA into IOSurface-backed BGRA for zero-copy Metal binding.
            CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
            CVPixelBufferLockBaseAddress(out, [])
            defer {
                CVPixelBufferUnlockBaseAddress(out, [])
                CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly)
            }
            if let src = CVPixelBufferGetBaseAddress(pixelBuffer),
               let dst = CVPixelBufferGetBaseAddress(out) {
                let srcBPR = CVPixelBufferGetBytesPerRow(pixelBuffer)
                let dstBPR = CVPixelBufferGetBytesPerRow(out)
                let copyBytes = min(srcBPR, dstBPR)
                for y in 0..<height {
                    memcpy(dst + y * dstBPR, src + y * srcBPR, copyBytes)
                }
            }
            return out
        }

        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        ciContext.render(ciImage, to: out)
        return out
    }

    private func bindTexture(
        pixelBuffer: CVPixelBuffer,
        usage: MTLTextureUsage
    ) throws -> (CVMetalTexture, MTLTexture) {
        guard let cache = textureCache else {
            throw MetalNormalizerError.textureCreationFailed(kCVReturnError)
        }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let attrs: [CFString: Any] = [
            kCVMetalTextureUsage: usage.rawValue
        ]
        var cvTexture: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            cache,
            pixelBuffer,
            attrs as CFDictionary,
            .bgra8Unorm,
            width,
            height,
            0,
            &cvTexture
        )
        guard status == kCVReturnSuccess,
              let validCVTex = cvTexture,
              let mtlTex = CVMetalTextureGetTexture(validCVTex) else {
            throw MetalNormalizerError.textureCreationFailed(status)
        }
        return (validCVTex, mtlTex)
    }

    private func sharedScratchBuffer(device: MTLDevice, minByteCount: Int) throws -> MTLBuffer {
        if let existing = scratchExtractBuffer, scratchExtractCapacity >= minByteCount {
            return existing
        }
        let aligned = ((minByteCount + 4095) / 4096) * 4096
        guard let created = device.makeBuffer(length: aligned, options: .storageModeShared) else {
            throw MetalNormalizerError.commandBufferFailed("Failed to allocate Metal shared buffer (\(aligned) bytes)")
        }
        scratchExtractBuffer = created
        scratchExtractCapacity = aligned
        return created
    }

    private func dispatch2D(
        encoder: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState,
        width: Int,
        height: Int
    ) {
        let w = pipeline.threadExecutionWidth
        let h = max(1, pipeline.maxTotalThreadsPerThreadgroup / w)
        let threadsPerGroup = MTLSize(width: w, height: h, depth: 1)
        let gridSize = MTLSize(width: width, height: height, depth: 1)
        encoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadsPerGroup)
    }

    @inline(__always)
    private func sampleBilinearBGR(
        _ base: UnsafePointer<UInt8>,
        width: Int,
        height: Int,
        stride: Int,
        x: Double,
        y: Double
    ) -> SIMD3<Float> {
        let cx = min(max(x, 0.0), Double(width - 1))
        let cy = min(max(y, 0.0), Double(height - 1))
        let x0 = Int(cx.rounded(.down))
        let y0 = Int(cy.rounded(.down))
        let x1 = min(x0 + 1, width - 1)
        let y1 = min(y0 + 1, height - 1)
        let fx = Float(cx - Double(x0))
        let fy = Float(cy - Double(y0))

        let row0 = base + y0 * stride
        let row1 = base + y1 * stride
        let p00 = row0 + x0 * 4
        let p10 = row0 + x1 * 4
        let p01 = row1 + x0 * 4
        let p11 = row1 + x1 * 4

        let w00 = (1.0 - fx) * (1.0 - fy)
        let w10 = fx * (1.0 - fy)
        let w01 = (1.0 - fx) * fy
        let w11 = fx * fy

        let inv255: Float = 1.0 / 255.0
        let b = (Float(p00[0]) * w00 + Float(p10[0]) * w10 + Float(p01[0]) * w01 + Float(p11[0]) * w11) * inv255
        let g = (Float(p00[1]) * w00 + Float(p10[1]) * w10 + Float(p01[1]) * w01 + Float(p11[1]) * w11) * inv255
        let r = (Float(p00[2]) * w00 + Float(p10[2]) * w10 + Float(p01[2]) * w01 + Float(p11[2]) * w11) * inv255
        return SIMD3<Float>(r, g, b)
    }
}
