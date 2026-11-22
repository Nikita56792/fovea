import Foundation
import CoreML
import CoreVideo
import CryptoKit
import os
import FoveaCore

// MARK: - Model Slot & Manifest Types

/// Logical slot in the Fovea Core ML vision pipeline.
public enum ModelSlot: String, Codable, Sendable, CaseIterable, Hashable {
    case faceDetector
    case faceLandmarker
    case faceBlendshapes
    case gazeMobileOne
    case gazeUniGaze

    /// Canonical filename candidates searched when a slot is loaded directly without
    /// an explicit manifest entry.
    public var defaultFilenames: [String] {
        switch self {
        case .faceDetector:
            return ["BlazeFace.mlpackage", "FaceDetector.mlpackage", "blaze_face_short_range.mlpackage", "face_detector.mlpackage"]
        case .faceLandmarker:
            return ["FaceLandmarker.mlpackage", "face_landmarks_detector.mlpackage", "face_landmarker.mlpackage"]
        case .faceBlendshapes:
            return ["FaceBlendshapes.mlpackage", "face_blendshapes.mlpackage"]
        case .gazeMobileOne:
            return ["MobileOneGaze.mlpackage", "GazeMobileOne.mlpackage", "mobileone_gaze.mlpackage", "gaze_mobileone.mlpackage"]
        case .gazeUniGaze:
            return ["UniGazeB16.mlpackage", "UniGaze.mlpackage", "unigaze_b16.mlpackage", "gaze_unigaze.mlpackage"]
        }
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        if let exact = ModelSlot(rawValue: raw) {
            self = exact
            return
        }
        let normalized = raw
            .lowercased()
            .replacingOccurrences(of: "_", with: "")
            .replacingOccurrences(of: "-", with: "")
        switch normalized {
        case "facedetector", "blazeface", "blazefaceshortrange":
            self = .faceDetector
        case "facelandmarker", "facelandmarks", "facelandmarksdetector", "facemesh":
            self = .faceLandmarker
        case "faceblendshapes", "blendshapes":
            self = .faceBlendshapes
        case "gazemobileone", "mobileonegaze", "mobileone", "mobileones0", "l2cs", "gazenetfast":
            self = .gazeMobileOne
        case "gazeunigaze", "unigaze", "unigazeb16", "gazenet", "gazenetaccurate":
            self = .gazeUniGaze
        default:
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Unknown ModelSlot value: '\(raw)'"
            )
        }
    }
}

/// Optional per-model output/input convention metadata stored in `models/manifest.json`.
///
/// Decodes either a plain string label (e.g. `"pitch_yaw_rad"`) or a structured JSON object
/// describing angle ordering, units, classification bin geometry, and channel statistics.
public struct ModelConvention: Codable, Sendable, Equatable {
    public var label: String?
    /// Angle output ordering, e.g. `"pitch_yaw"` or `"yaw_pitch"`.
    public var angleOrder: String?
    /// Output units, e.g. `"radians"` or `"degrees"`.
    public var units: String?
    /// Classification bin count for L2CS/MobileOne-style binned gaze heads (default 90).
    public var binCount: Int?
    /// Bin width in degrees (default 4.0).
    public var binWidthDegrees: Double?
    /// Offset in degrees added to `expectedBin * binWidthDegrees` (default -180.0).
    public var binOffsetDegrees: Double?
    /// Normalized virtual camera focal length in pixels (Zhang 2018 `K_n`).
    public var normalizedFocalLength: Double?
    /// Normalized virtual camera distance in millimeters (Zhang 2018 `d_n`).
    public var normalizedDistanceMm: Double?
    /// RGB channel mean used if the model expects a pre-normalized MultiArray.
    public var mean: [Double]?
    /// RGB channel standard deviation used if the model expects a pre-normalized MultiArray.
    public var std: [Double]?
    /// Optional raw key-value metadata string map for forward compatibility.
    public var extra: [String: String]?

    public init(
        label: String? = nil,
        angleOrder: String? = nil,
        units: String? = nil,
        binCount: Int? = nil,
        binWidthDegrees: Double? = nil,
        binOffsetDegrees: Double? = nil,
        normalizedFocalLength: Double? = nil,
        normalizedDistanceMm: Double? = nil,
        mean: [Double]? = nil,
        std: [Double]? = nil,
        extra: [String: String]? = nil
    ) {
        self.label = label
        self.angleOrder = angleOrder
        self.units = units
        self.binCount = binCount
        self.binWidthDegrees = binWidthDegrees
        self.binOffsetDegrees = binOffsetDegrees
        self.normalizedFocalLength = normalizedFocalLength
        self.normalizedDistanceMm = normalizedDistanceMm
        self.mean = mean
        self.std = std
        self.extra = extra
    }

    private enum CodingKeys: String, CodingKey {
        case label
        case angleOrder
        case order
        case units
        case binCount
        case bins
        case binWidthDegrees
        case binWidthDeg
        case binwidthDeg
        case binOffsetDegrees
        case offsetDeg
        case angleOffsetDeg
        case normalizedFocalLength
        case focalNormPx = "focal_norm_px"
        case normalizedDistanceMm
        case dNMm = "d_n_mm"
        case mean
        case imagenetMean
        case std
        case imagenetStd
        case extra
    }

    public init(from decoder: Decoder) throws {
        if let single = try? decoder.singleValueContainer(),
           let str = try? single.decode(String.self) {
            self.init(label: str)
            return
        }
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let explicitOffset = try c.decodeIfPresent(Double.self, forKey: .binOffsetDegrees)
            ?? (try c.decodeIfPresent(Double.self, forKey: .offsetDeg))
        let angleOffsetMag = try c.decodeIfPresent(Double.self, forKey: .angleOffsetDeg)
        let resolvedOffset = explicitOffset ?? angleOffsetMag.map { $0 > 0 ? -$0 : $0 }
        self.init(
            label: try c.decodeIfPresent(String.self, forKey: .label),
            angleOrder: try c.decodeIfPresent(String.self, forKey: .angleOrder)
                ?? (try c.decodeIfPresent(String.self, forKey: .order)),
            units: try c.decodeIfPresent(String.self, forKey: .units),
            binCount: try c.decodeIfPresent(Int.self, forKey: .binCount)
                ?? (try c.decodeIfPresent(Int.self, forKey: .bins)),
            binWidthDegrees: try c.decodeIfPresent(Double.self, forKey: .binWidthDegrees)
                ?? (try c.decodeIfPresent(Double.self, forKey: .binWidthDeg))
                ?? (try c.decodeIfPresent(Double.self, forKey: .binwidthDeg)),
            binOffsetDegrees: resolvedOffset,
            normalizedFocalLength: try c.decodeIfPresent(Double.self, forKey: .normalizedFocalLength)
                ?? (try c.decodeIfPresent(Double.self, forKey: .focalNormPx)),
            normalizedDistanceMm: try c.decodeIfPresent(Double.self, forKey: .normalizedDistanceMm)
                ?? (try c.decodeIfPresent(Double.self, forKey: .dNMm)),
            mean: try c.decodeIfPresent([Double].self, forKey: .mean)
                ?? (try c.decodeIfPresent([Double].self, forKey: .imagenetMean)),
            std: try c.decodeIfPresent([Double].self, forKey: .std)
                ?? (try c.decodeIfPresent([Double].self, forKey: .imagenetStd)),
            extra: try c.decodeIfPresent([String: String].self, forKey: .extra)
        )
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(label, forKey: .label)
        try c.encodeIfPresent(angleOrder, forKey: .angleOrder)
        try c.encodeIfPresent(units, forKey: .units)
        try c.encodeIfPresent(binCount, forKey: .binCount)
        try c.encodeIfPresent(binWidthDegrees, forKey: .binWidthDegrees)
        try c.encodeIfPresent(binOffsetDegrees, forKey: .binOffsetDegrees)
        try c.encodeIfPresent(normalizedFocalLength, forKey: .normalizedFocalLength)
        try c.encodeIfPresent(normalizedDistanceMm, forKey: .normalizedDistanceMm)
        try c.encodeIfPresent(mean, forKey: .mean)
        try c.encodeIfPresent(std, forKey: .std)
        try c.encodeIfPresent(extra, forKey: .extra)
    }
}

/// Single model entry in `models/manifest.json`.
public struct ModelEntry: Codable, Sendable, Equatable {
    public var slot: ModelSlot
    public var name: String
    public var filename: String
    public var version: String
    public var license: String
    public var sha256: String
    public var inputName: String
    public var inputType: String
    public var inputShape: [Int]
    public var outputNames: [String]
    public var convention: ModelConvention?

    public init(
        slot: ModelSlot,
        name: String,
        filename: String,
        version: String = "1.0.0",
        license: String = "Unknown",
        sha256: String = "",
        inputName: String = "image",
        inputType: String = "image",
        inputShape: [Int] = [],
        outputNames: [String] = [],
        convention: ModelConvention? = nil
    ) {
        self.slot = slot
        self.name = name
        self.filename = filename
        self.version = version
        self.license = license
        self.sha256 = sha256
        self.inputName = inputName
        self.inputType = inputType
        self.inputShape = inputShape
        self.outputNames = outputNames
        self.convention = convention
    }

    private enum CodingKeys: String, CodingKey {
        case slot, name, filename, version, license, sha256
        case inputName, inputType, inputShape, outputNames, convention
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.slot = try c.decode(ModelSlot.self, forKey: .slot)
        self.name = try c.decodeIfPresent(String.self, forKey: .name) ?? self.slot.rawValue
        self.filename = try c.decodeIfPresent(String.self, forKey: .filename)
            ?? (self.slot.defaultFilenames.first ?? "\(self.slot.rawValue).mlpackage")
        self.version = try c.decodeIfPresent(String.self, forKey: .version) ?? "1.0.0"
        self.license = try c.decodeIfPresent(String.self, forKey: .license) ?? "Unknown"
        self.sha256 = try c.decodeIfPresent(String.self, forKey: .sha256) ?? ""
        self.inputName = try c.decodeIfPresent(String.self, forKey: .inputName) ?? ""
        self.inputType = try c.decodeIfPresent(String.self, forKey: .inputType) ?? "auto"
        self.inputShape = try c.decodeIfPresent([Int].self, forKey: .inputShape) ?? []
        self.outputNames = try c.decodeIfPresent([String].self, forKey: .outputNames) ?? []
        self.convention = try c.decodeIfPresent(ModelConvention.self, forKey: .convention)
    }
}

/// Top-level `models/manifest.json` schema.
public struct ModelManifest: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var models: [ModelEntry]

    public init(schemaVersion: Int = 1, models: [ModelEntry]) {
        self.schemaVersion = schemaVersion
        self.models = models
    }

    public func entry(for slot: ModelSlot) -> ModelEntry? {
        models.first { $0.slot == slot }
    }
}

// MARK: - Model I/O Inspection

/// Runtime description of a Core ML model input feature.
public struct ModelInputSpec: Sendable, Equatable {
    public enum Kind: Sendable, Equatable {
        case image(width: Int, height: Int, pixelFormat: OSType)
        case multiArray(shape: [Int], dataType: MLMultiArrayDataType)
        case other(Int)
    }

    public let name: String
    public let kind: Kind

    public init(name: String, kind: Kind) {
        self.name = name
        self.kind = kind
    }

    /// Spatial dimensions `(width, height)` for either `.image` or 4D image `.multiArray`.
    public var imageSize: (width: Int, height: Int)? {
        switch kind {
        case .image(let w, let h, _):
            return (w, h)
        case .multiArray(let shape, _):
            if shape.count == 4 {
                // NCHW: [1, 3, H, W] vs NHWC: [1, H, W, 3]
                if shape[1] == 3 || shape[1] == 1 {
                    return (shape[3], shape[2])
                } else if shape[3] == 3 || shape[3] == 1 {
                    return (shape[2], shape[1])
                }
            } else if shape.count == 3 {
                if shape[0] == 3 || shape[0] == 1 {
                    return (shape[2], shape[1])
                } else if shape[2] == 3 || shape[2] == 1 {
                    return (shape[1], shape[0])
                }
            }
            return nil
        case .other:
            return nil
        }
    }

    /// True when a `.multiArray` input uses channels-last layout `[1, H, W, C]` (or `[H, W, C]`).
    public var isChannelsLast: Bool {
        guard case .multiArray(let shape, _) = kind else { return false }
        if shape.count == 4 {
            return (shape[3] == 3 || shape[3] == 1) && !(shape[1] == 3 || shape[1] == 1)
        }
        if shape.count == 3 {
            return (shape[2] == 3 || shape[2] == 1) && !(shape[0] == 3 || shape[0] == 1)
        }
        return false
    }
}

/// Runtime description of a Core ML model output feature.
public struct ModelOutputSpec: Sendable, Equatable {
    public let name: String
    public let featureType: MLFeatureType
    public let shape: [Int]
    public let dataType: MLMultiArrayDataType

    public init(name: String, featureType: MLFeatureType, shape: [Int], dataType: MLMultiArrayDataType) {
        self.name = name
        self.featureType = featureType
        self.shape = shape
        self.dataType = dataType
    }

    public var elementCount: Int {
        guard !shape.isEmpty else { return 0 }
        return shape.reduce(1, *)
    }
}

/// Complete introspected input/output signature of a compiled `MLModel`.
public struct ModelIOInspection: Sendable, Equatable {
    public let inputs: [ModelInputSpec]
    public let outputs: [ModelOutputSpec]

    public init(description: MLModelDescription) {
        self.inputs = description.inputDescriptionsByName
            .sorted { $0.key < $1.key }
            .map { name, desc -> ModelInputSpec in
                switch desc.type {
                case .image:
                    let c = desc.imageConstraint
                    return ModelInputSpec(
                        name: name,
                        kind: .image(
                            width: c?.pixelsWide ?? 224,
                            height: c?.pixelsHigh ?? 224,
                            pixelFormat: c?.pixelFormatType ?? kCVPixelFormatType_32BGRA
                        )
                    )
                case .multiArray:
                    let c = desc.multiArrayConstraint
                    let shape = c?.shape.map(\.intValue) ?? []
                    let dataType = c?.dataType ?? .float32
                    return ModelInputSpec(
                        name: name,
                        kind: .multiArray(shape: shape, dataType: dataType)
                    )
                default:
                    return ModelInputSpec(name: name, kind: .other(desc.type.rawValue))
                }
            }

        self.outputs = description.outputDescriptionsByName
            .sorted { $0.key < $1.key }
            .map { name, desc -> ModelOutputSpec in
                let c = desc.multiArrayConstraint
                return ModelOutputSpec(
                    name: name,
                    featureType: desc.type,
                    shape: c?.shape.map(\.intValue) ?? [],
                    dataType: c?.dataType ?? .float32
                )
            }
    }

    public func input(preferredName: String?) -> ModelInputSpec? {
        if let preferredName, !preferredName.isEmpty,
           let exact = inputs.first(where: { $0.name == preferredName }) {
            return exact
        }
        return inputs.first
    }

    public func output(named name: String) -> ModelOutputSpec? {
        outputs.first { $0.name == name }
    }

    public func output(containingSubstring needle: String) -> ModelOutputSpec? {
        let lower = needle.lowercased()
        return outputs.first { $0.name.lowercased().contains(lower) }
    }
}

// MARK: - Errors & Policy

public enum ModelRegistryError: Error, LocalizedError, Sendable {
    case modelsDirectoryNotFound([URL])
    case manifestNotFound(URL)
    case manifestDecodeFailed(URL, String)
    case modelPackageNotFound(ModelSlot, [URL])
    case checksumMismatch(ModelSlot, expected: String, actual: String)
    case compilationFailed(ModelSlot, String)
    case loadFailed(ModelSlot, String)
    case warmupFailed(ModelSlot, String)
    case invalidInputFeature(String)

    public var errorDescription: String? {
        switch self {
        case .modelsDirectoryNotFound(let searched):
            let paths = searched.map(\.path).joined(separator: ", ")
            return "Could not locate models directory. Searched: \(paths)"
        case .manifestNotFound(let url):
            return "Model manifest not found at \(url.path)"
        case .manifestDecodeFailed(let url, let detail):
            return "Failed to decode manifest at \(url.path): \(detail)"
        case .modelPackageNotFound(let slot, let candidates):
            let paths = candidates.map(\.path).joined(separator: ", ")
            return "Model package for slot '\(slot.rawValue)' not found. Tried: \(paths)"
        case .checksumMismatch(let slot, let expected, let actual):
            return "SHA-256 mismatch for slot '\(slot.rawValue)': expected \(expected), got \(actual)"
        case .compilationFailed(let slot, let detail):
            return "Failed to compile model '\(slot.rawValue)': \(detail)"
        case .loadFailed(let slot, let detail):
            return "Failed to load Core ML model '\(slot.rawValue)': \(detail)"
        case .warmupFailed(let slot, let detail):
            return "Warm-up inference failed for '\(slot.rawValue)': \(detail)"
        case .invalidInputFeature(let detail):
            return "Invalid Core ML input feature: \(detail)"
        }
    }
}

/// Controls how manifest SHA-256 checksums are validated during model loading.
public enum ChecksumPolicy: Sendable {
    case disabled
    case warnOnMismatch
    case strict
}

// MARK: - Loaded Model Handle

/// Thread-safe handle to a compiled and loaded Core ML model.
///
/// `MLModel.prediction(from:)` is documented thread-safe by Apple Core ML;
/// all stored metadata on `LoadedModel` is immutable except `warmedUp`,
/// which is updated under a lock.
public final class LoadedModel: @unchecked Sendable {
    public let slot: ModelSlot
    public let entry: ModelEntry?
    public let model: MLModel
    public let packageURL: URL
    public let compiledURL: URL
    public let inspection: ModelIOInspection

    private let lock = NSLock()
    private var _warmedUp: Bool = false

    public var isWarmedUp: Bool {
        lock.withLock { _warmedUp }
    }

    init(
        slot: ModelSlot,
        entry: ModelEntry?,
        model: MLModel,
        packageURL: URL,
        compiledURL: URL
    ) {
        self.slot = slot
        self.entry = entry
        self.model = model
        self.packageURL = packageURL
        self.compiledURL = compiledURL
        self.inspection = ModelIOInspection(description: model.modelDescription)
    }

    func markWarmedUp() {
        lock.withLock { _warmedUp = true }
    }

    /// Runs a single prediction synchronously.
    public func predict(features: [String: MLFeatureValue]) throws -> MLFeatureProvider {
        let provider = try MLDictionaryFeatureProvider(dictionary: features)
        return try model.prediction(from: provider)
    }
}

// MARK: - Model Registry

/// Discovers, verifies, compiles, caches, loads, and warms up Fovea Core ML models.
///
/// Search order for `models/`:
/// 1. Explicit URL passed to `init(modelsDirectory:)`
/// 2. `FOVEA_MODELS_DIR` environment variable (if set)
/// 3. `Bundle.main.resourceURL/models`
/// 4. `~/Library/Application Support/Fovea/models`
/// 5. Relative repository `models/` (walking upward from current working directory and bundle URL)
///
/// Compiled `.mlmodelc` bundles are cached in `~/Library/Caches/Fovea/CompiledModels/`
/// keyed by model stem + deterministic content/mtime fingerprint so subsequent launches
/// skip `MLModel.compileModel(at:)` completely.
public final class ModelRegistry: @unchecked Sendable {
    public let modelsDirectory: URL
    public let compiledCacheDirectory: URL
    public let computeUnits: MLComputeUnits
    public let checksumPolicy: ChecksumPolicy

    private let lock = NSLock()
    private var _manifest: ModelManifest?
    private var _loaded: [ModelSlot: LoadedModel] = [:]

    public var manifest: ModelManifest? {
        lock.withLock { _manifest }
    }

    /// Creates a registry using automatic `models/` discovery when `modelsDirectory` is `nil`.
    public init(
        modelsDirectory: URL? = nil,
        compiledCacheDirectory: URL? = nil,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        checksumPolicy: ChecksumPolicy = .warnOnMismatch
    ) throws {
        self.computeUnits = computeUnits
        self.checksumPolicy = checksumPolicy
        self.modelsDirectory = try Self.resolveModelsDirectory(explicit: modelsDirectory)
        self.compiledCacheDirectory = compiledCacheDirectory ?? Self.defaultCompiledCacheDirectory()

        try? FileManager.default.createDirectory(
            at: self.compiledCacheDirectory,
            withIntermediateDirectories: true
        )

        // Attempt to load manifest.json if present (non-fatal if absent so individual
        // .mlpackage files can still be discovered and loaded by filename).
        let manifestURL = self.modelsDirectory.appendingPathComponent("manifest.json")
        if FileManager.default.fileExists(atPath: manifestURL.path) {
            self._manifest = try Self.decodeManifest(at: manifestURL)
        }
    }

    /// Creates a registry pointing at an explicit directory without requiring it to exist yet
    /// (useful for tests or deferred model download).
    public init(
        uncheckedModelsDirectory: URL,
        compiledCacheDirectory: URL? = nil,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        checksumPolicy: ChecksumPolicy = .warnOnMismatch,
        manifest: ModelManifest? = nil
    ) {
        self.modelsDirectory = uncheckedModelsDirectory
        self.compiledCacheDirectory = compiledCacheDirectory ?? Self.defaultCompiledCacheDirectory()
        self.computeUnits = computeUnits
        self.checksumPolicy = checksumPolicy
        self._manifest = manifest
    }

    // MARK: - Discovery

    public static func defaultCompiledCacheDirectory() -> URL {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        return caches
            .appendingPathComponent("Fovea", isDirectory: true)
            .appendingPathComponent("CompiledModels", isDirectory: true)
    }

    public static func candidateModelsDirectories(explicit: URL? = nil) -> [URL] {
        var candidates: [URL] = []
        if let explicit {
            candidates.append(explicit)
        }
        if let envPath = ProcessInfo.processInfo.environment["FOVEA_MODELS_DIR"], !envPath.isEmpty {
            candidates.append(URL(fileURLWithPath: envPath, isDirectory: true))
        }
        if let resourceURL = Bundle.main.resourceURL {
            candidates.append(resourceURL.appendingPathComponent("models", isDirectory: true))
        }
        if let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            candidates.append(
                appSupport
                    .appendingPathComponent("Fovea", isDirectory: true)
                    .appendingPathComponent("models", isDirectory: true)
            )
        }

        // Walk upward from CWD and bundle URL to locate repository-local `models/`.
        let roots = [
            URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true),
            Bundle.main.bundleURL
        ]
        for root in roots {
            var dir = root.standardizedFileURL
            for _ in 0..<6 {
                candidates.append(dir.appendingPathComponent("models", isDirectory: true))
                let parent = dir.deletingLastPathComponent()
                if parent.path == dir.path { break }
                dir = parent
            }
        }

        var unique: [URL] = []
        var seen = Set<String>()
        for url in candidates {
            let key = url.standardizedFileURL.path
            if seen.insert(key).inserted {
                unique.append(url.standardizedFileURL)
            }
        }
        return unique
    }

    public static func resolveModelsDirectory(explicit: URL? = nil) throws -> URL {
        let fm = FileManager.default
        let candidates = candidateModelsDirectories(explicit: explicit)

        // First pass: prefer a directory that already contains manifest.json or at least one .mlpackage.
        for candidate in candidates {
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: candidate.path, isDirectory: &isDir), isDir.boolValue else {
                continue
            }
            if fm.fileExists(atPath: candidate.appendingPathComponent("manifest.json").path) {
                return candidate
            }
            if let contents = try? fm.contentsOfDirectory(atPath: candidate.path),
               contents.contains(where: { $0.hasSuffix(".mlpackage") || $0.hasSuffix(".mlmodelc") }) {
                return candidate
            }
        }

        // Second pass: accept any existing `models/` directory.
        for candidate in candidates {
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: candidate.path, isDirectory: &isDir), isDir.boolValue {
                return candidate
            }
        }

        throw ModelRegistryError.modelsDirectoryNotFound(candidates)
    }

    /// Reloads `models/manifest.json` from disk.
    @discardableResult
    public func reloadManifest() throws -> ModelManifest {
        let manifestURL = modelsDirectory.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            throw ModelRegistryError.manifestNotFound(manifestURL)
        }
        let decoded = try Self.decodeManifest(at: manifestURL)
        lock.withLock { _manifest = decoded }
        return decoded
    }

    private static func decodeManifest(at url: URL) throws -> ModelManifest {
        do {
            let data = try Data(contentsOf: url)
            return try JSONDecoder().decode(ModelManifest.self, from: data)
        } catch {
            throw ModelRegistryError.manifestDecodeFailed(url, error.localizedDescription)
        }
    }

    // MARK: - Loading & Caching

    /// Returns an already-loaded model for `slot`, if present in memory.
    public func loadedModel(for slot: ModelSlot) -> LoadedModel? {
        lock.withLock { _loaded[slot] }
    }

    /// Returns whether a package for `slot` exists on disk.
    public func isAvailable(slot: ModelSlot) -> Bool {
        (try? resolvePackageURL(for: slot).url) != nil
    }

    /// Returns all slots whose `.mlpackage` or `.mlmodelc` currently exists on disk.
    public func availableSlots() -> [ModelSlot] {
        ModelSlot.allCases.filter { isAvailable(slot: $0) }
    }

    /// Loads (compiling & caching `.mlmodelc` if needed) the Core ML model for `slot`.
    @discardableResult
    public func load(slot: ModelSlot, forceReload: Bool = false) throws -> LoadedModel {
        if !forceReload, let cached = loadedModel(for: slot) {
            return cached
        }

        let (packageURL, entry) = try resolvePackageURL(for: slot)

        if let expectedHash = entry?.sha256, !expectedHash.isEmpty, checksumPolicy != .disabled {
            try validateChecksum(slot: slot, packageURL: packageURL, expectedHex: expectedHash)
        }

        let compiledURL = try compileOrReuseCachedModel(slot: slot, packageURL: packageURL, entry: entry)

        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        config.allowLowPrecisionAccumulationOnGPU = true
        config.modelDisplayName = entry?.name ?? slot.rawValue

        let timer = StageTimer()
        let mlModel: MLModel
        do {
            mlModel = try MLModel(contentsOf: compiledURL, configuration: config)
        } catch {
            throw ModelRegistryError.loadFailed(slot, error.localizedDescription)
        }

        let handle = LoadedModel(
            slot: slot,
            entry: entry,
            model: mlModel,
            packageURL: packageURL,
            compiledURL: compiledURL
        )
        lock.withLock { _loaded[slot] = handle }

        let loadMs = timer.elapsed.milliseconds
        Log.vision.info("Loaded model \(slot.rawValue, privacy: .public) from \(compiledURL.lastPathComponent, privacy: .public) in \(loadMs, format: .fixed(precision: 1)) ms")
        return handle
    }

    /// Loads all models that currently exist on disk. Missing optional slots are skipped.
    @discardableResult
    public func loadAllAvailable() throws -> [ModelSlot: LoadedModel] {
        var result: [ModelSlot: LoadedModel] = [:]
        for slot in availableSlots() {
            result[slot] = try load(slot: slot)
        }
        return result
    }

    /// Async convenience wrapper around `load(slot:)`.
    public func loadAsync(slot: ModelSlot, forceReload: Bool = false) async throws -> LoadedModel {
        try await Task.detached(priority: .userInitiated) {
            try self.load(slot: slot, forceReload: forceReload)
        }.value
    }

    /// Runs `iterations` (default 2) dummy inferences on each loaded model (or specified slots)
    /// to pre-compile ANE/GPU graphs so the first live camera frame runs in < 2 ms instead of ~150 ms.
    public func warmUp(slots: [ModelSlot]? = nil, iterations: Int = 2) throws {
        let targets: [LoadedModel] = lock.withLock {
            if let slots {
                return slots.compactMap { _loaded[$0] }
            }
            return Array(_loaded.values)
        }

        for loaded in targets {
            try warmUp(loadedModel: loaded, iterations: iterations)
        }
    }

    public func warmUp(loadedModel: LoadedModel, iterations: Int = 2) throws {
        let runs = max(1, iterations)
        let provider = try Self.makeDummyInputProvider(for: loadedModel.inspection)
        let timer = StageTimer()
        do {
            for _ in 0..<runs {
                _ = try loadedModel.model.prediction(from: provider)
            }
        } catch {
            throw ModelRegistryError.warmupFailed(loadedModel.slot, error.localizedDescription)
        }
        loadedModel.markWarmedUp()
        let elapsedMs = timer.elapsed.milliseconds
        Log.vision.info("Warmed up \(loadedModel.slot.rawValue, privacy: .public) (\(runs)x) in \(elapsedMs, format: .fixed(precision: 1)) ms")
    }

    /// Unloads in-memory `MLModel` instances (compiled cache on disk is preserved).
    public func unloadAll() {
        lock.withLock { _loaded.removeAll() }
    }

    // MARK: - Package Resolution & Compilation Cache

    private func resolvePackageURL(for slot: ModelSlot) throws -> (url: URL, entry: ModelEntry?) {
        let fm = FileManager.default
        let entry = manifest?.entry(for: slot)
        var tried: [URL] = []

        if let entry {
            let candidate = modelsDirectory.appendingPathComponent(entry.filename)
            tried.append(candidate)
            if fm.fileExists(atPath: candidate.path) {
                return (candidate, entry)
            }
        }

        for filename in slot.defaultFilenames {
            let candidate = modelsDirectory.appendingPathComponent(filename)
            if !tried.contains(candidate) {
                tried.append(candidate)
            }
            if fm.fileExists(atPath: candidate.path) {
                return (candidate, entry)
            }
        }

        throw ModelRegistryError.modelPackageNotFound(slot, tried)
    }

    private func compileOrReuseCachedModel(
        slot: ModelSlot,
        packageURL: URL,
        entry: ModelEntry?
    ) throws -> URL {
        // Already pre-compiled .mlmodelc directly in models/
        if packageURL.pathExtension == "mlmodelc" {
            return packageURL
        }

        let fm = FileManager.default
        try fm.createDirectory(at: compiledCacheDirectory, withIntermediateDirectories: true)

        let stem = packageURL.deletingPathExtension().lastPathComponent
        let fingerprint = Self.packageFingerprint(at: packageURL, manifestHash: entry?.sha256)
        let shortKey = String(fingerprint.prefix(16))
        let cachedURL = compiledCacheDirectory.appendingPathComponent("\(stem)-\(shortKey).mlmodelc", isDirectory: true)

        if fm.fileExists(atPath: cachedURL.path),
           let contents = try? fm.contentsOfDirectory(atPath: cachedURL.path),
           !contents.isEmpty {
            return cachedURL
        }

        let timer = StageTimer()
        let tempCompiledURL: URL
        do {
            tempCompiledURL = try MLModel.compileModel(at: packageURL)
        } catch {
            throw ModelRegistryError.compilationFailed(slot, error.localizedDescription)
        }

        do {
            // Remove older cache versions for this stem.
            if let existing = try? fm.contentsOfDirectory(at: compiledCacheDirectory, includingPropertiesForKeys: nil) {
                for item in existing where item.lastPathComponent.hasPrefix("\(stem)-") && item != cachedURL {
                    try? fm.removeItem(at: item)
                }
            }
            if fm.fileExists(atPath: cachedURL.path) {
                try? fm.removeItem(at: tempCompiledURL)
            } else {
                try fm.moveItem(at: tempCompiledURL, to: cachedURL)
            }
        } catch {
            // If another thread raced to populate cachedURL, reuse it if valid; otherwise fallback to tempCompiledURL.
            if fm.fileExists(atPath: cachedURL.path) {
                try? fm.removeItem(at: tempCompiledURL)
                return cachedURL
            }
            return tempCompiledURL
        }

        let compileMs = timer.elapsed.milliseconds
        Log.vision.info("Compiled \(packageURL.lastPathComponent, privacy: .public) → \(cachedURL.lastPathComponent, privacy: .public) in \(compileMs, format: .fixed(precision: 1)) ms")
        return cachedURL
    }

    /// Computes a fast deterministic fingerprint over file paths, byte sizes, and modification dates
    /// inside an `.mlpackage` directory (or single file), mixed with any manifest SHA-256.
    public static func packageFingerprint(at url: URL, manifestHash: String? = nil) -> String {
        var hasher = SHA256()
        if let manifestHash, !manifestHash.isEmpty {
            hasher.update(data: Data(manifestHash.utf8))
        }

        let fm = FileManager.default
        let keys: Set<URLResourceKey> = [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey]
        if let enumerator = fm.enumerator(
            at: url,
            includingPropertiesForKeys: Array(keys),
            options: [.skipsHiddenFiles]
        ) {
            var entries: [String] = []
            let basePath = url.standardizedFileURL.path
            for case let fileURL as URL in enumerator {
                guard let vals = try? fileURL.resourceValues(forKeys: keys),
                      vals.isRegularFile == true else { continue }
                let rel = fileURL.standardizedFileURL.path.replacingOccurrences(of: basePath, with: "")
                let size = vals.fileSize ?? 0
                let mtime = Int64(((vals.contentModificationDate?.timeIntervalSince1970 ?? 0) * 1000.0).rounded())
                entries.append("\(rel)|\(size)|\(mtime)")
            }
            entries.sort()
            for item in entries {
                hasher.update(data: Data(item.utf8))
                hasher.update(data: Data([0x0A]))
            }
        } else if let attrs = try? fm.attributesOfItem(atPath: url.path) {
            let size = (attrs[.size] as? NSNumber)?.int64Value ?? 0
            let mtime = Int64((((attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0) * 1000.0).rounded())
            hasher.update(data: Data("\(url.lastPathComponent)|\(size)|\(mtime)".utf8))
        }

        let digest = hasher.finalize()
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    /// Computes SHA-256 of a file or deterministically over all sorted regular files in an `.mlpackage`.
    public static func contentSHA256(at url: URL) throws -> String {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &isDir) else {
            return ""
        }

        var hasher = SHA256()
        if !isDir.boolValue {
            try updateHasher(&hasher, fileURL: url)
        } else {
            let keys: Set<URLResourceKey> = [.isRegularFileKey]
            guard let enumerator = fm.enumerator(at: url, includingPropertiesForKeys: Array(keys)) else {
                return ""
            }
            var files: [(rel: String, url: URL)] = []
            let basePath = url.standardizedFileURL.path
            for case let fileURL as URL in enumerator {
                guard let vals = try? fileURL.resourceValues(forKeys: keys),
                      vals.isRegularFile == true else { continue }
                let rel = fileURL.standardizedFileURL.path.replacingOccurrences(of: basePath, with: "")
                files.append((rel, fileURL))
            }
            files.sort { $0.rel < $1.rel }
            for item in files {
                hasher.update(data: Data(item.rel.utf8))
                try updateHasher(&hasher, fileURL: item.url)
            }
        }

        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Computes SHA-256 over sorted `Data/com.apple.CoreML/*` files as `concat(rel_posix_path + "\0" + bytes)`,
    /// matching `models/manifest.json` (`hashAlgorithm`).
    public static func coreMLDataSHA256(at packageURL: URL) throws -> String {
        let coreMLRoot = packageURL
            .appendingPathComponent("Data", isDirectory: true)
            .appendingPathComponent("com.apple.CoreML", isDirectory: true)
        let fm = FileManager.default
        guard fm.fileExists(atPath: coreMLRoot.path) else { return "" }

        let keys: Set<URLResourceKey> = [.isRegularFileKey]
        guard let enumerator = fm.enumerator(at: coreMLRoot, includingPropertiesForKeys: Array(keys)) else {
            return ""
        }
        let pkgBase = packageURL.standardizedFileURL.path
        let prefix = pkgBase.hasSuffix("/") ? pkgBase : (pkgBase + "/")
        var files: [(rel: String, url: URL)] = []
        for case let fileURL as URL in enumerator {
            guard let vals = try? fileURL.resourceValues(forKeys: keys),
                  vals.isRegularFile == true else { continue }
            let fullPath = fileURL.standardizedFileURL.path
            let rel = fullPath.hasPrefix(prefix) ? String(fullPath.dropFirst(prefix.count)) : fileURL.lastPathComponent
            files.append((rel, fileURL))
        }
        files.sort { $0.rel < $1.rel }
        var hasher = SHA256()
        for item in files {
            hasher.update(data: Data(item.rel.utf8))
            hasher.update(data: Data([0]))
            try updateHasher(&hasher, fileURL: item.url)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func updateHasher(_ hasher: inout SHA256, fileURL: URL) throws {
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        while true {
            let chunk = try handle.read(upToCount: 1 << 20)
            guard let chunk, !chunk.isEmpty else { break }
            hasher.update(data: chunk)
        }
    }

    private func validateChecksum(slot: ModelSlot, packageURL: URL, expectedHex: String) throws {
        let expected = expectedHex.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        guard !expected.isEmpty else { return }

        // Check manifest CoreML Data/* deterministic hash (`rel_posix_path + '\0' + bytes`) first.
        if let coreMLHash = try? Self.coreMLDataSHA256(at: packageURL), coreMLHash == expected {
            return
        }

        // Check full package hash and raw weight.bin hash as fallbacks.
        let packageHash = (try? Self.contentSHA256(at: packageURL)) ?? ""
        if packageHash == expected { return }

        let weightsURL = packageURL
            .appendingPathComponent("Data", isDirectory: true)
            .appendingPathComponent("com.apple.CoreML", isDirectory: true)
            .appendingPathComponent("weights", isDirectory: true)
            .appendingPathComponent("weight.bin")
        if FileManager.default.fileExists(atPath: weightsURL.path),
           let weightsHash = try? Self.contentSHA256(at: weightsURL),
           weightsHash == expected {
            return
        }

        switch checksumPolicy {
        case .disabled:
            return
        case .warnOnMismatch:
            Log.vision.warning("Checksum mismatch for \(slot.rawValue, privacy: .public): manifest=\(expected, privacy: .public), computed=\(packageHash, privacy: .public)")
        case .strict:
            throw ModelRegistryError.checksumMismatch(slot, expected: expected, actual: packageHash)
        }
    }

    // MARK: - Dummy Feature Provider (Warm-Up)

    public static func makeDummyInputProvider(for inspection: ModelIOInspection) throws -> MLFeatureProvider {
        var dict: [String: MLFeatureValue] = [:]
        for spec in inspection.inputs {
            switch spec.kind {
            case .image(let width, let height, let pixelFormat):
                let format: OSType = (pixelFormat == kCVPixelFormatType_OneComponent8)
                    ? kCVPixelFormatType_OneComponent8
                    : kCVPixelFormatType_32BGRA
                var pb: CVPixelBuffer?
                let attrs: [CFString: Any] = [
                    kCVPixelBufferCGImageCompatibilityKey: true,
                    kCVPixelBufferCGBitmapContextCompatibilityKey: true,
                    kCVPixelBufferMetalCompatibilityKey: true,
                    kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]
                ]
                let status = CVPixelBufferCreate(
                    kCFAllocatorDefault,
                    max(1, width),
                    max(1, height),
                    format,
                    attrs as CFDictionary,
                    &pb
                )
                guard status == kCVReturnSuccess, let pixelBuffer = pb else {
                    throw ModelRegistryError.invalidInputFeature("Unable to allocate dummy \(width)x\(height) CVPixelBuffer")
                }
                CVPixelBufferLockBaseAddress(pixelBuffer, [])
                if let base = CVPixelBufferGetBaseAddress(pixelBuffer) {
                    memset(base, 0, CVPixelBufferGetBytesPerRow(pixelBuffer) * CVPixelBufferGetHeight(pixelBuffer))
                }
                CVPixelBufferUnlockBaseAddress(pixelBuffer, [])
                dict[spec.name] = MLFeatureValue(pixelBuffer: pixelBuffer)

            case .multiArray(let shape, let dataType):
                let resolvedShape = shape.isEmpty ? [1] : shape.map { max(1, $0) }
                let nsShape = resolvedShape.map { NSNumber(value: $0) }
                let array = try MLMultiArray(shape: nsShape, dataType: dataType)
                MLMultiArrayIO.zeroFill(array)
                dict[spec.name] = MLFeatureValue(multiArray: array)

            case .other(let rawType):
                throw ModelRegistryError.invalidInputFeature("Unsupported input feature type \(rawType) for '\(spec.name)'")
            }
        }
        return try MLDictionaryFeatureProvider(dictionary: dict)
    }
}

// MARK: - Stride-Safe MLMultiArray Utilities

/// Fast, stride-aware utilities for reading and writing `MLMultiArray` tensors.
///
/// Core ML / Neural Engine frequently returns tensors with 64-byte row padding in
/// `MLMultiArray.strides`. Blindly indexing `dataPointer` as tightly packed memory
/// silently corrupts outputs; `MLMultiArrayIO` checks contiguity and falls back to
/// exact stride-based pointer addressing without `NSNumber` boxing overhead.
public enum MLMultiArrayIO {

    /// Returns `true` iff `array` has tightly packed C-order (row-major) strides.
    public static func isContiguousRowMajor(_ array: MLMultiArray) -> Bool {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        guard shape.count == strides.count, !shape.isEmpty else { return true }
        var expectedStride = 1
        for i in stride(from: shape.count - 1, through: 0, by: -1) {
            if shape[i] > 1 && strides[i] != expectedStride {
                return false
            }
            expectedStride *= max(1, shape[i])
        }
        return true
    }

    /// Zeroes all storage in an `MLMultiArray`.
    public static func zeroFill(_ array: MLMultiArray) {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        guard !shape.isEmpty else { return }
        let span: Int
        if let maxStride = zip(shape, strides).map({ max(0, $0 - 1) * $1 }).reduce(0, +) as Int? {
            span = maxStride + 1
        } else {
            span = array.count
        }
        let elemSize: Int
        switch array.dataType {
        case .int8: elemSize = 1
        case .float16: elemSize = 2
        case .float32, .int32: elemSize = 4
        case .double: elemSize = 8
        @unknown default: elemSize = 4
        }
        memset(array.dataPointer, 0, span * elemSize)
    }

    /// Reads all logical elements of `array` in C-order (row-major) into a flat `[Float]` array,
    /// properly honoring padded strides and `.float16` / `.float32` / `.double` / `.int32` storage.
    public static func readFloats(_ array: MLMultiArray) -> [Float] {
        let shape = array.shape.map(\.intValue)
        let total = shape.reduce(1, *)
        guard total > 0 else { return [] }

        if isContiguousRowMajor(array) {
            return readContiguousFloats(pointer: array.dataPointer, count: total, dataType: array.dataType)
        }

        let strides = array.strides.map(\.intValue)
        var out = [Float](repeating: 0, count: total)
        out.withUnsafeMutableBufferPointer { dst in
            var indices = [Int](repeating: 0, count: shape.count)
            let rawPtr = array.dataPointer
            for linear in 0..<total {
                var offset = 0
                for d in 0..<shape.count {
                    offset += indices[d] * strides[d]
                }
                dst[linear] = readSingleFloat(pointer: rawPtr, elementOffset: offset, dataType: array.dataType)
                // Increment multi-dimensional index
                for d in stride(from: shape.count - 1, through: 0, by: -1) {
                    indices[d] += 1
                    if indices[d] < shape[d] { break }
                    indices[d] = 0
                }
            }
        }
        return out
    }

    /// Reads all logical elements of `array` in C-order into `[Double]`.
    public static func readDoubles(_ array: MLMultiArray) -> [Double] {
        let shape = array.shape.map(\.intValue)
        let total = shape.reduce(1, *)
        guard total > 0 else { return [] }

        if array.dataType == .double && isContiguousRowMajor(array) {
            let src = array.dataPointer.assumingMemoryBound(to: Double.self)
            return Array(UnsafeBufferPointer(start: src, count: total))
        }
        return readFloats(array).map(Double.init)
    }

    /// Writes a flat C-order `[Float]` buffer into `array` respecting strides and `array.dataType`.
    public static func writeFloats(_ values: [Float], into array: MLMultiArray) {
        let shape = array.shape.map(\.intValue)
        let total = min(values.count, shape.reduce(1, *))
        guard total > 0 else { return }

        if isContiguousRowMajor(array) {
            writeContiguousFloats(values, count: total, pointer: array.dataPointer, dataType: array.dataType)
            return
        }

        let strides = array.strides.map(\.intValue)
        var indices = [Int](repeating: 0, count: shape.count)
        let rawPtr = array.dataPointer
        for linear in 0..<total {
            var offset = 0
            for d in 0..<shape.count {
                offset += indices[d] * strides[d]
            }
            writeSingleFloat(values[linear], pointer: rawPtr, elementOffset: offset, dataType: array.dataType)
            for d in stride(from: shape.count - 1, through: 0, by: -1) {
                indices[d] += 1
                if indices[d] < shape[d] { break }
                indices[d] = 0
            }
        }
    }

    private static func readContiguousFloats(
        pointer: UnsafeMutableRawPointer,
        count: Int,
        dataType: MLMultiArrayDataType
    ) -> [Float] {
        switch dataType {
        case .float32:
            let src = pointer.assumingMemoryBound(to: Float.self)
            return Array(UnsafeBufferPointer(start: src, count: count))
        case .float16:
            #if arch(arm64)
            let src = pointer.assumingMemoryBound(to: Float16.self)
            var out = [Float](repeating: 0, count: count)
            for i in 0..<count { out[i] = Float(src[i]) }
            return out
            #else
            let src = pointer.assumingMemoryBound(to: UInt16.self)
            var out = [Float](repeating: 0, count: count)
            for i in 0..<count { out[i] = halfToFloat(src[i]) }
            return out
            #endif
        case .double:
            let src = pointer.assumingMemoryBound(to: Double.self)
            var out = [Float](repeating: 0, count: count)
            for i in 0..<count { out[i] = Float(src[i]) }
            return out
        case .int32:
            let src = pointer.assumingMemoryBound(to: Int32.self)
            var out = [Float](repeating: 0, count: count)
            for i in 0..<count { out[i] = Float(src[i]) }
            return out
        case .int8:
            let src = pointer.assumingMemoryBound(to: Int8.self)
            var out = [Float](repeating: 0, count: count)
            for i in 0..<count { out[i] = Float(src[i]) }
            return out
        @unknown default:
            let src = pointer.assumingMemoryBound(to: Float.self)
            return Array(UnsafeBufferPointer(start: src, count: count))
        }
    }

    private static func writeContiguousFloats(
        _ values: [Float],
        count: Int,
        pointer: UnsafeMutableRawPointer,
        dataType: MLMultiArrayDataType
    ) {
        switch dataType {
        case .float32:
            let dst = pointer.assumingMemoryBound(to: Float.self)
            values.withUnsafeBufferPointer { src in
                guard let base = src.baseAddress else { return }
                memcpy(dst, base, count * MemoryLayout<Float>.stride)
            }
        case .float16:
            #if arch(arm64)
            let dst = pointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<count { dst[i] = Float16(values[i]) }
            #else
            let dst = pointer.assumingMemoryBound(to: UInt16.self)
            for i in 0..<count { dst[i] = floatToHalf(values[i]) }
            #endif
        case .double:
            let dst = pointer.assumingMemoryBound(to: Double.self)
            for i in 0..<count { dst[i] = Double(values[i]) }
        case .int32:
            let dst = pointer.assumingMemoryBound(to: Int32.self)
            for i in 0..<count { dst[i] = Int32(values[i].rounded()) }
        case .int8:
            let dst = pointer.assumingMemoryBound(to: Int8.self)
            for i in 0..<count { dst[i] = Int8(clamping: Int(values[i].rounded())) }
        @unknown default:
            let dst = pointer.assumingMemoryBound(to: Float.self)
            for i in 0..<count { dst[i] = values[i] }
        }
    }

    @inline(__always)
    private static func readSingleFloat(
        pointer: UnsafeMutableRawPointer,
        elementOffset: Int,
        dataType: MLMultiArrayDataType
    ) -> Float {
        switch dataType {
        case .float32:
            return pointer.assumingMemoryBound(to: Float.self)[elementOffset]
        case .float16:
            #if arch(arm64)
            return Float(pointer.assumingMemoryBound(to: Float16.self)[elementOffset])
            #else
            return halfToFloat(pointer.assumingMemoryBound(to: UInt16.self)[elementOffset])
            #endif
        case .double:
            return Float(pointer.assumingMemoryBound(to: Double.self)[elementOffset])
        case .int32:
            return Float(pointer.assumingMemoryBound(to: Int32.self)[elementOffset])
        case .int8:
            return Float(pointer.assumingMemoryBound(to: Int8.self)[elementOffset])
        @unknown default:
            return pointer.assumingMemoryBound(to: Float.self)[elementOffset]
        }
    }

    @inline(__always)
    private static func writeSingleFloat(
        _ value: Float,
        pointer: UnsafeMutableRawPointer,
        elementOffset: Int,
        dataType: MLMultiArrayDataType
    ) {
        switch dataType {
        case .float32:
            pointer.assumingMemoryBound(to: Float.self)[elementOffset] = value
        case .float16:
            #if arch(arm64)
            pointer.assumingMemoryBound(to: Float16.self)[elementOffset] = Float16(value)
            #else
            pointer.assumingMemoryBound(to: UInt16.self)[elementOffset] = floatToHalf(value)
            #endif
        case .double:
            pointer.assumingMemoryBound(to: Double.self)[elementOffset] = Double(value)
        case .int32:
            pointer.assumingMemoryBound(to: Int32.self)[elementOffset] = Int32(value.rounded())
        case .int8:
            pointer.assumingMemoryBound(to: Int8.self)[elementOffset] = Int8(clamping: Int(value.rounded()))
        @unknown default:
            pointer.assumingMemoryBound(to: Float.self)[elementOffset] = value
        }
    }

    #if !arch(arm64)
    private static func halfToFloat(_ h: UInt16) -> Float {
        let sign = UInt32(h & 0x8000) << 16
        let exp = Int((h & 0x7C00) >> 10)
        let mant = UInt32(h & 0x03FF)
        if exp == 0 {
            if mant == 0 { return Float(bitPattern: sign) }
            var m = mant
            var e = -14
            while (m & 0x0400) == 0 {
                m <<= 1
                e -= 1
            }
            m &= 0x03FF
            let fExp = UInt32(e + 127) << 23
            return Float(bitPattern: sign | fExp | (m << 13))
        } else if exp == 31 {
            return Float(bitPattern: sign | 0x7F80_0000 | (mant << 13))
        }
        let fExp = UInt32(exp - 15 + 127) << 23
        return Float(bitPattern: sign | fExp | (mant << 13))
    }

    private static func floatToHalf(_ f: Float) -> UInt16 {
        let bits = f.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let exp = Int((bits >> 23) & 0xFF) - 127 + 15
        let mant = (bits >> 13) & 0x03FF
        if exp <= 0 { return sign }
        if exp >= 31 { return sign | 0x7C00 }
        return sign | UInt16(exp << 10) | UInt16(mant)
    }
    #endif
}
