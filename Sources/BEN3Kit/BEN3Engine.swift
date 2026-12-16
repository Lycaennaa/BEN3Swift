import Foundation

/// Compute precision for Metal inference.
public enum BEN3Precision: String, Sendable {
    case fp16
    case fp32
    case mixed

    var runtimePrecision: MetalRuntime.ComputePrecision {
        switch self {
        case .fp16: return .fp16
        case .fp32: return .fp32
        case .mixed: return .mixed
        }
    }
}

/// Controls whether BEN3 writes a grayscale alpha mask or a background-removed color cutout.
public enum BEN3OutputMode: Equatable, Sendable {
    /// 8-bit grayscale alpha mask (`1024x1024` by default, or original oriented input dimensions when `originalSize == true`).
    case mask(originalSize: Bool = false)
    /// Full-resolution cutout: transparent RGBA when `background == nil`, or composited onto a solid RGB background.
    case cutout(background: BEN3RGBColor? = nil, decontaminate: Bool = true)
}

/// Summary returned after processing an image or animation.
public struct BEN3ProcessResult: Sendable {
    public let frameCount: Int
    public let width: Int
    public let height: Int
    public let outputPath: String
    public let mode: BEN3OutputMode
    public let elapsedSeconds: Double
}

/// Metadata summary returned by `BEN3Engine.inspectCheckpoint(url:)`.
public struct BEN3InspectionSummary: Sendable {
    public struct TensorSummary: Sendable {
        public let name: String
        public let shape: [Int]
        public let dtype: String
        public let isContiguous: Bool
    }

    public let tensors: [TensorSummary]
    public let parameterCount: Int
}

/// Public high-level inference engine for embedding BEN3 in macOS apps, batch jobs, or persistent workers.
/// Keeps the Metal device, compiled MSL shaders, checkpoint mapping, and DINOv3 encoder warm across requests.
public final class BEN3Engine {
    public enum EngineError: Error, CustomStringConvertible {
        case invalidOutputPaths
        case animatedInputRequiresAnimatedOutput
        case unsupportedOutputFormat(String)
        case precisionRequiresFullCheckpoint(BEN3Precision, BEN3PackFormat)

        public var description: String {
            switch self {
            case .invalidOutputPaths:
                return "Output paths must be unique and must not overwrite any input path."
            case .animatedInputRequiresAnimatedOutput:
                return "Animated inputs require an animated output format (.gif, .png, .apng, or .mov)."
            case .unsupportedOutputFormat(let ext):
                return "Unsupported output format '.\(ext)'."
            case .precisionRequiresFullCheckpoint(let precision, let packFormat):
                return "Precision '\(precision.rawValue)' requires the full FP32 ben3.pth checkpoint; loaded packed .ben3 file uses '\(packFormat.rawValue)'. Use default fp16 precision or pass a ben3.pth file."
            }
        }
    }

    private let weights: BEN3WeightStore
    private let runtime: MetalRuntime
    private let encoder: DINOv3Encoder

    public let precision: BEN3Precision
    public var deviceName: String { runtime.device.name }
    public var packFormat: BEN3PackFormat? { weights.packFormat }
    public var modelFormatDescription: String {
        if let pack = weights.packFormat { return "ben3-\(pack.rawValue)" }
        return "pth-fp32"
    }

    public init(checkpointURL: URL, precision: BEN3Precision = .fp16) throws {
        let weights = try BEN3WeightStore(url: checkpointURL)
        try weights.validatePrecision(precision)
        weights.beginPageCachePrefetch()
        let runtime = try MetalRuntime(precision: precision.runtimePrecision)
        let encoder = try DINOv3Encoder(runtime: runtime, weights: weights)
        self.weights = weights
        self.runtime = runtime
        self.encoder = encoder
        self.precision = precision
    }

    /// Resolves the BEN3 model automatically (packed `.ben3` or `.pth` in `./Models/`,
    /// `$BEN3_MODEL_PATH`, or `~/Library/Application Support/BEN3Native/`), downloading and
    /// repacking to FP16 `.ben3` on first use when `autoDownload` is `true`.
    public convenience init(
        precision: BEN3Precision = .fp16,
        autoDownload: Bool = true,
        autoDownloadFormat: BEN3ModelFormat? = nil,
        progressHandler: ((BEN3ModelStore.DownloadProgress) -> Void)? = nil
    ) throws {
        let resolvedURL = try BEN3ModelStore.resolveModelURL(
            precision: precision,
            autoDownload: autoDownload,
            autoDownloadFormat: autoDownloadFormat ?? (precision == .fp32 ? .pth : .fp16),
            progressHandler: progressHandler
        )
        try self.init(checkpointURL: resolvedURL, precision: precision)
    }

    // MARK: - Checkpoint & Device Introspection

    public static func defaultMetalDeviceName() throws -> String {
        try MetalRuntime.defaultDeviceName()
    }

    public static func inspectCheckpoint(url: URL) throws -> BEN3InspectionSummary {
        let weights = try BEN3WeightStore(url: url)
        return try weights.inspectSummary()
    }

    public static func verifyCheckpointWeights(url: URL) throws -> (tensorCount: Int, totalBytes: Int64) {
        let weights = try BEN3WeightStore(url: url)
        return try weights.verifyWeights()
    }

    public static func encodeFeatureShapes(
        checkpointURL: URL,
        imagePath: String,
        precision: BEN3Precision = .fp16
    ) throws -> [[Int]] {
        let weights = try BEN3WeightStore(url: checkpointURL)
        try weights.validatePrecision(precision)
        weights.beginPageCachePrefetch()
        let runtime = try MetalRuntime(precision: precision.runtimePrecision)
        let encoder = try DINOv3Encoder(runtime: runtime, weights: weights)
        var image: PreparedRGBA8Image? = try ImagePreprocessor.prepareRGBA8(path: imagePath)
        let features = try encoder.run(consumingImage: &image, weights: weights)
        defer { for f in features { f.purge() } }
        return features.map(\.shape)
    }

    // MARK: - Persistent Engine Inference

    /// Runs DINOv3 + DPT on one frame and returns the raw `1024x1024` grayscale alpha mask bytes.
    public func predictMask(imagePath: String, frameIndex: Int = 0) throws -> Data {
        let session = try ImagePreprocessor.ImageSourceSession(path: imagePath)
        let maskBytes = try inferFrameMask(session: session, frameIndex: frameIndex, prefetchedFirstFrame: nil)
        runtime.purgeScratchHeaps()
        return maskBytes
    }

    /// Processes a single image or animated file (GIF/APNG) using this warm engine and writes
    /// the requested mask or background-removed cutout.
    public func process(
        inputPath: String,
        outputPath: String,
        mode: BEN3OutputMode
    ) throws -> BEN3ProcessResult {
        try Self.validatePaths([(inputPath, outputPath)])
        let session = try ImagePreprocessor.ImageSourceSession(path: inputPath)
        let outputURL = URL(fileURLWithPath: outputPath).standardizedFileURL
        return try runJob(
            session: session,
            outputURL: outputURL,
            mode: mode,
            prefetchedFirstFrame: nil
        )
    }

    /// Processes multiple input/output pairs sequentially on this warm engine.
    public func processBatch(
        pairs: [(inputPath: String, outputPath: String)],
        mode: BEN3OutputMode
    ) throws -> [BEN3ProcessResult] {
        try Self.validatePaths(pairs)
        var results: [BEN3ProcessResult] = []
        results.reserveCapacity(pairs.count)
        for pair in pairs {
            let session = try ImagePreprocessor.ImageSourceSession(path: pair.inputPath)
            let outputURL = URL(fileURLWithPath: pair.outputPath).standardizedFileURL
            results.append(try runJob(session: session, outputURL: outputURL, mode: mode, prefetchedFirstFrame: nil))
        }
        return results
    }

    public func purgeTransientCaches() {
        runtime.purgeScratchHeaps()
    }

    // MARK: - Low-Memory One-Shot CLI Fast Path

    /// Overlaps first-frame decode with Metal/checkpoint initialization and drops the encoder
    /// before DPT on single-frame jobs to match the lowest possible peak footprint (~75 MB FP16).
    public static func processOneShot(
        checkpointURL: URL,
        pairs: [(inputPath: String, outputPath: String)],
        precision: BEN3Precision,
        mode: BEN3OutputMode
    ) throws -> [BEN3ProcessResult] {
        try validatePaths(pairs)
        guard !pairs.isEmpty else { return [] }

        let sessions = try pairs.map {
            (try ImagePreprocessor.ImageSourceSession(path: $0.inputPath), URL(fileURLWithPath: $0.outputPath).standardizedFileURL)
        }
        for (session, outputURL) in sessions {
            try FrameOutputPipeline.validateOutputFormat(
                frameCount: session.frameDelays.count,
                outputURL: outputURL,
                mode: mode
            )
        }

        // Overlap frame 0 decode with Metal + checkpoint initialization.
        let prefetchQueue = DispatchQueue(label: "ben3.prefetch", qos: .userInitiated)
        let group = DispatchGroup()
        var prefetched: Result<PreparedRGBA8Image, Error>?
        group.enter()
        let firstSession = sessions[0].0
        prefetchQueue.async {
            defer { group.leave() }
            prefetched = Result { try firstSession.prepareRGBA8(frameIndex: 0) }
        }
        let takeFirstFrame: () throws -> PreparedRGBA8Image = {
            group.wait()
            guard let taken = prefetched else {
                throw MetalRuntime.RuntimeError.invalidTensorData
            }
            prefetched = nil
            return try taken.get()
        }

        let totalFrames = sessions.reduce(0) { $0 + $1.0.frameDelays.count }
        if totalFrames == 1, let (session, outputURL) = sessions.first {
            let start = CFAbsoluteTimeGetCurrent()
            let mask1024: Data = try autoreleasepool {
                let weights = try BEN3WeightStore(url: checkpointURL)
                try weights.validatePrecision(precision)
                weights.beginPageCachePrefetch()
                let runtime = try MetalRuntime(precision: precision.runtimePrecision)

                var features = try autoreleasepool { () throws -> [DINOv3Encoder.Feature] in
                    let encoder = try DINOv3Encoder(runtime: runtime, weights: weights)
                    var image: PreparedRGBA8Image? = try takeFirstFrame()
                    return try encoder.run(consumingImage: &image, weights: weights)
                }
                return try DPTDecoder.runMaskBytes(
                    runtime: runtime,
                    weights: weights,
                    features: &features
                )
            }
            let writer = try FrameOutputWriter(outputURL: outputURL, frameCount: 1, mode: mode)
            let (outW, outH) = try writer.appendFrame(
                mask1024: mask1024,
                session: session,
                frameIndex: 0,
                duration: session.frameDelays[0]
            )
            try writer.finish()
            return [BEN3ProcessResult(
                frameCount: 1,
                width: outW,
                height: outH,
                outputPath: outputURL.path,
                mode: mode,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - start
            )]
        }

        let engine = try BEN3Engine(checkpointURL: checkpointURL, precision: precision)
        var results: [BEN3ProcessResult] = []
        results.reserveCapacity(sessions.count)
        for (idx, (session, outputURL)) in sessions.enumerated() {
            let result = try engine.runJob(
                session: session,
                outputURL: outputURL,
                mode: mode,
                prefetchedFirstFrame: idx == 0 ? takeFirstFrame : nil
            )
            results.append(result)
        }
        return results
    }

    // MARK: - Internal Execution

    private func inferFrameMask(
        session: ImagePreprocessor.ImageSourceSession,
        frameIndex: Int,
        prefetchedFirstFrame: (() throws -> PreparedRGBA8Image)?
    ) throws -> Data {
        var features = try autoreleasepool { () throws -> [DINOv3Encoder.Feature] in
            var image: PreparedRGBA8Image? = try prefetchedFirstFrame?() ?? session.prepareRGBA8(frameIndex: frameIndex)
            return try encoder.run(consumingImage: &image, weights: weights)
        }
        return try DPTDecoder.runMaskBytes(
            runtime: runtime,
            weights: weights,
            features: &features
        )
    }

    private func runJob(
        session: ImagePreprocessor.ImageSourceSession,
        outputURL: URL,
        mode: BEN3OutputMode,
        prefetchedFirstFrame: (() throws -> PreparedRGBA8Image)?
    ) throws -> BEN3ProcessResult {
        let start = CFAbsoluteTimeGetCurrent()
        let frameCount = session.frameDelays.count
        let writer = try FrameOutputWriter(outputURL: outputURL, frameCount: frameCount, mode: mode)
        var finalWidth = BEN3ModelSpec.inputSize
        var finalHeight = BEN3ModelSpec.inputSize

        for frameIndex in 0..<frameCount {
            try autoreleasepool {
                let mask1024 = try inferFrameMask(
                    session: session,
                    frameIndex: frameIndex,
                    prefetchedFirstFrame: frameIndex == 0 ? prefetchedFirstFrame : nil
                )
                let (w, h) = try writer.appendFrame(
                    mask1024: mask1024,
                    session: session,
                    frameIndex: frameIndex,
                    duration: session.frameDelays[frameIndex]
                )
                finalWidth = w
                finalHeight = h
            }
        }
        try writer.finish()
        runtime.purgeScratchHeaps()
        return BEN3ProcessResult(
            frameCount: frameCount,
            width: finalWidth,
            height: finalHeight,
            outputPath: outputURL.path,
            mode: mode,
            elapsedSeconds: CFAbsoluteTimeGetCurrent() - start
        )
    }

    private static func validatePaths(_ pairs: [(inputPath: String, outputPath: String)]) throws {
        let inputPaths = Set(pairs.map {
            URL(fileURLWithPath: $0.inputPath).standardizedFileURL.resolvingSymlinksInPath().path
        })
        let outputPaths = pairs.map {
            URL(fileURLWithPath: $0.outputPath).standardizedFileURL.resolvingSymlinksInPath().path
        }
        guard Set(outputPaths).count == outputPaths.count,
              Set(outputPaths).isDisjoint(with: inputPaths) else {
            throw EngineError.invalidOutputPaths
        }
    }
}
