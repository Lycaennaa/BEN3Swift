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

    var isCutout: Bool {
        if case .cutout = self { return true }
        return false
    }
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

    let weights: BEN3WeightStore
    let runtime: MetalRuntime
    let encoder: DINOv3Encoder
    let decoder: DPTDecoder

    public let precision: BEN3Precision
    public var deviceName: String { runtime.device.name }
    public var packFormat: BEN3PackFormat? { weights.packFormat }
    public var modelFormatDescription: String {
        if let pack = weights.packFormat { return "ben3-\(pack.rawValue)" }
        return "pth-fp32"
    }

    public init(checkpointURL: URL, precision: BEN3Precision = .fp16, convCacheEnabled: Bool = true) throws {
        let weights = try BEN3WeightStore(url: checkpointURL)
        try weights.validatePrecision(precision)
        weights.beginPageCachePrefetch()
        let runtime = try MetalRuntime(precision: precision.runtimePrecision)
        let encoder = try DINOv3Encoder(runtime: runtime, weights: weights)
        self.weights = weights
        self.runtime = runtime
        self.encoder = encoder
        self.decoder = try DPTDecoder(runtime: runtime, weights: weights, convCacheEnabled: convCacheEnabled)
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
    /// the requested mask or background-removed cutout. `temporalConsistency` is off by
    /// default; when enabled for multi-frame inputs it only corrects an isolated
    /// single-frame mask flip toward the mean of its two neighboring masks.
    public func process(
        inputPath: String,
        outputPath: String,
        mode: BEN3OutputMode,
        temporalConsistency: Bool = false,
        tightHead: Bool = false,
        headOverride: Int? = nil,
        backgroundCleanup: Bool = false
    ) throws -> BEN3ProcessResult {
        try Self.validatePaths([(inputPath, outputPath)])
        let session = try ImagePreprocessor.ImageSourceSession(path: inputPath)
        let outputURL = URL(fileURLWithPath: outputPath).standardizedFileURL
        return try runJob(
            session: session,
            outputURL: outputURL,
            mode: mode,
            prefetchedFirstFrame: nil,
            temporalConsistency: temporalConsistency,
            tightHead: tightHead,
            headOverride: headOverride,
            backgroundCleanup: backgroundCleanup
        )
    }

    /// Processes multiple input/output pairs sequentially on this warm engine.
    public func processBatch(
        pairs: [(inputPath: String, outputPath: String)],
        mode: BEN3OutputMode,
        temporalConsistency: Bool = false,
        tightHead: Bool = false,
        headOverride: Int? = nil,
        backgroundCleanup: Bool = false
    ) throws -> [BEN3ProcessResult] {
        try Self.validatePaths(pairs)
        var results: [BEN3ProcessResult] = []
        results.reserveCapacity(pairs.count)
        for pair in pairs {
            let session = try ImagePreprocessor.ImageSourceSession(path: pair.inputPath)
            let outputURL = URL(fileURLWithPath: pair.outputPath).standardizedFileURL
            results.append(try runJob(session: session, outputURL: outputURL, mode: mode, prefetchedFirstFrame: nil, temporalConsistency: temporalConsistency, tightHead: tightHead, headOverride: headOverride, backgroundCleanup: backgroundCleanup))
        }
        return results
    }

    public func purgeTransientCaches() {
        runtime.purgeScratchHeaps()
        decoder.purgePreparedConvCache()
    }

    // MARK: - Low-Memory One-Shot CLI Fast Path

    /// Overlaps first-frame decode with Metal/checkpoint initialization and drops the encoder
    /// before DPT on single-frame jobs to match the lowest possible peak footprint (~75 MB FP16).
    public static func processOneShot(
        checkpointURL: URL,
        pairs: [(inputPath: String, outputPath: String)],
        precision: BEN3Precision,
        mode: BEN3OutputMode,
        temporalConsistency: Bool = false,
        tightHead: Bool = false,
        headOverride: Int? = nil,
        backgroundCleanup: Bool = false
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
            // For cutouts, decode the full-resolution frame in the
            // background right after the 1024x1024 model input is
            // ready, so the ~150 ms 12 MP JPEG decode overlaps GPU
            // inference instead of running serially after it.
            let decodeQueue = DispatchQueue(label: "ben3.fullres-decode", qos: .userInitiated)
            let decodeGroup = DispatchGroup()
            var fullRes: Result<FullResolutionFrame, Error>?
            let shouldPrefetchFullRes = mode.isCutout
            defer { decodeGroup.wait() }
            var outW: Int = 0
            var outH: Int = 0
            let writer = try FrameOutputWriter(outputURL: outputURL, frameCount: 1, mode: mode)
            try autoreleasepool {
                let weights = try BEN3WeightStore(url: checkpointURL)
                try weights.validatePrecision(precision)
                weights.beginPageCachePrefetch()
                let runtime = try MetalRuntime(precision: precision.runtimePrecision)
                var features = try autoreleasepool { () throws -> [DINOv3Encoder.Feature] in
                    let encoder = try DINOv3Encoder(runtime: runtime, weights: weights)
                    var image: PreparedRGBA8Image? = try takeFirstFrame()
                    if shouldPrefetchFullRes {
                        decodeGroup.enter()
                        decodeQueue.async {
                            defer { decodeGroup.leave() }
                            fullRes = Result { try session.decodeFullResolutionRGBA8(frameIndex: 0) }
                        }
                    }
                    return try encoder.run(consumingImage: &image, weights: weights)
                }
                // Single-frame fast path: head overrides are animated-only,
                // so the classifier decides here regardless of the flag.
                let decoder = try DPTDecoder(runtime: runtime, weights: weights, convCacheEnabled: false)
                let mask1024 = try decoder.runMaskBytes(features: &features)
                runtime.purgeScratchHeaps()
                var predecoded: FullResolutionFrame? = nil
                if shouldPrefetchFullRes {
                    decodeGroup.wait()
                    if let taken = fullRes { predecoded = try taken.get() }
                    fullRes = nil
                }
                let (w, h) = try writer.appendFrame(
                    mask1024: mask1024,
                    session: session,
                    frameIndex: 0,
                    duration: session.frameDelays[0],
                    predecodedSource: predecoded
                )
                outW = w; outH = h
            }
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
                prefetchedFirstFrame: idx == 0 ? takeFirstFrame : nil,
                temporalConsistency: temporalConsistency,
                tightHead: tightHead,
                headOverride: headOverride,
                backgroundCleanup: backgroundCleanup
            )
            results.append(result)
        }
        return results
    }

    // MARK: - Internal Execution

    private func inferFrameMask(
        session: ImagePreprocessor.ImageSourceSession,
        frameIndex: Int,
        prefetchedFirstFrame: (() throws -> PreparedRGBA8Image)?,
        headOverride: Int? = nil
    ) throws -> Data {
        var features = try autoreleasepool { () throws -> [DINOv3Encoder.Feature] in
            var image: PreparedRGBA8Image? = try prefetchedFirstFrame?() ?? session.prepareRGBA8(frameIndex: frameIndex)
            return try encoder.run(consumingImage: &image, weights: weights)
        }
        return try decoder.runMaskBytes(features: &features, headOverride: headOverride)
    }

    /// Decodes all three candidate heads for one frame when cleanup
    /// is enabled; the selected mask is `candidates[selected]`.
    private func inferFrameCandidates(
        session: ImagePreprocessor.ImageSourceSession,
        frameIndex: Int,
        prefetchedFirstFrame: (() throws -> PreparedRGBA8Image)?,
        headOverride: Int? = nil
    ) throws -> (candidates: [Data], selected: Int, source: PreparedRGBA8Image) {
        var image: PreparedRGBA8Image? = try prefetchedFirstFrame?() ?? session.prepareRGBA8(frameIndex: frameIndex)
        let prepared = image
        let features = try autoreleasepool { () throws -> [DINOv3Encoder.Feature] in
            return try encoder.run(consumingImage: &image, weights: weights)
        }
        var mutableFeatures = features
        let result = try decoder.runAllMaskBytes(features: &mutableFeatures, headOverride: headOverride)
        guard let source = prepared else { throw EngineError.invalidOutputPaths }
        return (result.candidates, result.selected, source)
    }

    private func runJob(
        session: ImagePreprocessor.ImageSourceSession,
        outputURL: URL,
        mode: BEN3OutputMode,
        prefetchedFirstFrame: (() throws -> PreparedRGBA8Image)?,
        temporalConsistency: Bool,
        tightHead: Bool = false,
        headOverride: Int? = nil,
        backgroundCleanup: Bool = false
    ) throws -> BEN3ProcessResult {
        let start = CFAbsoluteTimeGetCurrent()
        let frameCount = session.frameDelays.count
        // Head overrides apply to animated inputs only; a still keeps the
        // classifier's choice so single-image behavior is unchanged.
        let effectiveHeadOverride = BEN3ModelSpec.effectiveHeadOverride(
            tightHead: tightHead, headOverride: headOverride, frameCount: frameCount
        )
        let writer = try FrameOutputWriter(outputURL: outputURL, frameCount: frameCount, mode: mode)
        var finalWidth = BEN3ModelSpec.inputSize
        var finalHeight = BEN3ModelSpec.inputSize
        // Temporal consistency buffers at most two raw 1024x1024 masks in the
        // sequencer (previous + one pending); the writer still receives every
        // frame in order. Disabled or short clips write straight through.
        var sequencer = FrameOutputPipeline.TemporalMaskSequencer()
        // Cutout writes are serial on the background output queue, so
        // compositing + encoding of frame i-1 overlaps GPU inference
        // on frame i. A semaphore bounds it to one frame in flight.
        // Sequencers (temporal/cleanup) still emit on the main thread.
        let outputQueue = DispatchQueue(label: "ben3.output", qos: .userInitiated)
        let outputSem = DispatchSemaphore(value: 1)
        var outputError: Error?
        let cleanupActive = backgroundCleanup && frameCount > 2
        let canPipeline = frameCount > 1 && mode.isCutout && !temporalConsistency && !cleanupActive
        // Always drain any in-flight background write before leaving runJob so
        // `writer` and `session` are never torn down while in use.
        defer {
            if canPipeline { outputQueue.sync {} }
        }
        func emitMask(_ index: Int, _ mask: Data) throws {
            let (w, h) = try writer.appendFrame(
                mask1024: mask, session: session, frameIndex: index,
                duration: session.frameDelays[index]
            )
            finalWidth = w; finalHeight = h
        }
        func emitMaskPipelined(_ index: Int, _ mask: Data, _ predecoded: FullResolutionFrame) throws {
            // Hold the semaphore so at most one frame's write is in flight.
            _ = outputSem.wait(timeout: .distantFuture)
            if let existingError = outputError {
                outputSem.signal()
                throw existingError
            }
            outputQueue.async {
                defer { outputSem.signal() }
                do {
                    let (w, h) = try writer.appendFrame(
                        mask1024: mask, session: session, frameIndex: index,
                        duration: session.frameDelays[index],
                        predecodedSource: predecoded
                    )
                    finalWidth = w; finalHeight = h
                } catch {
                    outputError = error
                }
            }
        }
        func drainOutputQueue() throws {
            outputQueue.sync {}
            if let error = outputError { throw error }
        }
        // Single-frame warm cutout (e.g. `serve`): overlap full-res decode behind GPU inference.
        if frameCount == 1, mode.isCutout, !temporalConsistency, !cleanupActive {
            let decodeQueue = DispatchQueue(label: "ben3.fullres-decode", qos: .userInitiated)
            let decodeGroup = DispatchGroup()
            var fullRes: Result<FullResolutionFrame, Error>?
            defer { decodeGroup.wait() }
            try autoreleasepool {
                let prepared0: PreparedRGBA8Image
                if let prefetched = prefetchedFirstFrame {
                    prepared0 = try prefetched()
                } else {
                    prepared0 = try session.prepareRGBA8(frameIndex: 0)
                }
                decodeGroup.enter()
                decodeQueue.async {
                    defer { decodeGroup.leave() }
                    fullRes = Result { try session.decodeFullResolutionRGBA8(frameIndex: 0) }
                }
                let mask1024 = try inferFrameMask(
                    session: session,
                    frameIndex: 0,
                    prefetchedFirstFrame: { prepared0 },
                    headOverride: effectiveHeadOverride
                )
                runtime.purgeScratchHeaps()
                decodeGroup.wait()
                var predecoded: FullResolutionFrame? = nil
                if let taken = fullRes { predecoded = try taken.get() }
                fullRes = nil
                let (w, h) = try writer.appendFrame(
                    mask1024: mask1024, session: session, frameIndex: 0,
                    duration: session.frameDelays[0],
                    predecodedSource: predecoded
                )
                finalWidth = w; finalHeight = h
            }
            try writer.finish()
            return BEN3ProcessResult(
                frameCount: 1,
                width: finalWidth,
                height: finalHeight,
                outputPath: outputURL.path,
                mode: mode,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - start
            )
        }
        // Opt-in background cleanup needs each frame's three heads and
        // the previous frame's source. Stills and two-frame clips use
        // the single-mask path untouched.
        var cleanupSequencer = FrameOutputPipeline.BackgroundCleanupSequencer(policy: .standard)
        for frameIndex in 0..<frameCount {
            try autoreleasepool {
                if cleanupActive {
                    let frame = try inferFrameCandidates(
                        session: session, frameIndex: frameIndex,
                        prefetchedFirstFrame: frameIndex == 0 ? prefetchedFirstFrame : nil,
                        headOverride: effectiveHeadOverride)
                    let chosen = frame.candidates[frame.selected]
                    if temporalConsistency {
                        try cleanupSequencer.push(frameIndex: frameIndex, totalFrames: frameCount,
                                                  mask: chosen, candidates: frame.candidates,
                                                  source: frame.source.rgba8) { idx, cleaned in
                            try sequencer.push(frameIndex: idx, totalFrames: frameCount,
                                               mask: cleaned, emit: emitMask)
                        }
                    } else {
                        try cleanupSequencer.push(frameIndex: frameIndex, totalFrames: frameCount,
                                                  mask: chosen, candidates: frame.candidates,
                                                  source: frame.source.rgba8,
                                                  emit: emitMask)
                    }
                    return
                }
                let mask1024 = try inferFrameMask(
                    session: session,
                    frameIndex: frameIndex,
                    prefetchedFirstFrame: frameIndex == 0 ? prefetchedFirstFrame : nil,
                    headOverride: effectiveHeadOverride
                )
                if canPipeline {
                    // Predecode on the main thread (CGImageSource is not
                    // thread-safe) right after inference, then hand the
                    // mask + source to the background queue.
                    let predecoded = try session.decodeFullResolutionRGBA8(frameIndex: frameIndex)
                    try emitMaskPipelined(frameIndex, mask1024, predecoded)
                } else if temporalConsistency {
                    try sequencer.push(frameIndex: frameIndex, totalFrames: frameCount,
                                       mask: mask1024, emit: emitMask)
                } else {
                    try emitMask(frameIndex, mask1024)
                }
            }
        }
        if cleanupActive, temporalConsistency {
            // Flush cleanup first (in order), feeding each emitted
            // frame through the temporal sequencer, then flush the
            // temporal sequencer's pending frame.
            try cleanupSequencer.finish { idx, cleaned in
                try sequencer.push(frameIndex: idx, totalFrames: frameCount,
                                   mask: cleaned, emit: emitMask)
            }
            try sequencer.finish(emit: emitMask)
        } else if cleanupActive {
            try cleanupSequencer.finish(emit: emitMask)
        } else if temporalConsistency {
            try sequencer.finish(emit: emitMask)
        }
        if canPipeline { try drainOutputQueue() }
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
