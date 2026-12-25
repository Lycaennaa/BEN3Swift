import Foundation

/// Shared output container resolution and per-frame mask/cutout preparation used by all still and animated sinks.
enum FrameOutputPipeline {
    enum OutputContainer: Equatable {
        case stillPNG
        case stillJPEG
        case stillHEIC
        case gif
        case apng
        case mov
    }

    static func resolveContainer(frameCount: Int, outputURL: URL, mode: BEN3OutputMode) throws -> OutputContainer {
        let ext = outputURL.pathExtension.lowercased()
        let container: OutputContainer
        switch ext {
        case "", "png":
            container = (frameCount > 1) ? .apng : .stillPNG
        case "apng":
            container = .apng
        case "gif":
            container = .gif
        case "mov":
            container = .mov
        case "jpg", "jpeg":
            guard frameCount <= 1 else {
                throw BEN3Engine.EngineError.animatedInputRequiresAnimatedOutput
            }
            if case .cutout(let background, _) = mode, background == nil {
                throw ImageCompositor.CompositorError.formatDoesNotSupportAlpha("JPEG")
            }
            container = .stillJPEG
        case "heic":
            guard frameCount <= 1 else {
                throw BEN3Engine.EngineError.animatedInputRequiresAnimatedOutput
            }
            container = .stillHEIC
        default:
            throw BEN3Engine.EngineError.unsupportedOutputFormat(ext)
        }
        if frameCount > 1 && ext.isEmpty {
            throw BEN3Engine.EngineError.animatedInputRequiresAnimatedOutput
        }
        return container
    }

    static func validateOutputFormat(frameCount: Int, outputURL: URL, mode: BEN3OutputMode) throws {
        _ = try resolveContainer(frameCount: frameCount, outputURL: outputURL, mode: mode)
    }

    static func prepareMask(
        mask1024: Data,
        session: ImagePreprocessor.ImageSourceSession,
        frameIndex: Int,
        originalSize: Bool
    ) throws -> (bytes: Data, width: Int, height: Int) {
        guard originalSize else {
            return (mask1024, BEN3ModelSpec.inputSize, BEN3ModelSpec.inputSize)
        }
        let (origW, origH) = try session.originalDimensions(frameIndex: frameIndex)
        let resized = try ImageCompositor.resizeMask(
            mask1024,
            fromWidth: BEN3ModelSpec.inputSize,
            fromHeight: BEN3ModelSpec.inputSize,
            toWidth: origW,
            toHeight: origH
        )
        return (resized, origW, origH)
    }

    static func prepareCutout(
        mask1024: Data,
        session: ImagePreprocessor.ImageSourceSession,
        frameIndex: Int,
        background: BEN3RGBColor?,
        decontaminate: Bool,
        predecodedSource: FullResolutionFrame? = nil
    ) throws -> (rgba8: Data, width: Int, height: Int) {
        // Reuse a full-resolution decode the caller already performed
        // (e.g. prefetched while the GPU ran) instead of decoding twice.
        var source = try predecodedSource ?? session.decodeFullResolutionRGBA8(frameIndex: frameIndex)
        let resizedMask = try ImageCompositor.resizeMask(
            mask1024,
            fromWidth: BEN3ModelSpec.inputSize,
            fromHeight: BEN3ModelSpec.inputSize,
            toWidth: source.width,
            toHeight: source.height
        )
        try ImageCompositor.compositeCutoutInPlace(
            rgba8: &source.rgba8,
            mask: resizedMask,
            width: source.width,
            height: source.height,
            background: background,
            decontaminate: decontaminate
        )
        return (source.rgba8, source.width, source.height)
    }

    static func expandGrayscaleToOpaqueRGBA(_ gray: Data) -> Data {
        var rgba = Data(count: gray.count * 4)
        gray.withUnsafeBytes { srcRaw in
            rgba.withUnsafeMutableBytes { dstRaw in
                guard let s = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let d = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for i in 0..<gray.count {
                    let v = s[i]
                    let word = UInt32(v) | (UInt32(v) << 8) | (UInt32(v) << 16) | 0xFF00_0000
                    UnsafeMutableRawPointer(mutating: d.advanced(by: i << 2)).assumingMemoryBound(to: UInt32.self)[0] = word
                }
            }
        }
        return rgba
    }

    /// Corrects a single 1024x1024 mask whose subject segmentation flips for one frame
    /// (e.g. a blanket or background patch included only in this frame). Only fires when
    /// the two neighboring masks agree with each other but both strongly disagree with
    /// the current mask — the signature of an isolated model error rather than genuine
    /// motion (where the neighbors also diverge). When it fires, the current mask is
    /// blended halfway toward the neighbor median; sustained mode flips (2+ frames)
    /// and moving subjects are untouched, and the source frame is never changed, so
    /// no intentional detail or motion is blurred away.
    static func correctIsolatedMaskSpike(
        current: Data,
        previous: Data,
        next: Data
    ) -> Data {
        guard current.count == previous.count, current.count == next.count,
              current.count == BEN3ModelSpec.inputSize * BEN3ModelSpec.inputSize else {
            return current
        }
        var neighborAgreement = 0
        var spikeScore = 0
        current.withUnsafeBytes { cur in
            previous.withUnsafeBytes { prev in
                next.withUnsafeBytes { nxt in
                    let c = cur.baseAddress!.assumingMemoryBound(to: UInt8.self)
                    let p = prev.baseAddress!.assumingMemoryBound(to: UInt8.self)
                    let n = nxt.baseAddress!.assumingMemoryBound(to: UInt8.self)
                    for i in 0..<current.count {
                        let diffPrev = c[i] >= p[i] ? c[i] - p[i] : p[i] - c[i]
                        let diffNext = c[i] >= n[i] ? c[i] - n[i] : n[i] - c[i]
                        let diffNeighbors = p[i] >= n[i] ? p[i] - n[i] : n[i] - p[i]
                        neighborAgreement += Int(diffNeighbors)
                        spikeScore += Int(diffPrev < diffNext ? diffPrev : diffNext)
                    }
                }
            }
        }
        // Mean absolute deviation thresholds, calibrated against real animated
        // cutouts: neighbors agreeing within 24 gray levels while the current
        // frame deviates by at least 48 from each neighbor.
        guard Double(neighborAgreement) / Double(current.count) <= 24.0,
              Double(spikeScore) / Double(current.count) >= 48.0 else {
            return current
        }
        var corrected = Data(count: current.count)
        current.withUnsafeBytes { cur in
            previous.withUnsafeBytes { prev in
                next.withUnsafeBytes { nxt in
                    guard let c = cur.baseAddress?.assumingMemoryBound(to: UInt8.self),
                          let p = prev.baseAddress?.assumingMemoryBound(to: UInt8.self),
                          let n = nxt.baseAddress?.assumingMemoryBound(to: UInt8.self),
                          let dst = corrected.withUnsafeMutableBytes({ $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }) else {
                        return
                    }
                    for i in 0..<current.count {
                        // Blend halfway toward the mean of the two neighbor masks.
                        dst[i] = UInt8((UInt16(c[i]) * 2 + UInt16(p[i]) + UInt16(n[i])) >> 2)
                    }
                }
            }
        }
        return corrected
    }

    /// One-frame-delay sequencer for opt-in temporal consistency. Holds at most the
    /// previous mask and one pending mask (never all frames), writes frame 0
    /// immediately, and flushes the final pending frame only on `finish()` so a
    /// two-frame clip passes through untouched. The corrected (or, at the
    /// boundaries, untouched) mask is emitted via `emit(frameIndex, mask)`.
    struct TemporalMaskSequencer {
        private var previousMask: Data?
        private var pendingMask: Data?
        private var pendingIndex = 0

        /// Emits the given frame unless a successor is still needed to decide
        /// whether it is an isolated spike. For a still or two-frame clip every
        /// frame passes through immediately; `totalFrames` is the known count.
        mutating func push(frameIndex: Int, totalFrames: Int, mask: Data,
                           emit: (Int, Data) throws -> Void) throws {
            guard totalFrames > 2 else {
                try emit(frameIndex, mask)
                return
            }
            if frameIndex == 0 {
                try emit(0, mask)
                previousMask = mask
            } else if let pending = pendingMask, let previous = previousMask {
                try emit(pendingIndex, FrameOutputPipeline.correctIsolatedMaskSpike(
                    current: pending, previous: previous, next: mask))
                previousMask = pending
                pendingMask = mask
                pendingIndex = frameIndex
            } else {
                pendingMask = mask
                pendingIndex = frameIndex
            }
        }

        /// Flushes the final pending frame (never corrected: no next neighbor).
        /// No-op when nothing is pending or for a pass-through clip.
        mutating func finish(emit: (Int, Data) throws -> Void) throws {
            if let pending = pendingMask {
                try emit(pendingIndex, pending)
                pendingMask = nil
            }
        }
    }

    /// Bounded-memory sequencer for opt-in background cleanup. Holds
    /// only the previous two frames (never all frames, never all
    /// heads beyond one frame). Two-frame delay so every emitted
    /// frame is cleaned against *both* neighbours: a region present
    /// in only one frame is a model glitch, not a subject. Frame 0
    /// is cleaned against frame 1; the final two frames flush on
    /// `finish()` with the last available neighbour evidence.
    struct BackgroundCleanupSequencer {
        private let policy: BackgroundCleanupPolicy
        private var queue: [(index: Int, mask: Data, candidates: [Data], source: Data)] = []
        private var predecessor: (mask: Data, source: Data)?

        init(policy: BackgroundCleanupPolicy) { self.policy = policy }

        mutating func push(frameIndex: Int, totalFrames: Int, mask: Data,
                           candidates: [Data], source: Data,
                           emit: (Int, Data) throws -> Void) throws {
            guard totalFrames > 2 else {
                try emit(frameIndex, mask)
                return
            }
            queue.append((frameIndex, mask, candidates, source))
            // Emit the oldest once it has both neighbours: the
            // predecessor (retained separately) and the queue head.
            guard queue.count >= 3 else { return }
            let first = queue.removeFirst()
            let cleaned = BackgroundContamination.clean(
                mask: first.mask, candidates: first.candidates,
                neighborMask: queue[0].mask, neighborSource: queue[0].source,
                source: first.source,
                width: BEN3ModelSpec.inputSize, height: BEN3ModelSpec.inputSize,
                policy: policy,
                prevMask: predecessor?.mask, prevSource: predecessor?.source)
            try emit(first.index, cleaned)
            predecessor = (first.mask, first.source)
        }

        /// Flushes the held frames in order. Each frame except the
        /// last is cleaned against its successor (and its
        /// predecessor when available); the last frame is emitted
        /// unchanged (no successor evidence exists).
        mutating func finish(emit: (Int, Data) throws -> Void) throws {
            while queue.count > 1 {
                let first = queue.removeFirst()
                let cleaned = BackgroundContamination.clean(
                    mask: first.mask, candidates: first.candidates,
                    neighborMask: queue[0].mask, neighborSource: queue[0].source,
                    source: first.source,
                    width: BEN3ModelSpec.inputSize, height: BEN3ModelSpec.inputSize,
                    policy: policy,
                    prevMask: predecessor?.mask, prevSource: predecessor?.source)
                try emit(first.index, cleaned)
                predecessor = (first.mask, first.source)
            }
            // The last frame has no successor, but it does have a
            // predecessor: clean it against the predecessor so a
            // patch that only the final frame includes is removed
            // the same way as every other frame.
            if queue.count == 1, let pred = predecessor {
                let f = queue[0]
                let cleaned = BackgroundContamination.clean(
                    mask: f.mask, candidates: f.candidates,
                    neighborMask: pred.mask, neighborSource: pred.source,
                    source: f.source,
                    width: BEN3ModelSpec.inputSize, height: BEN3ModelSpec.inputSize,
                    policy: policy)
                try emit(f.index, cleaned)
            } else {
                for f in queue { try emit(f.index, f.mask) }
            }
            queue.removeAll()
        }
    }
}


/// Type-safe frame output sink unifying still image and streaming animated serialization.
/// Mode-to-writer binding is locked at initialization so incompatible combinations are unrepresentable.
final class FrameOutputWriter {
    private enum MaskSink {
        case stillPNG(URL)
        case stillOpaqueImage(URL)
        case gif(MaskGIFWriter)
        case apng(StreamingAPNGWriter)
        case mov(StreamingMOVWriter)

        func write(bytes: Data, width: Int, height: Int, duration: Double) throws {
            switch self {
            case .stillPNG(let url):
                try MaskPNGWriter.write(maskBytes: bytes, width: width, height: height, to: url)
            case .stillOpaqueImage(let url):
                let rgba = FrameOutputPipeline.expandGrayscaleToOpaqueRGBA(bytes)
                try ImageCompositor.writeStillImage(rgba8: rgba, width: width, height: height, hasAlpha: false, to: url)
            case .gif(let writer):
                try writer.addFrame(maskBytes: bytes, width: width, height: height, duration: duration)
            case .apng(let writer):
                try writer.addFrame(pixels: bytes, width: width, height: height, duration: duration)
            case .mov(let writer):
                let rgba = FrameOutputPipeline.expandGrayscaleToOpaqueRGBA(bytes)
                try writer.addFrame(rgba8: rgba, width: width, height: height, duration: duration)
            }
        }

        func finish() throws {
            switch self {
            case .stillPNG, .stillOpaqueImage:
                break
            case .gif(let writer):
                try writer.finish()
            case .apng(let writer):
                try writer.finish()
            case .mov(let writer):
                try writer.finish()
            }
        }
    }

    private enum CutoutSink {
        case stillImage(url: URL, hasAlpha: Bool)
        case gif(StreamingColorGIFWriter)
        case apng(StreamingAPNGWriter)
        case mov(StreamingMOVWriter)

        func write(rgba8: Data, width: Int, height: Int, duration: Double) throws {
            switch self {
            case .stillImage(let url, let hasAlpha):
                try ImageCompositor.writeStillImage(rgba8: rgba8, width: width, height: height, hasAlpha: hasAlpha, to: url)
            case .gif(let writer):
                try writer.addFrame(rgba8: rgba8, width: width, height: height, duration: duration)
            case .apng(let writer):
                try writer.addFrame(pixels: rgba8, width: width, height: height, duration: duration)
            case .mov(let writer):
                try writer.addFrame(rgba8: rgba8, width: width, height: height, duration: duration)
            }
        }

        func finish() throws {
            switch self {
            case .stillImage:
                break
            case .gif(let writer):
                try writer.finish()
            case .apng(let writer):
                try writer.finish()
            case .mov(let writer):
                try writer.finish()
            }
        }
    }

    private enum Channel {
        case mask(originalSize: Bool, MaskSink)
        case cutout(background: BEN3RGBColor?, decontaminate: Bool, CutoutSink)
    }

    private let channel: Channel

    init(outputURL: URL, frameCount: Int, mode: BEN3OutputMode) throws {
        let container = try FrameOutputPipeline.resolveContainer(
            frameCount: frameCount,
            outputURL: outputURL,
            mode: mode
        )

        switch mode {
        case .mask(let originalSize):
            let sink: MaskSink
            switch container {
            case .stillPNG:
                sink = .stillPNG(outputURL)
            case .stillJPEG, .stillHEIC:
                sink = .stillOpaqueImage(outputURL)
            case .gif:
                sink = .gif(try MaskGIFWriter(url: outputURL, expectedFrameCount: frameCount))
            case .apng:
                sink = .apng(try StreamingAPNGWriter(url: outputURL, layout: .grayscale8))
            case .mov:
                sink = .mov(try StreamingMOVWriter(url: outputURL, hasAlpha: false))
            }
            self.channel = .mask(originalSize: originalSize, sink)

        case .cutout(let background, let decontaminate):
            let hasAlpha = (background == nil)
            let sink: CutoutSink
            switch container {
            case .stillPNG, .stillJPEG, .stillHEIC:
                sink = .stillImage(url: outputURL, hasAlpha: hasAlpha)
            case .gif:
                sink = .gif(try StreamingColorGIFWriter(url: outputURL, expectedFrameCount: frameCount, hasAlpha: hasAlpha))
            case .apng:
                sink = .apng(try StreamingAPNGWriter(url: outputURL, layout: hasAlpha ? .rgba8 : .rgb8))
            case .mov:
                sink = .mov(try StreamingMOVWriter(url: outputURL, hasAlpha: hasAlpha))
            }
            self.channel = .cutout(background: background, decontaminate: decontaminate, sink)
        }
    }

    func appendFrame(
        mask1024: Data,
        session: ImagePreprocessor.ImageSourceSession,
        frameIndex: Int,
        duration: Double,
        predecodedSource: FullResolutionFrame? = nil
    ) throws -> (width: Int, height: Int) {
        switch channel {
        case .mask(let originalSize, let sink):
            let prepared = try FrameOutputPipeline.prepareMask(
                mask1024: mask1024,
                session: session,
                frameIndex: frameIndex,
                originalSize: originalSize
            )
            try sink.write(bytes: prepared.bytes, width: prepared.width, height: prepared.height, duration: duration)
            return (prepared.width, prepared.height)

        case .cutout(let background, let decontaminate, let sink):
            let prepared = try FrameOutputPipeline.prepareCutout(
                mask1024: mask1024,
                session: session,
                frameIndex: frameIndex,
                background: background,
                decontaminate: decontaminate,
                predecodedSource: predecodedSource
            )
            try sink.write(rgba8: prepared.rgba8, width: prepared.width, height: prepared.height, duration: duration)
            return (prepared.width, prepared.height)
        }
    }

    func finish() throws {
        switch channel {
        case .mask(_, let sink):
            try sink.finish()
        case .cutout(_, _, let sink):
            try sink.finish()
        }
    }
}
