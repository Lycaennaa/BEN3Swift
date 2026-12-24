import Foundation

extension BEN3Engine {
    // MARK: - Direct RGBA frame API (no files, no intermediate APNG)

    /// Runs inference over caller-supplied RGBA8 frames and emits
    /// composited cutouts (or masks) through `emit`, in frame order,
    /// with the caller's durations preserved. This is the in-memory
    /// counterpart of `process(inputPath:outputPath:...)`: same
    /// encoder/decoder, same tight-head / temporal-consistency /
    /// background-cleanup semantics, no file I/O and no dependence
    /// on either package knowing about the other.
    public func processFrames(
        _ frames: [BEN3RGBAFrame],
        mode: BEN3OutputMode,
        tightHead: Bool = false,
        headOverride: Int? = nil,
        temporalConsistency: Bool = false,
        backgroundCleanup: Bool = false,
        guidance: BEN3Guidance? = nil,
        onStageTiming: (@Sendable (String, Double) -> Void)? = nil,
        emit: (BEN3CompositedFrame) throws -> Void
    ) throws {
        // Wall-clock stage timing (honest measurement on this path:
        // MPSCommandBuffer does not expose MTLCommandBuffer
        // gpuStartTime/gpuEndTime, and the encoder commits many
        // small buffers per frame). Reports "encoder" and
        // "decoder" seconds per frame when a handler is given.
        try BEN3FrameValidation.validate(frames)
        if let guidance { try guidance.validate() }
        let frameCount = frames.count
        let effectiveHeadOverride = BEN3ModelSpec.effectiveHeadOverride(
            tightHead: tightHead, headOverride: headOverride, frameCount: frameCount)
        let cleanupActive = backgroundCleanup && frameCount > 2
        var sequencer = FrameOutputPipeline.TemporalMaskSequencer()
        var cleanupSequencer = FrameOutputPipeline.BackgroundCleanupSequencer(policy: .standard)

        func emitMask(_ index: Int, _ mask: Data) throws {
            let frame = frames[index]
            let out: BEN3CompositedFrame
            switch mode {
            case .mask(let originalSize):
                if originalSize {
                    let resized = try ImageCompositor.resizeMask(
                        mask, fromWidth: BEN3ModelSpec.inputSize, fromHeight: BEN3ModelSpec.inputSize,
                        toWidth: frame.width, toHeight: frame.height)
                    out = BEN3CompositedFrame(pixels: resized, width: frame.width,
                                              height: frame.height, duration: frame.duration)
                } else {
                    out = BEN3CompositedFrame(pixels: mask, width: BEN3ModelSpec.inputSize,
                                              height: BEN3ModelSpec.inputSize, duration: frame.duration)
                }
            case .cutout(let background, let decontaminate):
                var source = frame.pixels
                let resizedMask = try ImageCompositor.resizeMask(
                    mask, fromWidth: BEN3ModelSpec.inputSize, fromHeight: BEN3ModelSpec.inputSize,
                    toWidth: frame.width, toHeight: frame.height)
                try ImageCompositor.compositeCutoutInPlace(
                    rgba8: &source, mask: resizedMask, width: frame.width, height: frame.height,
                    background: background, decontaminate: decontaminate)
                out = BEN3CompositedFrame(pixels: source, width: frame.width,
                                          height: frame.height, duration: frame.duration)
            }
            try emit(out)
        }

        for index in 0..<frameCount {
            try autoreleasepool {
                let frame = frames[index]
                let prepared = try prepareModelInput(pixels: frame.pixels, width: frame.width, height: frame.height)
                var image: PreparedRGBA8Image? = prepared
                let encStart = DispatchTime.now()
                let features = try autoreleasepool { () throws -> [DINOv3Encoder.Feature] in
                    return try encoder.run(consumingImage: &image, weights: weights)
                }
                onStageTiming?("encoder", Double(DispatchTime.now().uptimeNanoseconds - encStart.uptimeNanoseconds) / 1_000_000_000)
                let decStart = DispatchTime.now()
                // All-heads decode only when the caller needs them:
                // cleanup feeds every candidate to the sequencer,
                // guidance re-scores them. Otherwise the single-mask
                // path is the identical tail with the selection
                // already applied. One `effectiveHeadOverride` here
                // is the single head-precedence policy: tightHead
                // wins over headOverride, invalid heads fall back to
                // the classifier (see BEN3ModelSpec).
                let needsAllHeads = cleanupActive || (guidance != nil && !guidance!.isEmpty)
                var mutableFeatures = features
                let decoded: (candidates: [Data], selected: Int)
                if needsAllHeads {
                    decoded = try decoder.runAllMaskBytes(features: &mutableFeatures, headOverride: effectiveHeadOverride)
                } else {
                    decoded = (candidates: [try decoder.runMaskBytes(features: &mutableFeatures, headOverride: effectiveHeadOverride)], selected: 0)
                }
                onStageTiming?("decoder", Double(DispatchTime.now().uptimeNanoseconds - decStart.uptimeNanoseconds) / 1_000_000_000)
                // Guidance re-scores the three real candidate heads
                // instead of mutating any mask, and only when the
                // classifier chose: any explicit head (tightHead or
                // headOverride) wins. Cleanup frames apply the same
                // gate before re-scoring.
                var selected = decoded.selected
                if effectiveHeadOverride == nil, let guidance, !guidance.isEmpty {
                    selected = try BEN3GuidanceScorer.selectHead(candidates: decoded.candidates,
                                                                 guidance: guidance, fallback: decoded.selected)
                }
                let mask = decoded.candidates[selected]
                if cleanupActive {
                    // When temporal consistency is also requested,
                    // cleaned frames flow through the temporal
                    // sequencer in order (cleanup already delays
                    // two frames; the temporal delay composes).
                    if temporalConsistency {
                        try cleanupSequencer.push(frameIndex: index, totalFrames: frameCount,
                                                  mask: mask, candidates: decoded.candidates,
                                                  source: prepared.rgba8) { idx, cleaned in
                            try sequencer.push(frameIndex: idx, totalFrames: frameCount,
                                               mask: cleaned, emit: emitMask)
                        }
                } else {
                    try cleanupSequencer.push(frameIndex: index, totalFrames: frameCount,
                                              mask: mask, candidates: decoded.candidates,
                                              source: prepared.rgba8, emit: emitMask)
                }
                } else if temporalConsistency {
                    try sequencer.push(frameIndex: index, totalFrames: frameCount,
                                       mask: mask, emit: emitMask)
                } else {
                    try emitMask(index, mask)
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
        runtime.purgeScratchHeaps()
    }

    /// Single-frame convenience: one RGBA8 frame in, one composited
    /// frame out. No file is ever written.
    public func processFrame(
        _ frame: BEN3RGBAFrame,
        mode: BEN3OutputMode,
        tightHead: Bool = false,
        headOverride: Int? = nil,
        guidance: BEN3Guidance? = nil
    ) throws -> BEN3CompositedFrame {
        var out: BEN3CompositedFrame?
        try processFrames([frame], mode: mode, tightHead: tightHead, headOverride: headOverride,
                          guidance: guidance) { emitted in
            out = emitted
        }
        guard let out else { throw BEN3FrameError.noFrameEmitted }
        return out
    }
}
