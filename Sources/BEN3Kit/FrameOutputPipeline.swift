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
        decontaminate: Bool
    ) throws -> (rgba8: Data, width: Int, height: Int) {
        var source = try session.decodeFullResolutionRGBA8(frameIndex: frameIndex)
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
                    let o = i << 2
                    d[o] = v; d[o &+ 1] = v; d[o &+ 2] = v; d[o &+ 3] = 255
                }
            }
        }
        return rgba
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
        duration: Double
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
                decontaminate: decontaminate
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
