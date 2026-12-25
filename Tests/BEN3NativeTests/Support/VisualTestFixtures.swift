import Accelerate
import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import BEN3Kit

/// Deterministic visual-input corpus for `VisualInputRegressionTests`.
///
/// Everything here is self-contained: real photos are read from
/// `Samples/` relative to this file, EXIF/geometry variants are
/// generated from `cat-domestic.jpg` into the caller's temp
/// directory, and every procedural scene is rendered from a pixel
/// closure so runs are byte-for-byte reproducible. No model is
/// required to build or inspect the corpus.
enum VisualFixtures {

    // MARK: - Discovery

    static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // Support/
            .deletingLastPathComponent() // BEN3NativeTests/
            .deletingLastPathComponent() // Tests/
            .deletingLastPathComponent() // repo root
    }

    static var samplesDirectory: URL { repoRoot.appendingPathComponent("Samples") }

    static func sampleURL(_ name: String) -> URL {
        samplesDirectory.appendingPathComponent(name)
    }

    /// Local FP16 model, or nil when absent (tests then `XCTSkip`).
    static var modelURL: URL? {
        BEN3ModelStore.findExistingModelURL(precision: .fp16)
    }

    // MARK: - RGBA8 helpers

    /// Builds a row-major RGBA8 buffer from a per-pixel closure.
    static func rgbaData(width: Int, height: Int,
                         pixel: (Int, Int) -> (UInt8, UInt8, UInt8, UInt8)) -> Data {
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let c = pixel(x, y)
                let i = (y * width + x) * 4
                bytes[i] = c.0; bytes[i + 1] = c.1; bytes[i + 2] = c.2; bytes[i + 3] = c.3
            }
        }
        return Data(bytes)
    }

    private static func cgImage(from rgba8: Data, width: Int, height: Int,
                                alphaInfo: CGImageAlphaInfo) throws -> CGImage {
        let provider = try XCTUnwrap(CGDataProvider(data: rgba8 as CFData))
        return try XCTUnwrap(CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: alphaInfo.rawValue
                | CGBitmapInfo.byteOrder32Big.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false,
            intent: .defaultIntent))
    }

    /// Writes straight-alpha RGBA8 bytes as a lossless PNG.
    static func writePNG(rgba8: Data, width: Int, height: Int, to url: URL) throws {
        let image = try cgImage(from: rgba8, width: width, height: height, alphaInfo: .last)
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(
            url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
    }

    /// Writes opaque RGBA8 bytes as a JPEG carrying `orientation`
    /// (EXIF 1–8). The stored pixel grid is written as-is; the
    /// orientation tag alone defines the oriented view.
    static func writeJPEG(rgba8: Data, width: Int, height: Int,
                          orientation: Int, to url: URL) throws {
        let image = try cgImage(from: rgba8, width: width, height: height,
                                alphaInfo: .noneSkipLast)
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(
            url as CFURL, UTType.jpeg.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(
            destination, image, [kCGImagePropertyOrientation: orientation] as CFDictionary)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
    }

    /// High-quality rescale of opaque RGBA8 (used only for opaque
    /// photo variants, so premultiplication handling is a no-op).
    static func resizedRGBA8(_ input: Data, fromWidth: Int, fromHeight: Int,
                             toWidth: Int, toHeight: Int) throws -> Data {
        var source = input
        var output = Data(count: toWidth * toHeight * 4)
        let error: vImage_Error = source.withUnsafeMutableBytes { srcRaw in
            output.withUnsafeMutableBytes { dstRaw in
                guard let srcBase = srcRaw.baseAddress, let dstBase = dstRaw.baseAddress else {
                    return kvImageMemoryAllocationError
                }
                var src = vImage_Buffer(data: srcBase, height: vImagePixelCount(fromHeight),
                                        width: vImagePixelCount(fromWidth), rowBytes: fromWidth * 4)
                var dst = vImage_Buffer(data: dstBase, height: vImagePixelCount(toHeight),
                                        width: vImagePixelCount(toWidth), rowBytes: toWidth * 4)
                return vImageScale_ARGB8888(&src, &dst, nil,
                                            vImage_Flags(kvImageHighQualityResampling))
            }
        }
        guard error == kvImageNoError else { throw ImagePreprocessor.PreprocessingError.resizeFailed(Int(error)) }
        return output
    }

    // MARK: - Real-photo geometry & EXIF variants

    /// `cat-domestic.jpg` downscaled to 320×240 with the given EXIF
    /// orientation tag. Orientations 3 (180°), 6 (90° CW) and 8
    /// (90° CCW) exercise every rotation branch.
    static func writeEXIFVariant(orientation: Int, source: URL, to url: URL) throws {
        let session = try ImagePreprocessor.ImageSourceSession(path: source.path)
        let full = try session.decodeFullResolutionRGBA8(frameIndex: 0)
        let small = try resizedRGBA8(full.rgba8, fromWidth: full.width, fromHeight: full.height,
                                     toWidth: 320, toHeight: 240)
        try writeJPEG(rgba8: small, width: 320, height: 240, orientation: orientation, to: url)
    }

    /// `cat-domestic.jpg` resized (lossless PNG) to exact dimensions:
    /// square, extreme aspect, odd/prime, and tiny sizes.
    static func writeResizedCat(width: Int, height: Int, source: URL, to url: URL) throws {
        let session = try ImagePreprocessor.ImageSourceSession(path: source.path)
        let full = try session.decodeFullResolutionRGBA8(frameIndex: 0)
        let resized = try resizedRGBA8(full.rgba8, fromWidth: full.width, fromHeight: full.height,
                                       toWidth: width, toHeight: height)
        try writePNG(rgba8: resized, width: width, height: height, to: url)
    }

    // MARK: - Procedural scenes

    /// Bright warm organic shape with 1–2 px radial filament spokes
    /// over a dark blue-green gradient. Fine edges + background
    /// spill stress decontamination.
    static func highContrastFilaments() -> (data: Data, width: Int, height: Int) {
        let w = 512, h = 512
        let spokes = 30.0
        let data = rgbaData(width: w, height: h) { x, y in
            let dx = Double(x - 256), dy = Double(y - 270)
            let r = sqrt(dx * dx + dy * dy)
            let angle = atan2(dy, dx)
            let nearestSpoke = round(angle / (2 * .pi / spokes)) * (2 * .pi / spokes)
            if r >= 30, r <= 230, abs(angle - nearestSpoke) * r < 1.2 {
                return (255, 220, 180, 255) // filament
            }
            if (dx / 170) * (dx / 170) + (dy / 150) * (dy / 150) <= 1 {
                if (dx / 90) * (dx / 90) + (dy / 80) * (dy / 80) <= 1 {
                    return (200, 90, 20, 255) // inner core
                }
                return (255, 150, 40, 255) // warm organic body
            }
            let t = Double(y) / Double(h - 1)
            return (UInt8(20 + 10 * (1 - t)), UInt8(60 + 20 * t), UInt8(60 - 10 * t), 255)
        }
        return (data, w, h)
    }

    /// Crisp diagonal band + vertical bar + circle crossing every
    /// 64 px horizontal strip boundary in 1024-space, so any
    /// strip-tiling seam appears as a row-gradient spike.
    static func stripSeamStress() -> (data: Data, width: Int, height: Int) {
        let w = 1024, h = 1024
        let data = rgbaData(width: w, height: h) { x, y in
            let inBand = abs(Double(y) - (Double(x) * 0.6 + 120)) <= 90
            let inBar = x >= 480 && x < 560
            let inCircle = sqrt(Double(x - 700) * Double(x - 700)
                                + Double(y - 700) * Double(y - 700)) <= 180
            if inBand || inBar || inCircle {
                return x % 16 < 8 ? (255, 210, 80, 255) : (230, 160, 40, 255)
            }
            let checker = ((x / 32) + (y / 32)) % 2 == 0 ? UInt8(8) : UInt8(0)
            return (UInt8(30 + 20 * y / (h - 1)) + checker,
                    UInt8(40) + checker,
                    UInt8(50 + 10 * x / (w - 1)) + checker, 255)
        }
        return (data, w, h)
    }

    /// Opaque core, feathered translucent halo (alpha 16…240),
    /// translucent glass patch, and a fully transparent background
    /// carrying bright hidden RGB (255, 0, 255) that must never be
    /// resurrected by compositing.
    static func semiTransparentSticker() -> (data: Data, width: Int, height: Int) {
        let w = 512, h = 512
        let data = rgbaData(width: w, height: h) { x, y in
            let dx = Double(x - 256), dy = Double(y - 256)
            let r = sqrt(dx * dx + dy * dy)
            if r < 120 { return (220, 40, 40, 255) }
            if r >= 120, r < 170 {
                let alpha = max(16, min(240, Int(240.0 * (1.0 - (r - 120) / 50.0))))
                return (255, 120, 20, UInt8(alpha))
            }
            if x >= 200, x < 204, y >= 256 - 120, y < 256 + 120 { return (255, 255, 255, 128) }
            if x >= 40, x < 180, y >= 340, y < 440 { return (40, 160, 255, 128) }
            return (255, 0, 255, 0) // hidden magenta behind zero alpha
        }
        return (data, w, h)
    }

    /// Left bright-warm subject + right cool subject on a textured
    /// neutral backdrop. Guidance foreground points sit on each
    /// subject; a background point sits on the backdrop between them.
    static func twoSubjectScene() -> (data: Data, width: Int, height: Int) {
        let w = 640, h = 360
        let data = rgbaData(width: w, height: h) { x, y in
            let noise = Int8(((x * 7 + y * 13) % 23) - 11)
            let base = UInt8(max(0, min(255, 140 + Int(noise))))
            func ellipse(_ cx: Int, _ cy: Int, _ rx: Int, _ ry: Int) -> Bool {
                let dx = Double(x - cx) / Double(rx), dy = Double(y - cy) / Double(ry)
                return dx * dx + dy * dy <= 1
            }
            if ellipse(170, 180, 110, 130) {
                return ellipse(170, 180, 55, 65) ? (200, 90, 20, 255) : (255, 140, 30, 255)
            }
            if ellipse(470, 180, 110, 130) {
                return ellipse(470, 180, 55, 65) ? (20, 90, 200, 255) : (30, 120, 255, 255)
            }
            return (base, base, base, 255)
        }
        return (data, w, h)
    }

    /// Guidance for `twoSubjectScene()`: both subjects in
    /// foreground, backdrop point in background, left-subject region.
    static var twoSubjectGuidance: BEN3Guidance {
        BEN3Guidance(
            foregroundPoints: [BEN3GuidedPoint(x: 170.0 / 640, y: 0.5),
                               BEN3GuidedPoint(x: 470.0 / 640, y: 0.5)],
            backgroundPoints: [BEN3GuidedPoint(x: 0.5, y: 0.5)],
            region: BEN3NormalizedRect(x: 0.05, y: 0.15, width: 0.4, height: 0.7))
    }

    static func darkScene() -> (data: Data, width: Int, height: Int) {
        let data = rgbaData(width: 256, height: 256) { x, y in
            let dx = Double(x - 128) / 60.0, dy = Double(y - 128) / 60.0
            if dx * dx + dy * dy <= 1 { return (30, 40, 50, 255) }
            return (UInt8(x / 32), UInt8(y / 32), UInt8((x + y) / 64), 255)
        }
        return (data, 256, 256)
    }

    static func overexposedScene() -> (data: Data, width: Int, height: Int) {
        let data = rgbaData(width: 256, height: 256) { x, y in
            let dx = Double(x - 128) / 60.0, dy = Double(y - 128) / 60.0
            if dx * dx + dy * dy <= 1 { return (255, 255, 255, 255) }
            return (UInt8(245 + x / 51), UInt8(245 + y / 51), 255, 255)
        }
        return (data, 256, 256)
    }

    static func checkerboardScene() -> (data: Data, width: Int, height: Int) {
        let data = rgbaData(width: 256, height: 256) { x, y in
            ((x / 16) + (y / 16)) % 2 == 0 ? (0, 0, 0, 255) : (255, 255, 255, 255)
        }
        return (data, 256, 256)
    }

    /// Deterministic high-frequency pseudo-random noise (LCG).
    static func noiseScene() -> (data: Data, width: Int, height: Int) {
        var state: UInt32 = 0x1234_5678
        func nextByte() -> UInt8 {
            state = state &* 1664525 &+ 1013904223
            return UInt8((state >> 24) & 0xFF)
        }
        let data = rgbaData(width: 256, height: 256) { _, _ in
            (nextByte(), nextByte(), nextByte(), 255)
        }
        return (data, 256, 256)
    }

    static func gradientScene() -> (data: Data, width: Int, height: Int) {
        let data = rgbaData(width: 256, height: 256) { x, y in
            (UInt8(x), UInt8(y), UInt8((x + y) / 2), 255)
        }
        return (data, 256, 256)
    }

    // MARK: - Animated synthetic clip

    static let clipWidth = 320
    static let clipHeight = 240
    static let clipFrameCount = 5

    /// Subject ellipse centre for frame `index` (moves +36 px/frame).
    static func clipSubjectCenter(_ index: Int) -> (x: Int, y: Int) {
        (60 + index * 36, 120)
    }

    /// 5-frame clip: textured foreground ellipse moving across a
    /// static striped/checkered background, a static top-right
    /// border patch in every frame, and a white flicker flash
    /// present only in frame 2.
    static func animatedClipFrames() -> [BEN3RGBAFrame] {
        (0..<clipFrameCount).map { index in
            let (cx, cy) = clipSubjectCenter(index)
            let data = rgbaData(width: clipWidth, height: clipHeight) { x, y in
                // Aperiodic background: deterministic hash noise, no
                // repeating lattice, so a 5x5 patch has one clear
                // offset match for tracked propagation.
                var hash = UInt32(x) &* 0x0101_01A7 &+ UInt32(y) &* 0x9E37_79B1
                hash ^= hash >> 13
                hash = hash &* 0x85EB_CA6B
                hash ^= hash >> 16
                // hash % 60 in 0...59, so 140 + value fits in UInt8.
                let bg = UInt8(140 + Int(hash % 60))
                if x >= 300, y < 14 { return (255, 0, 0, 255) } // static border patch
                if index == 2, x >= 140, x < 180, y >= 200, y < 230 {
                    return (255, 255, 255, 255) // flicker flash, frame 2 only
                }
                let dx = Double(x - cx) / 55.0, dy = Double(y - cy) / 45.0
                if dx * dx + dy * dy <= 1 {
                    if x % 16 < 8, y % 8 < 4 { return (255, 190, 90, 255) }
                    if x % 16 < 8 { return (240, 120, 30, 255) }
                    return (200, 90, 20, 255)
                }
                return (bg, UInt8(truncatingIfNeeded: bg &+ 12), UInt8(truncatingIfNeeded: bg &+ 24), 255)
            }
            return BEN3RGBAFrame(pixels: data, width: clipWidth, height: clipHeight,
                                 duration: 0.1)
        }
    }

    /// Hand-built initial cutouts for the clip: source pixels with
    /// alpha 255 inside the subject ellipse and 0 outside.
    static func animatedClipInitialCutouts(frames: [BEN3RGBAFrame]) -> [BEN3CompositedFrame] {
        frames.enumerated().map { index, frame in
            let (cx, cy) = clipSubjectCenter(index)
            var pixels = frame.pixels
            pixels.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for y in 0..<clipHeight {
                    for x in 0..<clipWidth {
                        let dx = Double(x - cx) / 55.0, dy = Double(y - cy) / 45.0
                        let o = (y * clipWidth + x) * 4
                        if dx * dx + dy * dy <= 1 {
                            base[o + 3] = 255
                        } else {
                            base[o] = 0; base[o + 1] = 0; base[o + 2] = 0; base[o + 3] = 0
                        }
                    }
                }
            }
            return BEN3CompositedFrame(pixels: pixels, width: clipWidth,
                                       height: clipHeight, duration: frame.duration)
        }
    }

    /// Writes the 5-frame clip as a lossless APNG so file-path
    /// tests can feed it through `BEN3Engine.process`.
    static func writeAnimatedClipAPNG(to url: URL) throws {
        let writer = try StreamingAPNGWriter(url: url, layout: .rgba8)
        for frame in animatedClipFrames() {
            try writer.addFrame(pixels: frame.pixels, width: frame.width,
                                height: frame.height, duration: frame.duration)
        }
        try writer.finish()
    }

    // MARK: - Mask statistics

    /// Fraction of mask pixels above the 127 foreground threshold.
    static func foregroundFraction(_ mask: Data) -> Double {
        guard !mask.isEmpty else { return 0 }
        return Double(mask.reduce(0) { $0 + ($1 > 127 ? 1 : 0) }) / Double(mask.count)
    }

    static func meanAlpha(_ mask: Data) -> Double {
        guard !mask.isEmpty else { return 0 }
        return Double(mask.reduce(0) { $0 + Int($1) }) / Double(mask.count)
    }

    static func sampleMask(_ mask: Data, width: Int, height: Int,
                           xNorm: Double, yNorm: Double) -> UInt8 {
        let x = min(width - 1, max(0, Int(xNorm * Double(width))))
        let y = min(height - 1, max(0, Int(yNorm * Double(height))))
        return mask[y * width + x]
    }

    /// Mean alpha of the four corner blocks (16×16, or smaller on
    /// tiny masks).
    static func cornerMeanAlphas(_ mask: Data, width: Int, height: Int) -> [Double] {
        let block = max(1, min(16, width / 8, height / 8))
        func blockMean(_ x0: Int, _ y0: Int) -> Double {
            var sum = 0, count = 0
            for y in y0..<(y0 + block) {
                for x in x0..<(x0 + block) {
                    sum += Int(mask[y * width + x]); count += 1
                }
            }
            return Double(sum) / Double(count)
        }
        return [
            blockMean(0, 0),
            blockMean(width - block, 0),
            blockMean(0, height - block),
            blockMean(width - block, height - block),
        ]
    }

    /// Mean absolute difference between row `atRow` and the row
    /// above it. A strip-tiling seam shows up as a spike here.
    static func rowTransition(_ mask: Data, width: Int, height: Int, atRow y: Int) -> Double {
        guard y > 0, y < height else { return 0 }
        var sum = 0
        for x in 0..<width {
            sum += abs(Int(mask[y * width + x]) - Int(mask[(y - 1) * width + x]))
        }
        return Double(sum) / Double(width)
    }

    /// Decodes a still (PNG) grayscale mask written by
    /// `MaskPNGWriter` back to raw mask bytes via the R channel.
    static func maskBytesFromFile(_ url: URL, frameIndex: Int = 0) throws -> Data {
        let session = try ImagePreprocessor.ImageSourceSession(path: url.path)
        let full = try session.decodeFullResolutionRGBA8(frameIndex: frameIndex)
        var mask = Data(count: full.width * full.height)
        full.rgba8.withUnsafeBytes { srcRaw in
            mask.withUnsafeMutableBytes { dstRaw in
                guard let src = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for i in 0..<(full.width * full.height) { dst[i] = src[i * 4] }
            }
        }
        return mask
    }

    // MARK: - MOV probing

    static func movProbe(url: URL) async throws -> (frameCount: Int, width: Int, height: Int) {
        let asset = AVURLAsset(url: url)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        let track = try XCTUnwrap(tracks.first)
        let size = try await track.load(.naturalSize)
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        reader.add(output)
        XCTAssertTrue(reader.startReading())
        var count = 0
        while output.copyNextSampleBuffer() != nil { count += 1 }
        return (count, Int(size.width), Int(size.height))
    }
}
