import Accelerate
import CoreGraphics
import Foundation
import ImageIO
import XCTest
import zlib
@testable import BEN3Kit

/// Bit-exactness and round-trip tests for the parallel-striped
/// `FastPNGCodec`, the decontaminate/composite hot paths, and the GIF
/// encoders. Every PNG assertion decodes through ImageIO (CGImageSource)
/// and, where a raw zlib stream is involved, through `inflate`.
final class ImageEncodingOptimizationTests: BEN3TestCase {

    // MARK: - Fixtures

    /// Deterministic pseudo-random bytes (LCG), so fixtures are stable.
    private func deterministicBytes(count: Int, seed: UInt64) -> [UInt8] {
        var state = seed
        var out = [UInt8](repeating: 0, count: count)
        for i in 0..<count {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            out[i] = UInt8((state >> 33) & 0xFF)
        }
        return out
    }

    private func makeRGBA(width: Int, height: Int, seed: UInt64, alpha: (Int, Int) -> UInt8) -> Data {
        var bytes = deterministicBytes(count: width * height * 4, seed: seed)
        for y in 0..<height {
            for x in 0..<width {
                bytes[(y * width + x) << 2 | 3] = alpha(x, y)
            }
        }
        return Data(bytes)
    }

    private func decodeImage(at url: URL) throws -> CGImage {
        let src = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
        return try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
    }

    /// Reads a PNG produced by `FastPNGCodec` back as raw bytes through a
    /// CGContext in the exact layout the encoder wrote (straight alpha).
    /// Reads a PNG produced by `FastPNGCodec` back as raw bytes through a
    /// CGContext. The draw target is always 4-byte premultipliedLast;
    /// for opaque (colorType 2) images the alpha byte is 255 and the RGB
    /// bytes are exact, so dropping the alpha byte yields the true RGB8
    /// payload. (A native 3-byte draw target cannot be used: CGContext
    /// draws with a 4-byte stride regardless of bytesPerRow.)
    private func readPixels(_ img: CGImage, bytesPerPixel: Int) -> [UInt8] {
        // Draw into a 4-byte-per-pixel premultipliedLast buffer for
        // color images (R,G,B,A in memory, no byte-order flag) and
        // a 1-byte-per-pixel buffer for grayscale.
        let bytesPerRow = img.width * (bytesPerPixel == 1 ? 1 : 4)
        var buffer = [UInt8](repeating: 0, count: bytesPerRow * img.height)
        let ctx = CGContext(
            data: &buffer, width: img.width, height: img.height, bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: bytesPerPixel == 1 ? CGColorSpaceCreateDeviceGray() : CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: bytesPerPixel == 1
                ? CGImageAlphaInfo.none.rawValue
                : CGImageAlphaInfo.premultipliedLast.rawValue
        )
        ctx?.draw(img, in: CGRect(x: 0, y: 0, width: img.width, height: img.height))
        if bytesPerPixel == 1 { return buffer }
        var rgb = [UInt8](repeating: 0, count: img.width * img.height * bytesPerPixel)
        for idx in 0..<(img.width * img.height) {
            switch bytesPerPixel {
            case 3:
                rgb[idx * 3] = buffer[idx << 2]
                rgb[idx * 3 + 1] = buffer[idx << 2 | 1]
                rgb[idx * 3 + 2] = buffer[idx << 2 | 2]
            default:
                rgb[idx * 4] = buffer[idx << 2]
                rgb[idx * 4 + 1] = buffer[idx << 2 | 1]
                rgb[idx * 4 + 2] = buffer[idx << 2 | 2]
                rgb[idx * 4 + 3] = buffer[idx << 2 | 3]
            }
        }
        return rgb
    }

    // MARK: - FastPNGCodec still-PNG round trips

    func testStillPNGRGBA8RoundTripsBitExact() throws {
        let cases: [(Int, Int)] = [(1, 1), (17, 13), (333, 277), (1024, 1024), (2048, 1536)]
        for (w, h) in cases {
            let rgba = makeRGBA(width: w, height: h, seed: UInt64(w * 1000 + h),
                                alpha: { _, _ in 255 })
            let url = tempDir.appendingPathComponent("rgba-\(w)x\(h).png")
            try ImageCompositor.writeStillImage(rgba8: rgba, width: w, height: h, hasAlpha: true, to: url)
            let img = try decodeImage(at: url)
            XCTAssertEqual(img.width, w)
            XCTAssertEqual(img.height, h)
            XCTAssertEqual(img.alphaInfo, .last)
            XCTAssertEqual(readPixels(img, bytesPerPixel: 4), Array(rgba),
                           "RGBA8 \(w)x\(h) must round-trip bit-exact")
        }
    }

    func testStillPNGRGB8RoundTripsBitExactDroppingAlpha() throws {
        let cases: [(Int, Int)] = [(1, 1), (17, 13), (333, 277), (1024, 1024)]
        for (w, h) in cases {
            // Non-255 alpha proves the encoder drops alpha instead of
            // keeping the last byte.
            let rgba = makeRGBA(width: w, height: h, seed: UInt64(w * 31 + h),
                                alpha: { x, y in UInt8((x * 7 + y * 13) % 256) })
            var expectedRGB = [UInt8](repeating: 0, count: w * h * 3)
            for i in 0..<(w * h) {
                expectedRGB[i * 3] = rgba[i << 2]
                expectedRGB[i * 3 + 1] = rgba[i << 2 | 1]
                expectedRGB[i * 3 + 2] = rgba[i << 2 | 2]
            }
            let url = tempDir.appendingPathComponent("rgb-\(w)x\(h).png")
            try ImageCompositor.writeStillImage(rgba8: rgba, width: w, height: h, hasAlpha: false, to: url)
            let img = try decodeImage(at: url)
            XCTAssertEqual(img.alphaInfo, .noneSkipLast)
            let got = readPixels(img, bytesPerPixel: 3)
            var firstDiff = -1
            for d in 0..<min(got.count, expectedRGB.count) where got[d] != expectedRGB[d] { firstDiff = d; break }
            XCTAssertEqual(got.count, expectedRGB.count)
            XCTAssertEqual(firstDiff, -1, "RGB8 \(w)x\(h) first diff byte \(firstDiff)")
        }
    }

    func testMaskPNGWriterRoundTripsBitExact() throws {
        let cases: [(Int, Int)] = [(1, 1), (17, 13), (333, 277), (1024, 1024), (2048, 1536)]
        for (w, h) in cases {
            let mask = Data(deterministicBytes(count: w * h, seed: UInt64(w * 7 + h)))
            let url = tempDir.appendingPathComponent("mask-\(w)x\(h).png")
            try MaskPNGWriter.write(maskBytes: mask, width: w, height: h, to: url)
            let img = try decodeImage(at: url)
            XCTAssertEqual(img.width, w)
            XCTAssertEqual(img.height, h)
            XCTAssertEqual(readPixels(img, bytesPerPixel: 1), Array(mask),
                           "Grayscale8 \(w)x\(h) must round-trip bit-exact")
        }
        XCTAssertThrowsError(try MaskPNGWriter.write(
            maskBytes: Data(count: 10), width: 4, height: 4, to: tempDir.appendingPathComponent("bad.png")))
    }

    func testStillPNGFullyTransparentAndGradientRoundTrip() throws {
        // Fully transparent: every pixel is zeroed RGBA; Sub-filtered rows
        // become all-zero, exercising the stripe Adler/combine path.
        let w = 333, h = 277
        let transparent = Data(repeating: 0, count: w * h * 4)
        let tURL = tempDir.appendingPathComponent("transparent.png")
        try ImageCompositor.writeStillImage(rgba8: transparent, width: w, height: h, hasAlpha: true, to: tURL)
        XCTAssertEqual(readPixels(try decodeImage(at: tURL), bytesPerPixel: 4), Array(transparent))

        // Gradient with mixed alpha.
        var gradient = [UInt8](repeating: 0, count: w * h * 4)
        for y in 0..<h {
            for x in 0..<w {
                let o = (y * w + x) << 2
                gradient[o] = UInt8(x * 255 / max(1, w - 1))
                gradient[o + 1] = UInt8(y * 255 / max(1, h - 1))
                gradient[o + 2] = UInt8(((x + y) &* 37) & 0xFF)
                gradient[o + 3] = UInt8((x + y * 2) % 256)
            }
        }
        let gURL = tempDir.appendingPathComponent("gradient.png")
        try ImageCompositor.writeStillImage(rgba8: Data(gradient), width: w, height: h, hasAlpha: true, to: gURL)
        var premultiplied = gradient
        for i in 0..<(w * h) {
            let a = Int(premultiplied[i << 2 | 3])
            for c in 0..<3 {
                premultiplied[i << 2 | c] = UInt8((Int(premultiplied[i << 2 | c]) * a + 127) / 255)
            }
        }
        XCTAssertEqual(readPixels(try decodeImage(at: gURL), bytesPerPixel: 4), premultiplied)
    }

    // MARK: - FastPNGCodec zlib stream (APNG frames)

    func testAPNGMultiFrameRoundTripsBitExact() throws {
        let cases: [(Int, Int, StreamingAPNGWriter.PixelLayout)] = [
            (17, 13, .rgba8), (333, 277, .rgba8), (1024, 1024, .rgba8),
            (333, 277, .rgb8), (1024, 1024, .grayscale8),
        ]
        for (w, h, layout) in cases {
            let url = tempDir.appendingPathComponent("apng-\(w)x\(h)-\(layout).apng")
            let writer = try StreamingAPNGWriter(url: url, layout: layout)
            var frames: [Data] = []
            for f in 0..<3 {
                let data: Data
                switch layout {
                case .grayscale8:
                    data = Data(deterministicBytes(count: w * h, seed: UInt64(f * 91 + w)))
                default:
                    data = makeRGBA(width: w, height: h, seed: UInt64(f * 1009 + w * 3 + h),
                                    alpha: { _, _ in 255 })
                }
                frames.append(data)
                try writer.addFrame(pixels: data, width: w, height: h, duration: 0.1)
            }
            try writer.finish()
            let src = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
            XCTAssertEqual(CGImageSourceGetCount(src), 3, "frame count \(w)x\(h) \(layout)")
            for idx in 0..<3 {
                let img = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, idx, nil))
                XCTAssertEqual(img.width, w)
                XCTAssertEqual(img.height, h)
                let bpp = layout.encodedBytesPerPixel
                let got = readPixels(img, bytesPerPixel: bpp)
                let expected: [UInt8]
                switch layout {
                case .grayscale8:
                    expected = Array(frames[idx])
                case .rgb8:
                    var rgb = [UInt8](repeating: 0, count: w * h * 3)
                    for i in 0..<(w * h) {
                        rgb[i * 3] = frames[idx][i << 2]
                        rgb[i * 3 + 1] = frames[idx][i << 2 | 1]
                        rgb[i * 3 + 2] = frames[idx][i << 2 | 2]
                    }
                    expected = rgb
                case .rgba8:
                    expected = Array(frames[idx])
                }
                var firstDiff = -1
                for d in 0..<min(got.count, expected.count) where got[d] != expected[d] { firstDiff = d; break }
                XCTAssertEqual(got.count, expected.count, "APNG frame \(idx) \(w)x\(h) \(layout) count")
                XCTAssertEqual(firstDiff, -1, "APNG frame \(idx) \(w)x\(h) \(layout) first diff byte \(firstDiff)")
            }
        }
    }

    func testEncodeZlibImageInflatesToFilteredScanlines() throws {
        // Directly inflate a codec stream and verify the Sub-filtered
        // scanlines and the Adler-32 trailer, independent of ImageIO.
        let w = 333, h = 277
        let rgba = makeRGBA(width: w, height: h, seed: 4242, alpha: { _, _ in 255 })
        let stream: Data = try rgba.withUnsafeBytes { raw -> Data in
            guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                throw FastPNGCodec.CodecError.invalidDimensions
            }
            return try FastPNGCodec.encodeZlibImage(
                pixels: base, width: w, height: h, inputBytesPerPixel: 4, outputBytesPerPixel: 4
            )
        }
        XCTAssertEqual(Array(stream[0..<2]), [0x78, 0x5E], "level 2 header")
        var strm = z_stream()
        let initResult = inflateInit2_(&strm, 15, zlibVersion(), Int32(MemoryLayout<z_stream>.size))
        XCTAssertEqual(initResult, Z_OK)
        defer { inflateEnd(&strm) }
        var output = [UInt8](repeating: 0, count: (1 + w * 4) * h)
        var inflateOK = false
        var inflatedCount = 0
        stream.withUnsafeBytes { (inRaw: UnsafeRawBufferPointer) in
            output.withUnsafeMutableBytes { outRaw in
                guard let inBase = inRaw.baseAddress, let outBase = outRaw.baseAddress else { return }
                strm.next_in = UnsafeMutableRawPointer(mutating: inBase).assumingMemoryBound(to: Bytef.self)
                strm.avail_in = UInt32(inRaw.count)
                strm.next_out = outBase.assumingMemoryBound(to: Bytef.self)
                let outCount = (1 + w * 4) * h
                strm.avail_out = UInt32(outCount)
                let ret = inflate(&strm, Z_NO_FLUSH)
                inflateOK = (ret == Z_STREAM_END)
                inflatedCount = Int(strm.total_out)
            }
        }
        XCTAssertTrue(inflateOK, "stream must inflate to Z_STREAM_END")
        XCTAssertEqual(inflatedCount, (1 + w * 4) * h)
        // Verify trailer is the Adler-32 of the filtered scanlines.
        var expectedAdler: UInt32 = 1
        output.withUnsafeBufferPointer { buf in
            if let base = buf.baseAddress {
                expectedAdler = UInt32(truncatingIfNeeded: zlib.adler32_z(
                    1, UnsafeRawPointer(base).assumingMemoryBound(to: Bytef.self), output.count))
            }
        }
        var storedAdler: UInt32 = 0
        for i in 0..<4 { storedAdler = (storedAdler << 8) | UInt32(stream[stream.count - 4 + i]) }
        XCTAssertEqual(storedAdler, expectedAdler, "Adler-32 trailer must match filtered data")
        // Verify filter byte and first-pixel passthrough on row 0.
        XCTAssertEqual(output[0], 1)
        XCTAssertEqual(Array(output[1..<(1 + 4)]), Array(rgba[0..<4]))
    }

    func testEncodeZlibImageRGB8InflatesToFilteredScanlines() throws {
        // RGBA -> RGB8 conversion across a stripe boundary: the filtered
        // scanlines must match a locally computed reference exactly.
        let w = 333, h = 277
        let rgba = makeRGBA(width: w, height: h, seed: 4242, alpha: { _, _ in 255 })
        let stream: Data = try rgba.withUnsafeBytes { raw -> Data in
            guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                throw FastPNGCodec.CodecError.invalidDimensions
            }
            return try FastPNGCodec.encodeZlibImage(
                pixels: base, width: w, height: h, inputBytesPerPixel: 4, outputBytesPerPixel: 3
            )
        }
        // Reference filtered scanlines (Sub filter, RGBA->RGB).
        var expected = [UInt8](repeating: 0, count: (1 + w * 3) * h)
        for y in 0..<h {
            let dRow = (y * (1 + w * 3)) + 1
            expected[y * (1 + w * 3)] = 1
            let sRow = y * w * 4
            expected[dRow] = rgba[sRow]
            expected[dRow + 1] = rgba[sRow + 1]
            expected[dRow + 2] = rgba[sRow + 2]
            for x in 1..<w {
                let si = sRow + x * 4, pi = sRow + (x - 1) * 4, di = dRow + x * 3
                expected[di] = rgba[si] &- rgba[pi]
                expected[di + 1] = rgba[si + 1] &- rgba[pi + 1]
                expected[di + 2] = rgba[si + 2] &- rgba[pi + 2]
            }
        }
        var strm = z_stream()
        XCTAssertEqual(inflateInit2_(&strm, 15, zlibVersion(), Int32(MemoryLayout<z_stream>.size)), Z_OK)
        defer { inflateEnd(&strm) }
        var output = [UInt8](repeating: 0, count: expected.count)
        stream.withUnsafeBytes { (inRaw: UnsafeRawBufferPointer) in
            output.withUnsafeMutableBytes { outRaw in
                guard let inBase = inRaw.baseAddress, let outBase = outRaw.baseAddress else { return }
                strm.next_in = UnsafeMutableRawPointer(mutating: inBase).assumingMemoryBound(to: Bytef.self)
                strm.avail_in = UInt32(inRaw.count)
                strm.next_out = outBase.assumingMemoryBound(to: Bytef.self)
                strm.avail_out = UInt32(expected.count)
                let ret = inflate(&strm, Z_NO_FLUSH)
                XCTAssertEqual(ret, Z_STREAM_END, "inflate must reach Z_STREAM_END")
            }
        }
        var firstDiff = -1
        for d in 0..<min(output.count, expected.count) where output[d] != expected[d] { firstDiff = d; break }
        XCTAssertEqual(firstDiff, -1, "filtered scanlines first diff byte \(firstDiff)")
    }

    // MARK: - Decontaminate / composite parity

    /// Naive reference: mirrors `CPUOptimizationParityTests.referenceDecontaminate`
    /// using only integer division and the original formulas.
    private func referenceDecontaminate(
        _ rgba: inout Data, mask: Data, width: Int, height: Int,
        weightAt: (Int) -> UInt8
    ) {
        let pixelCount = width * height
        let kernel = UInt32(max(3, min(31, ((min(width, height) / 80) | 1))))
        let rowBytes = width * 4
        var bufA = [UInt8](repeating: 0, count: pixelCount * 4)
        var bufB = [UInt8](repeating: 0, count: pixelCount * 4)
        rgba.withUnsafeBytes { rgbaRaw in
            guard let rgbaPtr = rgbaRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for i in 0..<pixelCount {
                let base = i << 2
                let a = Int(weightAt(i))
                let w = (a * a + 127) / 255
                bufA[base] = UInt8((Int(rgbaPtr[base]) * w + 127) / 255)
                bufA[base &+ 1] = UInt8((Int(rgbaPtr[base &+ 1]) * w + 127) / 255)
                bufA[base &+ 2] = UInt8((Int(rgbaPtr[base &+ 2]) * w + 127) / 255)
                bufA[base &+ 3] = UInt8(w)
            }
        }
        bufA.withUnsafeMutableBytes { aRaw in
            bufB.withUnsafeMutableBytes { bRaw in
                guard let bufAPtr = aRaw.baseAddress, let bufBPtr = bRaw.baseAddress else { return }
                var vA = vImage_Buffer(data: bufAPtr, height: vImagePixelCount(height),
                                       width: vImagePixelCount(width), rowBytes: rowBytes)
                var vB = vImage_Buffer(data: bufBPtr, height: vImagePixelCount(height),
                                       width: vImagePixelCount(width), rowBytes: rowBytes)
                let flags = vImage_Flags(kvImageEdgeExtend)
                XCTAssertEqual(vImageBoxConvolve_ARGB8888(&vA, &vB, nil, 0, 0, kernel, kernel, nil, flags), kvImageNoError)
                XCTAssertEqual(vImageBoxConvolve_ARGB8888(&vB, &vA, nil, 0, 0, kernel, kernel, nil, flags), kvImageNoError)
            }
        }
        rgba.withUnsafeMutableBytes { dstRaw in
            guard let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for i in 0..<pixelCount {
                let base = i << 2
                let effectiveA = Int(weightAt(i))
                if effectiveA == 0 {
                    dst[base] = 0; dst[base &+ 1] = 0; dst[base &+ 2] = 0
                    continue
                }
                let predA = Int(mask[i])
                if predA == 255 { continue }
                let bw = Int(bufA[base &+ 3])
                guard bw > 0 else { continue }
                let half = bw >> 1
                let fR = min(255, (Int(bufA[base]) * 255 + half) / bw)
                let fG = min(255, (Int(bufA[base &+ 1]) * 255 + half) / bw)
                let fB = min(255, (Int(bufA[base &+ 2]) * 255 + half) / bw)
                let alphaF = Float(predA) / 255.0
                let conf = min(1.0, Float(bw) / 16.0)
                let strength = (1.0 - alphaF) * conf
                let keep = 1.0 - strength
                dst[base] = UInt8(clamping: Int((Float(dst[base]) * keep + Float(fR) * strength).rounded()))
                dst[base &+ 1] = UInt8(clamping: Int((Float(dst[base &+ 1]) * keep + Float(fG) * strength).rounded()))
                dst[base &+ 2] = UInt8(clamping: Int((Float(dst[base &+ 2]) * keep + Float(fB) * strength).rounded()))
            }
        }
    }

    func testDecontaminateForegroundMatchesNaiveReference() throws {
        for (w, h, seed) in [(37, 29, UInt64(11)), (160, 161, UInt64(12)), (640, 480, UInt64(13)),
                             (1024, 768, UInt64(14)), (100, 300, UInt64(15))] {
            let mask = Data(deterministicBytes(count: w * h, seed: seed &+ 1))
            var expected = makeRGBA(width: w, height: h, seed: seed, alpha: { _, _ in 255 })
            referenceDecontaminate(&expected, mask: mask, width: w, height: h, weightAt: { mask[$0] })
            var actual = makeRGBA(width: w, height: h, seed: seed, alpha: { _, _ in 255 })
            actual.withUnsafeMutableBytes { dstRaw in
                mask.withUnsafeBytes { maskRaw in
                    guard let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                          let m = maskRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                        XCTFail("nil buffer"); return
                    }
                    do { try ImageCompositor.decontaminateForeground(rgba8: dst, mask: m, width: w, height: h) }
                    catch { XCTFail("decontaminateForeground threw: \(error)") }
                }
            }
            XCTAssertEqual(Array(actual), Array(expected), "decontaminate parity \(w)x\(h)")
        }
    }

    func testDecontaminatePreservesAlphaByteWhenMaskIsZero() throws {
        // Public overload with a separate mask: a pixel whose mask is 0
        // but whose source alpha is non-zero must keep its alpha byte.
        let w = 8, h = 8
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        for i in 0..<(w * h) {
            rgba[i << 2] = 200
            rgba[i << 2 | 1] = 100
            rgba[i << 2 | 2] = 50
            rgba[i << 2 | 3] = 200
        }
        var mask = Data(repeating: 0, count: w * h)
        mask[0] = 0
        mask[1] = 128
        var actual = Data(rgba)
        actual.withUnsafeMutableBytes { dstRaw in
            mask.withUnsafeBytes { maskRaw in
                guard let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let m = maskRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                do { try ImageCompositor.decontaminateForeground(rgba8: dst, mask: m, width: w, height: h) }
                catch { XCTFail("decontaminateForeground threw: \(error)") }
            }
        }
        XCTAssertEqual(actual[3], 200, "alpha byte of a zero-mask pixel must be preserved")
        XCTAssertEqual(actual[0], 0)
        XCTAssertEqual(actual[1], 0)
        XCTAssertEqual(actual[2], 0)
        XCTAssertEqual(actual[7], 200, "neighbor alpha byte preserved")
    }

    private func naiveComposite(
        source: Data, mask: Data, width: Int, height: Int,
        background: BEN3RGBColor?, decontaminate: Bool
    ) throws -> Data {
        var out = source
        let pixelCount = width * height
        out.withUnsafeMutableBytes { dstRaw in
            mask.withUnsafeBytes { maskRaw in
                guard let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let m = maskRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for i in 0..<pixelCount {
                    let base = i << 2
                    let srcA = Int(dst[base &+ 3])
                    let predA = Int(m[i])
                    dst[base &+ 3] = UInt8((srcA * predA + 127) / 255)
                }
            }
        }
        if decontaminate {
            let combined = out
            referenceDecontaminate(&out, mask: mask, width: width, height: height,
                                   weightAt: { combined[($0 << 2) &+ 3] })
        }
        if let bg = background {
            out.withUnsafeMutableBytes { dstRaw in
                guard let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for i in 0..<pixelCount {
                    let base = i << 2
                    let a = Int(dst[base &+ 3])
                    let inv = 255 - a
                    dst[base] = UInt8((Int(dst[base]) * a + Int(bg.r) * inv + 127) / 255)
                    dst[base &+ 1] = UInt8((Int(dst[base &+ 1]) * a + Int(bg.g) * inv + 127) / 255)
                    dst[base &+ 2] = UInt8((Int(dst[base &+ 2]) * a + Int(bg.b) * inv + 127) / 255)
                    dst[base &+ 3] = 255
                }
            }
        } else if !decontaminate {
            out.withUnsafeMutableBytes { dstRaw in
                guard let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for i in 0..<pixelCount {
                    if dst[i << 2 | 3] == 0 {
                        dst[i << 2] = 0; dst[i << 2 | 1] = 0; dst[i << 2 | 2] = 0
                    }
                }
            }
        }
        return out
    }

    func testCompositeCutoutMatchesNaiveReferenceAllModes() throws {
        let w = 300, h = 200
        let source = makeRGBA(width: w, height: h, seed: 42, alpha: { _, _ in 255 })
        let mask = Data((0..<(w * h)).map { UInt8(($0 * 7 + 13) % 256) })
        let bg = BEN3RGBColor(r: 10, g: 200, b: 90)
        for (background, decontaminate) in [(bg, false), (nil, false), (bg, true), (nil, true)] as [(BEN3RGBColor?, Bool)] {
            var actual = source
            try ImageCompositor.compositeCutoutInPlace(
                rgba8: &actual, mask: mask, width: w, height: h,
                background: background, decontaminate: decontaminate)
            let expected = try naiveComposite(
                source: source, mask: mask, width: w, height: h,
                background: background, decontaminate: decontaminate)
            XCTAssertEqual(Array(actual), Array(expected),
                           "composite bg=\(background.map { "\($0)" } ?? "nil") decontaminate=\(decontaminate)")
        }
    }

    func testCompositeCutoutLargeFusedPathMatchesReference() throws {
        // > 262_144 pixels so the parallel fused / combine paths run.
        let w = 1024, h = 512
        let source = makeRGBA(width: w, height: h, seed: 99, alpha: { x, _ in UInt8(x % 256) })
        let mask = Data((0..<(w * h)).map { UInt8(($0 * 11 + 7) % 256) })
        var actual = source
        try ImageCompositor.compositeCutoutInPlace(
            rgba8: &actual, mask: mask, width: w, height: h,
            background: BEN3RGBColor(r: 255, g: 0, b: 128), decontaminate: false)
        let expected = try naiveComposite(
            source: source, mask: mask, width: w, height: h,
            background: BEN3RGBColor(r: 255, g: 0, b: 128), decontaminate: false)
        XCTAssertEqual(Array(actual), Array(expected), "large fused blend path")
    }

    // MARK: - GIF writers

    func testMaskGIFWriterDecodesBitExact() throws {
        let w = 64, h = 48
        let mask = Data((0..<(w * h)).map { UInt8(($0 * 37 + 11) % 256) })
        let url = tempDir.appendingPathComponent("mask.gif")
        let writer = try MaskGIFWriter(url: url, expectedFrameCount: 1)
        try writer.addFrame(maskBytes: mask, width: w, height: h, duration: 0.1)
        try writer.finish()
        let src = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
        XCTAssertEqual(CGImageSourceGetCount(src), 1)
        let img = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        // Same gray-space draw-back the existing GIF round-trip test uses:
        // CGContext gray layout matches the mask's row order exactly.
        var decoded = [UInt8](repeating: 0, count: w * h)
        let ctx = try XCTUnwrap(CGContext(
            data: &decoded, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
            space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0))
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        XCTAssertEqual(Data(decoded), mask, "GIF mask must round-trip losslessly")
    }

    func testStreamingColorGIFWriterDecodesLargeFrame() throws {
        // > 262_144 pixels so the parallel LUT resolution path runs.
        let w = 600, h = 512
        var frame = [UInt8](repeating: 0, count: w * h * 4)
        for y in 0..<h {
            for x in 0..<w {
                let o = (y * w + x) << 2
                frame[o] = UInt8((x * 3 + y) & 0xFF)
                frame[o + 1] = UInt8((y * 5 + x) & 0xFF)
                frame[o + 2] = UInt8(((x ^ y) * 7) & 0xFF)
                frame[o + 3] = x < 300 ? 255 : 0
            }
        }
        let url = tempDir.appendingPathComponent("large.gif")
        let writer = try StreamingColorGIFWriter(url: url, expectedFrameCount: 1, hasAlpha: true)
        try writer.addFrame(rgba8: Data(frame), width: w, height: h, duration: 0.1)
        try writer.finish()
        let src = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
        XCTAssertEqual(CGImageSourceGetCount(src), 1)
        let img = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        XCTAssertEqual(img.width, w)
        XCTAssertEqual(img.height, h)
        var buf = [UInt8](repeating: 0, count: w * h * 4)
        let ctx = try XCTUnwrap(CGContext(
            data: &buf, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue))
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        // Left half opaque, right half transparent.
        XCTAssertEqual(buf[((h - 1 - 8) * w + 100) << 2 | 3], 255)
        XCTAssertEqual(buf[((h - 1 - 8) * w + 500) << 2 | 3], 0)
    }

    // MARK: - Benchmark (not a hard gate: reports only)

    func testFastPNGCodecBenchmark12MP() throws {
        let bundleURL = Bundle(for: type(of: self)).url(forResource: "flying-bird", withExtension: "jpg")
        let relativeURL = URL(fileURLWithPath: "Samples/flying-bird.jpg", isDirectory: false)
        guard let sampleURL = [bundleURL, relativeURL].compactMap({ $0 }).first(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
            throw XCTSkip("Samples/flying-bird.jpg not present")
        }
        let src = try XCTUnwrap(CGImageSourceCreateWithURL(sampleURL as CFURL, nil))
        let img = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        let w = img.width, h = img.height
        var buf = [UInt8](repeating: 0, count: w * h * 4)
        let ctx = try XCTUnwrap(CGContext(
            data: &buf, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue))
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        let rgba = Data(buf)
        let url = tempDir.appendingPathComponent("benchmark.png")
        let start = DispatchTime.now()
        try ImageCompositor.writeStillImage(rgba8: rgba, width: w, height: h, hasAlpha: true, to: url)
        let elapsed = Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1e9
        let size = try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int ?? 0
        print("[benchmark] FastPNGCodec \(w)x\(h) RGBA: \(elapsed) s, \(size) bytes")
        XCTAssertLessThan(elapsed, 1.0, "12 MP PNG encode must be well under a second")
        XCTAssertGreaterThan(size, 0)
    }
}
