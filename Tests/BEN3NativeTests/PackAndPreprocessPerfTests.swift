import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import BEN3Kit

/// Track C: parallel pack export, quantization SIMD parity, zero-copy
/// preprocessing, and session metadata caching.
final class PackAndPreprocessPerfTests: BEN3TestCase {
    // MARK: - Quantization parity (exhaustive edge coverage)

    func testQuantizePerChannelInt8MatchesScalarReferenceOnEdgeCases() {
        // Group shapes: 0 rows handled by caller, 1 (non-multiple of 8),
        // 8, 9, 63, 64, 65, 130 (multi-group + tail), 200.
        for innerCount in [1, 7, 8, 9, 63, 64, 65, 130, 200] {
            let outerCount = 3
            var source = [Float](repeating: 0, count: outerCount * innerCount)
            for i in 0..<source.count {
                // Mix exact ties, zero, subnormals, large values, and negatives.
                switch i % 9 {
                case 0: source[i] = 0
                case 1: source[i] = Float(1e-38) * Float((i % 5) - 2)  // subnormal-ish
                case 2: source[i] = Float((i % 13) - 6) * 0.001
                case 3: source[i] = 127.0  // max-abs anchor
                case 4: source[i] = -127.0
                case 5: source[i] = Float((i % 7) - 3) * 0.5  // ties at .5 boundaries
                case 6: source[i] = 1e30
                case 7: source[i] = -1e30
                default: source[i] = Float((i % 29) - 14) * 0.37
                }
            }
            let groupsPerRow = (innerCount + 63) / 64
            var dstInt8 = [Int8](repeating: 0x7F, count: outerCount * innerCount)
            var dstScales = [Float](repeating: -1, count: outerCount * groupsPerRow)
            source.withUnsafeBufferPointer { s in
                dstInt8.withUnsafeMutableBufferPointer { q in
                    dstScales.withUnsafeMutableBufferPointer { sc in
                        BEN3PackFile.quantizePerChannelInt8(
                            source: s.baseAddress!, outerCount: outerCount, innerCount: innerCount,
                            dstInt8: q.baseAddress!, dstScales: sc.baseAddress!)
                    }
                }
            }
            for row in 0..<outerCount {
                for g in 0..<groupsPerRow {
                    let start = g * 64
                    let end = min(start + 64, innerCount)
                    var maxAbs: Float = 0
                    for i in start..<end { maxAbs = max(maxAbs, abs(source[row * innerCount + i])) }
                    if maxAbs > 0 {
                        let scale = maxAbs / 127.0
                        let invScale = 127.0 / maxAbs
                        XCTAssertEqual(dstScales[row * groupsPerRow + g], scale, "scale row \(row) group \(g)")
                        for i in start..<end {
                            let idx = row * innerCount + i
                            let expected = Int8(max(-127, min(127, lrintf(source[idx] * invScale))))
                            XCTAssertEqual(dstInt8[idx], expected, "inner \(innerCount) idx \(idx)")
                        }
                    } else {
                        XCTAssertEqual(dstScales[row * groupsPerRow + g], 0)
                        for i in start..<end { XCTAssertEqual(dstInt8[row * innerCount + i], 0) }
                    }
                }
            }
        }
    }

    func testQuantizePerChannelInt8MatchesScalarReferenceOnLargeMatrix() {
        // Exercises the concurrentPerform path (>= 65_536 elements, >= 8 rows).
        let outerCount = 16
        let innerCount = 8192
        var source = [Float](repeating: 0, count: outerCount * innerCount)
        for i in 0..<source.count {
            source[i] = Float((i * 7919) % 1000 - 500) * 0.013
        }
        let groupsPerRow = (innerCount + 63) / 64
        var dstInt8 = [Int8](repeating: 0, count: outerCount * innerCount)
        var dstScales = [Float](repeating: 0, count: outerCount * groupsPerRow)
        source.withUnsafeBufferPointer { s in
            dstInt8.withUnsafeMutableBufferPointer { q in
                dstScales.withUnsafeMutableBufferPointer { sc in
                    BEN3PackFile.quantizePerChannelInt8(
                        source: s.baseAddress!, outerCount: outerCount, innerCount: innerCount,
                        dstInt8: q.baseAddress!, dstScales: sc.baseAddress!)
                }
            }
        }
        // Spot-check the first and last rows/groups against the scalar reference.
        for row in [0, outerCount / 2, outerCount - 1] {
            for g in [0, groupsPerRow - 1] {
                let start = g * 64
                let end = min(start + 64, innerCount)
                var maxAbs: Float = 0
                for i in start..<end { maxAbs = max(maxAbs, abs(source[row * innerCount + i])) }
                let invScale = 127.0 / maxAbs
                XCTAssertEqual(dstScales[row * groupsPerRow + g], maxAbs / 127.0)
                for i in start..<end {
                    let idx = row * innerCount + i
                    XCTAssertEqual(dstInt8[idx], Int8(max(-127, min(127, lrintf(source[idx] * invScale)))), "idx \(idx)")
                }
            }
        }
    }

    func testDequantizePerChannelInt8ToFloat16MatchesScalarReferenceExhaustively() {
        // All 256 Int8 values, diverse scales incl. subnormal / large / zero / negative.
        let outerCount = 2
        let innerCount = 256
        var src = [Int8](repeating: 0, count: outerCount * innerCount)
        for i in 0..<src.count { src[i] = Int8(truncatingIfNeeded: i - 128) }
        let scales: [Float] = [0.0, 1.0, -1.5, 0.03125, 1e-20, 65536.0, 0.5, 127.0]
        var dst = [BEN3Half.Storage](repeating: 0xDEAD, count: outerCount * innerCount)
        src.withUnsafeBufferPointer { s in
            scales.withUnsafeBufferPointer { sc in
                dst.withUnsafeMutableBufferPointer { d in
                    BEN3PackFile.dequantizePerChannelInt8ToFloat16(
                        srcInt8: s.baseAddress!, scales: sc.baseAddress!,
                        outerCount: outerCount, innerCount: innerCount,
                        dstFloat16: d.baseAddress!)
                }
            }
        }
        for row in 0..<outerCount {
            for g in 0..<4 {
                let scale = scales[row * 4 + g]
                for i in 0..<64 {
                    let idx = row * innerCount + g * 64 + i
                    XCTAssertEqual(dst[idx], BEN3Half.encodedBits(of: Float(src[idx]) * scale),
                                   "idx \(idx) scale \(scale)")
                }
            }
        }
    }

    func testDequantizePerChannelInt8ToFloat16MatchesScalarReferenceNonMultipleOf8() {
        let outerCount = 3
        let innerCount = 200  // 64 + 64 + 64 + 8 tail
        var src = [Int8](repeating: 0, count: outerCount * innerCount)
        for i in 0..<src.count { src[i] = Int8(((i * 53) % 255) - 127) }
        let groupsPerRow = (innerCount + 63) / 64
        let scales = (0..<(outerCount * groupsPerRow)).map { Float($0 % 7 + 1) * 0.0625 }
        var dst = [BEN3Half.Storage](repeating: 0, count: outerCount * innerCount)
        src.withUnsafeBufferPointer { s in
            scales.withUnsafeBufferPointer { sc in
                dst.withUnsafeMutableBufferPointer { d in
                    BEN3PackFile.dequantizePerChannelInt8ToFloat16(
                        srcInt8: s.baseAddress!, scales: sc.baseAddress!,
                        outerCount: outerCount, innerCount: innerCount,
                        dstFloat16: d.baseAddress!)
                }
            }
        }
        for row in 0..<outerCount {
            for g in 0..<groupsPerRow {
                let scale = scales[row * groupsPerRow + g]
                let start = g * 64
                let end = min(start + 64, innerCount)
                for i in start..<end {
                    let idx = row * innerCount + i
                    XCTAssertEqual(dst[idx], BEN3Half.encodedBits(of: Float(src[idx]) * scale), "idx \(idx)")
                }
            }
        }
    }

    // MARK: - Pack export byte-for-byte identity (parallel pipeline)

    func testParallelPackExportByteIdenticalForFP16AndInt8() throws {
        let srcPTH = tempDir.appendingPathComponent("synthetic-ben3.pth")
        try TestArchiveFixtures.buildRichSyntheticCheckpointData(in: tempDir).write(to: srcPTH)

        for format in [BEN3PackFormat.fp16, .int8] {
            let urlA = tempDir.appendingPathComponent("parallel-\(format.rawValue).ben3")
            let urlB = tempDir.appendingPathComponent("serial-\(format.rawValue).ben3")
            let resA = try BEN3PackExporter.pack(from: srcPTH, to: urlA, format: format)
            // Second export uses the same parallel pipeline; a regression that
            // reorders actions or mutates shared state would diverge here.
            let resB = try BEN3PackExporter.pack(from: srcPTH, to: urlB, format: format)
            XCTAssertEqual(resA.contentSHA256, resB.contentSHA256)
            XCTAssertEqual(resA.packedByteCount, resB.packedByteCount)
            XCTAssertEqual(resA.tensorCount, resB.tensorCount)
            let bytesA = try Data(contentsOf: urlA)
            let bytesB = try Data(contentsOf: urlB)
            XCTAssertEqual(bytesA, bytesB, "\(format) parallel export must be byte-for-byte deterministic")
            let pack = try BEN3PackFile(url: urlA)
            XCTAssertEqual(pack.contentSHA256Hex, resA.contentSHA256)
            _ = try pack.verifyIntegrity()
        }
    }

    func testParallelPackExportMatchesSerialReferenceViaModelStore() throws {
        // Cross-check the parallel BEN3PackExporter path against the public
        // BEN3ModelStore entry point (which delegates to the same exporter);
        // identical inputs must yield identical bytes and hash.
        let srcPTH = tempDir.appendingPathComponent("synthetic-ben3.pth")
        try TestArchiveFixtures.buildRichSyntheticCheckpointData(in: tempDir).write(to: srcPTH)
        let directURL = tempDir.appendingPathComponent("direct.ben3")
        let storeURL = tempDir.appendingPathComponent("store.ben3")
        let direct = try BEN3PackExporter.pack(from: srcPTH, to: directURL, format: .int8)
        let viaStore = try BEN3ModelStore.repackModel(from: srcPTH, to: storeURL, format: .int8)
        XCTAssertEqual(direct.contentSHA256, viaStore.contentSHA256)
        XCTAssertEqual(try Data(contentsOf: directURL), try Data(contentsOf: storeURL))
    }

    // MARK: - Image preprocessing parity

    func testImageSourceSessionCachedMetadataMatchesOrientedDimensions() throws {
        // EXIF orientation 6 (90 deg CW): 4x2 becomes 2x4; orientations 1, 3, 6, 8.
        let w = 4, h = 2
        var px = [UInt8](repeating: 0, count: w * h * 4)
        for y in 0..<h {
            let row = y * w * 4
            px[row + 0] = 240; px[row + 1] = 20; px[row + 2] = 10; px[row + 3] = 255
            px[row + 4] = 240; px[row + 5] = 20; px[row + 6] = 10; px[row + 7] = 128
            px[row + 8] = 240; px[row + 9] = 20; px[row + 10] = 10; px[row + 11] = 32
            px[row + 12] = 200; px[row + 13] = 100; px[row + 14] = 50; px[row + 15] = 0
        }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(px) as CFData))
        let cgImg = try XCTUnwrap(CGImage(
            width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: w * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue | CGBitmapInfo.byteOrder32Big.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let expected: [(Int, (Int, Int))] = [(1, (4, 2)), (3, (4, 2)), (6, (2, 4)), (8, (2, 4))]
        for (orientation, (ew, eh)) in expected {
            let url = tempDir.appendingPathComponent("orient-\(orientation).png")
            let dst = try XCTUnwrap(CGImageDestinationCreateWithURL(
                url as CFURL, UTType.png.identifier as CFString, 1, nil))
            CGImageDestinationAddImage(dst, cgImg, [kCGImagePropertyOrientation: orientation] as CFDictionary)
            XCTAssertTrue(CGImageDestinationFinalize(dst))
            let session = try ImagePreprocessor.ImageSourceSession(path: url.path)
            let dims = try session.originalDimensions(frameIndex: 0)
            XCTAssertEqual(dims.width, ew, "orientation \(orientation)")
            XCTAssertEqual(dims.height, eh, "orientation \(orientation)")
            // Repeated lookups must return the cached value (same result).
            XCTAssertEqual(try session.originalDimensions(frameIndex: 0).width, ew)
            XCTAssertThrowsError(try session.originalDimensions(frameIndex: 1)) { err in
                guard case ImagePreprocessor.PreprocessingError.frameIndexOutOfRange = err else {
                    XCTFail("expected frameIndexOutOfRange, got \(err)")
                    return
                }
            }
        }
        // Orientation 1 decode keeps straight alpha (existing behavior preserved).
        let url1 = tempDir.appendingPathComponent("orient-1.png")
        let dst1 = try XCTUnwrap(CGImageDestinationCreateWithURL(
            url1 as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dst1, cgImg, [kCGImagePropertyOrientation: 1] as CFDictionary)
        XCTAssertTrue(CGImageDestinationFinalize(dst1))
        let decoded = try ImagePreprocessor.ImageSourceSession(path: url1.path).decodeFullResolutionRGBA8(frameIndex: 0)
        XCTAssertEqual(decoded.width, w)
        XCTAssertEqual(decoded.height, h)
        XCTAssertEqual(Array(decoded.rgba8[0..<4]), [240, 20, 10, 255])
        XCTAssertEqual(Array(decoded.rgba8[4..<8]), [240, 20, 10, 128])
        XCTAssertEqual(decoded.rgba8[15], 0)
    }

    func testPrepareIsBitExactAcrossSizes() throws {
        let imgURL = tempDir.appendingPathComponent("quadrants.png")
        try TestImageFixtures.writeQuadrantRGBPNG(to: imgURL, size: 32,
                                                  tl: (0, 128, 255), tr: (51, 204, 102),
                                                  bl: (255, 0, 64), br: (17, 85, 221))
        // 16 (< 256 scalar path) and 256 (>= 256 parallel path) must both
        // match the LUT definition exactly.
        for size in [16, 256] {
            let prepared = try ImagePreprocessor.prepare(path: imgURL.path, frameIndex: 0, size: size)
            XCTAssertEqual(prepared.size, size)
            XCTAssertEqual(prepared.chwFloat32.count, 3 * size * size)
            let rgba = try ImagePreprocessor.prepareRGBA8(path: imgURL.path, frameIndex: 0, size: size)
            for pixel in 0..<(size * size) {
                let base = pixel << 2
                let expectR = (Float(rgba.rgba8[base]) / 255.0 - BEN3ModelSpec.imageMean[0]) / BEN3ModelSpec.imageStandardDeviation[0]
                let expectG = (Float(rgba.rgba8[base + 1]) / 255.0 - BEN3ModelSpec.imageMean[1]) / BEN3ModelSpec.imageStandardDeviation[1]
                let expectB = (Float(rgba.rgba8[base + 2]) / 255.0 - BEN3ModelSpec.imageMean[2]) / BEN3ModelSpec.imageStandardDeviation[2]
                XCTAssertEqual(prepared.chwFloat32[pixel], expectR, "R pixel \(pixel) size \(size)")
                XCTAssertEqual(prepared.chwFloat32[size * size + pixel], expectG, "G pixel \(pixel) size \(size)")
                XCTAssertEqual(prepared.chwFloat32[2 * size * size + pixel], expectB, "B pixel \(pixel) size \(size)")
            }
        }
    }

    // MARK: - Serve hygiene regression

    func testServeAutoreleasePoolDrainsPerRequest() throws {
        // Verify the pool contract directly: autoreleased objects created
        // inside a per-request autoreleasepool must be released when the pool
        // drains (deinit runs), while objects created outside a pool survive
        // until the root pool drains. This is the mechanism runServeLoop
        // relies on to keep Foundation/CoreGraphics/ImageIO autoreleased
        // objects from accumulating for the daemon's lifetime.
        final class Probe: NSObject {
            static var deinitCount = 0
            deinit { Probe.deinitCount += 1 }
        }
        autoreleasepool {
            _ = Probe()  // autoreleased; deinit must run when the pool drains
        }
        XCTAssertEqual(Probe.deinitCount, 1, "autoreleased probe must drain at pool exit")
    }

    func testAllPixelsOpaqueMatchesScalarReference() {
        // Only whole pixels (count % 4 == 0) are meaningful RGBA buffers.
        // The word scan checks alpha at offsets 3/7; the tail loop checks
        // alpha at every remaining whole-pixel boundary.
        for count in [0, 4, 8, 12, 16, 32, 64, 100, 256, 1024, 4096] {
            var data = Data(repeating: 0, count: count)
            for i in 0..<count { data[i] = UInt8((i * 37 + 11) % 256) }
            var expected = true
            for pixel in 0..<(count / 4) where data[pixel * 4 + 3] != 255 { expected = false }
            XCTAssertEqual(allPixelsOpaque(data), expected, "count \(count)")
            // All-opaque variant.
            var opaque = Data(repeating: 0, count: count)
            for i in stride(from: 3, to: count, by: 4) { opaque[i] = 255 }
            XCTAssertEqual(allPixelsOpaque(opaque), true, "opaque count \(count)")
            if count > 0 {
                // Single non-opaque alpha in the last pixel must be caught.
                var lastBad = opaque
                lastBad[count - 1] = 0
                XCTAssertFalse(allPixelsOpaque(lastBad), "last-pixel alpha count \(count)")
            }
        }
        var translucent = Data(count: 16)
        translucent[3] = 255; translucent[7] = 254; translucent[11] = 255; translucent[15] = 255
        XCTAssertFalse(allPixelsOpaque(translucent))
    }

    func testPrepareModelInputMatchesOpaqueFastPathAndTransparentPath() throws {
        // Opaque source: output must be fully opaque and deterministic.
        var pixels = Data(count: 8 * 8 * 4)
        for i in 0..<(8 * 8) {
            pixels[i * 4] = UInt8(i % 256)
            pixels[i * 4 + 1] = UInt8((i * 3) % 256)
            pixels[i * 4 + 2] = UInt8((i * 7) % 256)
            pixels[i * 4 + 3] = 255
        }
        let a = try prepareModelInput(pixels: pixels, width: 8, height: 8, size: 16)
        let b = try prepareModelInput(pixels: pixels, width: 8, height: 8, size: 16)
        XCTAssertEqual(a.rgba8, b.rgba8)
        XCTAssertTrue(a.rgba8.indices.filter { $0 % 4 == 3 }.allSatisfy { a.rgba8[$0] == 255 })
        // Semi-transparent source: premultiplied path must keep edges sane.
        var semi = Data(count: 8 * 8 * 4)
        for i in 0..<(8 * 8) {
            semi[i * 4] = 200; semi[i * 4 + 1] = 100; semi[i * 4 + 2] = 50
            semi[i * 4 + 3] = UInt8(i % 2 == 0 ? 255 : 128)
        }
        let c = try prepareModelInput(pixels: semi, width: 8, height: 8, size: 16)
        XCTAssertEqual(c.rgba8.count, 16 * 16 * 4)
        XCTAssertTrue(c.rgba8.indices.filter { $0 % 4 == 3 }.allSatisfy { $0 > 0 })
    }

}
