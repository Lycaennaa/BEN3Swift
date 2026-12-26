import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import BEN3Kit

final class ImageAndAnimationOutputTests: BEN3TestCase {
    func testImagePreprocessorNormalizesExactRGBAndEncodesHeader() throws {
        let imgURL = tempDir.appendingPathComponent("quadrants.png")
        let tl: (UInt8, UInt8, UInt8) = (0, 128, 255)
        let tr: (UInt8, UInt8, UInt8) = (51, 204, 102)
        let bl: (UInt8, UInt8, UInt8) = (255, 0, 64)
        let br: (UInt8, UInt8, UInt8) = (17, 85, 221)
        try TestImageFixtures.writeQuadrantRGBPNG(to: imgURL, size: 16, tl: tl, tr: tr, bl: bl, br: br)

        let prepared = try ImagePreprocessor.prepare(path: imgURL.path, frameIndex: 0, size: 16)
        XCTAssertEqual(prepared.size, 16)
        XCTAssertEqual(prepared.chwFloat32.count, 3 * 16 * 16)

        func assertPixel(x: Int, y: Int, rgb: (UInt8, UInt8, UInt8)) {
            let idx = y * 16 + x
            let expectedR = (Float(rgb.0) / 255.0 - BEN3ModelSpec.imageMean[0]) / BEN3ModelSpec.imageStandardDeviation[0]
            let expectedG = (Float(rgb.1) / 255.0 - BEN3ModelSpec.imageMean[1]) / BEN3ModelSpec.imageStandardDeviation[1]
            let expectedB = (Float(rgb.2) / 255.0 - BEN3ModelSpec.imageMean[2]) / BEN3ModelSpec.imageStandardDeviation[2]
            XCTAssertEqual(prepared.chwFloat32[idx], expectedR, accuracy: 1e-5, "R(\(x),\(y))")
            XCTAssertEqual(prepared.chwFloat32[256 + idx], expectedG, accuracy: 1e-5, "G(\(x),\(y))")
            XCTAssertEqual(prepared.chwFloat32[512 + idx], expectedB, accuracy: 1e-5, "B(\(x),\(y))")
        }
        assertPixel(x: 1, y: 1, rgb: tl)
        assertPixel(x: 14, y: 1, rgb: tr)
        assertPixel(x: 1, y: 14, rgb: bl)
        assertPixel(x: 14, y: 14, rgb: br)

        let rgba8 = try ImagePreprocessor.prepareRGBA8(path: imgURL.path, frameIndex: 0, size: 16)
        XCTAssertEqual(rgba8.size, 16)
        XCTAssertEqual(rgba8.rgba8.count, 16 * 16 * 4)
        for idx in 0..<(16 * 16) {
            let r = (Float(rgba8.rgba8[idx * 4]) / 255.0 - BEN3ModelSpec.imageMean[0]) / BEN3ModelSpec.imageStandardDeviation[0]
            let g = (Float(rgba8.rgba8[idx * 4 + 1]) / 255.0 - BEN3ModelSpec.imageMean[1]) / BEN3ModelSpec.imageStandardDeviation[1]
            let b = (Float(rgba8.rgba8[idx * 4 + 2]) / 255.0 - BEN3ModelSpec.imageMean[2]) / BEN3ModelSpec.imageStandardDeviation[2]
            XCTAssertEqual(r, prepared.chwFloat32[idx], accuracy: 1e-6)
            XCTAssertEqual(g, prepared.chwFloat32[256 + idx], accuracy: 1e-6)
            XCTAssertEqual(b, prepared.chwFloat32[512 + idx], accuracy: 1e-6)
        }

        let encoded = prepared.encoded()
        XCTAssertEqual(encoded.prefix(8), Data("BEN3F32\0".utf8))
        XCTAssertEqual(encoded.count, 8 + 16 + 3 * 16 * 16 * 4)

        let session = try ImagePreprocessor.ImageSourceSession(path: imgURL.path)
        XCTAssertThrowsError(try session.prepare(frameIndex: 1, size: 16))
        XCTAssertThrowsError(try session.prepareRGBA8(frameIndex: 1, size: 16))
    }

    func testMaskPNGAndGIFWritersRoundTripExactPixelsAndDelays() throws {
        let size = 16
        let pixels = Data((0..<(size * size)).map { UInt8($0 & 0xff) })
        let pngURL = tempDir.appendingPathComponent("mask.png")
        try MaskPNGWriter.write(maskBytes: pixels, size: size, to: pngURL)

        let pngSrc = try XCTUnwrap(CGImageSourceCreateWithURL(pngURL as CFURL, nil))
        let cgImg = try XCTUnwrap(CGImageSourceCreateImageAtIndex(pngSrc, 0, nil))
        XCTAssertEqual(cgImg.width, size)
        XCTAssertEqual(cgImg.height, size)
        var readBack = [UInt8](repeating: 0, count: size * size)
        let ctx = try XCTUnwrap(CGContext(
            data: &readBack, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size,
            space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0
        ))
        ctx.draw(cgImg, in: CGRect(x: 0, y: 0, width: size, height: size))
        XCTAssertEqual(Data(readBack), pixels)

        XCTAssertThrowsError(try MaskPNGWriter.write(maskBytes: Data([0, 1]), size: size, to: pngURL))

        let gifSize = 64
        var rngState: UInt64 = 0x9E37_79B9_7F4A_7C15
        let noisyFrame = Data((0..<(gifSize * gifSize)).map { _ -> UInt8 in
            rngState ^= rngState >> 12
            rngState ^= rngState << 25
            rngState ^= rngState >> 27
            return UInt8((rngState &* 0x2545_F491_4F6C_DD1D) >> 56)
        })
        let gradientFrame = Data((0..<(gifSize * gifSize)).map { UInt8(($0 * 255) / (gifSize * gifSize - 1)) })
        let solidFrame = Data(repeating: 173, count: gifSize * gifSize)
        let expectedFrames = [noisyFrame, gradientFrame, solidFrame]
        let expectedDelays = [0.05, 0.12, 0.30]

        let gifURL = tempDir.appendingPathComponent("mask.gif")
        let gifWriter = try MaskGIFWriter(url: gifURL, expectedFrameCount: expectedFrames.count)
        for (frame, delay) in zip(expectedFrames, expectedDelays) {
            try gifWriter.addFrame(maskBytes: frame, size: gifSize, duration: delay)
        }
        try gifWriter.finish()

        let delays = try ImagePreprocessor.frameDelays(path: gifURL.path)
        XCTAssertEqual(delays.count, expectedFrames.count)
        for (got, exp) in zip(delays, expectedDelays) {
            XCTAssertEqual(got, exp, accuracy: 0.015)
        }

        let gifSrc = try XCTUnwrap(CGImageSourceCreateWithURL(gifURL as CFURL, nil))
        XCTAssertEqual(CGImageSourceGetCount(gifSrc), expectedFrames.count)
        for (idx, expected) in expectedFrames.enumerated() {
            let frameImg = try XCTUnwrap(CGImageSourceCreateImageAtIndex(gifSrc, idx, nil))
            XCTAssertEqual(frameImg.width, gifSize)
            XCTAssertEqual(frameImg.height, gifSize)
            var decoded = [UInt8](repeating: 0, count: gifSize * gifSize)
            let frameCtx = try XCTUnwrap(CGContext(
                data: &decoded, width: gifSize, height: gifSize, bitsPerComponent: 8, bytesPerRow: gifSize,
                space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0
            ))
            frameCtx.draw(frameImg, in: CGRect(x: 0, y: 0, width: gifSize, height: gifSize))
            XCTAssertEqual(Data(decoded), expected, "GIF frame \(idx) did not round-trip losslessly")
        }

        let tinyURL = tempDir.appendingPathComponent("tiny.gif")
        let tinyWriter = try MaskGIFWriter(url: tinyURL, expectedFrameCount: 1)
        try tinyWriter.addFrame(maskBytes: Data([42]), size: 1, duration: 0.1)
        try tinyWriter.finish()
        let tinySrc = try XCTUnwrap(CGImageSourceCreateWithURL(tinyURL as CFURL, nil))
        let tinyImg = try XCTUnwrap(CGImageSourceCreateImageAtIndex(tinySrc, 0, nil))
        var tinyOut: UInt8 = 0
        let tinyCtx = try XCTUnwrap(CGContext(
            data: &tinyOut, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 1,
            space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0
        ))
        tinyCtx.draw(tinyImg, in: CGRect(x: 0, y: 0, width: 1, height: 1))
        XCTAssertEqual(tinyOut, 42)

        let mismatchURL = tempDir.appendingPathComponent("mismatch.gif")
        let mismatchWriter = try MaskGIFWriter(url: mismatchURL, expectedFrameCount: 2)
        try mismatchWriter.addFrame(maskBytes: Data(repeating: 0, count: 16), size: 4, duration: 0.1)
        XCTAssertThrowsError(try mismatchWriter.addFrame(maskBytes: Data(repeating: 0, count: 64), size: 8, duration: 0.1))
    }

    func testRGBColorParsingAndInvalidRejection() {
        XCTAssertEqual(BEN3RGBColor.parse("#FF8040"), BEN3RGBColor(r: 255, g: 128, b: 64))
        XCTAssertEqual(BEN3RGBColor.parse("0a1b2c"), BEN3RGBColor(r: 10, g: 27, b: 44))
        XCTAssertEqual(BEN3RGBColor.parse("#f0a"), BEN3RGBColor(r: 255, g: 0, b: 170))
        XCTAssertEqual(BEN3RGBColor.parse("  White "), BEN3RGBColor(r: 255, g: 255, b: 255))
        XCTAssertEqual(BEN3RGBColor.parse("green"), BEN3RGBColor(r: 0, g: 255, b: 0))
        XCTAssertNil(BEN3RGBColor.parse(""))
        XCTAssertNil(BEN3RGBColor.parse("#12"))
        XCTAssertNil(BEN3RGBColor.parse("#zzzzzz"))
        XCTAssertNil(BEN3RGBColor.parse("#1234567"))
    }

    func testImageCompositorResizeDecontaminateAndStillFormats() throws {
        let srcMask = Data((0..<(16 * 16)).map { UInt8(($0 % 16) * 17) })
        let resized = try ImageCompositor.resizeMask(srcMask, fromWidth: 16, fromHeight: 16, toWidth: 32, toHeight: 12)
        XCTAssertEqual(resized.count, 32 * 12)
        XCTAssertLessThan(resized[6 * 32 + 1], 40)
        XCTAssertGreaterThan(resized[6 * 32 + 30], 215)

        let nonSqPNG = tempDir.appendingPathComponent("nonsq.png")
        try MaskPNGWriter.write(maskBytes: resized, width: 32, height: 12, to: nonSqPNG)
        let nonSqSrc = try XCTUnwrap(CGImageSourceCreateWithURL(nonSqPNG as CFURL, nil))
        let nonSqImg = try XCTUnwrap(CGImageSourceCreateImageAtIndex(nonSqSrc, 0, nil))
        XCTAssertEqual(nonSqImg.width, 32)
        XCTAssertEqual(nonSqImg.height, 12)

        let nonSqGIF = tempDir.appendingPathComponent("nonsq.gif")
        let nonSqGIFWriter = try MaskGIFWriter(url: nonSqGIF, expectedFrameCount: 1)
        try nonSqGIFWriter.addFrame(maskBytes: resized, width: 32, height: 12, duration: 0.1)
        try nonSqGIFWriter.finish()
        let nonSqGIFSrc = try XCTUnwrap(CGImageSourceCreateWithURL(nonSqGIF as CFURL, nil))
        let nonSqGIFImg = try XCTUnwrap(CGImageSourceCreateImageAtIndex(nonSqGIFSrc, 0, nil))
        XCTAssertEqual(nonSqGIFImg.width, 32)
        XCTAssertEqual(nonSqGIFImg.height, 12)

        let w = 24, h = 16
        var srcRGBA = [UInt8](repeating: 0, count: w * h * 4)
        var mask = [UInt8](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let i = y * w + x
                let o = i * 4
                if x < 10 {
                    srcRGBA[o] = 240; srcRGBA[o + 1] = 20; srcRGBA[o + 2] = 10; srcRGBA[o + 3] = 255
                    mask[i] = 255
                } else if x == 10 {
                    srcRGBA[o] = 120; srcRGBA[o + 1] = 10; srcRGBA[o + 2] = 5; srcRGBA[o + 3] = 255
                    mask[i] = 128
                } else {
                    srcRGBA[o] = 15; srcRGBA[o + 1] = 25; srcRGBA[o + 2] = 35; srcRGBA[o + 3] = 255
                    mask[i] = 0
                }
            }
        }

        let cutoutRGBA = try ImageCompositor.compositeCutout(
            sourceRGBA8: Data(srcRGBA), mask: Data(mask), width: w, height: h,
            background: nil, decontaminate: true
        )
        let interiorOff = (8 * w + 4) * 4
        XCTAssertEqual(cutoutRGBA[interiorOff], 240)
        XCTAssertEqual(cutoutRGBA[interiorOff + 1], 20)
        XCTAssertEqual(cutoutRGBA[interiorOff + 2], 10)
        XCTAssertEqual(cutoutRGBA[interiorOff + 3], 255)
        let edgeOff = (8 * w + 10) * 4
        XCTAssertGreaterThan(cutoutRGBA[edgeOff], 160)
        XCTAssertEqual(cutoutRGBA[edgeOff + 3], 128)
        let bgOff = (8 * w + 20) * 4
        XCTAssertEqual(Array(cutoutRGBA[bgOff..<(bgOff + 4)]), [0, 0, 0, 0])

        let rgbaPNG = tempDir.appendingPathComponent("cutout.png")
        try ImageCompositor.writeStillImage(rgba8: cutoutRGBA, width: w, height: h, hasAlpha: true, to: rgbaPNG)
        let pngSrc = try XCTUnwrap(CGImageSourceCreateWithURL(rgbaPNG as CFURL, nil))
        let pngImg = try XCTUnwrap(CGImageSourceCreateImageAtIndex(pngSrc, 0, nil))
        XCTAssertEqual(pngImg.width, w)
        XCTAssertEqual(pngImg.height, h)
        XCTAssertNotEqual(pngImg.alphaInfo, .none)
        XCTAssertNotEqual(pngImg.alphaInfo, .noneSkipLast)

        let badJPG = tempDir.appendingPathComponent("bad.jpg")
        XCTAssertThrowsError(try ImageCompositor.writeStillImage(rgba8: cutoutRGBA, width: w, height: h, hasAlpha: true, to: badJPG))

        let solidCutout = try ImageCompositor.compositeCutout(
            sourceRGBA8: Data(srcRGBA), mask: Data(mask), width: w, height: h,
            background: BEN3RGBColor(r: 0, g: 255, b: 0), decontaminate: false
        )
        XCTAssertEqual(Array(solidCutout[bgOff..<(bgOff + 4)]), [0, 255, 0, 255])
        XCTAssertEqual(Array(solidCutout[interiorOff..<(interiorOff + 4)]), [240, 20, 10, 255])
        let okJPG = tempDir.appendingPathComponent("solid.jpg")
        try ImageCompositor.writeStillImage(rgba8: solidCutout, width: w, height: h, hasAlpha: false, to: okJPG)
        let jpgSrc = try XCTUnwrap(CGImageSourceCreateWithURL(okJPG as CFURL, nil))
        let jpgImg = try XCTUnwrap(CGImageSourceCreateImageAtIndex(jpgSrc, 0, nil))
        XCTAssertEqual(jpgImg.width, w)
        XCTAssertEqual(jpgImg.height, h)
    }

    func testStreamingAPNGWriterRoundTripsLosslessRGBAAndDelays() throws {
        let w = 24, h = 16
        let delays = [0.06, 0.14, 0.25]
        let frames: [Data] = (0..<3).map { f in
            var bytes = [UInt8](repeating: 0, count: w * h * 4)
            for y in 0..<h {
                for x in 0..<w {
                    let o = (y * w + x) * 4
                    let alpha: UInt8 = (x < 6) ? 0 : (x < 12 ? 128 : 255)
                    bytes[o] = (alpha == 0) ? 0 : UInt8((x * 10 + f * 40) & 0xFF)
                    bytes[o + 1] = (alpha == 0) ? 0 : UInt8((y * 15 + f * 30) & 0xFF)
                    bytes[o + 2] = (alpha == 0) ? 0 : UInt8(((x + y) * 7 + f * 50) & 0xFF)
                    bytes[o + 3] = alpha
                }
            }
            return Data(bytes)
        }

        let apngURL = tempDir.appendingPathComponent("cutout.apng")
        let writer = try StreamingAPNGWriter(url: apngURL, layout: .rgba8)
        for (frame, delay) in zip(frames, delays) {
            try writer.addFrame(pixels: frame, width: w, height: h, duration: delay)
        }
        try writer.finish()

        let readDelays = try ImagePreprocessor.frameDelays(path: apngURL.path)
        XCTAssertEqual(readDelays.count, 3)
        for (got, exp) in zip(readDelays, delays) {
            XCTAssertEqual(got, exp, accuracy: 0.005)
        }

        let src = try XCTUnwrap(CGImageSourceCreateWithURL(apngURL as CFURL, nil))
        XCTAssertEqual(CGImageSourceGetCount(src), 3)
        for idx in 0..<3 {
            let img = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, idx, nil))
            XCTAssertEqual(img.width, w)
            XCTAssertEqual(img.height, h)
            let rawData = try XCTUnwrap(img.dataProvider?.data as Data?)
            XCTAssertEqual(rawData, frames[idx], "APNG frame \(idx) did not round-trip losslessly")
        }

        let badAPNG = tempDir.appendingPathComponent("bad.apng")
        let badWriter = try StreamingAPNGWriter(url: badAPNG, layout: .grayscale8)
        try badWriter.addFrame(pixels: Data(repeating: 1, count: 16), width: 4, height: 4, duration: 0.1)
        XCTAssertThrowsError(try badWriter.addFrame(pixels: Data(repeating: 1, count: 32), width: 8, height: 4, duration: 0.1))
    }

    func testStreamingColorGIFWriterPreservesTransparencyAndColors() throws {
        let w = 24, h = 16
        let makeFrame: (Int, UInt8, UInt8, UInt8) -> Data = { fgStartX, r, g, b in
            var bytes = [UInt8](repeating: 0, count: w * h * 4)
            for y in 0..<h {
                for x in 0..<w {
                    let o = (y * w + x) * 4
                    if x >= fgStartX && x < fgStartX + 8 {
                        bytes[o] = r; bytes[o + 1] = g; bytes[o + 2] = b; bytes[o + 3] = 255
                    }
                }
            }
            return Data(bytes)
        }

        let gifURL = tempDir.appendingPathComponent("cutout.gif")
        let writer = try StreamingColorGIFWriter(url: gifURL, expectedFrameCount: 2, hasAlpha: true)
        try writer.addFrame(rgba8: makeFrame(2, 220, 40, 30), width: w, height: h, duration: 0.10)
        try writer.addFrame(rgba8: makeFrame(14, 30, 80, 230), width: w, height: h, duration: 0.20)
        try writer.finish()

        let delays = try ImagePreprocessor.frameDelays(path: gifURL.path)
        XCTAssertEqual(delays.count, 2)
        XCTAssertEqual(delays[0], 0.10, accuracy: 0.02)
        XCTAssertEqual(delays[1], 0.20, accuracy: 0.02)

        let src = try XCTUnwrap(CGImageSourceCreateWithURL(gifURL as CFURL, nil))
        let f0 = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        let f1 = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 1, nil))
        func samplePremulRGBA(_ img: CGImage, x: Int, y: Int) throws -> [UInt8] {
            var buf = [UInt8](repeating: 0, count: w * h * 4)
            let ctx = try XCTUnwrap(CGContext(
                data: &buf, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
            ))
            ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
            let o = ((h - 1 - y) * w + x) * 4
            return Array(buf[o..<(o + 4)])
        }
        let p0Fg = try samplePremulRGBA(f0, x: 5, y: 8)
        XCTAssertEqual(p0Fg[3], 255)
        XCTAssertGreaterThan(p0Fg[0], 200)
        XCTAssertLessThan(p0Fg[2], 50)
        XCTAssertEqual(try samplePremulRGBA(f0, x: 20, y: 8)[3], 0)
        let p1Fg = try samplePremulRGBA(f1, x: 16, y: 8)
        XCTAssertEqual(p1Fg[3], 255)
        XCTAssertGreaterThan(p1Fg[2], 200)
        XCTAssertEqual(try samplePremulRGBA(f1, x: 5, y: 8)[3], 0)
    }

    func testStreamingMOVWriterCreatesValidProRes4444AlphaVideo() async throws {
        let w = 32, h = 24
        var frame = [UInt8](repeating: 0, count: w * h * 4)
        for y in 0..<h {
            for x in 0..<w where x < 16 {
                let o = (y * w + x) * 4
                frame[o] = 200; frame[o + 1] = 100; frame[o + 2] = 50; frame[o + 3] = 255
            }
        }
        let movURL = tempDir.appendingPathComponent("cutout.mov")
        let writer = try StreamingMOVWriter(url: movURL, hasAlpha: true)
        try writer.addFrame(rgba8: Data(frame), width: w, height: h, duration: 0.1)
        try writer.addFrame(rgba8: Data(frame), width: w, height: h, duration: 0.1)
        try writer.finish()

        let asset = AVURLAsset(url: movURL)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        XCTAssertEqual(tracks.count, 1)
        let track = try XCTUnwrap(tracks.first)
        let naturalSize = try await track.load(.naturalSize)
        XCTAssertEqual(Int(naturalSize.width), w)
        XCTAssertEqual(Int(naturalSize.height), h)

        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        )
        reader.add(output)
        XCTAssertTrue(reader.startReading())
        var decodedFrames = 0
        while let sample = output.copyNextSampleBuffer() {
            if decodedFrames == 0, let pb = CMSampleBufferGetImageBuffer(sample) {
                CVPixelBufferLockBaseAddress(pb, .readOnly)
                defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
                let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(pb)?.assumingMemoryBound(to: UInt8.self))
                let rowBytes = CVPixelBufferGetBytesPerRow(pb)
                let fgAlpha = base[8 * rowBytes + 4 * 4 + 3]
                let bgAlpha = base[8 * rowBytes + 24 * 4 + 3]
                XCTAssertGreaterThan(fgAlpha, 240)
                XCTAssertLessThan(bgAlpha, 15)
            }
            decodedFrames += 1
        }
        XCTAssertEqual(decodedFrames, 2)
    }

    func testImagePreprocessorRespectsEXIFOrientationForDimensionsAndFullResDecode() throws {
        let rawW = 24, rawH = 12
        var bytes = [UInt8](repeating: 0, count: rawW * rawH * 4)
        for y in 0..<rawH {
            for x in 0..<rawW {
                let o = (y * rawW + x) * 4
                bytes[o] = (x < 12) ? 255 : 0
                bytes[o + 1] = 0
                bytes[o + 2] = (x < 12) ? 0 : 255
                bytes[o + 3] = 255
            }
        }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        let cgImg = try XCTUnwrap(CGImage(
            width: rawW, height: rawH, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: rawW * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let jpgURL = tempDir.appendingPathComponent("exif6.jpg")
        let dst = try XCTUnwrap(CGImageDestinationCreateWithURL(jpgURL as CFURL, UTType.jpeg.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dst, cgImg, [kCGImagePropertyOrientation: 6] as CFDictionary)
        XCTAssertTrue(CGImageDestinationFinalize(dst))

        let session = try ImagePreprocessor.ImageSourceSession(path: jpgURL.path)
        let dims = try session.originalDimensions(frameIndex: 0)
        XCTAssertEqual(dims.width, 12)
        XCTAssertEqual(dims.height, 24)

        let full = try session.decodeFullResolutionRGBA8(frameIndex: 0)
        XCTAssertEqual(full.width, 12)
        XCTAssertEqual(full.height, 24)
        let topPixelOff = (2 * 12 + 6) * 4
        let botPixelOff = (20 * 12 + 6) * 4
        XCTAssertGreaterThan(full.rgba8[topPixelOff], 200)
        XCTAssertGreaterThan(full.rgba8[botPixelOff + 2], 200)
    }

    func testFrameOutputWriterUnifiesStillAndAnimatedPreparationAndValidatesContainers() throws {
        let srcURL = tempDir.appendingPathComponent("src.png")
        try TestImageFixtures.writeQuadrantRGBPNG(
            to: srcURL, size: 16,
            tl: (240, 20, 10), tr: (20, 240, 10),
            bl: (10, 20, 240), br: (240, 240, 10)
        )
        let session = try ImagePreprocessor.ImageSourceSession(path: srcURL.path)
        var mask1024 = Data(count: BEN3ModelSpec.inputSize * BEN3ModelSpec.inputSize)
        mask1024.withUnsafeMutableBytes { raw in
            guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for y in 0..<BEN3ModelSpec.inputSize {
                for x in 0..<BEN3ModelSpec.inputSize {
                    ptr[y * BEN3ModelSpec.inputSize + x] = (x < BEN3ModelSpec.inputSize / 2) ? 255 : 0
                }
            }
        }

        // Original-size mask routed through FrameOutputWriter for both still PNG and APNG produces matching 16x16 outputs.
        let stillMaskURL = tempDir.appendingPathComponent("still-mask.png")
        let stillWriter = try FrameOutputWriter(outputURL: stillMaskURL, frameCount: 1, mode: .mask(originalSize: true))
        let stillDims = try stillWriter.appendFrame(mask1024: mask1024, session: session, frameIndex: 0, duration: 0.1)
        try stillWriter.finish()
        XCTAssertEqual(stillDims.width, 16)
        XCTAssertEqual(stillDims.height, 16)

        let apngCutoutURL = tempDir.appendingPathComponent("single-cutout.apng")
        let apngWriter = try FrameOutputWriter(outputURL: apngCutoutURL, frameCount: 1, mode: .cutout(background: nil, decontaminate: false))
        let apngDims = try apngWriter.appendFrame(mask1024: mask1024, session: session, frameIndex: 0, duration: 0.1)
        try apngWriter.finish()
        XCTAssertEqual(apngDims.width, 16)
        XCTAssertEqual(apngDims.height, 16)

        // Single-frame .apng is a real RGBA APNG (one animated frame, not a static PNG):
        // left half (mask 255) keeps the source color opaque, right half (mask 0) is fully transparent.
        let apngSrc = try XCTUnwrap(CGImageSourceCreateWithURL(apngCutoutURL as CFURL, nil))
        XCTAssertEqual(CGImageSourceGetCount(apngSrc), 1)
        let apngImg = try XCTUnwrap(CGImageSourceCreateImageAtIndex(apngSrc, 0, nil))
        XCTAssertNotEqual(apngImg.alphaInfo, .none)
        XCTAssertNotEqual(apngImg.alphaInfo, .noneSkipLast)
        XCTAssertEqual(apngImg.width, 16)
        XCTAssertEqual(apngImg.height, 16)
        var buf = [UInt8](repeating: 0, count: 16 * 16 * 4)
        let ctx = try XCTUnwrap(CGContext(
            data: &buf, width: 16, height: 16, bitsPerComponent: 8, bytesPerRow: 16 * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ))
        ctx.draw(apngImg, in: CGRect(x: 0, y: 0, width: 16, height: 16))
        // Row 4 is inside the top half (rows 0-7); row 8 would be the bottom half.
        let leftOff = (4 * 16 + 4) * 4
        XCTAssertEqual(buf[leftOff], 240)
        XCTAssertEqual(buf[leftOff + 1], 20)
        XCTAssertEqual(buf[leftOff + 2], 10)
        XCTAssertEqual(buf[leftOff + 3], 255)
        let rightOff = (4 * 16 + 12) * 4
        XCTAssertEqual(buf[rightOff], 0)
        XCTAssertEqual(buf[rightOff + 1], 0)
        XCTAssertEqual(buf[rightOff + 2], 0)
        XCTAssertEqual(buf[rightOff + 3], 0)

        // Container validation rejects transparent JPEG, multi-frame JPEG, and unknown extensions upfront.
        XCTAssertThrowsError(try FrameOutputWriter(
            outputURL: tempDir.appendingPathComponent("alpha.jpg"),
            frameCount: 1,
            mode: .cutout(background: nil, decontaminate: true)
        ))
        XCTAssertThrowsError(try FrameOutputWriter(
            outputURL: tempDir.appendingPathComponent("anim.jpg"),
            frameCount: 2,
            mode: .mask(originalSize: false)
        ))
        XCTAssertThrowsError(try FrameOutputWriter(
            outputURL: tempDir.appendingPathComponent("bad.webp"),
            frameCount: 1,
            mode: .mask(originalSize: false)
        ))
    }

    func testDecodeFullResolutionRGBA8PreservesStraightAlphaAndEXIFOrientation() throws {
        let w = 4, h = 2
        var px = [UInt8](repeating: 0, count: w * h * 4)
        for y in 0..<h {
            let row = y * w * 4
            // x=0: opaque red, x=1: 50% translucent red, x=2: low-alpha red, x=3: transparent with hidden RGB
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

        let straightURL = tempDir.appendingPathComponent("straight-alpha.png")
        let straightDst = try XCTUnwrap(CGImageDestinationCreateWithURL(straightURL as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(straightDst, cgImg, nil)
        XCTAssertTrue(CGImageDestinationFinalize(straightDst))

        let straightSession = try ImagePreprocessor.ImageSourceSession(path: straightURL.path)
        let decoded = try straightSession.decodeFullResolutionRGBA8(frameIndex: 0)
        XCTAssertEqual(decoded.width, w)
        XCTAssertEqual(decoded.height, h)
        XCTAssertEqual(Array(decoded.rgba8[0..<4]), [240, 20, 10, 255])
        XCTAssertEqual(Array(decoded.rgba8[4..<8]), [240, 20, 10, 128])
        XCTAssertEqual(Array(decoded.rgba8[8..<12]), [240, 20, 10, 32])
        XCTAssertEqual(decoded.rgba8[15], 0)

        // EXIF orientation 6 (90 deg CW): 4x2 becomes 2x4, keeping translucent RGB unpremultiplied.
        let rotatedURL = tempDir.appendingPathComponent("exif6-alpha.png")
        let rotatedDst = try XCTUnwrap(CGImageDestinationCreateWithURL(rotatedURL as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(rotatedDst, cgImg, [kCGImagePropertyOrientation: 6] as CFDictionary)
        XCTAssertTrue(CGImageDestinationFinalize(rotatedDst))

        let rotatedSession = try ImagePreprocessor.ImageSourceSession(path: rotatedURL.path)
        let rotated = try rotatedSession.decodeFullResolutionRGBA8(frameIndex: 0)
        XCTAssertEqual(rotated.width, 2)
        XCTAssertEqual(rotated.height, 4)
        let row0 = 0
        let row1 = 2 * 4
        let row3 = 3 * 2 * 4
        XCTAssertEqual(Array(rotated.rgba8[row0..<(row0 + 4)]), [240, 20, 10, 255])
        XCTAssertEqual(rotated.rgba8[row1 + 3], 128)
        XCTAssertGreaterThanOrEqual(rotated.rgba8[row1], 235)
        XCTAssertEqual(rotated.rgba8[row3 + 3], 0)
    }

    func testCompositeCutoutCombinesSourceAlphaWithoutResurrectionOrDoubleDarkening() throws {
        let w = 24, h = 16
        var srcRGBA = [UInt8](repeating: 0, count: w * h * 4)
        var mask = [UInt8](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let i = y * w + x
                let o = i * 4
                switch x {
                case 0..<8:
                    // Opaque foreground interior
                    srcRGBA[o] = 240; srcRGBA[o + 1] = 20; srcRGBA[o + 2] = 10; srcRGBA[o + 3] = 255
                    mask[i] = 255
                case 8:
                    // Opaque pixel on BEN3's predicted soft edge with dark spill
                    srcRGBA[o] = 120; srcRGBA[o + 1] = 10; srcRGBA[o + 2] = 5; srcRGBA[o + 3] = 255
                    mask[i] = 128
                case 9..<12:
                    // Original translucent sticker edge kept fully by BEN3 (a_pred == 255)
                    srcRGBA[o] = 240; srcRGBA[o + 1] = 20; srcRGBA[o + 2] = 10; srcRGBA[o + 3] = 128
                    mask[i] = 255
                case 12..<14:
                    // Original translucent blue detail kept fully by BEN3 (must not bleed red)
                    srcRGBA[o] = 10; srcRGBA[o + 1] = 40; srcRGBA[o + 2] = 240; srcRGBA[o + 3] = 128
                    mask[i] = 255
                case 14..<16:
                    // Original translucent coverage also softened by BEN3: (128 * 128 + 127) / 255 == 64
                    srcRGBA[o] = 240; srcRGBA[o + 1] = 20; srcRGBA[o + 2] = 10; srcRGBA[o + 3] = 128
                    mask[i] = 128
                case 16..<20:
                    // Fully transparent source pixels with hidden RGB where BEN3 falsely predicts foreground
                    srcRGBA[o] = 180; srcRGBA[o + 1] = 90; srcRGBA[o + 2] = 45; srcRGBA[o + 3] = 0
                    mask[i] = 255
                default:
                    // Opaque background removed by BEN3
                    srcRGBA[o] = 15; srcRGBA[o + 1] = 25; srcRGBA[o + 2] = 35; srcRGBA[o + 3] = 255
                    mask[i] = 0
                }
            }
        }

        let decontam = try ImageCompositor.compositeCutout(
            sourceRGBA8: Data(srcRGBA), mask: Data(mask), width: w, height: h,
            background: nil, decontaminate: true
        )
        let raw = try ImageCompositor.compositeCutout(
            sourceRGBA8: Data(srcRGBA), mask: Data(mask), width: w, height: h,
            background: nil, decontaminate: false
        )
        let px: (Data, Int) -> [UInt8] = { data, x in
            let o = (8 * w + x) * 4
            return Array(data[o..<(o + 4)])
        }

        // Opaque interior stays exact
        XCTAssertEqual(px(decontam, 4), [240, 20, 10, 255])
        // Opaque BEN3 edge still decontaminates brightly without being darkened by transparent neighbors
        XCTAssertGreaterThan(px(decontam, 8)[0], 160)
        XCTAssertEqual(px(decontam, 8)[3], 128)
        // Translucent source edge kept by BEN3 preserves exact straight RGB and soft alpha
        XCTAssertEqual(px(decontam, 10), [240, 20, 10, 128])
        XCTAssertEqual(px(raw, 10), [240, 20, 10, 128])
        // Translucent colored detail kept by BEN3 does not get overwritten by adjacent red interior
        XCTAssertEqual(px(decontam, 12), [10, 40, 240, 128])
        // Combined translucent source + translucent prediction multiplies coverage to 64 without darkening RGB
        XCTAssertEqual(px(raw, 15), [240, 20, 10, 64])
        XCTAssertEqual(px(decontam, 15)[3], 64)
        XCTAssertGreaterThanOrEqual(px(decontam, 15)[0], 180)
        // Transparent source pixels cannot be resurrected even when predicted mask is 255
        XCTAssertEqual(px(decontam, 18), [0, 0, 0, 0])
        XCTAssertEqual(px(raw, 18), [0, 0, 0, 0])
        // Opaque removed background stays transparent
        XCTAssertEqual(px(decontam, 22), [0, 0, 0, 0])

        // Solid white background composite: transparent source becomes pure white; translucent edge blends straight RGB
        let overWhite = try ImageCompositor.compositeCutout(
            sourceRGBA8: Data(srcRGBA), mask: Data(mask), width: w, height: h,
            background: .white, decontaminate: true
        )
        XCTAssertEqual(px(overWhite, 18), [255, 255, 255, 255])
        XCTAssertEqual(px(overWhite, 10), [247, 137, 132, 255])
    }

    func testAnimatedTransparentAPNGAndGIFCutoutExportPreserveCoverageAndRawMaskContract() throws {
        let w = 32, h = 16
        let delays = [0.08, 0.16]
        let makeAPNGFrame: (Bool) -> Data = { shifted in
            var bytes = [UInt8](repeating: 0, count: w * h * 4)
            for y in 0..<h {
                for x in 0..<w {
                    let o = (y * w + x) * 4
                    let sx = shifted ? (w - 1 - x) : x
                    if sx < 8 {
                        bytes[o] = 240; bytes[o + 1] = 20; bytes[o + 2] = 10; bytes[o + 3] = 255
                    } else if sx < 24 {
                        bytes[o] = 240; bytes[o + 1] = 20; bytes[o + 2] = 10; bytes[o + 3] = 128
                    } else {
                        // Transparent source pixels with non-zero RGB
                        bytes[o] = 200; bytes[o + 1] = 100; bytes[o + 2] = 50; bytes[o + 3] = 0
                    }
                }
            }
            return Data(bytes)
        }

        let inAPNG = tempDir.appendingPathComponent("input-sticker.apng")
        let inWriter = try StreamingAPNGWriter(url: inAPNG, layout: .rgba8)
        try inWriter.addFrame(pixels: makeAPNGFrame(false), width: w, height: h, duration: delays[0])
        try inWriter.addFrame(pixels: makeAPNGFrame(true), width: w, height: h, duration: delays[1])
        try inWriter.finish()

        // Predicted mask: 255 on the left half (0..<16) and 128 on the right half (16..<32).
        var mask1024 = Data(repeating: 255, count: BEN3ModelSpec.inputSize * BEN3ModelSpec.inputSize)
        mask1024.withUnsafeMutableBytes { raw in
            guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for y in 0..<BEN3ModelSpec.inputSize {
                for x in (BEN3ModelSpec.inputSize / 2)..<BEN3ModelSpec.inputSize {
                    ptr[y * BEN3ModelSpec.inputSize + x] = 128
                }
            }
        }

        let session = try ImagePreprocessor.ImageSourceSession(path: inAPNG.path)
        let outAPNG = tempDir.appendingPathComponent("output-sticker.apng")
        let writer = try FrameOutputWriter(outputURL: outAPNG, frameCount: 2, mode: .cutout(background: nil, decontaminate: true))
        for f in 0..<2 {
            let dims = try writer.appendFrame(mask1024: mask1024, session: session, frameIndex: f, duration: session.frameDelays[f])
            XCTAssertEqual(dims.width, w)
            XCTAssertEqual(dims.height, h)
        }
        try writer.finish()

        let outDelays = try ImagePreprocessor.frameDelays(path: outAPNG.path)
        XCTAssertEqual(outDelays.count, 2)
        XCTAssertEqual(outDelays[0], delays[0], accuracy: 0.005)
        XCTAssertEqual(outDelays[1], delays[1], accuracy: 0.005)

        let outSrc = try XCTUnwrap(CGImageSourceCreateWithURL(outAPNG as CFURL, nil))
        XCTAssertEqual(CGImageSourceGetCount(outSrc), 2)
        let f0Img = try XCTUnwrap(CGImageSourceCreateImageAtIndex(outSrc, 0, nil))
        let f0Raw = try XCTUnwrap(f0Img.dataProvider?.data as Data?)
        let sample: (Data, Int, Int) -> [UInt8] = { data, x, y in
            let o = (y * w + x) * 4
            return Array(data[o..<(o + 4)])
        }
        // Frame 0: x=4 opaque*255, x=10 translucent*255, x=21 translucent*128, x=28 transparent*128
        XCTAssertEqual(sample(f0Raw, 4, 8), [240, 20, 10, 255])
        XCTAssertEqual(sample(f0Raw, 10, 8), [240, 20, 10, 128])
        XCTAssertEqual(sample(f0Raw, 21, 8)[3], 64)
        XCTAssertGreaterThanOrEqual(sample(f0Raw, 21, 8)[0], 220)
        XCTAssertEqual(sample(f0Raw, 28, 8), [0, 0, 0, 0])

        // Frame 1 (horizontally mirrored): x=4 transparent*255, x=10 translucent*255, x=21 translucent*128, x=28 opaque*128
        let f1Img = try XCTUnwrap(CGImageSourceCreateImageAtIndex(outSrc, 1, nil))
        let f1Raw = try XCTUnwrap(f1Img.dataProvider?.data as Data?)
        XCTAssertEqual(sample(f1Raw, 4, 8), [0, 0, 0, 0])
        XCTAssertEqual(sample(f1Raw, 10, 8), [240, 20, 10, 128])
        XCTAssertEqual(sample(f1Raw, 21, 8)[3], 64)
        XCTAssertEqual(sample(f1Raw, 28, 8)[3], 128)
        XCTAssertGreaterThanOrEqual(sample(f1Raw, 28, 8)[0], 220)

        // Raw mask output mode remains unaffected by source alpha (preserves raw predicted mask contract).
        let outMaskURL = tempDir.appendingPathComponent("raw-mask.apng")
        let maskWriter = try FrameOutputWriter(outputURL: outMaskURL, frameCount: 2, mode: .mask(originalSize: true))
        for f in 0..<2 {
            _ = try maskWriter.appendFrame(mask1024: mask1024, session: session, frameIndex: f, duration: session.frameDelays[f])
        }
        try maskWriter.finish()
        let maskSrc = try XCTUnwrap(CGImageSourceCreateWithURL(outMaskURL as CFURL, nil))
        let maskImg = try XCTUnwrap(CGImageSourceCreateImageAtIndex(maskSrc, 1, nil))
        let maskRaw = try XCTUnwrap(maskImg.dataProvider?.data as Data?)
        XCTAssertEqual(maskRaw[8 * w + 4], 255)
        XCTAssertEqual(maskRaw[8 * w + 28], 128)

        // Transparent animated GIF -> animated APNG cutout cannot resurrect transparent GIF pixels.
        let inGIF = tempDir.appendingPathComponent("input-trans.gif")
        let gifWriter = try StreamingColorGIFWriter(url: inGIF, expectedFrameCount: 2, hasAlpha: true)
        for f in 0..<2 {
            var frame = [UInt8](repeating: 0, count: w * h * 4)
            for y in 0..<h {
                for x in 0..<w {
                    let o = (y * w + x) * 4
                    if (f == 0 && x < w / 2) || (f == 1 && x >= w / 2) {
                        frame[o] = 220; frame[o + 1] = 40; frame[o + 2] = 30; frame[o + 3] = 255
                    }
                }
            }
            try gifWriter.addFrame(rgba8: Data(frame), width: w, height: h, duration: delays[f])
        }
        try gifWriter.finish()

        let gifSession = try ImagePreprocessor.ImageSourceSession(path: inGIF.path)
        let gifOutAPNG = tempDir.appendingPathComponent("gif-cutout.apng")
        let allFGMask = Data(repeating: 255, count: BEN3ModelSpec.inputSize * BEN3ModelSpec.inputSize)
        let gifCutoutWriter = try FrameOutputWriter(outputURL: gifOutAPNG, frameCount: 2, mode: .cutout(background: nil, decontaminate: true))
        for f in 0..<2 {
            _ = try gifCutoutWriter.appendFrame(mask1024: allFGMask, session: gifSession, frameIndex: f, duration: gifSession.frameDelays[f])
        }
        try gifCutoutWriter.finish()

        let gifOutSrc = try XCTUnwrap(CGImageSourceCreateWithURL(gifOutAPNG as CFURL, nil))
        XCTAssertEqual(CGImageSourceGetCount(gifOutSrc), 2)
        let gf0 = try XCTUnwrap(CGImageSourceCreateImageAtIndex(gifOutSrc, 0, nil)?.dataProvider?.data as Data?)
        let gf1 = try XCTUnwrap(CGImageSourceCreateImageAtIndex(gifOutSrc, 1, nil)?.dataProvider?.data as Data?)
        XCTAssertEqual(sample(gf0, 6, 8)[3], 255)
        XCTAssertGreaterThan(sample(gf0, 6, 8)[0], 200)
        XCTAssertEqual(sample(gf0, 24, 8), [0, 0, 0, 0])
        XCTAssertEqual(sample(gf1, 6, 8), [0, 0, 0, 0])
        XCTAssertEqual(sample(gf1, 24, 8)[3], 255)
        XCTAssertGreaterThan(sample(gf1, 24, 8)[0], 200)
    }
}
