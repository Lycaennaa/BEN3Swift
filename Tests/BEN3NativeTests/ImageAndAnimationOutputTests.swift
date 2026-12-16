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

    func testStreamingMOVWriterCreatesValidProRes4444AlphaVideo() throws {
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
        let tracks = asset.tracks(withMediaType: .video)
        XCTAssertEqual(tracks.count, 1)
        let track = try XCTUnwrap(tracks.first)
        XCTAssertEqual(Int(track.naturalSize.width), w)
        XCTAssertEqual(Int(track.naturalSize.height), h)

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
}
