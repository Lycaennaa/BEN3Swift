import XCTest
@testable import BEN3Kit

final class RGBAFrameSourceTests: XCTestCase {
    private func solid(_ r: UInt8, _ g: UInt8, _ b: UInt8, _ a: UInt8, w: Int, h: Int) -> Data {
        Data(repeating: 0, count: 0) + Data((0..<(w * h)).flatMap { _ in [r, g, b, a] })
    }

    func testValidateAcceptsUniformFrames() throws {
        let frames = [
            BEN3RGBAFrame(pixels: solid(255, 0, 0, 255, w: 2, h: 2), width: 2, height: 2, duration: 0.1),
            BEN3RGBAFrame(pixels: solid(0, 0, 255, 255, w: 2, h: 2), width: 2, height: 2, duration: 0.2),
        ]
        XCTAssertNoThrow(try BEN3FrameValidation.validate(frames))
    }

    func testValidateRejectsBadFrames() throws {
        XCTAssertThrowsError(try BEN3FrameValidation.validate([]))
        let badCount = BEN3RGBAFrame(pixels: Data(count: 3), width: 2, height: 2, duration: 0.1)
        XCTAssertThrowsError(try BEN3FrameValidation.validate([badCount]))
        let zeroDuration = BEN3RGBAFrame(pixels: solid(0, 0, 0, 255, w: 2, h: 2), width: 2, height: 2, duration: 0)
        XCTAssertThrowsError(try BEN3FrameValidation.validate([zeroDuration]))
        let mixed = [
            BEN3RGBAFrame(pixels: solid(0, 0, 0, 255, w: 2, h: 2), width: 2, height: 2, duration: 0.1),
            BEN3RGBAFrame(pixels: solid(0, 0, 0, 255, w: 4, h: 1), width: 4, height: 1, duration: 0.1),
        ]
        XCTAssertThrowsError(try BEN3FrameValidation.validate(mixed))
    }

    func testModelInputStretchesRectangularSourceAcrossFullCanvas() throws {
        // 4x2 opaque red: the shared model-space prep stretches the
        // source across the whole 1024x1024 canvas (no letterbox
        // margin), so every output pixel is opaque red — including
        // the top-left corner and the bottom-right corner.
        let frame = BEN3RGBAFrame(pixels: solid(255, 0, 0, 255, w: 4, h: 2), width: 4, height: 2, duration: 0.1)
        let fitted = try prepareModelInput(pixels: frame.pixels, width: 4, height: 2)
        XCTAssertEqual(fitted.size, BEN3ModelSpec.inputSize)
        XCTAssertEqual(fitted.rgba8.count, 1024 * 1024 * 4)
        XCTAssertEqual(Array(fitted.rgba8[0..<4]), [255, 0, 0, 255])
        let last = (1024 * 1024 - 1) * 4
        XCTAssertEqual(Array(fitted.rgba8[last..<last + 4]), [255, 0, 0, 255])
    }

    func testModelInputDownscaleUsesPremultipliedAlphaWeighting() throws {
        // 2x1 [opaque red | transparent] downscaled to 1x1: the
        // transparent pixel's RGB 0 must not drag the result dark.
        var pixels = Data(count: 8)
        pixels[0] = 255; pixels[3] = 255  // opaque red
        // second pixel stays fully transparent
        let fitted = try prepareModelInput(pixels: pixels, width: 2, height: 1, size: 1)
        XCTAssertEqual(fitted.size, 1)
        XCTAssertEqual(fitted.rgba8[0], 255, "opaque red must survive the average")
        XCTAssertEqual(fitted.rgba8[3], 128, "alpha averages 255 and 0 (127.5 rounds up)")
    }

    func testModelInputTransparentSourceStaysTransparent() throws {
        let frame = BEN3RGBAFrame(pixels: solid(0, 0, 0, 0, w: 2, h: 2), width: 2, height: 2, duration: 0.1)
        let fitted = try prepareModelInput(pixels: frame.pixels, width: 2, height: 2)
        XCTAssertTrue(fitted.rgba8.allSatisfy { $0 == 0 })
    }

    func testModelInputIdentityAtModelSize() throws {
        let pixels = solid(10, 20, 30, 40, w: 1024, h: 1024)
        let fitted = try prepareModelInput(pixels: pixels, width: 1024, height: 1024)
        XCTAssertEqual(fitted.rgba8, pixels)
    }

    func testModelInputRejectsMismatchedBytes() throws {
        XCTAssertThrowsError(try prepareModelInput(pixels: Data(count: 3), width: 2, height: 2))
        XCTAssertThrowsError(try prepareModelInput(pixels: Data(count: 16), width: 0, height: 2))
        XCTAssertThrowsError(try prepareModelInput(pixels: Data(count: 16), width: 2, height: 2, size: 0))
    }

    func testValidateRejectsOverflowDimensions() {
        // width * height * 4 must be overflow-checked: huge
        // dimensions with a short buffer throw instead of trapping.
        let huge = BEN3RGBAFrame(pixels: Data(count: 4), width: Int.max / 4, height: Int.max / 4, duration: 0.1)
        XCTAssertThrowsError(try BEN3FrameValidation.validate([huge]))
        let overCap = BEN3RGBAFrame(pixels: Data(count: 4), width: 200_000, height: 200_000, duration: 0.1)
        XCTAssertThrowsError(try BEN3FrameValidation.validate([overCap]))
    }

    func testValidateRejectsNonFiniteDuration() {
        let nan = BEN3RGBAFrame(pixels: solid(0, 0, 0, 255, w: 2, h: 2), width: 2, height: 2, duration: .nan)
        XCTAssertThrowsError(try BEN3FrameValidation.validate([nan]))
        let inf = BEN3RGBAFrame(pixels: solid(0, 0, 0, 255, w: 2, h: 2), width: 2, height: 2, duration: .infinity)
        XCTAssertThrowsError(try BEN3FrameValidation.validate([inf]))
    }

    func testModelInputUpscaleInterpolatesGradient() throws {
        // 2x1 [black | white] upscaled to 4x1 must interpolate:
        // a nearest-neighbour upscale would emit only 0s and 255s.
        var pixels = Data(count: 8)
        pixels[0] = 0; pixels[3] = 255
        pixels[4] = 255; pixels[7] = 255
        let fitted = try prepareModelInput(pixels: pixels, width: 2, height: 1, size: 4)
        XCTAssertEqual(fitted.size, 4)
        let reds = (0..<4).map { Int(fitted.rgba8[$0 * 4]) }
        XCTAssertEqual(reds.first, 0)
        XCTAssertEqual(reds.last, 255)
        XCTAssertTrue(reds.dropFirst().dropLast().allSatisfy { $0 > 0 && $0 < 255 },
                      "intermediate outputs must be smooth, not block-replicated: \(reds)")
        XCTAssertTrue(zip(reds, reds.dropFirst()).allSatisfy { $0.1 >= $0.0 },
                      "upscale must be monotone: \(reds)")
        XCTAssertTrue((0..<4).allSatisfy { fitted.rgba8[$0 * 4 + 3] == 255 })
    }

    func testModelInputUpscaleKeepsTransparentEdgesClear() throws {
        // 2x1 [opaque red | fully transparent with stray RGB 255]:
        // the transparent half must stay transparent and the
        // semi-transparent edge must not leak black RGB.
        var pixels = Data(count: 8)
        pixels[0] = 255; pixels[3] = 255
        pixels[4] = 255; pixels[5] = 255; pixels[6] = 255; pixels[7] = 0
        let fitted = try prepareModelInput(pixels: pixels, width: 2, height: 1, size: 4)
        let last = 3 * 4
        XCTAssertEqual(fitted.rgba8[last + 3], 0, "far side of the transparent half stays transparent")
        let intermediates = (1..<3).map { $0 * 4 }
        for d in intermediates where fitted.rgba8[d + 3] > 0 && fitted.rgba8[d + 3] < 255 {
            XCTAssertGreaterThan(fitted.rgba8[d], fitted.rgba8[d + 3] / 2,
                                 "semi-transparent edge keeps a red tint, not black leak")
        }
    }
}
