import XCTest
@testable import BEN3Kit

/// Real-model parity: decode a GIF frame through the file path and
/// feed the identical pixels through `processFrames`. Skips when the
/// local weights are absent (CI has no model).
final class BridgeParityTests: XCTestCase {
    private var modelURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".tmp/ben3/models/ben3-fp16.ben3")
    }
    func testProcessFramesMatchesFilePathForStill() throws {
        guard FileManager.default.fileExists(atPath: modelURL.path) else {
            throw XCTSkip("local ben3-fp16.ben3 not present")
        }
        let engine = try BEN3Engine(checkpointURL: modelURL, precision: .fp16)
        let gifPath = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".tmp/bench/kitten.gif")
        guard FileManager.default.fileExists(atPath: gifPath.path) else {
            throw XCTSkip("kitten.gif fixture not present in BEN3Swift/.tmp/bench")
        }
        let session = try ImagePreprocessor.ImageSourceSession(path: gifPath.path)
        let source = try session.decodeFullResolutionRGBA8(frameIndex: 0)
        var emitted: [BEN3CompositedFrame] = []
        try engine.processFrames(
            [BEN3RGBAFrame(pixels: source.rgba8, width: source.width,
                           height: source.height, duration: session.frameDelays[0])],
            mode: .cutout(background: nil, decontaminate: true)) { emitted.append($0) }
        XCTAssertEqual(emitted.count, 1)
        XCTAssertEqual(emitted[0].width, source.width)
        XCTAssertEqual(emitted[0].height, source.height)
        XCTAssertEqual(emitted[0].duration, session.frameDelays[0], accuracy: 1e-9)
        XCTAssertEqual(emitted[0].pixels.count, source.rgba8.count)
        // The cutout is a genuine cutout (its alpha is reduced
        // everywhere the mask says background), not a pixel-exact
        // zero-byte probe: the mask's soft edge keeps alpha > 0
        // on every pixel of this frame, so assert the mask actually
        // removed background (some alpha < 128) instead of pinning
        // an incidental zero byte.
        XCTAssertTrue(emitted[0].pixels.enumerated().contains {
            $0.offset % 4 == 3 && $0.element < 128
        }, "cutout must clear background pixels")
    }

    func testFileAndInMemoryPreparationAreNumericallyIdentical() throws {
        // Numerical equivalence, no model: decode one frame through
        // ImageIO (the file path's decode), then prepare it both
        // ways — `session.prepareRGBA8` (file route) and
        // `prepareModelInput` on the same straight RGBA bytes
        // (in-memory route). The two model inputs must be
        // byte-identical, or every downstream mask diverges.
        let kittenURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".tmp/bench/kitten.gif")
        guard FileManager.default.fileExists(atPath: kittenURL.path)
        else { throw XCTSkip("kitten.gif fixture not present") }
        let session = try ImagePreprocessor.ImageSourceSession(path: kittenURL.path)
        for frameIndex in [0, 1] {
            let source = try session.decodeFullResolutionRGBA8(frameIndex: frameIndex)
            let viaFile = try session.prepareRGBA8(frameIndex: frameIndex)
            let viaMemory = try prepareModelInput(
                pixels: source.rgba8, width: source.width, height: source.height)
            XCTAssertEqual(viaFile.size, viaMemory.size)
            XCTAssertEqual(viaFile.rgba8, viaMemory.rgba8,
                           "file and in-memory preparation must agree byte-for-byte")
        }
    }

    func testAllInMemoryFlagsRunOnRealModel() throws {
        // Every in-memory flag combination through the public
        // frame API on a real clip: mask at 1024 and original
        // size, cutout with/without decontamination and a solid
        // background, temporal consistency, tight head, explicit
        // head, background cleanup, and guidance. Each run must
        // emit one frame per input with the caller's duration.
        let kittenURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".tmp/bench/kitten.gif")
        guard FileManager.default.fileExists(atPath: modelURL.path),
              FileManager.default.fileExists(atPath: kittenURL.path)
        else { throw XCTSkip("local model or kitten fixture not present") }
        let engine = try BEN3Engine(checkpointURL: modelURL, precision: .fp16)
        let session = try ImagePreprocessor.ImageSourceSession(path: kittenURL.path)
        var input: [BEN3RGBAFrame] = []
        for index in 0..<3 {
            let source = try session.decodeFullResolutionRGBA8(frameIndex: index)
            input.append(BEN3RGBAFrame(pixels: source.rgba8, width: source.width,
                                       height: source.height, duration: session.frameDelays[index]))
        }
        func run(mode: BEN3OutputMode, tightHead: Bool = false, headOverride: Int? = nil,
                 temporalConsistency: Bool = false, backgroundCleanup: Bool = false,
                 guidance: BEN3Guidance? = nil) throws -> [BEN3CompositedFrame] {
            var emitted: [BEN3CompositedFrame] = []
            try engine.processFrames(input, mode: mode, tightHead: tightHead,
                                     headOverride: headOverride,
                                     temporalConsistency: temporalConsistency,
                                     backgroundCleanup: backgroundCleanup,
                                     guidance: guidance) { emitted.append($0) }
            return emitted
        }
        for emitted in try [
            run(mode: .mask(originalSize: false)),
            run(mode: .mask(originalSize: true)),
            run(mode: .cutout(background: nil, decontaminate: true)),
            run(mode: .cutout(background: nil, decontaminate: false)),
            run(mode: .cutout(background: BEN3RGBColor(r: 255, g: 255, b: 255), decontaminate: true)),
            run(mode: .mask(originalSize: false), temporalConsistency: true),
            run(mode: .mask(originalSize: false), tightHead: true),
            run(mode: .mask(originalSize: false), headOverride: 1),
            run(mode: .cutout(background: nil, decontaminate: true), backgroundCleanup: true),
            run(mode: .mask(originalSize: false),
                guidance: BEN3Guidance(foregroundPoints: [BEN3GuidedPoint(x: 0.5, y: 0.5)])),
        ] {
            XCTAssertEqual(emitted.count, input.count)
            for (frame, source) in zip(emitted, input) {
                XCTAssertEqual(frame.duration, source.duration, accuracy: 1e-9)
            }
        }
        // Mask at 1024 stays 1024x1024; original-size mask keeps
        // the source geometry.
        let at1024 = try run(mode: .mask(originalSize: false))
        XCTAssertEqual(at1024[0].width, BEN3ModelSpec.inputSize)
        XCTAssertEqual(at1024[0].height, BEN3ModelSpec.inputSize)
        let original = try run(mode: .mask(originalSize: true))
        XCTAssertEqual(original[0].width, input[0].width)
        XCTAssertEqual(original[0].height, input[0].height)
    }
}
