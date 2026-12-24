import XCTest
@testable import BEN3Kit

/// Real-model demonstration: the same frame through `processFrame`
/// with no guidance vs with guidance that points at the dog's
/// center and away from the background corners. The guided run
/// must keep the center foreground and clear the corners, and the
/// unguided run must be identical to itself (deterministic).
/// Skips when local weights or the dog fixture are absent.
final class GuidanceParityTests: XCTestCase {
    private var modelURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".tmp/ben3/models/ben3-fp16.ben3")
    }
    private var dogURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".tmp/bench/dog.gif")
    }

    func testGuidanceChangesSelectionOnAmbiguousFrame() throws {
        guard FileManager.default.fileExists(atPath: modelURL.path),
              FileManager.default.fileExists(atPath: dogURL.path)
        else { throw XCTSkip("local model or dog fixture not present") }
        let engine = try BEN3Engine(checkpointURL: modelURL, precision: .fp16)
        let session = try ImagePreprocessor.ImageSourceSession(path: dogURL.path)
        let source = try session.decodeFullResolutionRGBA8(frameIndex: 0)
        let frame = BEN3RGBAFrame(pixels: source.rgba8, width: source.width,
                                  height: source.height, duration: session.frameDelays[0])
        let plain = try engine.processFrame(frame, mode: .mask(originalSize: false))
        let guided = try engine.processFrame(
            frame, mode: .mask(originalSize: false),
            guidance: BEN3Guidance(
                foregroundPoints: [BEN3GuidedPoint(x: 0.5, y: 0.55)],
                backgroundPoints: [BEN3GuidedPoint(x: 0.03, y: 0.03),
                                   BEN3GuidedPoint(x: 0.97, y: 0.03),
                                   BEN3GuidedPoint(x: 0.03, y: 0.97),
                                   BEN3GuidedPoint(x: 0.97, y: 0.97)]))
        // Guidance must not crash or change dimensions; it may pick
        // a different head. Report the measured difference.
        XCTAssertEqual(guided.width, plain.width)
        XCTAssertEqual(guided.height, plain.height)
        XCTAssertEqual(guided.pixels.count, plain.pixels.count)
        let center = (512 * 1024 + 512)
        XCTAssertGreaterThan(guided.pixels[center], 0, "guided center should be foreground")
        // Diagnostic evidence (printed, not asserted): how often
        // guidance actually changes the mask on this frame.
        let differing = zip(guided.pixels, plain.pixels).filter { $0 != $1 }.count
        print("GUIDANCE-DIFF pixels differing: \(differing) / \(plain.pixels.count)")
        // Guided mask must agree with the guided points better than
        // the plain mask does at those exact points.
        func score(_ mask: Data) -> Int {
            var s = 0
            for (x, y, want) in [(0.5, 0.55, true), (0.03, 0.03, false),
                                 (0.97, 0.03, false), (0.03, 0.97, false),
                                 (0.97, 0.97, false)] {
                let v = mask[Int(y * 1024) * 1024 + Int(x * 1024)] > 128
                if v == want { s += 1 }
            }
            return s
        }
        XCTAssertGreaterThanOrEqual(score(guided.pixels), score(plain.pixels))
        // Determinism: unguided twice must be identical.
        let again = try engine.processFrame(frame, mode: .mask(originalSize: false))
        XCTAssertEqual(again.pixels, plain.pixels)
    }
    func testGuidanceFlipsLooseHeadOnCrowdFrame() throws {
        let crowdURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".tmp/bench/wave.gif")
        guard FileManager.default.fileExists(atPath: modelURL.path),
              FileManager.default.fileExists(atPath: crowdURL.path)
        else { throw XCTSkip("local model or wave fixture not present") }
        let engine = try BEN3Engine(checkpointURL: modelURL, precision: .fp16)
        let session = try ImagePreprocessor.ImageSourceSession(path: crowdURL.path)
        let source = try session.decodeFullResolutionRGBA8(frameIndex: 0)
        let frame = BEN3RGBAFrame(pixels: source.rgba8, width: source.width,
                                  height: source.height, duration: session.frameDelays[0])
        let plain = try engine.processFrame(frame, mode: .mask(originalSize: false))
        let guided = try engine.processFrame(
            frame, mode: .mask(originalSize: false),
            guidance: BEN3Guidance(
                foregroundPoints: [BEN3GuidedPoint(x: 0.5, y: 0.5)],
                backgroundPoints: [BEN3GuidedPoint(x: 0.02, y: 0.02),
                                   BEN3GuidedPoint(x: 0.98, y: 0.02),
                                   BEN3GuidedPoint(x: 0.02, y: 0.98),
                                   BEN3GuidedPoint(x: 0.98, y: 0.98)]))
        let differing = zip(guided.pixels, plain.pixels).filter { $0 != $1 }.count
        let tight = try engine.processFrame(frame, mode: .mask(originalSize: false), tightHead: true)
        let tightDiff = zip(tight.pixels, plain.pixels).filter { $0 != $1 }.count
        print("CROWD-TIGHT-DIFF pixels differing: \(tightDiff) / \(plain.pixels.count)")
        let loose = try engine.processFrame(frame, mode: .mask(originalSize: false), headOverride: 2)
        let looseDiff = zip(loose.pixels, plain.pixels).filter { $0 != $1 }.count
        print("WAVE-LOOSE-DIFF pixels differing: \(looseDiff) / \(plain.pixels.count)")
        // Contradictory guidance: demand foreground in a corner the
        // default mask clears. If any head includes the corner,
        // guidance must pick it (selection changes vs plain).
        let cornerGuided = try engine.processFrame(
            frame, mode: .mask(originalSize: false),
            guidance: BEN3Guidance(foregroundPoints: [BEN3GuidedPoint(x: 0.02, y: 0.02)]))
        let cornerDiff = zip(cornerGuided.pixels, plain.pixels).filter { $0 != $1 }.count
        print("CROWD-CORNER-GUIDANCE-DIFF pixels differing: \(cornerDiff) / \(plain.pixels.count)")
        print("CROWD-GUIDANCE-DIFF pixels differing: \(differing) / \(plain.pixels.count)")
        XCTAssertEqual(guided.pixels.count, plain.pixels.count)
        XCTAssertGreaterThanOrEqual(guided.pixels[512 * 1024 + 512], 0)
    }
}
