import XCTest
@testable import BEN3Kit

/// Real-model guidance evidence on the kitten frame. Guidance
/// points are normalized *source* coordinates (top-left origin,
/// `y` down, before any model-space resize), and the model input
/// stretches the source across the full 1024x1024 canvas, so
/// the point maps to mask pixel `(Int(x * 1024), Int(y * 1024))`
/// with no letterbox offset. A background point on a region the
/// default head includes must flip the selection to a head that
/// clears it, with tightHead off so guidance - not the tight-head
/// override - does the work. Skips when the local model or the
/// kitten fixture is absent.
final class GuidanceKittenTests: XCTestCase {
    private var modelURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".tmp/ben3/models/ben3-fp16.ben3")
    }
    private var kittenURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".tmp/bench/kitten.gif")
    }

    func testBackgroundPointOnKittenFrameFlipsSelection() throws {
        guard FileManager.default.fileExists(atPath: modelURL.path),
              FileManager.default.fileExists(atPath: kittenURL.path)
        else { throw XCTSkip("local model or kitten fixture not present") }
        let engine = try BEN3Engine(checkpointURL: modelURL, precision: .fp16)
        let session = try ImagePreprocessor.ImageSourceSession(path: kittenURL.path)

        // Two frames: single-frame headOverride is ignored by
        // design (classifier decides), so the head comparison
        // needs an animated input, matching how the preserved
        // head masks were generated.
        func frames() throws -> [BEN3RGBAFrame] {
            var out: [BEN3RGBAFrame] = []
            for index in 0..<2 {
                let source = try session.decodeFullResolutionRGBA8(frameIndex: index)
                out.append(BEN3RGBAFrame(pixels: source.rgba8, width: source.width,
                                         height: source.height, duration: session.frameDelays[index]))
            }
            return out
        }
        func run(_ frames: [BEN3RGBAFrame], tightHead: Bool = false, headOverride: Int? = nil,
                 guidance: BEN3Guidance? = nil) throws -> [BEN3CompositedFrame] {
            var emitted: [BEN3CompositedFrame] = []
            try engine.processFrames(frames, mode: .mask(originalSize: false),
                                     tightHead: tightHead, headOverride: headOverride,
                                     guidance: guidance) { emitted.append($0) }
            return emitted
        }
        let input = try frames()
        let plain = try run(input)[0]
        let again = try run(input)[0]
        XCTAssertEqual(again.pixels, plain.pixels, "unguided run must be deterministic")

        // Source pixel (22, 157) of the 202x200 frame: normalized
        // source coords (22/202, 157/200) = (0.109, 0.785). In
        // stretched model space that is mask pixel (111, 803) —
        // the same physical point the old letterbox-based demo
        // aimed at, now expressed in the coordinate space the
        // API actually documents. The demo asserts the guided
        // mask clears the point while the plain mask includes it.
        let point = BEN3GuidedPoint(x: 22.0 / 202.0, y: 157.0 / 200.0)
        let idx = Int(point.y * 1024) * 1024 + Int(point.x * 1024)
        let tight = try run(input, headOverride: 0)[0]
        let loose = try run(input, headOverride: 1)[0]
        let head2 = try run(input, headOverride: 2)[0]
        // The point is background in at least one head; guidance
        // must pick a head that clears it.
        let clears = [tight.pixels[idx], loose.pixels[idx], head2.pixels[idx]]
            .filter { $0 <= 128 }.count
        XCTAssertGreaterThan(clears, 0,
                             "at least one head must clear the background point")
        let guided = try run(input, guidance: BEN3Guidance(backgroundPoints: [point]))[0]
        XCTAssertLessThanOrEqual(guided.pixels[idx], 128,
                             "guided mask must clear the background point")
        let differing = zip(guided.pixels, plain.pixels).filter { $0 != $1 }.count
        XCTAssertGreaterThan(differing, 0,
                             "guidance must change the mask on a head-disagreement frame")
        print("KITten-GUIDANCE-DIFF pixels differing: \(differing) / \(plain.pixels.count) "
            + "plain@point=\(plain.pixels[idx]) tight@point=\(tight.pixels[idx]) "
            + "loose@point=\(loose.pixels[idx]) head2@point=\(head2.pixels[idx]) guided@point=\(guided.pixels[idx])")
    }

    func testHeadOverridesBypassGuidance() throws {
        guard FileManager.default.fileExists(atPath: modelURL.path),
              FileManager.default.fileExists(atPath: kittenURL.path)
        else { throw XCTSkip("local model or kitten fixture not present") }
        let engine = try BEN3Engine(checkpointURL: modelURL, precision: .fp16)
        let session = try ImagePreprocessor.ImageSourceSession(path: kittenURL.path)
        var input: [BEN3RGBAFrame] = []
        for index in 0..<2 {
            let source = try session.decodeFullResolutionRGBA8(frameIndex: index)
            input.append(BEN3RGBAFrame(pixels: source.rgba8, width: source.width,
                                       height: source.height, duration: session.frameDelays[index]))
        }
        func run(tightHead: Bool = false, headOverride: Int? = nil,
                 guidance: BEN3Guidance? = nil) throws -> [BEN3CompositedFrame] {
            var emitted: [BEN3CompositedFrame] = []
            try engine.processFrames(input, mode: .mask(originalSize: false),
                                     tightHead: tightHead, headOverride: headOverride,
                                     guidance: guidance) { emitted.append($0) }
            return emitted
        }
        let tight = try run(tightHead: true)
        let guidedTight = try run(tightHead: true,
                                  guidance: BEN3Guidance(backgroundPoints: [BEN3GuidedPoint(x: 22.0 / 202.0, y: 157.0 / 200.0)]))
        XCTAssertEqual(guidedTight[0].pixels, tight[0].pixels,
                       "tight-head override must win over guidance")
        let head1 = try run(headOverride: 1)
        let guidedHead1 = try run(headOverride: 1,
                                  guidance: BEN3Guidance(backgroundPoints: [BEN3GuidedPoint(x: 22.0 / 202.0, y: 157.0 / 200.0)]))
        XCTAssertEqual(guidedHead1[0].pixels, head1[0].pixels,
                       "explicit head override must win over guidance")

    }
    /// The combination the three-branch `processFrames` got wrong:
    /// `tightHead` must win over `headOverride`, and guidance must
    /// not re-score when either is set. Byte-equal to the unguided
    /// tight-head run, and distinct from the unguided head-2 run.
    func testTightHeadWinsOverHeadOverrideAndGuidance() throws {
        guard FileManager.default.fileExists(atPath: modelURL.path),
              FileManager.default.fileExists(atPath: kittenURL.path)
        else { throw XCTSkip("local model or kitten fixture not present") }
        let engine = try BEN3Engine(checkpointURL: modelURL, precision: .fp16)
        let session = try ImagePreprocessor.ImageSourceSession(path: kittenURL.path)
        var input: [BEN3RGBAFrame] = []
        for index in 0..<2 {
            let source = try session.decodeFullResolutionRGBA8(frameIndex: index)
            input.append(BEN3RGBAFrame(pixels: source.rgba8, width: source.width,
                                       height: source.height, duration: session.frameDelays[index]))
        }
        func run(tightHead: Bool = false, headOverride: Int? = nil,
                 guidance: BEN3Guidance? = nil) throws -> [BEN3CompositedFrame] {
            var emitted: [BEN3CompositedFrame] = []
            try engine.processFrames(input, mode: .mask(originalSize: false),
                                    tightHead: tightHead, headOverride: headOverride,
                                    guidance: guidance) { emitted.append($0) }
            return emitted
        }
        let guidance = BEN3Guidance(backgroundPoints: [BEN3GuidedPoint(x: 22.0 / 202.0, y: 157.0 / 200.0)])
        let tight = try run(tightHead: true)
        let both = try run(tightHead: true, headOverride: 2, guidance: guidance)
        XCTAssertEqual(both.map(\.pixels), tight.map(\.pixels),
                       "tightHead must win over headOverride and guidance")
        let head2 = try run(headOverride: 2)
        XCTAssertNotEqual(tight[0].pixels, head2[0].pixels,
                          "fixture must distinguish head 0 from head 2")
    }
}
