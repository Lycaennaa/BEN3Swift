import XCTest
@testable import BEN3Kit

/// Regression test for the prepared-conv cache: a warmed engine
/// must produce byte-identical masks as a fresh engine when the
/// input changes, and the cache opt-out must not change numbers.
/// Skips when the local model or kitten fixture is absent.
final class CacheParityTests: XCTestCase {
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

    private func frame(_ engine: BEN3Engine, index: Int) throws -> BEN3RGBAFrame {
        let session = try ImagePreprocessor.ImageSourceSession(path: kittenURL.path)
        let source = try session.decodeFullResolutionRGBA8(frameIndex: index)
        return BEN3RGBAFrame(pixels: source.rgba8, width: source.width,
                             height: source.height, duration: session.frameDelays[index])
    }

    func testWarmedEngineMatchesFreshEngineAcrossFrames() throws {
        guard FileManager.default.fileExists(atPath: modelURL.path),
              FileManager.default.fileExists(atPath: kittenURL.path)
        else { throw XCTSkip("local model or kitten fixture not present") }
        let engine = try BEN3Engine(checkpointURL: modelURL, precision: .fp16)
        let first = try engine.processFrame(frame(engine, index: 0), mode: .mask(originalSize: false))
        let second = try engine.processFrame(frame(engine, index: 1), mode: .mask(originalSize: false))
        XCTAssertNotEqual(first.pixels, second.pixels, "different frames must give different masks")
        // Fresh engine, frame 1 only: must match the warmed engine's frame-1 mask.
        let fresh = try BEN3Engine(checkpointURL: modelURL, precision: .fp16)
        let freshSecond = try fresh.processFrame(frame(fresh, index: 1), mode: .mask(originalSize: false))
        XCTAssertEqual(freshSecond.pixels, second.pixels,
                       "warmed cache must not alias frame 0 state into frame 1")
        // After purging, frame 0 must still match the first run.
        engine.purgeTransientCaches()
        let afterPurge = try engine.processFrame(frame(engine, index: 0), mode: .mask(originalSize: false))
        XCTAssertEqual(afterPurge.pixels, first.pixels, "purge must not change numeric output")
    }

    func testCacheOptOutMatchesCachedEngine() throws {
        guard FileManager.default.fileExists(atPath: modelURL.path),
              FileManager.default.fileExists(atPath: kittenURL.path)
        else { throw XCTSkip("local model or kitten fixture not present") }
        let cached = try BEN3Engine(checkpointURL: modelURL, precision: .fp16)
        let uncached = try BEN3Engine(checkpointURL: modelURL, precision: .fp16, convCacheEnabled: false)
        let frame = try frame(cached, index: 0)
        let a = try cached.processFrame(frame, mode: .mask(originalSize: false))
        let b = try uncached.processFrame(frame, mode: .mask(originalSize: false))
        XCTAssertEqual(a.pixels, b.pixels, "cache opt-out must not change numeric output")
    }
}
