import XCTest
@testable import BEN3Kit

final class GuidanceTests: XCTestCase {
    private func mask(filled: Bool) -> Data {
        Data(repeating: filled ? 255 : 0, count: 1024 * 1024)
    }

    /// Head 0 is a tight blob at the left edge; head 1 fills the
    /// whole frame; head 2 is empty. A foreground point at x=0.1
    /// (inside head 0 only) and a background point at x=0.9 (inside
    /// head 1 only) must select head 0 even when the classifier
    /// fallback is head 1.
    func testForegroundAndBackgroundPointsSelectHead() throws {
        var tight = Data(repeating: 0, count: 1024 * 1024)
        for y in 0..<1024 { for x in 0..<200 { tight[y * 1024 + x] = 255 } }
        let guidance = BEN3Guidance(
            foregroundPoints: [BEN3GuidedPoint(x: 0.1, y: 0.5)],
            backgroundPoints: [BEN3GuidedPoint(x: 0.9, y: 0.5)])
        let selected = try BEN3GuidanceScorer.selectHead(
            candidates: [tight, mask(filled: true), mask(filled: false)],
            guidance: guidance, fallback: 1)
        XCTAssertEqual(selected, 0)
    }

    func testEmptyGuidanceKeepsFallback() throws {
        let selected = try BEN3GuidanceScorer.selectHead(
            candidates: [mask(filled: false), mask(filled: true)],
            guidance: BEN3Guidance(), fallback: 1)
        XCTAssertEqual(selected, 1)
    }

    func testRegionPriorBreaksTiesWithoutOverridingPoints() throws {
        // Both heads empty at every point; only the region bonus
        // distinguishes them, and it must stay within ±0.25 so a
        // single point vote always wins over it.
        var left = Data(repeating: 0, count: 1024 * 1024)
        var right = Data(repeating: 0, count: 1024 * 1024)
        for row in 0..<1024 {
            for col in 0..<512 { left[row * 1024 + col] = 255 }
            for col in 512..<1024 { right[row * 1024 + col] = 255 }
        }
        // Region on the left half: left head concentrates there.
        XCTAssertEqual(try BEN3GuidanceScorer.selectHead(
            candidates: [left, right],
            guidance: BEN3Guidance(region: BEN3NormalizedRect(x: 0, y: 0, width: 0.5, height: 1)),
            fallback: 1), 0)
        // A background point inside the left head outweighs the region.
        XCTAssertEqual(try BEN3GuidanceScorer.selectHead(
            candidates: [left, right],
            guidance: BEN3Guidance(backgroundPoints: [BEN3GuidedPoint(x: 0.25, y: 0.5)],
                                   region: BEN3NormalizedRect(x: 0, y: 0, width: 0.5, height: 1)),
            fallback: 1), 1)
    }

    func testOutOfRangeGuidanceRejected() throws {
        XCTAssertThrowsError(try BEN3Guidance(foregroundPoints: [BEN3GuidedPoint(x: 1.5, y: 0.5)]).validate()) { error in
            XCTAssertTrue(error is BEN3GuidanceError)
        }
        XCTAssertThrowsError(try BEN3Guidance(region: BEN3NormalizedRect(x: 0.8, y: 0, width: 0.5, height: 1)).validate())
    }

    func testGuidanceDoesNotMutateCandidates() throws {
        let candidates = [mask(filled: true), mask(filled: false)]
        let before = candidates
        _ = try BEN3GuidanceScorer.selectHead(
            candidates: candidates,
            guidance: BEN3Guidance(foregroundPoints: [BEN3GuidedPoint(x: 0.5, y: 0.5)]),
            fallback: 0)
        XCTAssertEqual(candidates, before)
    }

    /// All heads identical at every guided point: no discriminating
    /// evidence, so the classifier's fallback (head 1) must survive
    /// rather than defaulting to head 0.
    func testGuidanceTieKeepsClassifierFallback() throws {
        let candidates = [mask(filled: true), mask(filled: true), mask(filled: true)]
        let selected = try BEN3GuidanceScorer.selectHead(
            candidates: candidates,
            guidance: BEN3Guidance(foregroundPoints: [BEN3GuidedPoint(x: 0.5, y: 0.5)]),
            fallback: 1)
        XCTAssertEqual(selected, 1)
    }
}
