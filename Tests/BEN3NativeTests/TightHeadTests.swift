import XCTest
@testable import BEN3Kit

/// Regression tests for `--tight-head` / `--head` selection
/// (`BEN3ModelSpec.effectiveHeadOverride`), the single resolver the engine
/// consults before any mask head is chosen.
///
/// Invariants pinned here: the default (no flags) stays classifier-decided
/// (`nil`); `--tight-head` forces head 0, wins over an explicit `--head`,
/// and applies only to animated inputs — a single frame keeps the
/// classifier's choice. An explicit head likewise applies only to
/// animated inputs, and an out-of-range index resolves to the classifier
/// rather than trapping in the decoder.
final class TightHeadTests: XCTestCase {

    private func resolve(_ tightHead: Bool, _ headOverride: Int?, _ frameCount: Int) -> Int? {
        BEN3ModelSpec.effectiveHeadOverride(
            tightHead: tightHead, headOverride: headOverride, frameCount: frameCount
        )
    }

    func testDefaultSelectionIsClassifierDecidedForAnimatedInput() {
        XCTAssertNil(resolve(false, nil, 23))
        XCTAssertNil(resolve(false, nil, 2))
    }

    func testDefaultSelectionIsClassifierDecidedForSingleFrame() {
        XCTAssertNil(resolve(false, nil, 1))
        XCTAssertNil(resolve(false, nil, 0))
    }

    func testTightHeadForcesHeadZeroForAnimatedInput() {
        XCTAssertEqual(resolve(true, nil, 23), 0)
        XCTAssertEqual(resolve(true, nil, 2), 0)
    }

    func testTightHeadIsIgnoredForSingleFrame() {
        XCTAssertNil(resolve(true, nil, 1))
        XCTAssertNil(resolve(true, nil, 0))
    }

    func testTightHeadWinsOverExplicitHead() {
        XCTAssertEqual(resolve(true, 1, 23), 0)
        XCTAssertEqual(resolve(true, 2, 23), 0)
    }

    func testTightHeadDoesNotApplyExplicitHeadToSingleFrame() {
        XCTAssertNil(resolve(true, 2, 1))
    }

    func testExplicitHeadAppliesToAnimatedInput() {
        XCTAssertEqual(resolve(false, 0, 23), 0)
        XCTAssertEqual(resolve(false, 1, 23), 1)
        XCTAssertEqual(resolve(false, 2, 23), 2)
    }

    func testExplicitHeadIsIgnoredForSingleFrame() {
        XCTAssertNil(resolve(false, 0, 1))
        XCTAssertNil(resolve(false, 2, 1))
    }

    func testOutOfRangeHeadFallsBackToClassifierInsteadOfTrapping() {
        XCTAssertNil(resolve(false, 3, 23))
        XCTAssertNil(resolve(false, -1, 23))
        XCTAssertNil(resolve(false, Int.max, 23))
    }
}
