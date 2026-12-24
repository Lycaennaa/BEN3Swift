import XCTest
@testable import BEN3Kit

/// Pure-logic tests for interactive mask refinement. No model,
/// no file I/O: synthetic sources, hand-built initial cutouts.
final class MaskRefinementTests: XCTestCase {
    // MARK: - Fixtures

    private func rgba(_ w: Int, _ h: Int, _ pixel: (Int, Int) -> (UInt8, UInt8, UInt8, UInt8)) -> Data {
        var data = Data(count: w * h * 4)
        for y in 0..<h { for x in 0..<w {
            let p = pixel(x, y)
            data[(y * w + x) * 4] = p.0; data[(y * w + x) * 4 + 1] = p.1
            data[(y * w + x) * 4 + 2] = p.2; data[(y * w + x) * 4 + 3] = p.3
        }}
        return data
    }

    /// 24x24 source: red block at x 8..<16, y 8..<16 (opaque),
    /// grey background. Initial cutout: alpha 255 in the block,
    /// 40 outside (leaked background), RGB copied from source.
    private func redBlockSource(_ w: Int = 24, _ h: Int = 24) -> BEN3RGBAFrame {
        BEN3RGBAFrame(pixels: rgba(w, h) { x, y in
            (x >= 8 && x < 16 && y >= 8 && y < 16) ? (255, 0, 0, 255) : (128, 128, 128, 255)
        }, width: w, height: h, duration: 0.1)
    }
    private func blockCutout(_ source: BEN3RGBAFrame) -> BEN3CompositedFrame {
        BEN3CompositedFrame(pixels: rgba(source.width, source.height) { x, y in
            let b = (y * source.width + x) * 4
            return (source.pixels[b], source.pixels[b + 1], source.pixels[b + 2],
                    (x >= 8 && x < 16 && y >= 8 && y < 16) ? 255 : 40)
        }, width: source.width, height: source.height, duration: source.duration)
    }
    private func editor(_ count: Int = 1) throws -> BEN3MaskRefinementEditor {
        let sources = (0..<count).map { _ in redBlockSource() }
        return try BEN3MaskRefinementEditor(sources: sources,
                                            initialFrames: sources.map(blockCutout))
    }

    private func alpha(_ frame: BEN3CompositedFrame, x: Int, y: Int) -> Int {
        Int(frame.pixels[(y * frame.width + x) * 4 + 3])
    }

    private func rgb(_ frame: BEN3CompositedFrame, x: Int, y: Int) -> [UInt8] {
        let b = (y * frame.width + x) * 4
        return [frame.pixels[b], frame.pixels[b + 1], frame.pixels[b + 2]]
    }

    private func eraseStroke(_ point: BEN3GuidedPoint, radius: Double = 0.125) -> BEN3BrushStroke {
        BEN3BrushStroke(points: [point],
                        settings: BEN3BrushSettings(mode: .erase, radius: radius, hardness: 1))
    }

    // MARK: - Erase / restore

    func testEraseTapClearsAlphaAndZeroesRGB() throws {
        let e = try editor()
        try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 2.5 / 24, y: 2.5 / 24)), onFrame: 0)
        let f = try e.frame(0)
        XCTAssertEqual(alpha(f, x: 2, y: 2), 0)
        XCTAssertEqual(rgb(f, x: 2, y: 2), [0, 0, 0])
        XCTAssertEqual(alpha(f, x: 22, y: 22), 40)
    }

    func testEraseDoesNotTouchOtherFrames() throws {
        let e = try editor(3)
        try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 2.5 / 24, y: 2.5 / 24)), onFrame: 1)
        XCTAssertEqual(alpha(try e.frame(0), x: 2, y: 2), 40)
        XCTAssertEqual(alpha(try e.frame(2), x: 2, y: 2), 40)
    }

    func testContinuousPathErasesEverySegment() throws {
        let e = try editor()
        let points = (1...22).map { BEN3GuidedPoint(x: (Double($0) + 0.5) / 24, y: 2.5 / 24) }
        try e.applyStroke(BEN3BrushStroke(
            points: points,
            settings: BEN3BrushSettings(mode: .erase, radius: 0.125, hardness: 1)), onFrame: 0)
        for x in 1...22 { XCTAssertEqual(alpha(try e.frame(0), x: x, y: 2), 0, "x=\(x)") }
        XCTAssertEqual(alpha(try e.frame(0), x: 12, y: 0), 0, "radius 3px from y=2.5 covers row 0")
        XCTAssertEqual(alpha(try e.frame(0), x: 12, y: 6), 40, "below the brush")
    }

    func testRestoreBoundedBySourceAlpha() throws {
        let source = BEN3RGBAFrame(pixels: rgba(8, 8) { _, _ in (10, 20, 30, 100) },
                                    width: 8, height: 8, duration: 0.1)
        let initial = BEN3CompositedFrame(pixels: rgba(8, 8) { _, _ in (0, 0, 0, 0) },
                                          width: 8, height: 8, duration: 0.1)
        let e = try BEN3MaskRefinementEditor(sources: [source], initialFrames: [initial])
        try e.applyStroke(BEN3BrushStroke(
            points: [BEN3GuidedPoint(x: 3.5 / 8, y: 3.5 / 8)],
            settings: BEN3BrushSettings(mode: .restore, radius: 0.25, hardness: 1)), onFrame: 0)
        let f = try e.frame(0)
        XCTAssertEqual(alpha(f, x: 3, y: 3), 100, "never above the source alpha")
        XCTAssertEqual(rgb(f, x: 3, y: 3), [10, 20, 30])
        let opaque = BEN3RGBAFrame(pixels: rgba(8, 8) { _, _ in (1, 2, 3, 255) },
                                   width: 8, height: 8, duration: 0.1)
        let e2 = try BEN3MaskRefinementEditor(sources: [opaque], initialFrames: [initial])
        try e2.applyStroke(BEN3BrushStroke(
            points: [BEN3GuidedPoint(x: 3.5 / 8, y: 3.5 / 8)],
            settings: BEN3BrushSettings(mode: .restore, radius: 0.25, hardness: 1)), onFrame: 0)
        XCTAssertEqual(alpha(try e2.frame(0), x: 3, y: 3), 255)
    }

    func testFeatheredBrushFallsOffGradually() throws {
        let e = try editor()
        try e.applyStroke(BEN3BrushStroke(
            points: [BEN3GuidedPoint(x: 12.5 / 24, y: 12.5 / 24)],
            settings: BEN3BrushSettings(mode: .erase, radius: 0.25, hardness: 0)), onFrame: 0)
        let f = try e.frame(0)
        XCTAssertEqual(alpha(f, x: 12, y: 12), 0, "centre fully erased")
        XCTAssertGreaterThan(alpha(f, x: 16, y: 12), 0, "edge pixel partially erased")
        XCTAssertLessThan(alpha(f, x: 16, y: 12), 255)
        XCTAssertEqual(alpha(f, x: 20, y: 12), 40, "outside radius keeps the leaked 40")
    }

    func testRoundBrushOnNonSquareFrame() throws {
        // 40x10: radius 0.25 of the *shorter* side (10) = 2.5px.
        let source = BEN3RGBAFrame(pixels: rgba(40, 10) { _, _ in (7, 8, 9, 255) },
                                    width: 40, height: 10, duration: 0.1)
        let initial = BEN3CompositedFrame(pixels: source.pixels, width: 40, height: 10, duration: 0.1)
        let e = try BEN3MaskRefinementEditor(sources: [source], initialFrames: [initial])
        try e.applyStroke(BEN3BrushStroke(
            points: [BEN3GuidedPoint(x: 20.5 / 40, y: 4.5 / 10)],
            settings: BEN3BrushSettings(mode: .erase, radius: 0.25, hardness: 1)), onFrame: 0)
        let f = try e.frame(0)
        XCTAssertEqual(alpha(f, x: 20, y: 4), 0)
        XCTAssertEqual(alpha(f, x: 23, y: 4), 255, "beyond 2.5px of the short side")
        XCTAssertEqual(alpha(f, x: 20, y: 7), 255, "beyond radius vertically")
    }

    func testPreviewDoesNotCommitOrChangeUndoDepth() throws {
        let e = try editor()
        let preview = try e.previewStroke(eraseStroke(BEN3GuidedPoint(x: 2.5 / 24, y: 2.5 / 24)), onFrame: 0)
        XCTAssertEqual(alpha(preview, x: 2, y: 2), 0)
        XCTAssertEqual(alpha(try e.frame(0), x: 2, y: 2), 40, "preview must not commit")
        XCTAssertEqual(e.undoDepth, 0)
        XCTAssertFalse(e.undo())
    }

    // MARK: - Undo / reset / immutability

    func testUndoReplaysFromOriginalsAndRestoresExactBytes() throws {
        let e = try editor(2)
        let before = e.frames()
        try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 2.5 / 24, y: 2.5 / 24)), onFrame: 0)
        try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 20.5 / 24, y: 20.5 / 24)), onFrame: 0)
        XCTAssertTrue(e.undo())
        XCTAssertEqual(alpha(try e.frame(0), x: 2, y: 2), 0)
        XCTAssertEqual(alpha(try e.frame(0), x: 20, y: 20), 40)
        XCTAssertTrue(e.undo())
        XCTAssertEqual(e.frames(), before, "undoing all strokes restores initial bytes")
        XCTAssertFalse(e.undo())
        XCTAssertEqual(e.undoDepth, 0)
    }

    func testResetClearsAllEdits() throws {
        let e = try editor()
        let before = e.frames()
        try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 0.5, y: 0.5)), onFrame: 0)
        e.reset()
        XCTAssertEqual(e.frames(), before)
        XCTAssertEqual(e.undoDepth, 0)
    }

    func testInputsAreNotMutated() throws {
        let source = redBlockSource()
        let initial = blockCutout(source)
        let initialCopy = initial
        let e = try BEN3MaskRefinementEditor(sources: [source], initialFrames: [initial])
        try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 0.5, y: 0.5)), onFrame: 0)
        XCTAssertEqual(initial, initialCopy)
        XCTAssertEqual(source.pixels, redBlockSource().pixels)
    }

    func testDimensionsAndDurationsPreserved() throws {
        let e = try editor(3)
        try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 0.1, y: 0.1)), onFrame: 0)
        for f in e.frames() {
            XCTAssertEqual(f.width, 24); XCTAssertEqual(f.height, 24)
            XCTAssertEqual(f.duration, 0.1, accuracy: 1e-12)
            XCTAssertEqual(f.pixels.count, 24 * 24 * 4)
        }
    }

    // MARK: - Propagation

    /// Frame i has the red block at x 8+2i..<16+2i, y 8..<16.
    private func shiftedSources(_ count: Int) -> [BEN3RGBAFrame] {
        (0..<count).map { i in
            BEN3RGBAFrame(pixels: rgba(24, 24) { x, y in
                if x >= 8 + 2 * i && x < 16 + 2 * i && y >= 8 && y < 16 {
                    // A dark 4x4 marker inside the block makes
                    // the patch position-identifiable (like a
                    // real texture), not uniform.
                    if x >= 10 + 2 * i && x < 14 + 2 * i && y >= 10 && y < 14 {
                        return (0, 0, 0, 255)
                    }
                    return (255, 0, 0, 255)
                }
                return (128, 128, 128, 255)
            }, width: 24, height: 24, duration: 0.1)
        }
    }

    private func shiftedCutout(_ source: BEN3RGBAFrame, shift: Int) -> BEN3CompositedFrame {
        BEN3CompositedFrame(pixels: rgba(24, 24) { x, y in
            let b = (y * 24 + x) * 4
            return (source.pixels[b], source.pixels[b + 1], source.pixels[b + 2],
                    (x >= 8 + shift && x < 16 + shift && y >= 8 && y < 16) ? 255 : 40)
        }, width: 24, height: 24, duration: source.duration)
    }

    func testPropagationFollowsMotionBothDirections() throws {
        let sources = shiftedSources(5)
        let e = try BEN3MaskRefinementEditor(
            sources: sources,
            initialFrames: sources.enumerated().map { shiftedCutout($0.element, shift: 2 * $0.offset) })
        let edited = try e.applyStroke(
            eraseStroke(BEN3GuidedPoint(x: 12.5 / 24, y: 12.5 / 24)),
            onFrame: 2, propagation: BEN3MaskPropagationOptions(enabled: true, maxFrames: 2, searchRadiusPixels: 8))
        XCTAssertEqual(edited, [2, 1, 0, 3, 4])
        XCTAssertEqual(alpha(try e.frame(2), x: 12, y: 12), 0)
        XCTAssertLessThan(alpha(try e.frame(1), x: 10, y: 12), 255, "block shifted -2px in frame 1")
        XCTAssertLessThan(alpha(try e.frame(3), x: 14, y: 12), 255, "block shifted +2px in frame 3")
        // Frame 1's shifted brush (centre 10.5 ± 3px) also covers
        // x=12, so it is erased too; x=6 is outside every brush
        // and keeps the leaked alpha of its initial cutout.
        XCTAssertEqual(alpha(try e.frame(1), x: 12, y: 12), 0)
        XCTAssertEqual(alpha(try e.frame(1), x: 6, y: 12), 40)
        XCTAssertTrue(e.undo())
        XCTAssertEqual(alpha(try e.frame(2), x: 12, y: 12), 255)
        XCTAssertEqual(alpha(try e.frame(1), x: 10, y: 12), 255)
    }

    func testPropagationDisabledByDefault() throws {
        let sources = shiftedSources(3)
        let e = try BEN3MaskRefinementEditor(
            sources: sources,
            initialFrames: sources.enumerated().map { shiftedCutout($0.element, shift: 2 * $0.offset) })
        let edited = try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 12.5 / 24, y: 12.5 / 24)), onFrame: 1)
        XCTAssertEqual(edited, [1])
    }

    func testPropagationStopsOnSceneChange() throws {
        var sources = shiftedSources(3)
        sources[2] = BEN3RGBAFrame(pixels: rgba(24, 24) { _, _ in (0, 0, 255, 255) },
                                   width: 24, height: 24, duration: 0.1)
        let e = try BEN3MaskRefinementEditor(
            sources: sources,
            initialFrames: sources.enumerated().map { shiftedCutout($0.element, shift: 2 * $0.offset) })
        let edited = try e.applyStroke(
            eraseStroke(BEN3GuidedPoint(x: 12.5 / 24, y: 12.5 / 24)),
            onFrame: 1, propagation: BEN3MaskPropagationOptions(enabled: true, maxFrames: 2, searchRadiusPixels: 8))
        XCTAssertEqual(edited, [1, 0])
        XCTAssertEqual(alpha(try e.frame(2), x: 12, y: 12), 255, "unmatched cut frame untouched")
    }

    func testPropagationDoesNotOverrideManualCorrection() throws {
        let sources = shiftedSources(3)
        let e = try BEN3MaskRefinementEditor(
            sources: sources,
            initialFrames: sources.enumerated().map { shiftedCutout($0.element, shift: 2 * $0.offset) })
        try e.applyStroke(BEN3BrushStroke(
            points: [BEN3GuidedPoint(x: 10.5 / 24, y: 12.5 / 24)],
            settings: BEN3BrushSettings(mode: .restore, radius: 0.125, hardness: 1)), onFrame: 1)
        try e.applyStroke(
            eraseStroke(BEN3GuidedPoint(x: 12.5 / 24, y: 12.5 / 24)),
            onFrame: 0, propagation: BEN3MaskPropagationOptions(enabled: true, maxFrames: 1, searchRadiusPixels: 8))
        XCTAssertEqual(alpha(try e.frame(1), x: 10, y: 12), 255,
                       "propagated erase must not override a manual restore")
    }

    func testPropagationInStaticUniformSceneDoesNotGuess() throws {
        let grey = BEN3RGBAFrame(pixels: rgba(24, 24) { _, _ in (128, 128, 128, 255) },
                                 width: 24, height: 24, duration: 0.1)
        let cutout = BEN3CompositedFrame(pixels: grey.pixels, width: 24, height: 24, duration: 0.1)
        let e = try BEN3MaskRefinementEditor(sources: [grey, grey, grey],
                                             initialFrames: [cutout, cutout, cutout])
        let edited = try e.applyStroke(
            eraseStroke(BEN3GuidedPoint(x: 0.5, y: 0.5)),
            onFrame: 1, propagation: BEN3MaskPropagationOptions(enabled: true, maxFrames: 2, searchRadiusPixels: 8))
        XCTAssertEqual(edited, [1])
    }

    // MARK: - Validation (no traps)

    func testInvalidInputsThrow() throws {
        let source = redBlockSource()
        XCTAssertThrowsError(try BEN3MaskRefinementEditor(sources: [], initialFrames: []))
        XCTAssertThrowsError(try BEN3MaskRefinementEditor(sources: [source], initialFrames: []))
        let wrongSize = BEN3CompositedFrame(pixels: Data(count: 4), width: 1, height: 1, duration: 0.1)
        XCTAssertThrowsError(try BEN3MaskRefinementEditor(sources: [source], initialFrames: [wrongSize]))
        let wrongDuration = BEN3CompositedFrame(pixels: blockCutout(source).pixels,
                                               width: 24, height: 24, duration: 0.2)
        XCTAssertThrowsError(try BEN3MaskRefinementEditor(sources: [source], initialFrames: [wrongDuration]))
        let e = try editor()
        XCTAssertThrowsError(try e.frame(1))
        XCTAssertThrowsError(try e.frame(-1))
        XCTAssertThrowsError(try e.applyStroke(BEN3BrushStroke(points: [], settings: .erase), onFrame: 0))
        XCTAssertThrowsError(try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 1.2, y: 0.5)), onFrame: 0))
        XCTAssertThrowsError(try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 0.5, y: .nan)), onFrame: 0))
        XCTAssertThrowsError(try e.applyStroke(BEN3BrushStroke(
            points: [BEN3GuidedPoint(x: 0.5, y: 0.5)],
            settings: BEN3BrushSettings(radius: 0, hardness: 0.5)), onFrame: 0))
        XCTAssertThrowsError(try e.applyStroke(BEN3BrushStroke(
            points: [BEN3GuidedPoint(x: 0.5, y: 0.5)],
            settings: BEN3BrushSettings(radius: 0.1, hardness: 1.5)), onFrame: 0))
        XCTAssertThrowsError(try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 0.5, y: 0.5)),
            onFrame: 0, propagation: BEN3MaskPropagationOptions(enabled: true, maxFrames: 99)))
        XCTAssertThrowsError(try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 0.5, y: 0.5)),
            onFrame: 0, propagation: BEN3MaskPropagationOptions(enabled: true, searchRadiusPixels: 0)))
        let tiny = BEN3RGBAFrame(pixels: Data([9, 9, 9, 255]), width: 1, height: 1, duration: 0.1)
        let tinyEditor = try BEN3MaskRefinementEditor(sources: [tiny],
                                                      initialFrames: [BEN3CompositedFrame(pixels: tiny.pixels, width: 1, height: 1, duration: 0.1)])
        try tinyEditor.applyStroke(BEN3BrushStroke(
            points: [BEN3GuidedPoint(x: 0.5, y: 0.5)],
            settings: BEN3BrushSettings(mode: .erase, radius: 0.5, hardness: 1)), onFrame: 0)
        XCTAssertEqual(alpha(try tinyEditor.frame(0), x: 0, y: 0), 0)
    }

    func testStrokeTooManyPointsRejected() throws {
        let e = try editor()
        let many = (0..<3000).map { _ in BEN3GuidedPoint(x: 0.5, y: 0.5) }
        XCTAssertThrowsError(try e.applyStroke(BEN3BrushStroke(points: many, settings: .erase), onFrame: 0))
    }

    // MARK: - Range apply (fixed position, single undo)

    func testRangeApplyEditsEveryFrameAndUndoesAsOne() throws {
        let e = try editor(4)
        let before = e.frames()
        let edited = try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 2.5 / 24, y: 2.5 / 24)), toFrames: 1...3)
        XCTAssertEqual(edited, [1, 2, 3])
        XCTAssertEqual(e.undoDepth, 1)
        XCTAssertEqual(alpha(try e.frame(0), x: 2, y: 2), 40, "frame outside range untouched")
        for index in 1...3 {
            XCTAssertEqual(alpha(try e.frame(index), x: 2, y: 2), 0, "frame \(index) edited")
        }
        XCTAssertTrue(e.undo(), "one undo removes the whole range")
        XCTAssertEqual(e.frames(), before)
    }

    func testRangeApplyOutOfBoundsIsAtomic() throws {
        let e = try editor(3)
        let before = e.frames()
        XCTAssertThrowsError(try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 0.5, y: 0.5)), toFrames: 0...3))
        XCTAssertThrowsError(try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 0.5, y: 0.5)), toFrames: (-1)...1))
        XCTAssertEqual(e.frames(), before, "failed range apply must not mutate anything")
        XCTAssertEqual(e.undoDepth, 0)
    }

    func testRangeApplySingleFrameRangeIsLegal() throws {
        let e = try editor(2)
        let edited = try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 2.5 / 24, y: 2.5 / 24)), toFrames: 1...1)
        XCTAssertEqual(edited, [1])
        XCTAssertEqual(alpha(try e.frame(1), x: 2, y: 2), 0)
        XCTAssertEqual(alpha(try e.frame(0), x: 2, y: 2), 40)
    }

    func testPreviewMatchesCommitAndOverlapComposes() throws {
        let e = try editor()
        let first = eraseStroke(BEN3GuidedPoint(x: 2.5 / 24, y: 2.5 / 24))
        let preview = try e.previewStroke(first, onFrame: 0)
        try e.applyStroke(first, onFrame: 0)
        XCTAssertEqual(try e.frame(0), preview, "commit must match the preview")
        // Overlap: preview a second, overlapping stroke against the
        // committed state and check the commit agrees.
        let second = BEN3BrushStroke(
            points: [BEN3GuidedPoint(x: 3.5 / 24, y: 2.5 / 24)],
            settings: BEN3BrushSettings(mode: .erase, radius: 0.125, hardness: 1))
        let preview2 = try e.previewStroke(second, onFrame: 0)
        try e.applyStroke(second, onFrame: 0)
        XCTAssertEqual(try e.frame(0), preview2, "overlapping commit must match its preview")
        XCTAssertEqual(alpha(try e.frame(0), x: 3, y: 2), 0)
    }

    func testIncrementalUndoRestoresOnlyAffectedFrames() throws {
        let e = try editor(3)
        let base = e.frames()
        try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 2.5 / 24, y: 2.5 / 24)), onFrame: 0)
        let afterFirst = e.frames()
        try e.applyStroke(eraseStroke(BEN3GuidedPoint(x: 20.5 / 24, y: 20.5 / 24)), onFrame: 2)
        XCTAssertTrue(e.undo())
        XCTAssertEqual(e.frames(), afterFirst, "undoing the frame-2 stroke restores frame 2 only")
        XCTAssertTrue(e.undo())
        XCTAssertEqual(e.frames(), base)
    }
}
