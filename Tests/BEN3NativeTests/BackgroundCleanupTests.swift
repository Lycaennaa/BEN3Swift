import XCTest
@testable import BEN3Kit

final class BackgroundCleanupTests: XCTestCase {
    // 16x16 helpers: mask bytes, and RGBA source filled with a flat colour.
    private func mask(_ fg: [(x: Int, y: Int)], size: Int = 16) -> Data {
        var d = Data(count: size * size)
        for p in fg { d[p.y * size + p.x] = 255 }
        return d
    }
    private func source(_ v: UInt8, size: Int = 16) -> Data {
        Data(repeating: v, count: size * size * 4)
    }
    private func rect(x0: Int, y0: Int, x1: Int, y1: Int) -> [(Int, Int)] {
        (y0...y1).flatMap { y in (x0...x1).map { x in (x, y) } }
    }

    // Detached, border-touching, persistent, static patch is removed
    // even when all heads agree on it.
    func testDetachedPersistentStaticPatchIsRemoved() {
        let subject = rect(x0: 5, y0: 5, x1: 9, y1: 9)
        let patch = rect(x0: 0, y0: 0, x1: 1, y1: 1)
        let m = mask(subject + patch.map { ($0.0, $0.1) })
        let neighbor = m
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: neighbor,
            neighborSource: source(90), source: source(90), width: 16, height: 16)
        XCTAssertEqual(cleaned[0], 0) // patch corner removed
        XCTAssertEqual(cleaned[6 * 16 + 6], 255) // subject kept
    }

    // A legitimate secondary subject (detached but moving) survives.
    func testDetachedMovingSubjectSurvives() {
        let subject = rect(x0: 6, y0: 6, x1: 9, y1: 9)
        let secondary = rect(x0: 0, y0: 0, x1: 2, y1: 2)
        let m = mask(subject + secondary.map { ($0.0, $0.1) })
        var moved = source(90)
        for i in stride(from: 0, to: moved.count, by: 4) { moved[i] = 200; moved[i + 1] = 200 }
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: m,
            neighborSource: source(90), source: moved, width: 16, height: 16)
        XCTAssertEqual(cleaned[0], 255)
    }

    // A large detached component is a second subject, not contamination.
    func testLargeDetachedComponentSurvives() {
        let subject = rect(x0: 8, y0: 8, x1: 11, y1: 11)
        let big = rect(x0: 0, y0: 0, x1: 4, y1: 4)
        let m = mask(subject + big.map { ($0.0, $0.1) })
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: m,
            neighborSource: source(90), source: source(90), width: 16, height: 16)
        XCTAssertEqual(cleaned[0], 255)
    }

    // Head disagreement caps a weakly attached fringe at the tightest
    // head, while a confident interior is untouched.
    func testDisagreeingFringeCapsAtTightestHead() {
        var loose = Data(count: 256); loose[5 * 16 + 5] = 255; loose[6 * 16 + 6] = 255
        var tight = Data(count: 256); tight[6 * 16 + 6] = 255
        var neighbor = Data(count: 256); neighbor[5 * 16 + 5] = 255; neighbor[6 * 16 + 6] = 255
        let cleaned = BackgroundContamination.clean(
            mask: loose, candidates: [tight, loose, loose], neighborMask: neighbor,
            neighborSource: source(90), source: source(90), width: 16, height: 16)
        XCTAssertEqual(cleaned[5 * 16 + 5], 0) // disagreed + fringe + static + persistent
        XCTAssertEqual(cleaned[6 * 16 + 6], 255)
    }

    // No neighbour evidence (first/last frame) means no change.
    func testNoNeighborEvidenceLeavesMaskUnchanged() {
        let m = mask(rect(x0: 0, y0: 0, x1: 2, y1: 2).map { ($0.0, $0.1) })
        XCTAssertEqual(BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: nil,
            neighborSource: nil, source: source(90), width: 16, height: 16), m)
    }

    // A moving subject (source changed) is never suppressed even when
    // the heads disagree.
    func testMovingSubjectIsNeverSuppressed() {
        var loose = Data(count: 256); loose[5 * 16 + 5] = 255
        let tight = Data(count: 256)
        let cleaned = BackgroundContamination.clean(
            mask: loose, candidates: [tight, loose, loose], neighborMask: loose,
            neighborSource: source(90), source: source(200), width: 16, height: 16)
        XCTAssertEqual(cleaned[5 * 16 + 5], 255)
    }
    // Attached patch: foreground touches the border, is static and
    // persistent, while a moving core exists elsewhere in the frame.
    func testAttachedStaticBorderPatchIsRemovedButMovingCoreStays() {
        let subject = rect(x0: 8, y0: 8, x1: 11, y1: 11)
        let patch = rect(x0: 0, y0: 0, x1: 2, y1: 2)
        let m = mask(subject + patch.map { ($0.0, $0.1) })
        var moved = source(90)
        for i in stride(from: 8 * 16 + 8, to: 12 * 16 + 12, by: 4) { moved[i] = 200 }
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: m,
            neighborSource: source(90), source: moved, width: 16, height: 16)
        XCTAssertEqual(cleaned[0], 0)
        XCTAssertEqual(cleaned[9 * 16 + 9], 255)
    }

    // A fully static frame (no moving core) never triggers the
    // attached-patch pass, protecting static subjects.
    func testStaticFrameIsUntouchedByAttachedPass() {
        let subject = rect(x0: 0, y0: 0, x1: 3, y1: 3)
        let m = mask(subject.map { ($0.0, $0.1) })
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: m,
            neighborSource: source(90), source: source(90), width: 16, height: 16)
        XCTAssertEqual(cleaned, m)
    }

    // Seeded-core pass: a static patch 30px from the moving subject
    // is removed while the subject and its near halo survive.
    func testStaticPatchFarFromSeededCoreIsRemoved() {
        let size = 32
        let subject = rect(x0: 20, y0: 12, x1: 27, y1: 19)   // 64 px, moving
        let halo = rect(x0: 18, y0: 10, x1: 19, y1: 11)      // near halo (dist 1)
        let patch = rect(x0: 0, y0: 0, x1: 3, y1: 3)          // far static patch
        let m = mask(subject + halo + patch.map { ($0.0, $0.1) }, size: size)
        var moved = Data(repeating: 90, count: size * size * 4)
        for y in 12...19 { for x in 20...27 { moved[(y * size + x) * 4] = 200 } }
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: m,
            neighborSource: Data(repeating: 90, count: size * size * 4),
            source: moved, width: size, height: size)
        XCTAssertEqual(cleaned[0], 0)                        // far patch gone
        XCTAssertEqual(cleaned[12 * size + 20], 255)          // subject kept
        XCTAssertEqual(cleaned[10 * size + 18], 255)          // near halo kept
    }
    // A large (41% of foreground) detached, border-touching, static,
    // persistent patch whose colours match the border ring is removed,
    // even though it exceeds the major-component cap.
    func testLargeBorderColouredPatchIsRemoved() {
        let subject = rect(x0: 9, y0: 6, x1: 12, y1: 12)
        let patch = rect(x0: 0, y0: 0, x1: 3, y1: 3)
        let m = mask(subject + patch.map { ($0.0, $0.1) })
        // Flat source: every pixel matches the border ring by
        // construction, so the colour gate passes.
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: m,
            neighborSource: source(90), source: source(90), width: 16, height: 16)
        XCTAssertEqual(cleaned[0], 0)
        XCTAssertEqual(cleaned[9 * 16 + 9], 255)
    }
    // A patch that appears for exactly one frame (held-out) is
    // removed when the neighbour mask lacks it, provided the
    // component evidence otherwise holds (static + persistent-in-
    // neighbour is NOT required when the neighbour disagrees).
    func testHeldOutPatchAgainstNeighbour() {
        let subject = rect(x0: 6, y0: 6, x1: 12, y1: 12)
        let patch = rect(x0: 0, y0: 0, x1: 3, y1: 3)
        let m = mask(subject + patch.map { ($0.0, $0.1) })
        let neighbor = mask(subject.map { ($0.0, $0.1) }) // no patch
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: neighbor,
            neighborSource: source(90), source: source(90), width: 16, height: 16,
            prevMask: neighbor, prevSource: source(90))
        XCTAssertEqual(cleaned[0], 0)
        XCTAssertEqual(cleaned[9 * 16 + 9], 255)
    }
    // A low-alpha (32-127) halo around a detached patch is removed
    // by the low-threshold pass, even though no pixel exceeds 127.
    func testLowAlphaHaloAroundPatchIsRemoved() {
        var m = Data(count: 256)
        for y in 4...12 { for x in 9...12 { m[y * 16 + x] = 255 } }  // subject
        for y in 0...3 { for x in 0...3 { m[y * 16 + x] = 64 } }    // halo patch
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: m,
            neighborSource: source(90), source: source(90), width: 16, height: 16)
        XCTAssertEqual(cleaned[0], 0)
        XCTAssertEqual(cleaned[9 * 16 + 9], 255)
    }

    // Regression: a fast-moving foreground pixel absent from BOTH
    // neighbour masks but present in the source (changed against
    // both) is newly arriving foreground, not a one-frame glitch.
    func testFastForegroundAbsentFromBothNeighboursSurvivesGlitchPass() {
        let subject = rect(x0: 6, y0: 6, x1: 9, y1: 9)
        let hand = rect(x0: 13, y0: 2, x1: 14, y1: 3)
        let m = mask(subject + hand.map { ($0.0, $0.1) })
        let neighbours = mask(subject.map { ($0.0, $0.1) })
        var moving = source(90)
        for y in 2...3 { for x in 13...14 { moving[(y * 16 + x) * 4] = 200 } }
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: neighbours,
            neighborSource: source(90), source: moving, width: 16, height: 16,
            prevMask: neighbours, prevSource: source(90))
        XCTAssertEqual(cleaned[2 * 16 + 13], 255)
        XCTAssertEqual(cleaned[9 * 16 + 9], 255)
    }

    // A one-frame pixel whose source is unchanged against both
    // neighbours is still a glitch and is removed.
    func testStaticOneFramePixelIsStillRemovedAsGlitch() {
        let subject = rect(x0: 6, y0: 6, x1: 9, y1: 9)
        let flicker = rect(x0: 13, y0: 2, x1: 14, y1: 3)
        let m = mask(subject + flicker.map { ($0.0, $0.1) })
        let neighbours = mask(subject.map { ($0.0, $0.1) })
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: neighbours,
            neighborSource: source(90), source: source(90), width: 16, height: 16,
            prevMask: neighbours, prevSource: source(90))
        XCTAssertEqual(cleaned[2 * 16 + 13], 0)
        XCTAssertEqual(cleaned[9 * 16 + 9], 255)
    }

    // A low-alpha fringe pixel within two of a condemned component
    // is lowered to the tightest head when static and persistent,
    // while a distant low-alpha pixel is untouched.
    func testCondemnedAnchoredFringeIsLoweredButDistantPixelIsKept() {
        var m = Data(count: 256)
        for y in 4...12 { for x in 9...12 { m[y * 16 + x] = 255 } }  // subject
        for y in 0...3 { for x in 0...3 { m[y * 16 + x] = 255 } }    // patch core
        m[4 * 16 + 2] = 20   // sub-32 fringe adjacent to condemned patch
        m[4 * 16 + 6] = 20   // sub-32 pixel at distance 3 from the patch
        m[15 * 16 + 15] = 20 // distant sub-32 pixel
        var tight = m; tight[4 * 16 + 2] = 0
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [tight, m, m], neighborMask: m,
            neighborSource: source(90), source: source(90), width: 16, height: 16,
            prevMask: m, prevSource: source(90))
        XCTAssertEqual(cleaned[4 * 16 + 2], 0)
        XCTAssertEqual(cleaned[4 * 16 + 6], 20) // distance 3: outside the 2px halo
        XCTAssertEqual(cleaned[15 * 16 + 15], 20)
        XCTAssertEqual(cleaned[9 * 16 + 9], 255)
    }
    // A thin low-alpha chain (halo outline) separated from the
    // opaque subject by more than the geodesic budget is removed
    // when static against both neighbours and persistent in one.
    func testUnsupportedHaloChainIsRemoved() {
        var m = Data(count: 256)
        for y in 6...9 { for x in 10...13 { m[y * 16 + x] = 255 } } // subject
        for x in 0...3 { m[3 * 16 + x] = 40 }                          // halo chain
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: m,
            neighborSource: source(90), source: source(90), width: 16, height: 16,
            prevMask: m, prevSource: source(90))
        XCTAssertEqual(cleaned[3 * 16], 0)
        XCTAssertEqual(cleaned[6 * 16 + 10], 255)
    }

    // A low-alpha pixel adjacent to the opaque subject is supported
    // by a short strong path and is kept.
    func testSupportedLowAlphaEdgeIsKept() {
        var m = Data(count: 256)
        for y in 6...9 { for x in 10...13 { m[y * 16 + x] = 255 } }
        m[5 * 16 + 11] = 40
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: m,
            neighborSource: source(90), source: source(90), width: 16, height: 16,
            prevMask: m, prevSource: source(90))
        XCTAssertEqual(cleaned[5 * 16 + 11], 40)
    }

    // A low-alpha chain that moves (source changed against both
    // neighbours) is genuine foreground and survives the geodesic
    // pass even though it is weakly supported.
    func testMovingWeakChainSurvivesGeodesicPass() {
        var m = Data(count: 256)
        for y in 6...9 { for x in 10...13 { m[y * 16 + x] = 255 } }
        for x in 0...3 { m[3 * 16 + x] = 40 }
        var moved = source(90)
        for x in 0...3 { moved[(3 * 16 + x) * 4] = 200 }
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: m,
            neighborSource: source(90), source: moved, width: 16, height: 16,
            prevMask: m, prevSource: source(90))
        XCTAssertEqual(cleaned[3 * 16], 40)
    }

    // A foreground pixel zeroed by cleanup that lies inside a hole
    // enclosed by surviving foreground is restored (bridge through
    // a genuine gap); a border-touching hole stays removed.
    func testInteriorBridgeRestoredButBorderHoleStaysRemoved() {
        var m = Data(count: 256)
        // Ring of opaque foreground enclosing a 3x3 interior.
        for y in 4...10 { for x in 4...10 where !(x >= 6 && x <= 8 && y >= 6 && y <= 8) { m[y * 16 + x] = 255 } }
        m[6 * 16 + 7] = 255 // bridge pixel inside the hole
        // Border-touching isolated pixel, absent from both neighbours.
        m[0] = 255
        var neigh = Data(count: 256)
        for y in 4...10 { for x in 4...10 where !(x >= 6 && x <= 8 && y >= 6 && y <= 8) { neigh[y * 16 + x] = 255 } }
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: neigh,
            neighborSource: source(90), source: source(90), width: 16, height: 16,
            prevMask: neigh, prevSource: source(90))
        XCTAssertEqual(cleaned[6 * 16 + 7], 255) // bridge restored
        XCTAssertEqual(cleaned[0], 0)            // border hole stays removed
    }

    // The geodesic pass never lowers opaque foreground, even when
    // it is a disconnected island: only pixels above 32 with a cost
    // over budget are candidates.
    // The geodesic pass never lowers opaque foreground: a core
    // pixel costs 0 by definition, even far from the main subject.
    // The island here moves (source differs from the neighbour), so
    // the component/seeded passes skip it and only the geodesic
    // pass could touch it — it must not.
    func testGeodesicPassNeverTouchesOpaqueForeground() {
        var m = Data(count: 256)
        for y in 6...9 { for x in 10...13 { m[y * 16 + x] = 255 } }
        m[3 * 16] = 255 // opaque island, far from the subject
        var moved = source(90)
        moved[(3 * 16) * 4] = 200
        let cleaned = BackgroundContamination.clean(
            mask: m, candidates: [m, m, m], neighborMask: m,
            neighborSource: source(90), source: moved, width: 16, height: 16,
            prevMask: m, prevSource: source(90))
        XCTAssertEqual(cleaned[3 * 16], 255)
    }
}
