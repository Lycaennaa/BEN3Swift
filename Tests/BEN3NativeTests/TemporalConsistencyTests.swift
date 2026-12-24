import Foundation
import XCTest
@testable import BEN3Kit

/// Regression tests for the opt-in isolated single-frame mask-spike correction
/// (`FrameOutputPipeline.correctIsolatedMaskSpike`). The correction is the only
/// temporal behavior in the pipeline; these tests pin its gate so genuine motion
/// and sustained multi-frame flips pass through untouched.
final class TemporalConsistencyTests: XCTestCase {

    private func constantMask(_ value: UInt8) -> Data {
        Data(repeating: value, count: BEN3ModelSpec.inputSize * BEN3ModelSpec.inputSize)
    }

    private func maskWithBlock(value: UInt8, block: UInt8) -> Data {
        var mask = constantMask(value)
        let size = BEN3ModelSpec.inputSize
        for y in (size / 4)..<(size / 2) {
            for x in (size / 4)..<(size / 2) {
                mask[y * size + x] = block
            }
        }
        return mask
    }

    func testCorrectsIsolatedSingleFrameFlip() {
        let neighbors = constantMask(20)
        let spiked = constantMask(230)
        let corrected = FrameOutputPipeline.correctIsolatedMaskSpike(
            current: spiked, previous: neighbors, next: neighbors
        )
        // Halfway between the spike (230) and the neighbor mean (20): 125.
        XCTAssertEqual(corrected, constantMask(125))
    }

    func testPreservesMismatchedNeighbors() {
        // Neighbors disagree strongly with each other, so the current frame is
        // consistent with genuine motion, not an isolated error.
        let current = constantMask(200)
        let corrected = FrameOutputPipeline.correctIsolatedMaskSpike(
            current: current, previous: constantMask(20), next: constantMask(230)
        )
        XCTAssertEqual(corrected, current)
    }

    func testPreservesFrameThatAgreesWithANeighbor() {
        // Current frame matches one neighbor closely (a sustained flip starting
        // one frame earlier); it is not an isolated spike.
        let current = constantMask(230)
        let corrected = FrameOutputPipeline.correctIsolatedMaskSpike(
            current: current, previous: constantMask(230), next: constantMask(20)
        )
        XCTAssertEqual(corrected, current)
    }

    func testPreservesSmallDeviationFromNeighbors() {
        let current = constantMask(60)
        let corrected = FrameOutputPipeline.correctIsolatedMaskSpike(
            current: current, previous: constantMask(20), next: constantMask(20)
        )
        XCTAssertEqual(corrected, current)
    }

    func testPreservesFineEdgeDetailInNeighbors() {
        // Neighbors agree (identical masks) but carry a distinct foreground block;
        // only the spiked frame is blended, and the block value is preserved.
        let neighbor = maskWithBlock(value: 20, block: 240)
        let corrected = FrameOutputPipeline.correctIsolatedMaskSpike(
            current: constantMask(230), previous: neighbor, next: neighbor
        )
        XCTAssertEqual(corrected, maskWithBlock(value: 125, block: 235))
    }

    func testReturnsInputUnchangedForMismatchedLengths() {
        let short = Data(count: 16)
        XCTAssertEqual(
            FrameOutputPipeline.correctIsolatedMaskSpike(
                current: short, previous: short, next: short
            ),
            short
        )
        let full = constantMask(10)
        XCTAssertEqual(
            FrameOutputPipeline.correctIsolatedMaskSpike(
                current: full, previous: short, next: full
            ),
            full
        )
    }

    // MARK: - TemporalMaskSequencer buffer / flush behavior

    private func runSequencer(_ masks: [Data], totalFrames: Int? = nil) throws -> [(index: Int, mask: Data)] {
        var sequencer = FrameOutputPipeline.TemporalMaskSequencer()
        var emitted: [(index: Int, mask: Data)] = []
        for (i, mask) in masks.enumerated() {
            try sequencer.push(frameIndex: i, totalFrames: totalFrames ?? masks.count,
                               mask: mask) { index, out in emitted.append((index, out)) }
        }
        try sequencer.finish { index, out in emitted.append((index, out)) }
        return emitted
    }

    func testSequencerEmitsEveryFrameInOrderForFiveFrameClip() throws {
        let masks = (0..<5).map { constantMask(UInt8(20 + $0 * 10)) }
        let emitted = try runSequencer(masks)
        XCTAssertEqual(emitted.map(\.index), [0, 1, 2, 3, 4])
        XCTAssertEqual(emitted.map(\.mask), masks)
    }

    func testSequencerFlushesLastFrameOnlyOnFinish() throws {
        var sequencer = FrameOutputPipeline.TemporalMaskSequencer()
        var emitted: [Int] = []
        let masks = (0..<4).map { constantMask(UInt8(30 + $0 * 10)) }
        for (i, mask) in masks.enumerated() {
            try sequencer.push(frameIndex: i, totalFrames: masks.count, mask: mask) { index, _ in
                emitted.append(index)
            }
        }
        // The final frame is pending its (nonexistent) successor until flush.
        XCTAssertEqual(emitted, [0, 1, 2])
        try sequencer.finish { index, _ in emitted.append(index) }
        XCTAssertEqual(emitted, [0, 1, 2, 3])
    }

    func testSequencerCorrectsIsolatedSpikeInMiddleFrame() throws {
        let low = constantMask(20)
        let high = constantMask(230)
        let masks = [low, low, high, low, low]
        let emitted = try runSequencer(masks)
        XCTAssertEqual(emitted.map(\.index), [0, 1, 2, 3, 4])
        // Frame 2 (the spike) is blended halfway toward its agreeing neighbors.
        XCTAssertEqual(emitted[2].mask, constantMask(125))
        XCTAssertEqual(emitted[0].mask, low)
        XCTAssertEqual(emitted[4].mask, low)
    }

    func testSequencerPassesThroughStillsAndTwoFrameClipsUntouched() throws {
        let spike = constantMask(230)
        let normal = constantMask(20)
        XCTAssertEqual(try runSequencer([spike]).map(\.mask), [spike])
        XCTAssertEqual(try runSequencer([spike, normal]).map(\.mask), [spike, normal])
        XCTAssertEqual(try runSequencer([normal, spike]).map(\.mask), [normal, spike])
    }

    func testSequencerFinishIsIdempotentWhenNothingPending() throws {
        var sequencer = FrameOutputPipeline.TemporalMaskSequencer()
        let mask = constantMask(40)
        try sequencer.push(frameIndex: 0, totalFrames: 1, mask: mask) { _, _ in }
        var count = 0
        try sequencer.finish { _, _ in count += 1 }
        try sequencer.finish { _, _ in count += 1 }
        XCTAssertEqual(count, 0)
    }

    /// Composed path: background-cleanup emissions feed the temporal
    /// sequencer, so --background-cleanup + --temporal-consistency
    /// still corrects an isolated spike instead of cleanup alone.
    /// Candidates are all identical and uniform, so cleanup is an
    /// identity transform; the spike must be corrected by the
    /// temporal stage, proving the composition runs.
    func testCleanupThenTemporalComposesSpikeCorrection() throws {
        let low = constantMask(20)
        let high = constantMask(230)
        let masks = [low, low, high, low, low]
        var cleanup = FrameOutputPipeline.BackgroundCleanupSequencer(policy: .standard)
        var temporal = FrameOutputPipeline.TemporalMaskSequencer()
        var emitted: [(index: Int, mask: Data)] = []
        let source = Data(repeating: 90, count: BEN3ModelSpec.inputSize * BEN3ModelSpec.inputSize * 4)
        for (i, mask) in masks.enumerated() {
            try cleanup.push(frameIndex: i, totalFrames: masks.count, mask: mask,
                             candidates: [mask, mask, mask], source: source) { idx, cleaned in
                try temporal.push(frameIndex: idx, totalFrames: masks.count, mask: cleaned) { index, out in
                    emitted.append((index, out))
                }
            }
        }
        try cleanup.finish { idx, cleaned in
            try temporal.push(frameIndex: idx, totalFrames: masks.count, mask: cleaned) { index, out in
                emitted.append((index, out))
            }
        }
        try temporal.finish { index, out in emitted.append((index, out)) }
        XCTAssertEqual(emitted.map(\.index), [0, 1, 2, 3, 4])
        XCTAssertEqual(emitted[2].mask, constantMask(125))
    }
}
