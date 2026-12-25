import Foundation

/// Interactive mask refinement over `processFrames` cutouts.
///
/// The host runs inference once with
/// `BEN3OutputMode.cutout(background: nil, ...)`, keeps the
/// original `BEN3RGBAFrame`s, and hands both to this editor.
/// Strokes only ever rewrite alpha (and, for restore, RGB from
/// the original source pixels, bounded by the source alpha);
/// dimensions and durations are carried through untouched and
/// no inference is re-run.
///
/// Commits are incremental: each `applyStroke` rewrites only
/// the frames its steps touch, on top of the current state,
/// and `undo` rebuilds only the frames the dropped operation
/// touched, from the immutable base plus every *earlier*
/// operation's steps for those frames. The result is always
/// byte-identical to replaying the whole operation log from
/// the immutable base (earlier steps always precede later
/// ones within a frame), but neither commit nor undo touches
/// unrelated frames or history. `preview` applies a stroke to
/// a copy of the current frame only, so low-latency dragging
/// never touches committed state.
///
/// Thread safety: every public entry point takes the single
/// internal lock, so all mutable state (`operations`,
/// `current`, `manualEdited`) is only accessed under it and
/// the immutable `sources`/`baseFrames` are never mutated.
/// (@unchecked Sendable is required by the class form; the
/// invariant above is the proof: one lock, no other access.)
public final class BEN3MaskRefinementEditor: @unchecked Sendable {
    private struct Step {
        let frameIndex: Int
        let stroke: BEN3BrushStroke
        /// 1 for a direct stroke; < 1 for propagated ones.
        let strength: Double
        let isDirect: Bool
    }

    private struct Operation {
        let steps: [Step]
    }

    private let lock = NSLock()
    private let sources: [BEN3RGBAFrame]
    private let baseFrames: [BEN3CompositedFrame]
    private var operations: [Operation] = []
    private var current: [BEN3CompositedFrame]
    /// Pixel indices edited by a direct (manual) stroke, per
    /// frame. Propagated strokes skip these.
    private var manualEdited: [Int: Set<Int>] = [:]

    /// - Parameters:
    ///   - sources: the original frames fed to `processFrames`,
    ///     in order.
    ///   - initialFrames: the cutouts `processFrames` emitted
    ///     for `sources`, same order. Each must share its
    ///     source's dimensions and duration.
    public init(sources: [BEN3RGBAFrame], initialFrames: [BEN3CompositedFrame]) throws {
        guard !sources.isEmpty else { throw BEN3MaskRefinementError.emptySources }
        try BEN3FrameValidation.validate(sources)
        guard initialFrames.count == sources.count else {
            throw BEN3MaskRefinementError.mismatchedInitialFrames(
                expected: sources.count, actual: initialFrames.count)
        }
        for (index, initial) in initialFrames.enumerated() {
            let source = sources[index]
            guard initial.width == source.width, initial.height == source.height,
                  initial.pixels.count == source.pixels.count,
                  initial.duration == source.duration,
                  initial.width > 0, initial.height > 0
            else { throw BEN3MaskRefinementError.initialFrameMismatch(index) }
        }
        self.sources = sources
        self.baseFrames = initialFrames
        self.current = initialFrames
    }

    public var frameCount: Int {
        lock.lock(); defer { lock.unlock() }
        return sources.count
    }

    public var undoDepth: Int {
        lock.lock(); defer { lock.unlock() }
        return operations.count
    }

    public var hasEdits: Bool { undoDepth > 0 }

    /// Current (edited) frame, or throws for a bad index.
    public func frame(_ index: Int) throws -> BEN3CompositedFrame {
        lock.lock(); defer { lock.unlock() }
        guard sources.indices.contains(index) else {
            throw BEN3MaskRefinementError.frameIndexOutOfRange(index)
        }
        return current[index]
    }

    /// All current frames, in order, with durations intact.
    public func frames() -> [BEN3CompositedFrame] {
        lock.lock(); defer { lock.unlock() }
        return current
    }

    /// Applies `stroke` to a copy of the current frame and
    /// returns it. Committed state, undo depth, and neighbours
    /// are untouched. Call this on every gesture sample.
    public func previewStroke(_ stroke: BEN3BrushStroke, onFrame index: Int) throws -> BEN3CompositedFrame {
        try stroke.validate()
        lock.lock(); defer { lock.unlock() }
        guard sources.indices.contains(index) else {
            throw BEN3MaskRefinementError.frameIndexOutOfRange(index)
        }
        return Self.apply(stroke, strength: 1, skipManual: nil,
                          to: current[index], source: sources[index])
    }

    /// Commits `stroke` on `index`. With propagation enabled,
    /// the stroke is additionally shifted onto neighbouring
    /// frames (both directions) while patch matching stays
    /// confident. Returns every frame index actually edited,
    /// target first, in propagation order.
    @discardableResult
    public func applyStroke(_ stroke: BEN3BrushStroke, onFrame index: Int,
                             propagation: BEN3MaskPropagationOptions = BEN3MaskPropagationOptions())
        throws -> [Int] {
        try stroke.validate()
        try propagation.validate()
        lock.lock(); defer { lock.unlock() }
        guard sources.indices.contains(index) else {
            throw BEN3MaskRefinementError.frameIndexOutOfRange(index)
        }
        var steps: [Step] = [Step(frameIndex: index, stroke: stroke, strength: 1, isDirect: true)]
        if propagation.enabled {
            for direction in [-1, 1] {
                steps.append(contentsOf: propagate(stroke, from: index, direction: direction, options: propagation))
            }
        }
        commit(steps)
        return steps.map(\.frameIndex)
    }

    /// Applies the same `stroke`, in the same source
    /// coordinates, to every frame in `range` as a single
    /// undo operation. Use for stationary background leaks;
    /// unlike tracked propagation the stroke is never shifted
    /// or matched, so it is the right tool when the defect is
    /// at the same place in every frame.
    ///
    /// Validates everything before mutating anything: an
    /// out-of-bounds range throws and leaves committed state
    /// and undo depth untouched. Each frame is treated as a
    /// direct stroke, so later propagated strokes never
    /// override these pixels.
    @discardableResult
    public func applyStroke(_ stroke: BEN3BrushStroke, toFrames range: ClosedRange<Int>)
        throws -> [Int] {
        try stroke.validate()
        lock.lock(); defer { lock.unlock() }
        guard range.lowerBound >= 0, range.upperBound < sources.count,
              range.lowerBound <= range.upperBound else {
            throw BEN3MaskRefinementError.invalidFrameRange(range)
        }
        let steps = range.map { Step(frameIndex: $0, stroke: stroke, strength: 1, isDirect: true) }
        commit(steps)
        return steps.map(\.frameIndex)
    }

    /// Appends an already-validated operation and applies its
    /// steps incrementally to `current` only. The propagation
    /// skip-set for a propagated step is read from
    /// `manualEdited` *before* this operation's own direct
    /// steps land — exactly the state a full replay would
    /// have seen — so incremental commit and full replay
    /// agree byte-for-byte.
    private func commit(_ steps: [Step]) {
        var skipByFrame: [Int: Set<Int>] = [:]
        for step in steps where !step.isDirect {
            if let existing = manualEdited[step.frameIndex] { skipByFrame[step.frameIndex] = existing }
        }
        operations.append(Operation(steps: steps))
        for step in steps {
            let skip = step.isDirect ? nil : skipByFrame[step.frameIndex]
            current[step.frameIndex] = Self.apply(
                step.stroke, strength: step.strength, skipManual: skip,
                to: current[step.frameIndex], source: sources[step.frameIndex])
        }
        // Manual bookkeeping runs last so a propagated step in
        // this operation still sees only *earlier* direct edits.
        for step in steps where step.isDirect {
            let touched = Self.touchedPixels(step.stroke, width: sources[step.frameIndex].width,
                                             height: sources[step.frameIndex].height)
            manualEdited[step.frameIndex, default: []].formUnion(touched)
        }
    }

    /// Drops the most recent committed stroke (including any
    /// propagation it carried). Only the frames that operation
    /// touched are rebuilt, from the immutable base plus the
    /// surviving operations' steps for those frames, in order.
    /// Returns false when nothing to undo.
    @discardableResult
    public func undo() -> Bool {
        lock.lock(); defer { lock.unlock() }
        guard let dropped = operations.popLast() else { return false }
        let affected = Set(dropped.steps.map(\.frameIndex))
        // manualEdited must reflect only the surviving
        // operations, and only for affected frames: recompute
        // those sets from scratch.
        for frameIndex in affected {
            var union: Set<Int> = []
            for operation in operations {
                for step in operation.steps where step.isDirect && step.frameIndex == frameIndex {
                    union.formUnion(Self.touchedPixels(step.stroke,
                                                       width: sources[frameIndex].width,
                                                       height: sources[frameIndex].height))
                }
            }
            if union.isEmpty { manualEdited.removeValue(forKey: frameIndex) }
            else { manualEdited[frameIndex] = union }
        }
        for frameIndex in affected {
            var frame = baseFrames[frameIndex]
            var skip: Set<Int> = []
            for operation in operations {
                for step in operation.steps where step.frameIndex == frameIndex {
                    frame = Self.apply(step.stroke, strength: step.strength,
                                       skipManual: step.isDirect ? nil : skip,
                                       to: frame, source: sources[frameIndex])
                    if step.isDirect {
                        skip.formUnion(Self.touchedPixels(step.stroke,
                                                          width: sources[frameIndex].width,
                                                          height: sources[frameIndex].height))
                    }
                }
            }
            current[frameIndex] = frame
        }
        return true
    }

    /// Clears every committed stroke, restoring the initial
    /// cutouts exactly.
    public func reset() {
        lock.lock(); defer { lock.unlock() }
        operations.removeAll()
        current = baseFrames
        manualEdited = [:]
    }

    // MARK: - Propagation

    /// Walks one direction from `from`, accumulating a single
    /// locally-matched offset per step (constant-velocity
    /// assumption): each new frame is matched against the
    /// *previous* frame, so the total shift grows by the
    /// per-step delta. Stops on the first frame that does not
    /// match confidently enough (cut, occlusion, or motion
    /// beyond the search window).
    private func propagate(_ stroke: BEN3BrushStroke, from fromIndex: Int, direction: Int,
                           options: BEN3MaskPropagationOptions) -> [Step] {
        guard let anchor = stroke.points.first else { return [] }
        let width = sources[fromIndex].width
        let height = sources[fromIndex].height
        let anchorPx = (x: min(width - 1, max(0, Int(anchor.x * Double(width)))),
                        y: min(height - 1, max(0, Int(anchor.y * Double(height)))))
        guard anchorPatchValid(source: sources[fromIndex], at: anchorPx) else { return [] }

        var steps: [Step] = []
        var cumulative: (dx: Int, dy: Int) = (0, 0)
        var previousIndex = fromIndex
        for stepCount in 1...options.maxFrames {
            let neighbourIndex = fromIndex + direction * stepCount
            guard sources.indices.contains(neighbourIndex) else { break }
            let prevAnchor = (x: anchorPx.x + cumulative.dx, y: anchorPx.y + cumulative.dy)
            guard let delta = matchOffset(from: sources[previousIndex], to: sources[neighbourIndex],
                                         at: prevAnchor, options: options) else { break }
            cumulative = (dx: cumulative.dx + delta.dx, dy: cumulative.dy + delta.dy)
            guard let shifted = shiftedStroke(stroke, offset: cumulative, width: width, height: height) else { break }
            let strength = max(0.25, 1.0 - 0.15 * Double(stepCount - 1))
            steps.append(Step(frameIndex: neighbourIndex, stroke: shifted, strength: strength, isDirect: false))
            previousIndex = neighbourIndex
        }
        return steps
    }

    private func shiftedStroke(_ stroke: BEN3BrushStroke, offset: (dx: Int, dy: Int),
                               width: Int, height: Int) -> BEN3BrushStroke? {
        var points: [BEN3GuidedPoint] = []
        for point in stroke.points {
            let x = point.x + Double(offset.dx) / Double(width)
            let y = point.y + Double(offset.dy) / Double(height)
            guard (0...1).contains(x), (0...1).contains(y) else { continue }
            points.append(BEN3GuidedPoint(x: x, y: y))
        }
        guard !points.isEmpty else { return nil }
        return BEN3BrushStroke(points: points, settings: stroke.settings)
    }

    // MARK: - Patch matching

    private static let patchHalf = 2

    private func anchorPatchValid(source: BEN3RGBAFrame, at anchor: (x: Int, y: Int)) -> Bool {
        var valid = 0
        for dy in -Self.patchHalf...Self.patchHalf {
            for dx in -Self.patchHalf...Self.patchHalf {
                let x = anchor.x + dx, y = anchor.y + dy
                guard x >= 0, x < source.width, y >= 0, y < source.height,
                      sourceAlpha(source, x: x, y: y) >= 8 else { continue }
                valid += 1
            }
        }
        return valid >= 9
    }

    private func matchOffset(from a: BEN3RGBAFrame, to b: BEN3RGBAFrame, at anchor: (x: Int, y: Int),
                            options: BEN3MaskPropagationOptions) -> (dx: Int, dy: Int)? {
        // Single pass tracking best and second-best over *all* offsets:
        // a strictly lower score replaces the best (demoting the old best
        // to second-best); any other score competes for second-best.
        // An exact tie with the winner therefore lands in second-best
        // with secondBest == bestScore, so the margin check below still
        // rejects ties exactly as the old two-pass version did.
        var bestOffset: (Int, Int)?
        var bestScore = Double.infinity
        var secondBestScore = Double.infinity
        let radius = options.searchRadiusPixels
        for dy in -radius...radius {
            for dx in -radius...radius {
                guard let score = patchScore(from: a, to: b, at: anchor, offset: (dx, dy)) else { continue }
                if score < bestScore {
                    secondBestScore = bestScore
                    bestScore = score
                    bestOffset = (dx, dy)
                } else if score < secondBestScore {
                    secondBestScore = score
                }
            }
        }
        guard let bestOffset else { return nil }
        guard bestScore <= options.maxMeanDifference,
              secondBestScore > bestScore + 4 else { return nil }
        return (dx: bestOffset.0, dy: bestOffset.1)
    }

    /// Mean absolute per-channel difference over the 5x5 patch
    /// (alpha weighted half). Samples with either source alpha
    /// below 8 are skipped; fewer than 9 valid samples yields
    /// nil so callers stop instead of guessing.
    private func patchScore(from a: BEN3RGBAFrame, to b: BEN3RGBAFrame, at anchor: (x: Int, y: Int),
                            offset: (dx: Int, dy: Int)) -> Double? {
        var total = 0.0
        var samples = 0
        return a.pixels.withUnsafeBytes { aRaw in
            b.pixels.withUnsafeBytes { bRaw in
                guard let aPtr = aRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let bPtr = bRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return nil }
                for dy in -Self.patchHalf...Self.patchHalf {
                    for dx in -Self.patchHalf...Self.patchHalf {
                        let ax = anchor.x + dx, ay = anchor.y + dy
                        let bx = ax + offset.dx, by = ay + offset.dy
                        guard ax >= 0, ax < a.width, ay >= 0, ay < a.height,
                              bx >= 0, bx < b.width, by >= 0, by < b.height else { continue }
                        let aBase = (ay * a.width + ax) << 2
                        let bBase = (by * b.width + bx) << 2
                        guard aPtr[aBase &+ 3] >= 8, bPtr[bBase &+ 3] >= 8 else { continue }
                        var diff = 0.0
                        diff += abs(Double(aPtr[aBase]) - Double(bPtr[bBase]))
                        diff += abs(Double(aPtr[aBase &+ 1]) - Double(bPtr[bBase &+ 1]))
                        diff += abs(Double(aPtr[aBase &+ 2]) - Double(bPtr[bBase &+ 2]))
                        diff += 0.5 * abs(Double(aPtr[aBase &+ 3]) - Double(bPtr[bBase &+ 3]))
                        total += diff
                        samples += 1
                    }
                }
                guard samples >= 9 else { return nil }
                return total / Double(samples)
            }
        }
    }

    private func sourceAlpha(_ source: BEN3RGBAFrame, x: Int, y: Int) -> UInt8 {
        source.pixels[(y * source.width + x) * 4 + 3]
    }

    // MARK: - Brush application

    /// Pixels (indices into the frame) whose centre falls
    /// inside the stroke's support radius.
    private static func touchedPixels(_ stroke: BEN3BrushStroke, width: Int, height: Int) -> Set<Int> {
        var result = Set<Int>()
        for (index, _) in influences(stroke, width: width, height: height) { result.insert(index) }
        return result
    }

    /// (pixelIndex, influence 0...1) for every pixel the brush
    /// touches, using the nearest segment of the polyline.
    static func influences(_ stroke: BEN3BrushStroke, width: Int, height: Int)
        -> [(index: Int, influence: Double)] {
        let radiusPx = max(0.5, stroke.settings.radius * Double(min(width, height)))
        let core = radiusPx * stroke.settings.hardness
        let falloff = radiusPx * (1 - stroke.settings.hardness)
        let pixelPoints = stroke.points.map {
            (x: $0.x * Double(width), y: $0.y * Double(height))
        }
        let segments: [((Double, Double), (Double, Double))] = pixelPoints.count == 1
            ? [(pixelPoints[0], pixelPoints[0])]
            : zip(pixelPoints, pixelPoints.dropFirst()).map { ($0, $1) }
        let loX = max(0, Int((pixelPoints.map(\.x).min() ?? 0).rounded(.down) - radiusPx - 1))
        let hiX = min(width - 1, Int((pixelPoints.map(\.x).max() ?? 0).rounded(.up) + radiusPx + 1))
        let loY = max(0, Int((pixelPoints.map(\.y).min() ?? 0).rounded(.down) - radiusPx - 1))
        let hiY = min(height - 1, Int((pixelPoints.map(\.y).max() ?? 0).rounded(.up) + radiusPx + 1))
        guard loX <= hiX, loY <= hiY else { return [] }
        let bboxW = hiX - loX + 1
        let bboxH = hiY - loY + 1
        // Per-segment local scan: each segment only touches its own
        // clamped bounding box, so work is O(S * segment bbox) rather
        // than O(W * H * S). Bit-exact: minSq is a pure min over the
        // same per-pixel distance computations, order-independent.
        var minSq = [Double](repeating: .infinity, count: bboxW * bboxH)
        for (a, b) in segments {
            let dx = b.0 - a.0, dy = b.1 - a.1
            let lenSq = dx * dx + dy * dy
            let segLoX = max(loX, Int(min(a.0, b.0).rounded(.down) - radiusPx - 1))
            let segHiX = min(hiX, Int(max(a.0, b.0).rounded(.up) + radiusPx + 1))
            let segLoY = max(loY, Int(min(a.1, b.1).rounded(.down) - radiusPx - 1))
            let segHiY = min(hiY, Int(max(a.1, b.1).rounded(.up) + radiusPx + 1))
            guard segLoX <= segHiX, segLoY <= segHiY else { continue }
            for y in segLoY...segHiY {
                for x in segLoX...segHiX {
                    let t = lenSq == 0 ? 0 : min(1, max(0, ((Double(x) + 0.5 - a.0) * dx + (Double(y) + 0.5 - a.1) * dy) / lenSq))
                    let px = a.0 + t * dx - (Double(x) + 0.5), py = a.1 + t * dy - (Double(y) + 0.5)
                    let localIdx = (y - loY) * bboxW + (x - loX)
                    let dSq = px * px + py * py
                    if dSq < minSq[localIdx] { minSq[localIdx] = dSq }
                }
            }
        }
        // Emit in exact row-major (y, x) order, same as before.
        var out: [(index: Int, influence: Double)] = []
        let radiusSq = radiusPx * radiusPx
        for y in loY...hiY {
            for x in loX...hiX {
                let localIdx = (y - loY) * bboxW + (x - loX)
                let dSq = minSq[localIdx]
                guard dSq <= radiusSq else { continue }
                let d = dSq.squareRoot()
                let influence: Double
                if d <= core { influence = 1 }
                else if falloff <= 0 { influence = 0 }
                else { influence = 1 - (d - core) / falloff }
                guard influence > 0 else { continue }
                out.append((index: y * width + x, influence: influence))
            }
        }
        return out
    }

    private static func apply(_ stroke: BEN3BrushStroke, strength: Double, skipManual: Set<Int>?,
                              to frame: BEN3CompositedFrame, source: BEN3RGBAFrame)
        -> BEN3CompositedFrame {
        var pixels = frame.pixels
        let isErase = stroke.settings.mode == .erase
        let frameWidth = frame.width
        let frameHeight = frame.height
        let duration = frame.duration
        let touches = influences(stroke, width: frameWidth, height: frameHeight)
        pixels.withUnsafeMutableBytes { dstRaw in
            source.pixels.withUnsafeBytes { srcRaw in
                guard let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let srcPtr = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for (index, influence) in touches {
                    if let skipManual, skipManual.contains(index) { continue }
                    let base = index << 2
                    let oldAlpha = Int(dst[base &+ 3])
                    let effective = influence * strength
                    let newAlpha: Int
                    if isErase {
                        newAlpha = Int((Double(oldAlpha) * (1 - effective)).rounded())
                    } else {
                        let srcAlpha = Int(srcPtr[base &+ 3])
                        newAlpha = min(srcAlpha, max(oldAlpha, Int((Double(srcAlpha) * effective).rounded())))
                    }
                    dst[base &+ 3] = UInt8(min(255, max(0, newAlpha)))
                    if !isErase && effective > 0 {
                        dst[base] = srcPtr[base]
                        dst[base &+ 1] = srcPtr[base &+ 1]
                        dst[base &+ 2] = srcPtr[base &+ 2]
                    }
                    if dst[base &+ 3] == 0 {
                        dst[base] = 0; dst[base &+ 1] = 0; dst[base &+ 2] = 0
                    }
                }
            }
        }
        return BEN3CompositedFrame(pixels: pixels, width: frameWidth,
                                   height: frameHeight, duration: duration)
    }

    private static func sourceAlpha(_ source: BEN3RGBAFrame, x: Int, y: Int) -> UInt8 {
        source.pixels[(y * source.width + x) * 4 + 3]
    }
}
