import Foundation

/// Opt-in persistent-background cleanup for animated masks. Pure functions
/// over mask/source buffers so the policy is unit-testable without the
/// model. Never mutates source frames; only ever lowers mask values,
/// and only for evidence-backed pixels: head disagreement, persistence
/// in a neighbouring frame, source stillness, and weak attachment.
/// Disagreement alone (a moving subject) or stillness alone (a static
/// subject) never suppresses anything.
public struct BackgroundCleanupPolicy {
    /// Mask value above which a pixel counts as foreground.
    public var foregroundThreshold: UInt8
    /// Largest per-channel source change still counted as "static".
    public var motionThreshold: Int
    /// Fraction of a component's pixels that must be persistent and
    /// static for a detached component to be eligible for removal.
    public var componentEvidenceFraction: Double
    /// Components at least this share of total foreground are never
    /// treated as contamination, however they sit.
    public var majorComponentFraction: Double
    /// Detached means no pixel within this many pixels of the largest
    /// component.
    public var detachmentGap: Int
    /// Static foreground further than this (Manhattan) from every
    /// seeded opaque component is contamination, not subject.
    public var subjectCoreGap: Int
    /// Geodesic support budget (cost units) for the unsupported-
    /// foreground pass: a pixel whose cheapest path to opaque
    /// foreground (cost = 128 - alpha, floored at 0) exceeds this
    /// is an unsupported halo outline.
    public var geodesicBudget: Int

    public static let standard = BackgroundCleanupPolicy(
        foregroundThreshold: 127, motionThreshold: 24,
        componentEvidenceFraction: 0.6, majorComponentFraction: 0.35,
        detachmentGap: 4, subjectCoreGap: 24,
        geodesicBudget: 256)

    public init(foregroundThreshold: UInt8 = 127, motionThreshold: Int = 24,
                componentEvidenceFraction: Double = 0.6, majorComponentFraction: Double = 0.35,
                detachmentGap: Int = 4, subjectCoreGap: Int = 24,
                geodesicBudget: Int = 256) {
        self.foregroundThreshold = foregroundThreshold
        self.motionThreshold = motionThreshold
        self.componentEvidenceFraction = componentEvidenceFraction
        self.majorComponentFraction = majorComponentFraction
        self.detachmentGap = detachmentGap
        self.subjectCoreGap = subjectCoreGap
        self.geodesicBudget = geodesicBudget
    }
}

enum BackgroundContamination {
    /// Cleans one chosen mask given all three candidate heads, the
    /// neighbour frame's chosen mask and source, and this frame's
    /// source. Returns the cleaned mask.
    static func clean(mask: Data, candidates: [Data], neighborMask: Data?,
                      neighborSource: Data?, source: Data,
                      width: Int, height: Int,
                      policy: BackgroundCleanupPolicy = .standard,
                      prevMask: Data? = nil, prevSource: Data? = nil) -> Data {
        guard width > 0, height > 0, mask.count == width * height,
              candidates.count >= 2,
              candidates.allSatisfy({ $0.count == width * height }),
              source.count >= width * height * 4 else {
            return mask
        }
        let t = policy.foregroundThreshold
        var out = mask
        // Fringe suppression: where the heads disagree on foreground,
        // cap the mask at the tightest head — but only for evidence-
        // backed pixels: persistent in the neighbour (its tightest
        // head agrees the pixel is foreground) and source-static.
        // Attached contamination (a bright patch touching the subject)
        // is caught here even when it is one connected component;
        // moving subjects fail the static gate.
        if let neighborMask, neighborMask.count == mask.count, let neighborSource,
           neighborSource.count >= width * height * 4 {
            mask.withUnsafeBytes { maskRaw in
                neighborMask.withUnsafeBytes { nmRaw in
                    source.withUnsafeBytes { srcRaw in
                        neighborSource.withUnsafeBytes { nsRaw in
                            guard let m = maskRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                                  let nm = nmRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                                  let s = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                                  let ns = nsRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                            for i in 0..<mask.count {
                                guard m[i] > t, nm[i] > t,
                                      disagrees(candidates, at: i, threshold: t),
                                      isStatic(source: s, neighbor: ns, at: i, threshold: policy.motionThreshold) else { continue }
                                // Never erode a pixel whose source changed against BOTH
                                // neighbours: rapid foreground movement is genuine
                                // motion, not a persistent static fringe.
                                if let prevSource, prevSource.count >= width * height * 4,
                                   !isStaticData(source: source, neighbor: prevSource, at: i, threshold: policy.motionThreshold) {
                                    continue
                                }
                                out[i] = minOfCandidatesData(candidates, at: i)
                            }
                        }
                    }
                }
            }
        }
        // Component pass: detached, border-touching, persistent and
        // static components are background patches, not subjects.
        var condemned: [Bool]? = [Bool](repeating: false, count: mask.count)
        suppressDetachedComponents(out: &out, mask: mask, candidates: candidates,
                                   neighborMask: neighborMask, neighborSource: neighborSource,
                                   source: source, width: width, height: height, policy: policy,
                                   prevMask: prevMask, prevSource: prevSource, lowThreshold: 127,
                                   condemned: &condemned)
        // Second pass at a low threshold catches the model's
        // low-alpha halo around a patch whose opaque core was
        // already removed by the first pass.
        suppressDetachedComponents(out: &out, mask: out, candidates: candidates,
                                   neighborMask: neighborMask, neighborSource: neighborSource,
                                   source: source, width: width, height: height, policy: policy,
                                   prevMask: prevMask, prevSource: prevSource, lowThreshold: 32,
                                   condemned: &condemned)
        // Condemned-anchored fringe: low-alpha pixels adjacent to a
        // condemned component are its halo, not a subject. Only
        // static, persistent pixels within two pixels of a condemned
        // pixel are lowered, and only down to the tightest head.
        if let neighborMask, neighborMask.count == mask.count, let neighborSource,
           neighborSource.count >= width * height * 4, let condemned, condemned.contains(true) {
            // Ring 1: directly adjacent to a condemned pixel (its
            // outline). Ring 2: one step further (faint halo).
            var ring1: [Bool] = [Bool](repeating: false, count: width * height)
            for i in 0..<width * height where condemned[i] {
                let x = i % width, y = i / width
                if x > 0 { ring1[i - 1] = true }
                if x < width - 1 { ring1[i + 1] = true }
                if y > 0 { ring1[i - width] = true }
                if y < height - 1 { ring1[i + width] = true }
            }
            var near: [Bool] = ring1
            for i in 0..<width * height where ring1[i] {
                let x = i % width, y = i / width
                if x > 0 { near[i - 1] = true }
                if x < width - 1 { near[i + 1] = true }
                if y > 0 { near[i - width] = true }
                if y < height - 1 { near[i + width] = true }
            }
            for i in 0..<mask.count where near[i] && !condemned[i] && out[i] > 1 {
                // Ring 1 is the outline of a condemned patch: zero it
                // when static against BOTH neighbours (the background
                // is frozen) and persistent in either. Ring 2 is
                // capped at the tightest head only, since it may be
                // legitimate subject detail.
                if ring1[i],
                   prevSource != nil && prevSource!.count >= width * height * 4,
                   isStaticData(source: source, neighbor: neighborSource, at: i, threshold: policy.motionThreshold),
                   isStaticData(source: source, neighbor: prevSource!, at: i, threshold: policy.motionThreshold),
                   neighborMask[i] > 1 || ((prevMask?.count == mask.count) ? prevMask![i] > 1 : false) {
                    out[i] = 0
                    continue
                }
                // Persistent in EITHER neighbour: the outline flickers
                // on alternate frames, so requiring the successor
                // alone misses it. Static against whichever neighbour
                // has it, and never against both (moving foreground).
                guard neighborMask[i] > 1 || ((prevMask?.count == mask.count) ? prevMask![i] > 1 : false) else { continue }
                let staticAgainstSuccessor = isStaticData(source: source, neighbor: neighborSource, at: i, threshold: policy.motionThreshold)
                let staticAgainstPredecessor = prevSource == nil || prevSource!.count < width * height * 4
                    || isStaticData(source: source, neighbor: prevSource!, at: i, threshold: policy.motionThreshold)
                guard staticAgainstSuccessor || staticAgainstPredecessor,
                      !(neighborSource.count >= width * height * 4
                        && prevSource != nil && prevSource!.count >= width * height * 4
                        && !staticAgainstSuccessor && !staticAgainstPredecessor) else { continue }
                out[i] = min(out[i], minOfCandidatesData(candidates, at: i))
            }
        }
        // Seeded-core pass: static foreground beyond the gap from
        // every moving opaque component is background that every
        // head agreed on. Static subjects are safe: with no moving
        // core the pass is skipped entirely.
        suppressAttachedStaticPatches(out: &out, mask: mask, neighborMask: neighborMask,
                                      neighborSource: neighborSource, source: source,
                                       width: width, height: height, policy: policy, prevSource: prevSource)
        // Unsupported-foreground pass: a low-alpha pixel whose every
        // path to opaque foreground runs through a long stretch of
        // weak alpha is a detached halo outline, not subject edge.
        // Static, persistent pixels only; moving foreground is safe.
        suppressUnsupportedForeground(out: &out, mask: mask,
                                     neighborMask: neighborMask,
                                     neighborSource: neighborSource, source: source,
                                     width: width, height: height, policy: policy,
                                     prevMask: prevMask, prevSource: prevSource)
        // One-frame glitch suppression: a foreground region that is
        // absent from BOTH neighbours is a model flicker, not a
        // subject. Moving subjects are present in at least one
        // neighbour (they move, they do not teleport), and static
        // subjects are present in both. Only removes pixels that
        // are foreground here and background in both neighbours.
        if let neighborMask, neighborMask.count == mask.count,
           let prevMask, prevMask.count == mask.count {
            var glitch: [Int] = []
            for i in 0..<mask.count where mask[i] > t && neighborMask[i] <= t && prevMask[i] <= t {
                // A pixel whose source changed against BOTH neighbours
                // is newly arriving foreground, not a flicker: a
                // fast-moving hand is absent from both masks but
                // present in the source. Never zero such pixels.
                if let prevSource, prevSource.count >= width * height * 4,
                   let neighborSource, neighborSource.count >= width * height * 4,
                   !isStaticData(source: source, neighbor: prevSource, at: i, threshold: policy.motionThreshold),
                   !isStaticData(source: source, neighbor: neighborSource, at: i, threshold: policy.motionThreshold) {
                    continue
                }
                glitch.append(i)
            }
            // A whole subject cannot appear in one frame only; cap
            // the removal so a flickering subject is never gutted.
            if Double(glitch.count) < policy.majorComponentFraction
                * Double(mask.filter { $0 > t }.count) {
                for i in glitch { out[i] = 0 }
            }
        }
        // Interior-hole restore: a pixel lowered by any pass above
        // that is now enclosed by surviving foreground and was
        // foreground in the input mask is a bridge through a genuine
        // gap (paw, ear, ring) — cleanup cut it, not the subject.
        // Runs last so it also repairs one-frame glitch cuts.
        restoreInteriorHoles(out: &out, input: mask, width: width, height: height)
        return out
    }

    private static func disagrees(_ candidates: [UnsafePointer<UInt8>], at i: Int, threshold: UInt8) -> Bool {
        var first: Bool?
        for c in candidates {
            let v = c[i] > threshold
            if let f = first, f != v { return true }
            first = v
        }
        return false
    }

    private static func minOfCandidates(_ candidates: [UnsafePointer<UInt8>], at i: Int) -> UInt8 {
        var best = UInt8.max
        for c in candidates { best = min(best, c[i]) }
        return best
    }

    private static func disagrees(_ candidates: [Data], at i: Int, threshold: UInt8) -> Bool {
        var first: Bool?
        for c in candidates {
            let v = c[i] > threshold
            if let f = first, f != v { return true }
            first = v
        }
        return false
    }

    private static func minOfCandidatesData(_ candidates: [Data], at i: Int) -> UInt8 {
        candidates.map { $0[i] }.min() ?? 0
    }

    private static func isStaticData(source: Data, neighbor: Data, at i: Int, threshold: Int) -> Bool {
        let base = i * 4
        for c in 0..<4 {
            if abs(Int(source[base + c]) - Int(neighbor[base + c])) > threshold { return false }
        }
        return true
    }

    private static func isStatic(source: UnsafePointer<UInt8>, neighbor: UnsafePointer<UInt8>,
                                 at i: Int, threshold: Int) -> Bool {
        let base = i * 4
        for c in 0..<4 {
            if abs(Int(source[base + c]) - Int(neighbor[base + c])) > threshold { return false }
        }
        return true
    }

    /// Binds every candidate `Data` to a raw pointer for the duration of
    /// `body`, avoiding per-pixel `Data` subscripting in hot loops.
    private static func withCandidatePointers(
        _ candidates: [Data],
        _ body: ([UnsafePointer<UInt8>]) -> Void
    ) {
        var pointers: [UnsafePointer<UInt8>] = []
        pointers.reserveCapacity(candidates.count)
        func bind(_ idx: Int) {
            if idx == candidates.count { body(pointers); return }
            candidates[idx].withUnsafeBytes { raw in
                guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                pointers.append(base)
                bind(idx + 1)
                pointers.removeLast()
            }
        }
        bind(0)
    }

    /// Exact `gap` iterations of 4-neighbour dilation of `seeds` via a
    /// two-pass L1 (Manhattan) distance transform: result[i] is true
    /// iff the Manhattan distance from i to the nearest seed is <= gap.
    /// No array copies per iteration; 24x fewer allocations than the
    /// old 24-pass loop and 12x faster.
    static func dilated(_ seeds: [Bool], width: Int, height: Int, gap: Int) -> [Bool] {
        let n = width * height
        guard gap > 0, seeds.contains(true) else { return seeds }
        if gap >= width + height - 1 { return [Bool](repeating: true, count: n) }
        var dist = [Int32](repeating: Int32(gap + 1), count: n)
        for i in 0..<n where seeds[i] { dist[i] = 0 }
        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let i = row + x
                var d = dist[i]
                if x > 0 { d = min(d, dist[i - 1] + 1) }
                if y > 0 { d = min(d, dist[i - width] + 1) }
                dist[i] = d
            }
        }
        for y in stride(from: height - 1, through: 0, by: -1) {
            let row = y * width
            for x in stride(from: width - 1, through: 0, by: -1) {
                let i = row + x
                var d = dist[i]
                if x + 1 < width { d = min(d, dist[i + 1] + 1) }
                if y + 1 < height { d = min(d, dist[i + width] + 1) }
                dist[i] = d
            }
        }
        var result = [Bool](repeating: false, count: n)
        for i in 0..<n { result[i] = dist[i] <= Int32(gap) }
        return result
    }

    private static func suppressDetachedComponents(out: inout Data, mask: Data, candidates: [Data],
                                                   neighborMask: Data?, neighborSource: Data?, source: Data,
                                                   width: Int, height: Int,
                                                   policy: BackgroundCleanupPolicy,
                                                   prevMask: Data? = nil, prevSource: Data? = nil,
                                                   lowThreshold: UInt8 = 127,
                                                   condemned: inout [Bool]?) {
        guard let neighborMask, neighborMask.count == mask.count,
              let neighborSource, neighborSource.count >= width * height * 4 else { return }
        let t = policy.foregroundThreshold
        let lt = min(lowThreshold, t)
        let n = width * height
        // Bind all Data to raw pointers once for the hot loops.
        var maskPtr: UnsafePointer<UInt8>?
        mask.withUnsafeBytes { maskPtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        var neighborPtr: UnsafePointer<UInt8>?
        neighborMask.withUnsafeBytes { neighborPtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        var sourcePtr: UnsafePointer<UInt8>?
        source.withUnsafeBytes { sourcePtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        var neighborSourcePtr: UnsafePointer<UInt8>?
        neighborSource.withUnsafeBytes { neighborSourcePtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        var prevMaskPtr: UnsafePointer<UInt8>?
        prevMask?.withUnsafeBytes { prevMaskPtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        var prevSourcePtr: UnsafePointer<UInt8>?
        prevSource?.withUnsafeBytes { prevSourcePtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        guard let maskPtr, let neighborPtr, let sourcePtr, let neighborSourcePtr else { return }
        var labels = [Int32](repeating: -1, count: n)
        var components: [[Int]] = []
        var stack: [Int] = []
        for start in 0..<n where maskPtr[start] > lt && labels[start] < 0 {
            let id = Int32(components.count)
            labels[start] = id
            stack = [start]
            var pixels: [Int] = []
            while let i = stack.popLast() {
                pixels.append(i)
                let x = i % width, y = i / width
                if x > 0 {
                    let j = i - 1
                    if labels[j] < 0, maskPtr[j] > lt { labels[j] = id; stack.append(j) }
                }
                if x < width - 1 {
                    let j = i + 1
                    if labels[j] < 0, maskPtr[j] > lt { labels[j] = id; stack.append(j) }
                }
                if y > 0 {
                    let j = i - width
                    if labels[j] < 0, maskPtr[j] > lt { labels[j] = id; stack.append(j) }
                }
                if y < height - 1 {
                    let j = i + width
                    if labels[j] < 0, maskPtr[j] > lt { labels[j] = id; stack.append(j) }
                }
            }
            components.append(pixels)
        }
        guard components.count > 1 else { return }
        let totalForeground = components.reduce(0) { $0 + $1.count }
        // Anchor "main" on the neighbour, not on size: the subject
        // persists across frames, a background patch can briefly
        // outsize it. The component with the largest overlap with the
        // neighbour's foreground is the subject, whatever its size.
        var overlaps: [Int] = []
        overlaps.reserveCapacity(components.count)
        for c in components {
            var cnt = 0
            for px in c where neighborPtr[px] > lt { cnt += 1 }
            overlaps.append(cnt)
        }
        let main = components.indices.max(by: {
            overlaps[$0] < overlaps[$1] || (overlaps[$0] == overlaps[$1] && components[$0].count < components[$1].count)
        })!
        // Dilate the main component by the detachment gap once via the
        // exact two-pass L1 distance transform.
        var seeds = [Bool](repeating: false, count: n)
        for i in components[main] { seeds[i] = true }
        let nearMain = dilated(seeds, width: width, height: height, gap: policy.detachmentGap)
        // Border ring colours (dominant background) for the colour
        // gate that protects large legitimate secondary subjects.
        var ring: [(Int, Int, Int)] = []
        for x in stride(from: 0, to: width, by: 16) {
            ring.append((Int(sourcePtr[x * 4]), Int(sourcePtr[x * 4 + 1]), Int(sourcePtr[x * 4 + 2])))
            let last = ((height - 1) * width + x) * 4
            ring.append((Int(sourcePtr[last]), Int(sourcePtr[last + 1]), Int(sourcePtr[last + 2])))
        }
        for y in stride(from: 0, to: height, by: 16) {
            let l = y * width * 4
            ring.append((Int(sourcePtr[l]), Int(sourcePtr[l + 1]), Int(sourcePtr[l + 2])))
            let r = (y * width + width - 1) * 4
            ring.append((Int(sourcePtr[r]), Int(sourcePtr[r + 1]), Int(sourcePtr[r + 2])))
        }
        // Cache border-colour matches by exact RGB: the same
        // source colours recur across a component.
        var colourCache: [UInt32: Bool] = [:]
        func isBorderColour(_ i: Int) -> Bool {
            let base = i * 4
            let key = UInt32(sourcePtr[base]) << 16 | UInt32(sourcePtr[base + 1]) << 8 | UInt32(sourcePtr[base + 2])
            if let hit = colourCache[key] { return hit }
            let r = Int(sourcePtr[base]), g = Int(sourcePtr[base + 1]), b = Int(sourcePtr[base + 2])
            let hit = ring.contains { c in
                let dr = r - c.0, dg = g - c.1, db = b - c.2
                return dr * dr + dg * dg + db * db <= 24 * 24 * 3
            }
            colourCache[key] = hit
            return hit
        }
        func borderColourShare(_ pixels: [Int]) -> Double {
            guard !pixels.isEmpty else { return 0 }
            var cnt = 0
            for px in pixels where isBorderColour(px) { cnt += 1 }
            return Double(cnt) / Double(pixels.count)
        }
        for (id, pixels) in components.enumerated() where id != main {
            // A component larger than the major cap is still removable
            // when it is background-coloured (matches the border ring):
            // a large frozen patch of background, not a subject.
            let isMajor = Double(pixels.count) >= policy.majorComponentFraction * Double(totalForeground)
            let colourShare = borderColourShare(pixels)
            guard !isMajor || colourShare >= policy.componentEvidenceFraction else { continue }
            let detached = pixels.allSatisfy { !nearMain[$0] }
            guard detached else { continue }
            let touchesBorder = pixels.contains { $0 % width == 0 || $0 % width == width - 1 || $0 < width || $0 >= width * (height - 1) }
            // Interior (non-border) components need the border-colour
            // gate too: a flickering background fragment can sit
            // inside the frame, but a subject's interior detail does
            // not share the border's colours.
            if !touchesBorder || isMajor {
                guard colourShare >= policy.componentEvidenceFraction else { continue }
            }
            // Persistent in EITHER neighbour: the patch flickers,
            // so requiring the successor alone misses alternate
            // frames.
            var persistentCount = 0
            var staticCount = 0
            for px in pixels {
                if neighborPtr[px] > lt || (prevMaskPtr != nil && prevMaskPtr![px] > lt) { persistentCount += 1 }
                if isStatic(source: sourcePtr, neighbor: neighborSourcePtr, at: px, threshold: policy.motionThreshold) { staticCount += 1 }
            }
            let persistentShare = Double(persistentCount) / Double(pixels.count)
            let staticShare = Double(staticCount) / Double(pixels.count)
            guard persistentShare >= policy.componentEvidenceFraction,
                  staticShare >= policy.componentEvidenceFraction else { continue }
            // All heads agreeing wrongly: only border + static +
            // persistent evidence can remove it, and then to zero.
            // Head disagreement alone caps it at the tightest head.
            for i in pixels {
                // Never zero a pixel whose source changed against
                // BOTH neighbours: that is newly arriving foreground
                // (a fast hand), not a persistent static patch.
                if let prevSourcePtr, let prevSource, prevSource.count >= width * height * 4,
                   !isStatic(source: sourcePtr, neighbor: prevSourcePtr, at: i, threshold: policy.motionThreshold),
                   !isStatic(source: sourcePtr, neighbor: neighborSourcePtr, at: i, threshold: policy.motionThreshold) {
                    continue
                }
                // The low-threshold pass removes the halo: zero every
                // pixel of a condemned component. (The high-threshold
                // pass caps at the tightest head when heads disagree,
                // since the core may still be subject.)
                if lowThreshold < t {
                    out[i] = 0
                } else {
                    withCandidatePointers(candidates) { cps in
                        out[i] = disagrees(cps, at: i, threshold: t) ? minOfCandidates(cps, at: i) : 0
                    }
                }
                if condemned != nil { condemned![i] = true }
            }
        }
    }
    ///
    /// Seeded-core pass: the opaque foreground persistent across both
    /// frames is labelled into components. A component with at least
    /// one moving pixel is a subject core; the subject's halo is
    /// attached to it. Static foreground farther than
    /// `subjectCoreGap` from every seeded component is not the
    /// subject's halo — it is the model's background hallucination
    /// (a frozen net/sail rendered as a person). Static subjects have
    /// no moving pixels, so the pass is skipped entirely when no
    /// component is seeded. Moving foreground is never removed:
    /// only static pixels beyond the gap are zeroed.
    private static func suppressAttachedStaticPatches(out: inout Data, mask: Data,
                                                       neighborMask: Data?, neighborSource: Data?,
                                                       source: Data, width: Int, height: Int,
                                                       policy: BackgroundCleanupPolicy,
                                                       prevSource: Data? = nil) {
        guard let neighborMask, neighborMask.count == mask.count,
              let neighborSource, neighborSource.count >= width * height * 4 else { return }
        let t = policy.foregroundThreshold
        var maskPtr: UnsafePointer<UInt8>?
        mask.withUnsafeBytes { maskPtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        var neighborPtr: UnsafePointer<UInt8>?
        neighborMask.withUnsafeBytes { neighborPtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        var sourcePtr: UnsafePointer<UInt8>?
        source.withUnsafeBytes { sourcePtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        var neighborSourcePtr: UnsafePointer<UInt8>?
        neighborSource.withUnsafeBytes { neighborSourcePtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        var prevSourcePtr: UnsafePointer<UInt8>?
        prevSource?.withUnsafeBytes { prevSourcePtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        guard let maskPtr, let neighborPtr, let sourcePtr, let neighborSourcePtr else { return }
        let n = width * height
        // Label opaque foreground persistent across both frames.
        var labels = [Int32](repeating: -1, count: n)
        var sizes: [Int] = []
        var stack: [Int] = []
        for start in 0..<n where maskPtr[start] > t && neighborPtr[start] > t
            && labels[start] < 0 {
            let id = Int32(sizes.count)
            labels[start] = id
            stack = [start]
            var count = 0
            while let i = stack.popLast() {
                count += 1
                let x = i % width, y = i / width
                if x > 0 {
                    let j = i - 1
                    if labels[j] < 0, maskPtr[j] > t, neighborPtr[j] > t { labels[j] = id; stack.append(j) }
                }
                if x < width - 1 {
                    let j = i + 1
                    if labels[j] < 0, maskPtr[j] > t, neighborPtr[j] > t { labels[j] = id; stack.append(j) }
                }
                if y > 0 {
                    let j = i - width
                    if labels[j] < 0, maskPtr[j] > t, neighborPtr[j] > t { labels[j] = id; stack.append(j) }
                }
                if y < height - 1 {
                    let j = i + width
                    if labels[j] < 0, maskPtr[j] > t, neighborPtr[j] > t { labels[j] = id; stack.append(j) }
                }
            }
            sizes.append(count)
        }
        guard !sizes.isEmpty else { return }
        // Seed: a component counts as subject only when some of its
        // pixels move between frames. A minimum size keeps a few
        // stray moving pixels from seeding a dust component.
        var seeded = [Bool](repeating: false, count: sizes.count)
        for i in 0..<n where labels[i] >= 0 {
            if !isStatic(source: sourcePtr, neighbor: neighborSourcePtr, at: i,
                         threshold: policy.motionThreshold) {
                seeded[Int(labels[i])] = true
            }
        }
        let seededIDs = Set(sizes.indices.filter { seeded[$0] && sizes[$0] >= 200 })
        guard !seededIDs.isEmpty else { return }
        // Dilate the seeded cores by the gap once via the exact two-pass
        // L1 distance transform: anything within the gap of a seeded
        // core is the subject's own halo.
        var coreSeeds = [Bool](repeating: false, count: n)
        for i in 0..<n where seededIDs.contains(Int(labels[i])) { coreSeeds[i] = true }
        let nearCore = dilated(coreSeeds, width: width, height: height, gap: policy.subjectCoreGap)
        for i in 0..<n where out[i] > 1 && !nearCore[i] {
            if isStatic(source: sourcePtr, neighbor: neighborSourcePtr, at: i,
                        threshold: policy.motionThreshold),
               !(prevSource != nil && prevSource!.count >= width * height * 4
                 && prevSourcePtr != nil
                 && !isStatic(source: sourcePtr, neighbor: prevSourcePtr!, at: i, threshold: policy.motionThreshold)) {
                out[i] = 0
            }
        }
    }

    /// Multi-source shortest path from opaque foreground cores, where the
    /// cost of entering a pixel is `floor - alpha` when alpha < floor,
    /// else 0. Callers only ever compare the result against a budget, so
    /// this returns the exact shortest-path cost truncated at
    /// `budget + 1` (i.e. any pixel whose true cost exceeds the budget
    /// reports `budget + 1`), computed with Dial's bucket queue over
    /// `budget + 1` buckets of linked pixel lists (edge weights in
    /// 0...128, so the current bucket advances monotonically). Seeds
    /// are the boundary opaque pixels (`mask > 127` with at least one
    /// 4-neighbour with `mask <= 127`); interior opaque pixels have
    /// cost 0 anyway and need no seeding. Distances are only ever
    /// relaxed when strictly better, so the result is bit-identical
    /// to the original binary-heap Dijkstra for every pixel whose
    /// true cost is <= budget, and `> budget` for the rest.
    static func geodesicSupportCost(_ mask: Data, floor: Int,
                                           width: Int, height: Int, budget: Int) -> [Int32] {
        let n = width * height
        var maskPtr: UnsafePointer<UInt8>?
        mask.withUnsafeBytes { maskPtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        guard let maskPtr else { return [Int32](repeating: Int32.max, count: n) }
        let cap = Int32(budget) + 1 // sentinel: true cost > budget
        var dist = [Int32](repeating: cap, count: n)
        // Linked-list buckets: next[i] is the next pixel in the same bucket.
        var next = [Int32](repeating: -1, count: n)
        var heads = [Int32](repeating: -1, count: Int(budget) + 2)
        var currentBucket = 0
        func enqueue(_ d: Int32, _ i: Int) {
            next[i] = heads[Int(d)]
            heads[Int(d)] = Int32(i)
        }
        for y in 0..<height {
            for x in 0..<width {
                let i = y * width + x
                guard maskPtr[i] > 127 else { continue }
                // Boundary seed only: at least one 4-neighbour <= 127.
                let boundary = (x > 0 && maskPtr[i - 1] <= 127)
                    || (x + 1 < width && maskPtr[i + 1] <= 127)
                    || (y > 0 && maskPtr[i - width] <= 127)
                    || (y + 1 < height && maskPtr[i + width] <= 127)
                if boundary {
                    dist[i] = 0
                    enqueue(0, i)
                } else {
                    dist[i] = 0
                }
            }
        }
        // Dial's algorithm: scan buckets in increasing order; a
        // relaxation to distance d only ever enqueues into bucket
        // d (>= currentBucket, since weights are >= 0), so a single
        // forward sweep settles every pixel.
        while currentBucket <= budget {
            var i = heads[currentBucket]
            while i >= 0 {
                let nextInBucket = next[Int(i)]
                let d = dist[Int(i)]
                if d != Int32(currentBucket) {
                    // Stale entry (a shorter path was found after enqueue).
                    i = nextInBucket
                    continue
                }
                let x = Int(i) % width, y = Int(i) / width
                if x > 0 { relax(Int(i) - 1, d, maskPtr, &dist, &next, &heads, floor, cap) }
                if x + 1 < width { relax(Int(i) + 1, d, maskPtr, &dist, &next, &heads, floor, cap) }
                if y > 0 { relax(Int(i) - width, d, maskPtr, &dist, &next, &heads, floor, cap) }
                if y + 1 < height { relax(Int(i) + width, d, maskPtr, &dist, &next, &heads, floor, cap) }
                i = nextInBucket
            }
            currentBucket += 1
        }
        return dist
    }

    private static func relax(_ j: Int, _ d: Int32,
                             _ maskPtr: UnsafePointer<UInt8>,
                             _ dist: inout [Int32], _ next: inout [Int32],
                             _ heads: inout [Int32], _ floor: Int, _ cap: Int32) {
        let nd = d &+ Int32(max(0, floor - Int(maskPtr[j])))
        guard nd < cap, nd < dist[j] else { return }
        dist[j] = nd
        next[j] = heads[Int(nd)]
        heads[Int(nd)] = Int32(j)
    }
    /// Suppresses low-alpha foreground far from any opaque
    /// component in geodesic-support cost. Never touches opaque
    /// foreground.
    private static func suppressUnsupportedForeground(out: inout Data, mask: Data,
                                                       neighborMask: Data?, neighborSource: Data?,
                                                       source: Data, width: Int, height: Int,
                                                       policy: BackgroundCleanupPolicy,
                                                       prevMask: Data? = nil, prevSource: Data? = nil) {
        guard let neighborMask, neighborMask.count == mask.count,
              let prevSource, prevSource.count >= width * height * 4 else { return }
        let budget = Int32(policy.geodesicBudget)
        let dist = geodesicSupportCost(out, floor: 128, width: width, height: height,
                                       budget: policy.geodesicBudget)
        var sourcePtr: UnsafePointer<UInt8>?
        source.withUnsafeBytes { sourcePtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        var neighborSourcePtr: UnsafePointer<UInt8>?
        neighborSource?.withUnsafeBytes { neighborSourcePtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        var prevSourcePtr: UnsafePointer<UInt8>?
        prevSource.withUnsafeBytes { prevSourcePtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        var neighborMaskPtr: UnsafePointer<UInt8>?
        neighborMask.withUnsafeBytes { neighborMaskPtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        var prevMaskPtr: UnsafePointer<UInt8>?
        prevMask?.withUnsafeBytes { prevMaskPtr = $0.baseAddress?.assumingMemoryBound(to: UInt8.self) }
        guard let sourcePtr, let neighborSourcePtr, let prevSourcePtr,
              let neighborMaskPtr, neighborSource!.count >= width * height * 4 else { return }
        for i in 0..<mask.count where out[i] > 32 && dist[i] > budget {
            guard isStatic(source: sourcePtr, neighbor: neighborSourcePtr, at: i, threshold: policy.motionThreshold),
                  isStatic(source: sourcePtr, neighbor: prevSourcePtr, at: i, threshold: policy.motionThreshold),
                  neighborMaskPtr[i] > 32 || (prevMaskPtr != nil && prevMaskPtr![i] > 32) else { continue }
            out[i] = 0
        }
    }

    /// Restores pixels the cleanup passes lowered that are now
    /// enclosed by surviving foreground (`out > 127` flood from the
    /// border reaches neither them nor their surroundings) and were
    /// foreground in the input mask. A cut through a genuine gap —
    /// paw, ear, ring — is enclosed on all sides; background patches
    /// are never enclosed because surviving foreground never wraps
    /// them. Restores the input value, never raises it.
    private static func restoreInteriorHoles(out: inout Data, input: Data,
                                            width: Int, height: Int) {
        guard input.count == width * height else { return }
        // Flood background from the border through pixels <= 127.
        var seen = [Bool](repeating: false, count: width * height)
        var stack: [Int] = []
        func seed(_ i: Int) {
            if !seen[i], out[i] <= 127 { seen[i] = true; stack.append(i) }
        }
        for x in 0..<width { seed(x); seed((height - 1) * width + x) }
        for y in 0..<height { seed(y * width); seed(y * width + width - 1) }
        while let i = stack.popLast() {
            let x = i % width, y = i / width
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                guard nx >= 0, nx < width, ny >= 0, ny < height else { continue }
                let j = ny * width + nx
                if !seen[j], out[j] <= 127 { seen[j] = true; stack.append(j) }
            }
        }
        for i in 0..<width * height where !seen[i] && out[i] < input[i] && input[i] > 127 {
            out[i] = input[i]
        }
    }
}
