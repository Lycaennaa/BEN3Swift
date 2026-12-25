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
        let n = width * height
        var out = mask
        let prevSourceValid = prevSource.map { $0.count >= n * 4 } ?? false
        let validNeighborMask = (neighborMask?.count == n) ? neighborMask : nil
        let validNeighborSource = (neighborSource != nil && neighborSource!.count >= n * 4) ? neighborSource : nil
        func withOptBytes(_ data: Data?, _ body: (UnsafePointer<UInt8>?) -> Void) {
            if let data {
                data.withUnsafeBytes { raw in
                    body(raw.baseAddress?.assumingMemoryBound(to: UInt8.self))
                }
            } else {
                body(nil)
            }
        }
        func withCandidatePointers(_ items: [Data], _ body: ([UnsafePointer<UInt8>]) -> Void) {
            var ptrs: [UnsafePointer<UInt8>] = []
            ptrs.reserveCapacity(items.count)
            func bind(_ idx: Int) {
                if idx == items.count { body(ptrs); return }
                items[idx].withUnsafeBytes { raw in
                    guard let p = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                    ptrs.append(p)
                    bind(idx + 1)
                    ptrs.removeLast()
                }
            }
            bind(0)
        }
        // Scope every raw pointer strictly inside its `withUnsafeBytes` closure
        // so inline/small `Data` buffers are never accessed out of scope.
        mask.withUnsafeBytes { maskRaw in
            source.withUnsafeBytes { sourceRaw in
                withOptBytes(validNeighborMask) { neighborMaskPtr in
                    withOptBytes(validNeighborSource) { neighborSourcePtr in
                        withOptBytes(prevMask) { prevMaskPtr in
                            withOptBytes(prevSource) { prevSourcePtr in
                                withCandidatePointers(candidates) { candidatePtrs in
                                    out.withUnsafeMutableBytes { outRaw in
                                        guard let outPtr = outRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                                              let maskPtr = maskRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                                              let sourcePtr = sourceRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            // Fringe suppression: where the heads disagree on foreground,
            // cap the mask at the tightest head — but only for evidence-
            // backed pixels: persistent in the neighbour (its tightest
            // head agrees the pixel is foreground) and source-static.
            // Attached contamination (a bright patch touching the subject)
            // is caught here even when it is one connected component;
            // moving subjects fail the static gate.
            if let neighborMaskPtr, let neighborSourcePtr {
                for i in 0..<n where maskPtr[i] > t && neighborMaskPtr[i] > t
                    && disagrees(candidatePtrs, at: i, threshold: t)
                    && isStatic(source: sourcePtr, neighbor: neighborSourcePtr, at: i,
                                threshold: policy.motionThreshold) {
                    // Never erode a pixel whose source changed against BOTH
                    // neighbours: rapid foreground movement is genuine
                    // motion, not a persistent static fringe.
                    if prevSourceValid, let prevSourcePtr,
                       !isStatic(source: sourcePtr, neighbor: prevSourcePtr, at: i,
                                 threshold: policy.motionThreshold) {
                        continue
                    }
                    outPtr[i] = minOfCandidates(candidatePtrs, at: i)
                }
            }
            // Component pass: detached, border-touching, persistent and
            // static components are background patches, not subjects.
            var condemned: [UInt8] = [UInt8](repeating: 0, count: n)
            if let neighborMaskPtr, let neighborSourcePtr {
                suppressDetachedComponents(out: outPtr, mask: maskPtr, candidates: candidatePtrs,
                                           neighborMask: neighborMaskPtr, neighborSource: neighborSourcePtr,
                                           source: sourcePtr, prevMask: prevMaskPtr,
                                           prevSource: prevSourcePtr, prevSourceValid: prevSourceValid,
                                           width: width, height: height, policy: policy,
                                           lowThreshold: 127, condemned: &condemned)
            }
            // Second pass at a low threshold catches the model's
            // low-alpha halo around a patch whose opaque core was
            // already removed by the first pass.
            if let neighborMaskPtr, let neighborSourcePtr {
                suppressDetachedComponents(out: outPtr, mask: outPtr, candidates: candidatePtrs,
                                           neighborMask: neighborMaskPtr, neighborSource: neighborSourcePtr,
                                           source: sourcePtr, prevMask: prevMaskPtr,
                                           prevSource: prevSourcePtr, prevSourceValid: prevSourceValid,
                                           width: width, height: height, policy: policy,
                                           lowThreshold: 32, condemned: &condemned)
            }
            // Condemned-anchored fringe: low-alpha pixels adjacent to a
            // condemned component are its halo, not a subject. Only
            // static, persistent pixels within two pixels of a condemned
            // pixel are lowered, and only down to the tightest head.
            if let neighborMaskPtr, let neighborSourcePtr, condemned.contains(1) {
                // Ring 1: directly adjacent to a condemned pixel (its
                // outline). Ring 2: one step further (faint halo).
                var ring1 = [UInt8](repeating: 0, count: n)
                ring1.withUnsafeMutableBufferPointer { r1 in
                    for y in 0..<height {
                        let row = y * width
                        for x in 0..<width {
                            let i = row + x
                            guard r1[i] == 0 || condemned[i] != 0 else { continue }
                            guard condemned[i] != 0 else { continue }
                            if x > 0 { r1[i - 1] = 1 }
                            if x < width - 1 { r1[i + 1] = 1 }
                            if y > 0 { r1[i - width] = 1 }
                            if y < height - 1 { r1[i + width] = 1 }
                        }
                    }
                }
                var near = ring1
                near.withUnsafeMutableBufferPointer { nr in
                    for y in 0..<height {
                        let row = y * width
                        for x in 0..<width {
                            let i = row + x
                            guard ring1[i] != 0 else { continue }
                            if x > 0 { nr[i - 1] = 1 }
                            if x < width - 1 { nr[i + 1] = 1 }
                            if y > 0 { nr[i - width] = 1 }
                            if y < height - 1 { nr[i + width] = 1 }
                        }
                    }
                }
                ring1.withUnsafeBufferPointer { r1 in
                    near.withUnsafeBufferPointer { nr in
                        for y in 0..<height {
                            let row = y * width
                            for x in 0..<width {
                                let i = row + x
                                guard nr[i] != 0, condemned[i] == 0, outPtr[i] > 1 else { continue }
                                // Ring 1 is the outline of a condemned patch: zero it
                                // when static against BOTH neighbours (the background
                                // is frozen) and persistent in either. Ring 2 is
                                // capped at the tightest head only, since it may be
                                // legitimate subject detail.
                                let persistent = neighborMaskPtr[i] > 1
                                    || (prevMask?.count == n && prevMaskPtr.map { $0[i] > 1 } ?? false)
                                if r1[i] != 0,
                                   prevSourceValid, let prevSourcePtr,
                                   isStatic(source: sourcePtr, neighbor: neighborSourcePtr, at: i,
                                            threshold: policy.motionThreshold),
                                   isStatic(source: sourcePtr, neighbor: prevSourcePtr, at: i,
                                            threshold: policy.motionThreshold),
                                   persistent {
                                    outPtr[i] = 0
                                    continue
                                }
                                // Persistent in EITHER neighbour: the outline flickers
                                // on alternate frames, so requiring the successor
                                // alone misses it. Static against whichever neighbour
                                // has it, and never against both (moving foreground).
                                guard persistent else { continue }
                                let staticAgainstSuccessor = isStatic(
                                    source: sourcePtr, neighbor: neighborSourcePtr, at: i,
                                    threshold: policy.motionThreshold)
                                let staticAgainstPredecessor = !prevSourceValid
                                    || (prevSourcePtr.map {
                                        isStatic(source: sourcePtr, neighbor: $0, at: i,
                                                 threshold: policy.motionThreshold)
                                    } ?? true)
                                guard staticAgainstSuccessor || staticAgainstPredecessor,
                                      !(prevSourceValid
                                        && !staticAgainstSuccessor && !staticAgainstPredecessor) else { continue }
                                outPtr[i] = min(outPtr[i], minOfCandidates(candidatePtrs, at: i))
                        }
                    }
                }
            }
            }
            // Seeded-core pass: static foreground beyond the gap from
            // every moving opaque component is background that every
            // head agreed on. Static subjects are safe: with no moving
            // core the pass is skipped entirely.
            if let neighborMaskPtr, let neighborSourcePtr {
                suppressAttachedStaticPatches(out: outPtr, mask: maskPtr,
                                              neighborMask: neighborMaskPtr,
                                              neighborSource: neighborSourcePtr,
                                              source: sourcePtr,
                                              prevSource: prevSourcePtr,
                                              prevSourceValid: prevSourceValid,
                                              width: width, height: height, policy: policy)
            }
            // Unsupported-foreground pass: a low-alpha pixel whose every
            // path to opaque foreground runs through a long stretch of
            // weak alpha is a detached halo outline, not subject edge.
            // Static, persistent pixels only; moving foreground is safe.
            if let neighborMaskPtr, let neighborSourcePtr, let prevSourcePtr, prevSourceValid {
                suppressUnsupportedForeground(out: outPtr, neighborMask: neighborMaskPtr,
                                              neighborSource: neighborSourcePtr, source: sourcePtr,
                                              prevMask: prevMaskPtr, prevSource: prevSourcePtr,
                                              width: width, height: height, policy: policy)
            }
            // One-frame glitch suppression: a foreground region that is
            // absent from BOTH neighbours is a model flicker, not a
            // subject. Moving subjects are present in at least one
            // neighbour (they move, they do not teleport), and static
            // subjects are present in both. Only removes pixels that
            // are foreground here and background in both neighbours.
            if let neighborMaskPtr, let prevMaskPtr, prevMask?.count == n {
                var glitch: [Int] = []
                for y in 0..<height {
                    let row = y * width
                    for x in 0..<width {
                        let i = row + x
                        guard maskPtr[i] > t, neighborMaskPtr[i] <= t, prevMaskPtr[i] <= t else { continue }
                        // A pixel whose source changed against BOTH neighbours
                        // is newly arriving foreground, not a flicker: a
                        // fast-moving hand is absent from both masks but
                        // present in the source. Never zero such pixels.
                        if prevSourceValid, let neighborSourcePtr, let prevSourcePtr,
                           !isStatic(source: sourcePtr, neighbor: prevSourcePtr, at: i,
                                     threshold: policy.motionThreshold),
                           !isStatic(source: sourcePtr, neighbor: neighborSourcePtr, at: i,
                                     threshold: policy.motionThreshold) {
                            continue
                        }
                        glitch.append(i)
                    }
                }
                // A whole subject cannot appear in one frame only; cap
                // the removal so a flickering subject is never gutted.
                var foregroundCount = 0
                for i in 0..<n where maskPtr[i] > t { foregroundCount += 1 }
                if Double(glitch.count) < policy.majorComponentFraction
                    * Double(foregroundCount) {
                    for i in glitch { outPtr[i] = 0 }
                }
            }
            // Interior-hole restore: a pixel lowered by any pass above
            // that is now enclosed by surviving foreground and was
            // foreground in the input mask is a bridge through a genuine
            // gap (paw, ear, ring) — cleanup cut it, not the subject.
            // Runs last so it also repairs one-frame glitch cuts.
            restoreInteriorHoles(out: outPtr, input: maskPtr, width: width, height: height)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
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

    private static func isStatic(source: UnsafePointer<UInt8>, neighbor: UnsafePointer<UInt8>,
                                 at i: Int, threshold: Int) -> Bool {
        let base = i * 4
        // Byte-identical pixels are static for any non-negative
        // threshold; one 32-bit load replaces four channel checks.
        if threshold >= 0,
           UnsafeRawPointer(source).advanced(by: base).loadUnaligned(as: UInt32.self)
               == UnsafeRawPointer(neighbor).advanced(by: base).loadUnaligned(as: UInt32.self) {
            return true
        }
        if abs(Int(source[base]) - Int(neighbor[base])) > threshold { return false }
        if abs(Int(source[base &+ 1]) - Int(neighbor[base &+ 1])) > threshold { return false }
        if abs(Int(source[base &+ 2]) - Int(neighbor[base &+ 2])) > threshold { return false }
        if abs(Int(source[base &+ 3]) - Int(neighbor[base &+ 3])) > threshold { return false }
        return true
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
        var result = [Bool](repeating: false, count: n)
        seeds.withUnsafeBytes { sRaw in
            result.withUnsafeMutableBytes { rRaw in
                guard let sBase = sRaw.baseAddress, let rBase = rRaw.baseAddress else { return }
                dilatedCore(UnsafeRawPointer(sBase).assumingMemoryBound(to: UInt8.self),
                            width: width, height: height, gap: gap,
                            out: UnsafeMutableRawPointer(rBase).assumingMemoryBound(to: UInt8.self))
            }
        }
        return result
    }

    /// `[UInt8]` twin of `dilated` (non-zero seed / result byte) for
    /// internal passes that already work in bytes.
    private static func dilated(_ seeds: [UInt8], width: Int, height: Int, gap: Int) -> [UInt8] {
        let n = width * height
        guard gap > 0, seeds.contains(where: { $0 != 0 }) else { return seeds }
        if gap >= width + height - 1 { return [UInt8](repeating: 1, count: n) }
        var result = [UInt8](repeating: 0, count: n)
        seeds.withUnsafeBytes { sRaw in
            result.withUnsafeMutableBytes { rRaw in
                guard let sBase = sRaw.baseAddress, let rBase = rRaw.baseAddress else { return }
                dilatedCore(UnsafeRawPointer(sBase).assumingMemoryBound(to: UInt8.self),
                            width: width, height: height, gap: gap,
                            out: UnsafeMutableRawPointer(rBase).assumingMemoryBound(to: UInt8.self))
            }
        }
        return result
    }

    /// Shared two-pass L1 distance transform over raw bytes: `seeds`
    /// non-zero marks a seed, `out` receives 1 where the Manhattan
    /// distance to the nearest seed is <= `gap`. `dist` is scratch;
    /// `seeds` / `out` must have `width * height` bytes.
    private static func dilatedCore(_ seeds: UnsafePointer<UInt8>,
                                    width: Int, height: Int, gap: Int,
                                    out: UnsafeMutablePointer<UInt8>) {
        let n = width * height
        var dist = [Int32](repeating: Int32(gap + 1), count: n)
        dist.withUnsafeMutableBufferPointer { dp in
            for i in 0..<n where seeds[i] != 0 { dp[i] = 0 }
            for y in 0..<height {
                let row = y * width
                for x in 0..<width {
                    let i = row + x
                    var d = dp[i]
                    if x > 0 { let v = dp[i - 1] &+ 1; if v < d { d = v } }
                    if y > 0 { let v = dp[i - width] &+ 1; if v < d { d = v } }
                    dp[i] = d
                }
            }
            for y in stride(from: height - 1, through: 0, by: -1) {
                let row = y * width
                for x in stride(from: width - 1, through: 0, by: -1) {
                    let i = row + x
                    var d = dp[i]
                    if x + 1 < width { let v = dp[i + 1] &+ 1; if v < d { d = v } }
                    if y + 1 < height { let v = dp[i + width] &+ 1; if v < d { d = v } }
                    dp[i] = d
                }
            }
            let cap = Int32(gap)
            for i in 0..<n { out[i] = dp[i] <= cap ? 1 : 0 }
        }
    }

    private static func suppressDetachedComponents(out: UnsafeMutablePointer<UInt8>,
                                                   mask: UnsafePointer<UInt8>,
                                                   candidates: [UnsafePointer<UInt8>],
                                                   neighborMask: UnsafePointer<UInt8>,
                                                   neighborSource: UnsafePointer<UInt8>,
                                                   source: UnsafePointer<UInt8>,
                                                   prevMask: UnsafePointer<UInt8>?,
                                                   prevSource: UnsafePointer<UInt8>?,
                                                   prevSourceValid: Bool,
                                                   width: Int, height: Int,
                                                   policy: BackgroundCleanupPolicy,
                                                   lowThreshold: UInt8,
                                                   condemned: inout [UInt8]) {
        let t = policy.foregroundThreshold
        let lt = min(lowThreshold, t)
        let n = width * height
        var labels = [Int32](repeating: -1, count: n)
        var components: [[Int]] = []
        var stack: [Int32] = []
        stack.reserveCapacity(n)
        labels.withUnsafeMutableBufferPointer { labelBuf in
                guard let labelPtr = labelBuf.baseAddress else { return }
                for start in 0..<n where mask[start] > lt && labelPtr[start] < 0 {
                    let id = Int32(components.count)
                    labelPtr[start] = id
                    stack.removeAll(keepingCapacity: true)
                    stack.append(Int32(start))
                    var pixels: [Int] = []
                    while let i32 = stack.popLast() {
                        let i = Int(i32)
                        pixels.append(i)
                        let y = i / width
                        let x = i - y * width
                        if x > 0 {
                            let j = i - 1
                            if labelPtr[j] < 0, mask[j] > lt { labelPtr[j] = id; stack.append(Int32(j)) }
                        }
                        if x < width - 1 {
                            let j = i + 1
                            if labelPtr[j] < 0, mask[j] > lt { labelPtr[j] = id; stack.append(Int32(j)) }
                        }
                        if y > 0 {
                            let j = i - width
                            if labelPtr[j] < 0, mask[j] > lt { labelPtr[j] = id; stack.append(Int32(j)) }
                        }
                        if y < height - 1 {
                            let j = i + width
                            if labelPtr[j] < 0, mask[j] > lt { labelPtr[j] = id; stack.append(Int32(j)) }
                        }
                    }
                    components.append(pixels)
                }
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
                for px in c where neighborMask[px] > lt { cnt += 1 }
                overlaps.append(cnt)
            }
            // `components.count > 1` was guarded above, so a maximum exists.
            guard let main = components.indices.max(by: {
                overlaps[$0] < overlaps[$1] || (overlaps[$0] == overlaps[$1] && components[$0].count < components[$1].count)
            }) else { return }
            // Dilate the main component by the detachment gap once via the
            // exact two-pass L1 distance transform.
            var seeds = [UInt8](repeating: 0, count: n)
            for i in components[main] { seeds[i] = 1 }
            let nearMain = dilated(seeds, width: width, height: height, gap: policy.detachmentGap)
            // Border ring colours (dominant background) for the colour
            // gate that protects large legitimate secondary subjects.
            // Deduplicated: the same few colours recur across the ring.
            var seenRing: Set<UInt32> = []
            seenRing.reserveCapacity(256)
            var ringR: [Int32] = []
            var ringG: [Int32] = []
            var ringB: [Int32] = []
            func appendRing(_ byteOffset: Int) {
                let r = Int32(source[byteOffset]), g = Int32(source[byteOffset &+ 1]), b = Int32(source[byteOffset &+ 2])
                let key = UInt32(bitPattern: r) << 16 | UInt32(bitPattern: g) << 8 | UInt32(bitPattern: b)
                if seenRing.insert(key).inserted {
                    ringR.append(r); ringG.append(g); ringB.append(b)
                }
            }
            for x in stride(from: 0, to: width, by: 16) {
                appendRing(x * 4)
                appendRing(((height - 1) * width + x) * 4)
            }
            for y in stride(from: 0, to: height, by: 16) {
                appendRing(y * width * 4)
                appendRing((y * width + width - 1) * 4)
            }
            let ringCount = ringR.count
            // Cache border-colour matches by exact RGB: the same
            // source colours recur across a component.
            var colourCache: [UInt32: Bool] = [:]
            func isBorderColour(_ i: Int) -> Bool {
                let base = i * 4
                let key = UInt32(source[base]) << 16 | UInt32(source[base &+ 1]) << 8 | UInt32(source[base &+ 2])
                if let hit = colourCache[key] { return hit }
                let r = Int32(source[base]), g = Int32(source[base &+ 1]), b = Int32(source[base &+ 2])
                var hit = false
                for k in 0..<ringCount {
                    let dr = Int(r - ringR[k]), dg = Int(g - ringG[k]), db = Int(b - ringB[k])
                    // Bounding-box rejection: a single channel off by
                    // >= 42 already exceeds 24*24*3 (42*42 = 1764).
                    if abs(dr) > 41 || abs(dg) > 41 || abs(db) > 41 { continue }
                    if dr * dr + dg * dg + db * db <= 24 * 24 * 3 { hit = true; break }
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
                // Cheapest rejection first: an attached component can
                // never be condemned, whatever its colours.
                let detached = pixels.allSatisfy { nearMain[$0] == 0 }
                guard detached else { continue }
                let touchesBorder = pixels.contains {
                    $0 < width || $0 >= n - width || $0 % width == 0 || $0 % width == width - 1
                }
                // A component larger than the major cap is still removable
                // when it is background-coloured (matches the border ring):
                // a large frozen patch of background, not a subject.
                let isMajor = Double(pixels.count) >= policy.majorComponentFraction * Double(totalForeground)
                // Colour share is only ever consulted for major or
                // interior components; skip the scan otherwise.
                if isMajor || !touchesBorder {
                    guard borderColourShare(pixels) >= policy.componentEvidenceFraction else { continue }
                }
                // Persistent in EITHER neighbour: the patch flickers,
                // so requiring the successor alone misses alternate
                // frames.
                var persistentCount = 0
                var staticCount = 0
                for px in pixels {
                    if neighborMask[px] > lt || (prevMask != nil && prevMask![px] > lt) { persistentCount += 1 }
                    if isStatic(source: source, neighbor: neighborSource, at: px,
                               threshold: policy.motionThreshold) { staticCount += 1 }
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
                    if prevSourceValid, let prevSourcePtr = prevSource,
                       !isStatic(source: source, neighbor: prevSourcePtr, at: i,
                                 threshold: policy.motionThreshold),
                       !isStatic(source: source, neighbor: neighborSource, at: i,
                                 threshold: policy.motionThreshold) {
                        continue
                    }
                    // The low-threshold pass removes the halo: zero every
                    // pixel of a condemned component. (The high-threshold
                    // pass caps at the tightest head when heads disagree,
                    // since the core may still be subject.)
                    if lowThreshold < t {
                        out[i] = 0
                    } else {
                        out[i] = disagrees(candidates, at: i, threshold: t) ? minOfCandidates(candidates, at: i) : 0
                    }
                    condemned[i] = 1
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
        private static func suppressAttachedStaticPatches(out: UnsafeMutablePointer<UInt8>,
                                                           mask: UnsafePointer<UInt8>,
                                                           neighborMask: UnsafePointer<UInt8>,
                                                           neighborSource: UnsafePointer<UInt8>,
                                                           source: UnsafePointer<UInt8>,
                                                           prevSource: UnsafePointer<UInt8>?,
                                                           prevSourceValid: Bool,
                                                           width: Int, height: Int,
                                                           policy: BackgroundCleanupPolicy) {
            let t = policy.foregroundThreshold
            let n = width * height
            // Label opaque foreground persistent across both frames.
            var labels = [Int32](repeating: -1, count: n)
            var sizes: [Int] = []
            var stack: [Int32] = []
            stack.reserveCapacity(n)
            labels.withUnsafeMutableBufferPointer { labelBuf in
                guard let labelPtr = labelBuf.baseAddress else { return }
                for start in 0..<n where mask[start] > t && neighborMask[start] > t
                        && labelPtr[start] < 0 {
                        let id = Int32(sizes.count)
                        labelPtr[start] = id
                    stack.removeAll(keepingCapacity: true)
                    stack.append(Int32(start))
                    var count = 0
                    while let i32 = stack.popLast() {
                        let i = Int(i32)
                        count += 1
                        let y = i / width
                        let x = i - y * width
                        if x > 0 {
                            let j = i - 1
                            if labelPtr[j] < 0, mask[j] > t, neighborMask[j] > t { labelPtr[j] = id; stack.append(Int32(j)) }
                        }
                        if x < width - 1 {
                            let j = i + 1
                            if labelPtr[j] < 0, mask[j] > t, neighborMask[j] > t { labelPtr[j] = id; stack.append(Int32(j)) }
                        }
                        if y > 0 {
                            let j = i - width
                            if labelPtr[j] < 0, mask[j] > t, neighborMask[j] > t { labelPtr[j] = id; stack.append(Int32(j)) }
                        }
                        if y < height - 1 {
                            let j = i + width
                            if labelPtr[j] < 0, mask[j] > t, neighborMask[j] > t { labelPtr[j] = id; stack.append(Int32(j)) }
                        }
                    }
                        sizes.append(count)
                }
            }
        guard !sizes.isEmpty else { return }
        // Seed: a component counts as subject only when some of its
        // pixels move between frames. A minimum size keeps a few
        // stray moving pixels from seeding a dust component.
        var seeded = [Bool](repeating: false, count: sizes.count)
        for i in 0..<n where labels[i] >= 0 {
            if !isStatic(source: source, neighbor: neighborSource, at: i,
                         threshold: policy.motionThreshold) {
                seeded[Int(labels[i])] = true
            }
        }
        let seededIDs = Set(sizes.indices.filter { seeded[$0] && sizes[$0] >= 200 })
        guard !seededIDs.isEmpty else { return }
        // Dilate the seeded cores by the gap once via the exact two-pass
        // L1 distance transform: anything within the gap of a seeded
        // core is the subject's own halo.
        var coreSeeds = [UInt8](repeating: 0, count: n)
        for i in 0..<n where seededIDs.contains(Int(labels[i])) { coreSeeds[i] = 1 }
        let nearCore = dilated(coreSeeds, width: width, height: height, gap: policy.subjectCoreGap)
        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let i = row + x
                guard out[i] > 1, nearCore[i] == 0 else { continue }
                var arriving = false
                if prevSourceValid, let prevPtr = prevSource,
                   !isStatic(source: source, neighbor: prevPtr, at: i,
                             threshold: policy.motionThreshold) {
                    arriving = true
                }
                if isStatic(source: source, neighbor: neighborSource, at: i,
                            threshold: policy.motionThreshold), !arriving {
                    out[i] = 0
                }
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
        mask.withUnsafeBytes { raw in
            guard let maskPtr = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                return [Int32](repeating: Int32.max, count: width * height)
            }
            return geodesicSupportCost(maskPtr, count: width * height, floor: floor,
                                       width: width, height: height, budget: budget)
        }
    }

    /// Pointer form of `geodesicSupportCost` for internal callers that
    /// already hold the mask buffer.
    private static func geodesicSupportCost(_ maskPtr: UnsafePointer<UInt8>, count n: Int,
                                           floor: Int, width: Int, height: Int, budget: Int) -> [Int32] {
        let cap = Int32(budget) + 1 // sentinel: true cost > budget
        var dist = [Int32](repeating: cap, count: n)
        // Linked-list buckets: next[i] is the next pixel in the same bucket.
        var next = [Int32](repeating: -1, count: n)
        var heads = [Int32](repeating: -1, count: Int(budget) + 2)
        dist.withUnsafeMutableBufferPointer { distBuf in
            next.withUnsafeMutableBufferPointer { nextBuf in
                heads.withUnsafeMutableBufferPointer { headsBuf in
                    guard let distPtr = distBuf.baseAddress,
                          let nextPtr = nextBuf.baseAddress,
                          let headsPtr = headsBuf.baseAddress else { return }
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
                    distPtr[i] = 0
                    nextPtr[i] = headsPtr[0]
                    headsPtr[0] = Int32(i)
                } else {
                    distPtr[i] = 0
                }
            }
        }
        // Power-of-two widths index x/y with a shift/mask instead of a
        // division per popped pixel.
        let widthIsPow2 = width != 0 && (width & (width - 1)) == 0
        let widthShift = widthIsPow2 ? width.trailingZeroBitCount : 0
        func relax(_ j: Int, _ d: Int32) {
            let nd = d &+ Int32(max(0, floor - Int(maskPtr[j])))
            guard nd < cap, nd < distPtr[j] else { return }
            distPtr[j] = nd
            nextPtr[j] = headsPtr[Int(nd)]
            headsPtr[Int(nd)] = Int32(j)
        }
        // Dial's algorithm: scan buckets in increasing order; a
        // relaxation to distance d only ever enqueues into bucket
        // d (>= currentBucket, since weights are >= 0), so a single
        // forward sweep settles every pixel.
        var currentBucket = 0
        while currentBucket <= budget {
            var i = headsPtr[currentBucket]
            while i >= 0 {
                let nextInBucket = nextPtr[Int(i)]
                let d = distPtr[Int(i)]
                if d != Int32(currentBucket) {
                    // Stale entry (a shorter path was found after enqueue).
                    i = nextInBucket
                    continue
                }
                let idx = Int(i)
                let x: Int, y: Int
                if widthIsPow2 {
                    y = idx >> widthShift
                    x = idx & (width - 1)
                } else {
                    y = idx / width
                    x = idx - y * width
                }
                if x > 0 { relax(idx - 1, d) }
                if x + 1 < width { relax(idx + 1, d) }
                if y > 0 { relax(idx - width, d) }
                if y + 1 < height { relax(idx + width, d) }
                i = nextInBucket
            }
            currentBucket += 1
        }
                }
            }
        }
        return dist
    }
    /// Suppresses low-alpha foreground far from any opaque
    /// component in geodesic-support cost. Never touches opaque
    /// foreground.
    private static func suppressUnsupportedForeground(out: UnsafeMutablePointer<UInt8>,
                                                       neighborMask: UnsafePointer<UInt8>,
                                                       neighborSource: UnsafePointer<UInt8>,
                                                       source: UnsafePointer<UInt8>,
                                                       prevMask: UnsafePointer<UInt8>?,
                                                       prevSource: UnsafePointer<UInt8>,
                                                       width: Int, height: Int,
                                                       policy: BackgroundCleanupPolicy) {
        let n = width * height
        let budget = Int32(policy.geodesicBudget)
        let dist = geodesicSupportCost(out, count: n, floor: 128,
                                       width: width, height: height,
                                       budget: policy.geodesicBudget)
        for i in 0..<n where out[i] > 32 && dist[i] > budget {
            guard isStatic(source: source, neighbor: neighborSource, at: i,
                           threshold: policy.motionThreshold),
                  isStatic(source: source, neighbor: prevSource, at: i,
                           threshold: policy.motionThreshold),
                  neighborMask[i] > 32 || (prevMask != nil && prevMask![i] > 32) else { continue }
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
    private static func restoreInteriorHoles(out: UnsafeMutablePointer<UInt8>,
                                             input: UnsafePointer<UInt8>,
                                             width: Int, height: Int) {
        let n = width * height
        // Flood background from the border through pixels <= 127.
        var seen = [UInt8](repeating: 0, count: n)
        var stack: [Int32] = []
        stack.reserveCapacity(n)
        seen.withUnsafeMutableBufferPointer { sp in
            func seed(_ i: Int) {
                if sp[i] == 0, out[i] <= 127 { sp[i] = 1; stack.append(Int32(i)) }
            }
            for x in 0..<width { seed(x); seed((height - 1) * width + x) }
            for y in 0..<height { seed(y * width); seed(y * width + width - 1) }
            while let i32 = stack.popLast() {
                let i = Int(i32)
                let y = i / width
                let x = i - y * width
                if x > 0 {
                    let j = i - 1
                    if sp[j] == 0, out[j] <= 127 { sp[j] = 1; stack.append(Int32(j)) }
                }
                if x < width - 1 {
                    let j = i + 1
                    if sp[j] == 0, out[j] <= 127 { sp[j] = 1; stack.append(Int32(j)) }
                }
                if y > 0 {
                    let j = i - width
                    if sp[j] == 0, out[j] <= 127 { sp[j] = 1; stack.append(Int32(j)) }
                }
                if y < height - 1 {
                    let j = i + width
                    if sp[j] == 0, out[j] <= 127 { sp[j] = 1; stack.append(Int32(j)) }
                }
            }
            for i in 0..<n where sp[i] == 0 && out[i] < input[i] && input[i] > 127 {
                out[i] = input[i]
            }
        }
    }
}
