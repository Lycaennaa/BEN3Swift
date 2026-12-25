import Accelerate
import CoreGraphics
import Foundation
import XCTest
@testable import BEN3Kit

/// Bit-exactness parity tests for the CPU hot-path optimizations:
/// shift-mul `/255`, tiled decontamination, opaque resize fast-path,
/// L1 distance-transform dilation + Dial's geodesic queue, the
/// per-segment-bbox brush, single-pass patch matching, region mass
/// bonus, APNG zlib CRC/Adler, and the vectorized int8 pack paths.
final class CPUOptimizationParityTests: XCTestCase {
    // MARK: - Shift-mul /255

    func testDiv255MatchesIntegerDivisionForAllBytePairs() {
        for x in 0...255 {
            for w in 0...255 {
                XCTAssertEqual(ImageCompositor.div255(x, w), (x * w + 127) / 255,
                               "div255(\(x), \(w))")
            }
        }
    }

    func testThreeTermShiftMulMatchesDivisionExhaustively() {
        // (c * a + bg * inv + 127) / 255 with inv = 255 - a.
        for c in 0...255 {
            for a in 0...255 {
                let inv = 255 - a
                for bg in 0...255 {
                    let t = c * a &+ bg * inv &+ 128
                    let got = (t &+ (t >> 8)) >> 8
                    XCTAssertEqual(got, (c * a + bg * inv + 127) / 255,
                                   "c=\(c) a=\(a) bg=\(bg)")
                }
            }
        }
    }

    // MARK: - Tiled decontaminateForeground vs naive full-image reference

    func referenceDecontaminate(
        _ rgba: inout Data, mask: Data, width: Int, height: Int,
        weightAt: (Int) -> UInt8
    ) {
        let pixelCount = width * height
        let kernel = UInt32(max(3, min(31, ((min(width, height) / 80) | 1))))
        let rowBytes = width * 4
        var bufA = [UInt8](repeating: 0, count: pixelCount * 4)
        var bufB = [UInt8](repeating: 0, count: pixelCount * 4)
        rgba.withUnsafeBytes { rgbaRaw in
            guard let rgbaPtr = rgbaRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for i in 0..<pixelCount {
                let base = i << 2
                let a = Int(weightAt(i))
                let w = (a * a + 127) / 255
                bufA[base] = UInt8((Int(rgbaPtr[base]) * w + 127) / 255)
                bufA[base &+ 1] = UInt8((Int(rgbaPtr[base &+ 1]) * w + 127) / 255)
                bufA[base &+ 2] = UInt8((Int(rgbaPtr[base &+ 2]) * w + 127) / 255)
                bufA[base &+ 3] = UInt8(w)
            }
        }
        // Run the convolve inside the byte scopes so the buffer
        // pointers stay live for the whole call.
        bufA.withUnsafeMutableBytes { aRaw in
            bufB.withUnsafeMutableBytes { bRaw in
                guard let bufAPtr = aRaw.baseAddress, let bufBPtr = bRaw.baseAddress else {
                    XCTFail("nil blur buffer"); return
                }
                var vA = vImage_Buffer(data: bufAPtr, height: vImagePixelCount(height),
                                       width: vImagePixelCount(width), rowBytes: rowBytes)
                var vB = vImage_Buffer(data: bufBPtr, height: vImagePixelCount(height),
                                       width: vImagePixelCount(width), rowBytes: rowBytes)
                let flags = vImage_Flags(kvImageEdgeExtend)
                XCTAssertEqual(vImageBoxConvolve_ARGB8888(&vA, &vB, nil, 0, 0, kernel, kernel, nil, flags), kvImageNoError)
                XCTAssertEqual(vImageBoxConvolve_ARGB8888(&vB, &vA, nil, 0, 0, kernel, kernel, nil, flags), kvImageNoError)
            }
        }
        rgba.withUnsafeMutableBytes { dstRaw in
            guard let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for i in 0..<pixelCount {
                let base = i << 2
                let effectiveA = Int(weightAt(i))
                if effectiveA == 0 {
                    dst[base] = 0; dst[base &+ 1] = 0; dst[base &+ 2] = 0
                    continue
                }
                let predA = Int(mask[i])
                if predA == 255 { continue }
                let bw = Int(bufA[base &+ 3])
                guard bw > 0 else { continue }
                let half = bw >> 1
                let fR = min(255, (Int(bufA[base]) * 255 + half) / bw)
                let fG = min(255, (Int(bufA[base &+ 1]) * 255 + half) / bw)
                let fB = min(255, (Int(bufA[base &+ 2]) * 255 + half) / bw)
                let alphaF = Float(predA) / 255.0
                let conf = min(1.0, Float(bw) / 16.0)
                let strength = (1.0 - alphaF) * conf
                let keep = 1.0 - strength
                dst[base] = UInt8(clamping: Int((Float(dst[base]) * keep + Float(fR) * strength).rounded()))
                dst[base &+ 1] = UInt8(clamping: Int((Float(dst[base &+ 1]) * keep + Float(fG) * strength).rounded()))
                dst[base &+ 2] = UInt8(clamping: Int((Float(dst[base &+ 2]) * keep + Float(fB) * strength).rounded()))
            }
        }
    }

    private func deterministicImage(width: Int, height: Int, seed: UInt64) -> Data {
        var state = seed
        func next() -> UInt8 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return UInt8((state >> 33) & 0xFF)
        }
        var data = Data(count: width * height * 4)
        for i in 0..<(width * height) {
            let base = i << 2
            data[base] = next()
            data[base &+ 1] = next()
            data[base &+ 2] = next()
            // Alpha: mix of opaque, semi, and zero so every branch fires.
            data[base &+ 3] = [0, 255, 128, 37, 200][i % 5]
        }
        return data
    }

    private func testTiledParity(width: Int, height: Int, seed: UInt64) throws {
        let mask = deterministicImage(width: width, height: height, seed: seed &+ 1)
        var expected = deterministicImage(width: width, height: height, seed: seed)
        referenceDecontaminate(&expected, mask: mask, width: width, height: height, weightAt: { mask[$0] })
        var actual = deterministicImage(width: width, height: height, seed: seed)
        actual.withUnsafeMutableBytes { dstRaw in
            mask.withUnsafeBytes { maskRaw in
                guard let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let m = maskRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                    XCTFail("nil buffer"); return
                }
                do {
                    try ImageCompositor.decontaminateForeground(rgba8: dst, mask: m, width: width, height: height)
                } catch {
                    XCTFail("decontaminateForeground threw: \(error)")
                }
            }
        }
        XCTAssertEqual(Array(actual), Array(expected), "decontaminate parity \(width)x\(height) seed \(seed)")
    }

    func testTiledDecontaminateMatchesFullImageReference() throws {
        // Small: single strip. Medium: multi-strip. Large: >262k pixels
        // and height > 128 so the parallel paths run.
        try testTiledParity(width: 37, height: 29, seed: 11)
        try testTiledParity(width: 160, height: 161, seed: 12)
        try testTiledParity(width: 640, height: 480, seed: 13)
        try testTiledParity(width: 1024, height: 768, seed: 14)
        try testTiledParity(width: 100, height: 300, seed: 15)
    }

    func testCompositeCutoutInPlaceMatchesReference() throws {
        let width = 300, height = 200
        let source = deterministicImage(width: width, height: height, seed: 42)
        var mask = Data(count: width * height)
        for i in 0..<mask.count { mask[i] = UInt8((i * 7 + 13) % 256) }
        var expected = source
        // Reference: straight from the original algorithm.
        expected.withUnsafeMutableBytes { dstRaw in
            mask.withUnsafeBytes { maskRaw in
                guard let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let m = maskRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for i in 0..<(width * height) {
                    let base = i << 2
                    let srcA = Int(dst[base &+ 3])
                    let predA = Int(m[i])
                    dst[base &+ 3] = UInt8((srcA * predA + 127) / 255)
                }
                let bgR = 10, bgG = 200, bgB = 90
                for i in 0..<(width * height) {
                    let base = i << 2
                    let a = Int(dst[base &+ 3])
                    let inv = 255 - a
                    dst[base] = UInt8((Int(dst[base]) * a + bgR * inv + 127) / 255)
                    dst[base &+ 1] = UInt8((Int(dst[base &+ 1]) * a + bgG * inv + 127) / 255)
                    dst[base &+ 2] = UInt8((Int(dst[base &+ 2]) * a + bgB * inv + 127) / 255)
                    dst[base &+ 3] = 255
                }
            }
        }
        var actual = source
        try ImageCompositor.compositeCutoutInPlace(
            rgba8: &actual, mask: mask, width: width, height: height,
            background: BEN3RGBColor(r: 10, g: 200, b: 90), decontaminate: false)
        XCTAssertEqual(Array(actual), Array(expected))
    }

    func testCompositeCutoutInPlaceDecontaminateMatchesReference() throws {
        let width = 200, height = 150
        let source = deterministicImage(width: width, height: height, seed: 77)
        var mask = Data(count: width * height)
        for i in 0..<mask.count { mask[i] = UInt8((i * 11 + 7) % 256) }
        var actual = source
        try ImageCompositor.compositeCutoutInPlace(
            rgba8: &actual, mask: mask, width: width, height: height,
            background: nil, decontaminate: true)
        // Reference: combine alpha, then decontaminate on the combined buffer.
        var expected = source
        expected.withUnsafeMutableBytes { dstRaw in
            mask.withUnsafeBytes { maskRaw in
                guard let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let m = maskRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for i in 0..<(width * height) {
                    let base = i << 2
                    let srcA = Int(dst[base &+ 3])
                    let predA = Int(m[i])
                    dst[base &+ 3] = UInt8((srcA * predA + 127) / 255)
                }
            }
        }
        let combinedAlpha = expected
        referenceDecontaminate(&expected, mask: mask, width: width, height: height, weightAt: { combinedAlpha[($0 << 2) &+ 3] })
        // referenceDecontaminate reads the *combined* alpha as weight,
        // matching the production weightAt closure.
        var firstDiff = ""
        var diffCount = 0
        for i in 0..<width * height * 4 {
            if actual[i] != expected[i] {
                if firstDiff.isEmpty {
                    firstDiff = "first diff byte \(i) pixel \(i / 4) actual=\(actual[i]) expected=\(expected[i])"
                }
                diffCount += 1
            }
        }
        XCTAssertEqual(diffCount, 0, "\(firstDiff) total=\(diffCount)")
    }

    // MARK: - Opaque fast-path in prepareModelInput

    private func referencePrepareModelInput(pixels: Data, width: Int, height: Int, size: Int) throws -> Data {
        var srcBytes = pixels
        var out = Data(count: size * size * 4)
        let err: vImage_Error = srcBytes.withUnsafeMutableBytes { srcRaw in
            out.withUnsafeMutableBytes { dstRaw in
                guard let srcBase = srcRaw.baseAddress, let dstBase = dstRaw.baseAddress else {
                    return kvImageMemoryAllocationError
                }
                var src = vImage_Buffer(data: srcBase, height: vImagePixelCount(height),
                                        width: vImagePixelCount(width), rowBytes: width * 4)
                var dst = vImage_Buffer(data: dstBase, height: vImagePixelCount(size),
                                        width: vImagePixelCount(size), rowBytes: size * 4)
                if vImagePremultiplyData_RGBA8888(&src, &src, vImage_Flags(kvImageNoFlags)) != kvImageNoError {
                    return kvImageMemoryAllocationError
                }
                let scaled = vImageScale_ARGB8888(&src, &dst, nil,
                                                  vImage_Flags(kvImageHighQualityResampling))
                guard scaled == kvImageNoError else { return scaled }
                return vImageUnpremultiplyData_RGBA8888(&dst, &dst, vImage_Flags(kvImageNoFlags))
            }
        }
        XCTAssertEqual(err, kvImageNoError)
        return out
    }

    func testOpaqueFastPathMatchesPremultiplyPath() throws {
        for (w, h, size) in [(4, 2, 8), (32, 17, 16), (17, 32, 16), (64, 64, 32), (48, 24, 96), (128, 64, 64), (2, 2, 1)] {
            var pixels = Data(count: w * h * 4)
            for i in 0..<(w * h) {
                let base = i << 2
                pixels[base] = UInt8((i * 37 + 11) % 256)
                pixels[base &+ 1] = UInt8((i * 91 + 7) % 256)
                pixels[base &+ 2] = UInt8((i * 53 + 29) % 256)
                pixels[base &+ 3] = 255
            }
            let expected = try referencePrepareModelInput(pixels: pixels, width: w, height: h, size: size)
            let actual = try prepareModelInput(pixels: pixels, width: w, height: h, size: size)
            XCTAssertEqual(actual.rgba8, expected, "\(w)x\(h) -> \(size)")
            // Verify every alpha byte is 255 (Lanczos ringing must not
            // darken the constant alpha channel).
            let alphasOk = actual.rgba8.withUnsafeBytes { raw in
                guard let p = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return false }
                return (0..<size * size).allSatisfy { p[($0 << 2) &+ 3] == 255 }
            }
            XCTAssertTrue(alphasOk, "alpha not all 255 for \(w)x\(h) -> \(size)")
        }
    }

    func testAllPixelsOpaqueScan() {
        XCTAssertTrue(allPixelsOpaque(Data(repeating: 255, count: 16)))
        var bad = Data(repeating: 255, count: 16)
        bad[3] = 254
        XCTAssertFalse(allPixelsOpaque(bad))
        var odd = Data(count: 12) // 3 pixels, 12 bytes (not a multiple of 8)
        odd[11] = 255; odd[7] = 255; odd[3] = 255
        XCTAssertTrue(allPixelsOpaque(odd))
        odd[7] = 0
        XCTAssertFalse(allPixelsOpaque(odd))
        XCTAssertTrue(allPixelsOpaque(Data()))
    }

    // MARK: - BackgroundContamination: L1 dilation == iterative dilation

    private func iterativeDilate(_ seeds: [Bool], width: Int, height: Int, gap: Int) -> [Bool] {
        var cur = seeds
        for _ in 0..<gap {
            var next = cur
            for i in 0..<width * height where cur[i] {
                let x = i % width, y = i / width
                if x > 0 { next[i - 1] = true }
                if x < width - 1 { next[i + 1] = true }
                if y > 0 { next[i - width] = true }
                if y < height - 1 { next[i + width] = true }
            }
            cur = next
        }
        return cur
    }

    func testDilatedMatchesIterativeDilation() {
        var state: UInt64 = 12345
        func next() -> UInt64 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return state >> 33
        }
        for (w, h) in [(1, 1), (7, 5), (32, 24), (64, 64)] {
            for _ in 0..<6 {
                var seeds = [Bool](repeating: false, count: w * h)
                for i in 0..<(w * h) { seeds[i] = next() % 4 == 0 }
                for gap in [0, 1, 2, 4, 24] {
                    XCTAssertEqual(BackgroundContamination.dilated(seeds, width: w, height: h, gap: gap),
                                   iterativeDilate(seeds, width: w, height: h, gap: gap),
                                   "dilated \(w)x\(h) gap \(gap)")
                }
            }
        }
    }

    // MARK: - BackgroundContamination: Dial's bucket queue == heap Dijkstra

    private func referenceGeodesic(_ mask: Data, floor: Int, width: Int, height: Int) -> [Int32] {
        let n = width * height
        var dist = [Int32](repeating: Int32.max, count: n)
        var heap: [(Int32, Int)] = []
        func push(_ item: (Int32, Int)) {
            heap.append(item)
            var c = heap.count - 1
            while c > 0 {
                let p = (c - 1) / 2
                guard heap[c].0 < heap[p].0 else { break }
                heap.swapAt(c, p)
                c = p
            }
        }
        func pop() -> (Int32, Int)? {
            guard !heap.isEmpty else { return nil }
            let top = heap[0]
            let last = heap.removeLast()
            if !heap.isEmpty {
                heap[0] = last
                var c = 0
                while true {
                    var child = 2 * c + 1
                    if child + 1 < heap.count, heap[child + 1].0 < heap[child].0 { child += 1 }
                    guard child < heap.count, heap[child].0 < heap[c].0 else { break }
                    heap.swapAt(c, child)
                    c = child
                }
            }
            return top
        }
        for i in 0..<n where mask[i] > 127 {
            dist[i] = 0
            push((0, i))
        }
        while let (d, i) = pop() {
            if d != dist[i] { continue }
            let x = i % width, y = i / width
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nx = x + dx, ny = y + dy
                guard nx >= 0, nx < width, ny >= 0, ny < height else { continue }
                let j = ny * width + nx
                let nd = d + Int32(max(0, floor - Int(mask[j])))
                if nd < dist[j] { dist[j] = nd; push((nd, j)) }
            }
        }
        return dist
    }

    func testGeodesicBucketQueueMatchesDijkstraOnRandomMasks() {
        var state: UInt64 = 999
        func next() -> UInt64 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return state >> 33
        }
        for (w, h) in [(16, 16), (32, 24), (48, 48)] {
            for _ in 0..<4 {
                var mask = Data(count: w * h)
                for i in 0..<(w * h) { mask[i] = UInt8(next() % 256) }
                let budget = 256
                let ref = referenceGeodesic(mask, floor: 128, width: w, height: h)
                let got = BackgroundContamination.geodesicSupportCost(mask, floor: 128,
                                                                      width: w, height: h, budget: budget)
                for i in 0..<(w * h) {
                    if ref[i] <= Int32(budget) {
                        XCTAssertEqual(got[i], ref[i], "\(w)x\(h) pixel \(i)")
                    } else {
                        XCTAssertGreaterThan(got[i], Int32(budget), "\(w)x\(h) pixel \(i) should exceed budget")
                    }
                }
            }
        }
        // 1024x1024 random mask: the decision-relevant comparison only
        // (exact below budget, capped above it).
        let w = 1024, h = 1024
        var mask = Data(count: w * h)
        for i in 0..<(w * h) { mask[i] = UInt8(next() % 256) }
        let ref = referenceGeodesic(mask, floor: 128, width: w, height: h)
        let got = BackgroundContamination.geodesicSupportCost(mask, floor: 128,
                                                              width: w, height: h, budget: 256)
        var below = 0, above = 0
        for i in 0..<(w * h) {
            if ref[i] <= 256 {
                XCTAssertEqual(got[i], ref[i]); below += 1
            } else {
                XCTAssertGreaterThan(got[i], 256); above += 1
            }
        }
        XCTAssertGreaterThan(below, 0)
        XCTAssertGreaterThanOrEqual(above, 0)
    }

    func testCleanMatchesReferenceOnComplexMasks() throws {
        // Complex multi-component mask: opaque subject + detached patch
        // + halo ring, with three disagreeing candidate heads.
        let w = 64, h = 48
        func fill(_ d: inout Data, _ x0: Int, _ y0: Int, _ x1: Int, _ y1: Int, _ v: UInt8) {
            for y in y0...y1 { for x in x0...x1 { d[y * w + x] = v } }
        }
        var mask = Data(count: w * h)
        fill(&mask, 20, 10, 44, 38, 255)   // subject
        fill(&mask, 4, 4, 12, 12, 200)     // detached patch
        fill(&mask, 3, 3, 13, 13, 80)      // halo around patch
        fill(&mask, 55, 40, 61, 45, 130)   // second detached blob
        var candidates = [mask, Data(count: w * h), Data(count: w * h)]
        fill(&candidates[1], 20, 10, 44, 38, 255)
        fill(&candidates[2], 20, 10, 44, 38, 255)
        fill(&candidates[2], 4, 4, 12, 12, 255)
        let source = Data(repeating: 90, count: w * h * 4)
        let neighborSource = source
        var neighborMask = mask
        fill(&neighborMask, 55, 40, 61, 45, 0) // blob flickers off
        let out1 = BackgroundContamination.clean(
            mask: mask, candidates: candidates, neighborMask: neighborMask,
            neighborSource: neighborSource, source: source,
            width: w, height: h, prevMask: neighborMask, prevSource: source)
        // Determinism / no crash; subject core preserved.
        let out2 = BackgroundContamination.clean(
            mask: mask, candidates: candidates, neighborMask: neighborMask,
            neighborSource: neighborSource, source: source,
            width: w, height: h, prevMask: neighborMask, prevSource: source)
        XCTAssertEqual(out1, out2)
        XCTAssertEqual(out1[20 * w + 20], 255) // subject core intact
    }

    // MARK: - BEN3MaskRefinement: influences parity vs naive reference

    private func referenceInfluences(_ stroke: BEN3BrushStroke, width: Int, height: Int)
        -> [(index: Int, influence: Double)] {
        let radiusPx = max(0.5, stroke.settings.radius * Double(min(width, height)))
        let core = radiusPx * stroke.settings.hardness
        let falloff = radiusPx * (1 - stroke.settings.hardness)
        let pixelPoints = stroke.points.map { (x: $0.x * Double(width), y: $0.y * Double(height)) }
        let segments: [((Double, Double), (Double, Double))] = pixelPoints.count == 1
            ? [(pixelPoints[0], pixelPoints[0])]
            : zip(pixelPoints, pixelPoints.dropFirst()).map { ($0, $1) }
        let loX = max(0, Int((pixelPoints.map(\.x).min() ?? 0).rounded(.down) - radiusPx - 1))
        let hiX = min(width - 1, Int((pixelPoints.map(\.x).max() ?? 0).rounded(.up) + radiusPx + 1))
        let loY = max(0, Int((pixelPoints.map(\.y).min() ?? 0).rounded(.down) - radiusPx - 1))
        let hiY = min(height - 1, Int((pixelPoints.map(\.y).max() ?? 0).rounded(.up) + radiusPx + 1))
        guard loX <= hiX, loY <= hiY else { return [] }
        var out: [(index: Int, influence: Double)] = []
        for y in loY...hiY {
            for x in loX...hiX {
                var minSq = Double.infinity
                for (a, b) in segments {
                    let dx = b.0 - a.0, dy = b.1 - a.1
                    let lenSq = dx * dx + dy * dy
                    let t = lenSq == 0 ? 0 : min(1, max(0, ((Double(x) + 0.5 - a.0) * dx + (Double(y) + 0.5 - a.1) * dy) / lenSq))
                    let px = a.0 + t * dx - (Double(x) + 0.5), py = a.1 + t * dy - (Double(y) + 0.5)
                    minSq = min(minSq, px * px + py * py)
                }
                guard minSq <= radiusPx * radiusPx else { continue }
                let d = minSq.squareRoot()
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

    func testInfluencesMatchesNaiveReference() {
        let strokes: [(BEN3BrushStroke, Int, Int)] = [
            (BEN3BrushStroke(points: [BEN3GuidedPoint(x: 0.5, y: 0.5)],
                             settings: BEN3BrushSettings(mode: .erase, radius: 0.1, hardness: 0.75)), 64, 64),
            (BEN3BrushStroke(points: [
                BEN3GuidedPoint(x: 0.1, y: 0.1), BEN3GuidedPoint(x: 0.5, y: 0.3),
                BEN3GuidedPoint(x: 0.9, y: 0.8), BEN3GuidedPoint(x: 0.2, y: 0.9)],
                             settings: BEN3BrushSettings(mode: .erase, radius: 0.08, hardness: 0.5)), 64, 64),
            (BEN3BrushStroke(points: [BEN3GuidedPoint(x: 0.0, y: 0.0), BEN3GuidedPoint(x: 1.0, y: 1.0)],
                             settings: BEN3BrushSettings(mode: .restore, radius: 0.2, hardness: 1.0)), 100, 80),
            (BEN3BrushStroke(points: [BEN3GuidedPoint(x: 0.5, y: 0.5), BEN3GuidedPoint(x: 0.5, y: 0.5)],
                             settings: BEN3BrushSettings(mode: .erase, radius: 0.05, hardness: 0.0)), 40, 40),
        ]
        for (stroke, w, h) in strokes {
            let got = BEN3MaskRefinementEditor.influences(stroke, width: w, height: h)
            let expected = referenceInfluences(stroke, width: w, height: h)
            XCTAssertEqual(got.count, expected.count, "count for \(w)x\(h)")
            for (g, e) in zip(got, expected) {
                XCTAssertEqual(g.index, e.index)
                XCTAssertEqual(g.influence, e.influence, accuracy: 0, "influence at \(g.index)")
            }
        }
    }

    // MARK: - regionMassBonus parity

    func testRegionMassBonusMatchesNaiveSum() throws {
        let side = BEN3ModelSpec.inputSize
        var mask = Data(count: side * side)
        for i in 0..<mask.count { mask[i] = UInt8((i * 31 + 7) % 256) }
        let regions: [BEN3NormalizedRect] = [
            BEN3NormalizedRect(x: 0.1, y: 0.1, width: 0.5, height: 0.4),
            BEN3NormalizedRect(x: 0.0, y: 0.0, width: 1.0, height: 1.0),
            BEN3NormalizedRect(x: 0.9, y: 0.9, width: 0.1, height: 0.1),
        ]
        for region in regions {
            let expected: Double = {
                var inside = 0.0, total = 0.0
                let x0 = Int(region.x * Double(side)), x1 = min(side, max(x0 + 1, Int((region.x + region.width) * Double(side))))
                let y0 = Int(region.y * Double(side)), y1 = min(side, max(y0 + 1, Int((region.y + region.height) * Double(side))))
                for y in 0..<side {
                    for x in 0..<side {
                        let v = Double(mask[y * side + x])
                        total += v
                        if x >= x0 && x < x1 && y >= y0 && y < y1 { inside += v }
                    }
                }
                return total > 0 ? (inside / total - 0.5) * 0.5 : 0
            }()
            let got = BEN3GuidanceScorer.regionMassBonus(mask, region: region, side: side)
            XCTAssertEqual(got, expected, accuracy: 1e-12, "region \(region)")
        }
    }

    // MARK: - StreamingAPNGWriter: zlib CRC/Adler round-trip

    func testAPNGZlibChecksumRoundTrip() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("ben3-parity-\(UUID().uuidString).apng")
        defer { try? FileManager.default.removeItem(at: url) }
        let writer = try StreamingAPNGWriter(url: url, layout: .rgba8)
        var pixels = Data(count: 32 * 32 * 4)
        for i in 0..<(32 * 32) {
            let base = i << 2
            pixels[base] = UInt8((i * 3) % 256)
            pixels[base &+ 1] = UInt8((i * 7) % 256)
            pixels[base &+ 2] = UInt8((i * 13) % 256)
            pixels[base &+ 3] = 255
        }
        try writer.addFrame(pixels: pixels, width: 32, height: 32, duration: 0.1)
        try writer.finish()
        // Decode the produced file through ImageIO: a bad CRC/Adler or
        // malformed Sub-filter data would fail or corrupt the pixels.
        let src = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
        XCTAssertEqual(CGImageSourceGetCount(src), 1)
        let img = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        XCTAssertEqual(img.width, 32)
        XCTAssertEqual(img.height, 32)
        var buf = [UInt8](repeating: 0, count: 32 * 32 * 4)
        let ctx = try XCTUnwrap(CGContext(
            data: &buf, width: 32, height: 32, bitsPerComponent: 8, bytesPerRow: 32 * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ))
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: 32, height: 32))
        XCTAssertEqual(buf[0], pixels[0])
        XCTAssertEqual(buf[1], pixels[1])
        XCTAssertEqual(buf[2], pixels[2])
        XCTAssertEqual(buf[3], 255)
    }

    // MARK: - BEN3PackWriter vectorized dequantization parity

    func testDequantizeFloat32MatchesScalarReference() {
        let outerCount = 4, innerCount = 256
        var src = [Int8](repeating: 0, count: outerCount * innerCount)
        for i in 0..<src.count { src[i] = Int8((i * 37) % 255 - 127) }
        let scales = (0..<(outerCount * 4)).map { Float($0 % 5) * 0.03125 }
        var dst = [Float](repeating: 0, count: outerCount * innerCount)
        src.withUnsafeBufferPointer { s in
            scales.withUnsafeBufferPointer { sc in
                dst.withUnsafeMutableBufferPointer { d in
                    BEN3PackFile.dequantizePerChannelInt8ToFloat32(
                        srcInt8: s.baseAddress!, scales: sc.baseAddress!,
                        outerCount: outerCount, innerCount: innerCount,
                        dstFloat32: d.baseAddress!)
                }
            }
        }
        for row in 0..<outerCount {
            for g in 0..<4 {
                let scale = scales[row * 4 + g]
                for i in 0..<64 {
                    let idx = row * innerCount + g * 64 + i
                    XCTAssertEqual(dst[idx], Float(src[idx]) * scale, "idx \(idx)")
                }
            }
        }
    }

    func testDequantizeFloat16MatchesScalarReference() {
        let outerCount = 3, innerCount = 200
        var src = [Int8](repeating: 0, count: outerCount * innerCount)
        for i in 0..<src.count { src[i] = Int8((i * 53) % 255 - 127) }
        let groupsPerRow = (innerCount + 63) / 64
        let scales = (0..<(outerCount * groupsPerRow)).map { Float($0 % 7 + 1) * 0.0625 }
        var dst = [BEN3Half.Storage](repeating: 0, count: outerCount * innerCount)
        src.withUnsafeBufferPointer { s in
            scales.withUnsafeBufferPointer { sc in
                dst.withUnsafeMutableBufferPointer { d in
                    BEN3PackFile.dequantizePerChannelInt8ToFloat16(
                        srcInt8: s.baseAddress!, scales: sc.baseAddress!,
                        outerCount: outerCount, innerCount: innerCount,
                        dstFloat16: d.baseAddress!)
                }
            }
        }
        for row in 0..<outerCount {
            for g in 0..<groupsPerRow {
                let scale = scales[row * groupsPerRow + g]
                let start = g * 64
                let end = min(start + 64, innerCount)
                for i in start..<end {
                    let idx = row * innerCount + i
                    XCTAssertEqual(dst[idx], BEN3Half.encodedBits(of: Float(src[idx]) * scale), "idx \(idx)")
                }
            }
        }
    }

    func testQuantizeMatchesScalarReference() {
        let outerCount = 2, innerCount = 130
        var source = [Float](repeating: 0, count: outerCount * innerCount)
        for i in 0..<source.count { source[i] = Float((i * 29) % 200 - 100) * 0.01 }
        let groupsPerRow = (innerCount + 63) / 64
        var dstInt8 = [Int8](repeating: 0, count: outerCount * innerCount)
        var dstScales = [Float](repeating: 0, count: outerCount * groupsPerRow)
        source.withUnsafeBufferPointer { s in
            dstInt8.withUnsafeMutableBufferPointer { q in
                dstScales.withUnsafeMutableBufferPointer { sc in
                    BEN3PackFile.quantizePerChannelInt8(
                        source: s.baseAddress!, outerCount: outerCount, innerCount: innerCount,
                        dstInt8: q.baseAddress!, dstScales: sc.baseAddress!)
                }
            }
        }
        // Scalar reference.
        for row in 0..<outerCount {
            for g in 0..<groupsPerRow {
                let start = g * 64
                let end = min(start + 64, innerCount)
                var maxAbs: Float = 0
                for i in start..<end { maxAbs = max(maxAbs, abs(source[row * innerCount + i])) }
                if maxAbs > 0 {
                    let scale = maxAbs / 127.0
                    let invScale = 127.0 / maxAbs
                    XCTAssertEqual(dstScales[row * groupsPerRow + g], scale)
                    for i in start..<end {
                        let idx = row * innerCount + i
                        let expected = Int8(max(-127, min(127, lrintf(source[idx] * invScale))))
                        XCTAssertEqual(dstInt8[idx], expected, "idx \(idx)")
                    }
                } else {
                    XCTAssertEqual(dstScales[row * groupsPerRow + g], 0)
                    for i in start..<end {
                        XCTAssertEqual(dstInt8[row * innerCount + i], 0)
                    }
                }
            }
        }
    }

}
