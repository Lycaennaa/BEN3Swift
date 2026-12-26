import Accelerate
@testable import BEN3Kit

/// Shared naive oracles for the CPU hot-path parity tests.
///
/// One home for the deliberately-slow reference implementations
/// (integer division, heap Dijkstra, per-pixel Double falloff) so
/// `CPUOptimizationParityTests`, `CleanupAndRefinementPerfTests`, and
/// `ImageEncodingOptimizationTests` all pin against the same code.
/// Keeping these out of the test classes also means a fix to an
/// oracle cannot silently un-pin another file's assertions.
enum ParityOracles {

    // MARK: - decontaminateForeground

    static func referenceDecontaminate(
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
                    guard let bufAPtr = aRaw.baseAddress, let bufBPtr = bRaw.baseAddress else { return }
                    var vA = vImage_Buffer(data: bufAPtr, height: vImagePixelCount(height),
                                           width: vImagePixelCount(width), rowBytes: rowBytes)
                    var vB = vImage_Buffer(data: bufBPtr, height: vImagePixelCount(height),
                                           width: vImagePixelCount(width), rowBytes: rowBytes)
                    let flags = vImage_Flags(kvImageEdgeExtend)
                    guard vImageBoxConvolve_ARGB8888(&vA, &vB, nil, 0, 0, kernel, kernel, nil, flags) == kvImageNoError,
                          vImageBoxConvolve_ARGB8888(&vB, &vA, nil, 0, 0, kernel, kernel, nil, flags) == kvImageNoError else { return }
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

    // MARK: - geodesicSupportCost (heap Dijkstra)

    static func referenceGeodesic(_ mask: Data, floor: Int, width: Int, height: Int) -> [Int32] {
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

    // MARK: - BEN3MaskRefinementEditor.influences

    static func referenceInfluences(_ stroke: BEN3BrushStroke, width: Int, height: Int)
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
    }
