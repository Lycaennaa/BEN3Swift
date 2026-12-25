import XCTest
@testable import BEN3Kit
import Metal
import MetalPerformanceShaders

/// Direct GPU kernel parity checks for the optimized kernels. These run the
/// real PSOs against CPU references on synthetic data, so a broken kernel
/// fails here even if the end-to-end mask looks plausible.
final class GPUOptimizationParityTests: XCTestCase {

    private func makeRuntime() throws -> MetalRuntime {
        try MetalRuntime(precision: .fp16)
    }

    /// FlashAttention-2 (Q_TILE=32 / KV_TILE=64, 2-phase rescale) vs a CPU
    /// softmax(QK^T/sqrt(64)) @ V reference.
    func testFlashAttentionF16MatchesReference() throws {
        let runtime = try makeRuntime()
        let qLen = 100, kvLen = 137, hidden = 768
        var rng = SplitMix64(seed: 42)
        func nextHalf() -> Float { Float(Int(rng.next() % 2001) - 1000) / 200.0 }
        var q = [Float](repeating: 0, count: qLen * hidden)
        var k = [Float](repeating: 0, count: kvLen * hidden)
        var v = [Float](repeating: 0, count: kvLen * hidden)
        for i in 0..<q.count { q[i] = nextHalf() }
        for i in 0..<k.count { k[i] = nextHalf() }
        for i in 0..<v.count { v[i] = nextHalf() }
        let toHalf = { (a: [Float]) in a.map { Float16($0).bitPattern } }
        let qH = toHalf(q), kH = toHalf(k), vH = toHalf(v)
        let qBuf = try runtime.makeSharedBuffer(byteLength: qH.count * 2)
        let kBuf = try runtime.makeSharedBuffer(byteLength: kH.count * 2)
        let vBuf = try runtime.makeSharedBuffer(byteLength: vH.count * 2)
        let oBuf = try runtime.makeSharedBuffer(byteLength: qH.count * 2)
        qH.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(qBuf.contents(), b, qH.count * 2) }
        kH.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(kBuf.contents(), b, kH.count * 2) }
        vH.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(vBuf.contents(), b, vH.count * 2) }
        var scale = Float((1.0 / sqrt(64.0)) * 1.4426950408889634)
        let cb = try runtime.makeCommandBuffer()
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "flashAttnTest")
        enc.setComputePipelineState(runtime.kernels.flashAttn)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2)
        enc.setBuffer(oBuf, offset: 0, index: 3)
        var qLenU = UInt32(qLen); var kvLenU = UInt32(kvLen)
        enc.setBytes(&qLenU, length: 4, index: 4)
        enc.setBytes(&kvLenU, length: 4, index: 5)
        enc.setBytes(&scale, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (qLen + 31) / 32, height: 12, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        var gotH = [UInt16](repeating: 0, count: q.count)
        gotH.withUnsafeMutableBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(b, oBuf.contents(), q.count * 2) }
        let got = gotH.map { Float(Float16(bitPattern: $0)) }
        var maxDiff: Float = 0
        for head in 0..<12 {
            for r in 0..<qLen {
                let inv: Float = 1.0 / Float(sqrt(64.0))
                var s2: [Float] = []
                for j in 0..<kvLen {
                    var dot: Float = 0
                    for d in 0..<64 {
                        dot += Float(Float16(q[r * hidden + head * 64 + d])) * Float(Float16(k[j * hidden + head * 64 + d]))
                    }
                    s2.append(dot * inv)
                }
                let m = s2.max() ?? 0
                var ws = s2.map { exp(Float($0 - m)) }
                let sum = ws.reduce(0, +)
                ws = ws.map { $0 / sum }
                for d in 0..<64 {
                    var acc: Float = 0
                    for j in 0..<kvLen {
                        acc += ws[j] * Float(Float16(v[j * hidden + head * 64 + d]))
                    }
                    maxDiff = max(maxDiff, abs(acc - got[r * hidden + head * 64 + d]))
                }
            }
        }
        XCTAssertLessThan(maxDiff, 0.05, "flash_attn_f16 max diff \(maxDiff)")
    }

    /// Vectorized LayerNorm vs CPU reference (FP32 accumulation, eps 1e-5).
    func testLayerNormMatchesReference() throws {
        let runtime = try makeRuntime()
        let rows = 5, hidden = 768
        var rng = SplitMix64(seed: 7)
        var src = [Float](repeating: 0, count: rows * hidden)
        var gamma = [Float](repeating: 0, count: hidden)
        var beta = [Float](repeating: 0, count: hidden)
        for i in 0..<src.count { src[i] = Float(Int(rng.next() % 2001) - 1000) / 200.0 }
        for i in 0..<hidden { gamma[i] = 0.5 + Float(i % 7) * 0.1; beta[i] = Float(i % 5) * 0.05 - 0.1 }
        let srcH = src.map { Float16($0).bitPattern }
        let srcBuf = try runtime.makeSharedBuffer(byteLength: srcH.count * 2)
        let dstBuf = try runtime.makeSharedBuffer(byteLength: srcH.count * 2)
        let gammaBuf = try runtime.makeSharedBuffer(byteLength: hidden * 4)
        let betaBuf = try runtime.makeSharedBuffer(byteLength: hidden * 4)
        srcH.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(srcBuf.contents(), b, srcH.count * 2) }
        gamma.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(gammaBuf.contents(), b, hidden * 4) }
        beta.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(betaBuf.contents(), b, hidden * 4) }
        let cb = try runtime.makeCommandBuffer()
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "layerNormTest")
        enc.setComputePipelineState(runtime.kernels.layerNorm)
        enc.setBuffer(srcBuf, offset: 0, index: 0)
        enc.setBuffer(dstBuf, offset: 0, index: 1)
        enc.setBuffer(gammaBuf, offset: 0, index: 2)
        enc.setBuffer(betaBuf, offset: 0, index: 3)
        var rU = UInt32(rows)
        enc.setBytes(&rU, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 192, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        var gotH = [UInt16](repeating: 0, count: srcH.count)
        gotH.withUnsafeMutableBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(b, dstBuf.contents(), srcH.count * 2) }
        let got = gotH.map { Float(Float16(bitPattern: $0)) }
        var maxDiff: Float = 0
        for r in 0..<rows {
            let row = (0..<hidden).map { Float(Float16(bitPattern: srcH[r * hidden + $0])) }
            let mean = row.reduce(0, +) / Float(hidden)
            let variance = row.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(hidden)
            let invStd = 1.0 / sqrt(variance + 1e-5)
            for c in 0..<hidden {
                let expected = (row[c] - mean) * invStd * gamma[c] + beta[c]
                maxDiff = max(maxDiff, abs(expected - got[r * hidden + c]))
            }
        }
        XCTAssertLessThan(maxDiff, 0.02, "layer_norm max diff \(maxDiff)")
    }

    /// Coalesced INT8 quantize vs CPU per-channel reference.
    func testQuantizeFeaturesChI8MatchesReference() throws {
        let runtime = try makeRuntime()
        let tokens = 4096, hidden = 768
        var rng = SplitMix64(seed: 11)
        var srcHalf = [UInt16](repeating: 0, count: tokens * hidden)
        for i in 0..<srcHalf.count {
            let v = Float(Int(rng.next() % 4001) - 2000) / 1000.0
            srcHalf[i] = Float16(v).bitPattern
        }
        let srcBuf = try runtime.makeSharedBuffer(byteLength: srcHalf.count * 2)
        let dstBuf = try runtime.makeSharedBuffer(byteLength: tokens * hidden)
        let scalesBuf = try runtime.makeSharedBuffer(byteLength: hidden * 4)
        srcHalf.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(srcBuf.contents(), b, srcHalf.count * 2) }
        let cb = try runtime.makeCommandBuffer()
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "quantizeTest")
        enc.setComputePipelineState(runtime.kernels.quantizeFeaturesChI8PSO)
        enc.setBuffer(srcBuf, offset: 0, index: 0)
        enc.setBuffer(dstBuf, offset: 0, index: 1)
        enc.setBuffer(scalesBuf, offset: 0, index: 2)
        var tokU = UInt32(tokens)
        enc.setBytes(&tokU, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        var gotQ = [Int8](repeating: 0, count: tokens * hidden)
        gotQ.withUnsafeMutableBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(b, dstBuf.contents(), tokens * hidden) }
        var gotScales = [Float](repeating: 0, count: hidden)
        gotScales.withUnsafeMutableBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(b, scalesBuf.contents(), hidden * 4) }
        for ch in 0..<hidden {
            var maxAbs: Float = 0
            for t in 0..<tokens { maxAbs = max(maxAbs, abs(Float(Float16(bitPattern: srcHalf[t * hidden + ch])))) }
            let expectedScale: Float = maxAbs > 0 ? maxAbs / 127.0 : 1.0
            XCTAssertEqual(gotScales[ch], expectedScale, accuracy: 1e-6, "channel \(ch) scale")
            let inv = maxAbs > 0 ? 127.0 / maxAbs : 0.0
            for t in 0..<tokens {
                let hv = Float(Float16(bitPattern: srcHalf[t * hidden + ch]))
                let expected = Int8(max(-127, min(127, Int(rint(hv * inv)))))
                XCTAssertEqual(gotQ[t * hidden + ch], expected, "token \(t) channel \(ch)")
            }
        }
    }

    /// Vectorized bias/GELU vs CPU reference.
    func testVectorizedBiasGeluMatchesReference() throws {
        let runtime = try makeRuntime()
        let rows = 3, cols = 3072
        var rng = SplitMix64(seed: 23)
        var data = [Float](repeating: 0, count: rows * cols)
        var bias = [Float](repeating: 0, count: cols)
        for i in 0..<data.count { data[i] = Float(Int(rng.next() % 2001) - 1000) / 1000.0 }
        for i in 0..<cols { bias[i] = Float(i % 11) * 0.02 - 0.1 }
        let dataH = data.map { Float16($0).bitPattern }
        let dataBuf = try runtime.makeSharedBuffer(byteLength: dataH.count * 2)
        let biasBuf = try runtime.makeSharedBuffer(byteLength: cols * 4)
        dataH.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(dataBuf.contents(), b, dataH.count * 2) }
        bias.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(biasBuf.contents(), b, cols * 4) }
        let cb = try runtime.makeCommandBuffer()
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "geluTest")
        enc.setComputePipelineState(runtime.kernels.biasGelu)
        enc.setBuffer(dataBuf, offset: 0, index: 0)
        enc.setBuffer(biasBuf, offset: 0, index: 1)
        var rU = UInt32(rows); var cU = UInt32(cols)
        enc.setBytes(&rU, length: 4, index: 2)
        enc.setBytes(&cU, length: 4, index: 3)
        enc.dispatchThreads(MTLSize(width: cols / 4, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        var gotH = [UInt16](repeating: 0, count: dataH.count)
        gotH.withUnsafeMutableBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(b, dataBuf.contents(), dataH.count * 2) }
        let got = gotH.map { Float(Float16(bitPattern: $0)) }
        var maxDiff: Float = 0
        for i in 0..<data.count {
            let x = Float(Float16(bitPattern: dataH[i])) + bias[i % cols]
            let expected = 0.5 * x * (1.0 + erfApprox(x * 0.7071067811865475))
            maxDiff = max(maxDiff, abs(expected - got[i]))
        }
        XCTAssertLessThan(maxDiff, 0.01, "bias_gelu max diff \(maxDiff)")
    }

    /// dequantize_group64_i8_f16 vs CPU group-64 dequantization.
    func testDequantizeGroup64MatchesReference() throws {
        let runtime = try makeRuntime()
        let outer = 5, inner = 200
        var rng = SplitMix64(seed: 31)
        var q = [Int8](repeating: 0, count: outer * inner)
        var scales = [Float](repeating: 0, count: outer * 4)
        for i in 0..<q.count { q[i] = Int8(Int(rng.next() % 251) - 125) }
        for i in 0..<scales.count { scales[i] = 0.001 + Float(i % 5) * 0.002 }
        let qBuf = try runtime.makeSharedBuffer(byteLength: q.count)
        let sBuf = try runtime.makeSharedBuffer(byteLength: scales.count * 4)
        let dstBuf = try runtime.makeSharedBuffer(byteLength: outer * inner * 2)
        q.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(qBuf.contents(), b, q.count) }
        scales.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(sBuf.contents(), b, scales.count * 4) }
        let cb = try runtime.makeCommandBuffer()
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "dequantTest")
        enc.setComputePipelineState(runtime.kernels.dequantizeGroup64I8)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(sBuf, offset: 0, index: 1)
        enc.setBuffer(dstBuf, offset: 0, index: 2)
        var oU = UInt32(outer); var iU = UInt32(inner)
        enc.setBytes(&oU, length: 4, index: 3)
        enc.setBytes(&iU, length: 4, index: 4)
        enc.dispatchThreads(MTLSize(width: (inner + 3) / 4, height: outer, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        var got = [UInt16](repeating: 0, count: outer * inner)
        got.withUnsafeMutableBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(b, dstBuf.contents(), outer * inner * 2) }
        for o in 0..<outer {
            for i in 0..<inner {
                let expected = Float16(Float(q[o * inner + i]) * scales[o * 4 + i / 64]).bitPattern
                XCTAssertEqual(got[o * inner + i], expected, "outer \(o) inner \(i)")
            }
        }
    }

    private func erfApprox(_ x: Float) -> Float {
        let sign: Float = x < 0 ? -1 : 1
        let ax = abs(x)
        if ax > 6 { return sign }
        let t = 1.0 / (1.0 + 0.3275911 * ax)
        let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
        return sign * (1.0 - poly * exp(-ax * ax))
    }

    struct SplitMix64 {
        var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func next() -> UInt64 {
            state &+= 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return z ^ (z >> 31)
        }
    }
}
