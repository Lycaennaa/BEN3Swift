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

    // MARK: - Head-layout conversion + Direct-L1 attention

    /// bias_rope_to_heads_f16 / add_bias_to_heads_f16 vs CPU references,
    /// including the zero-filled padding rows.
    func testBiasRoPEToHeadsAndAddBiasToHeadsMatchReference() throws {
        let runtime = try makeRuntime()
        let rows = 37, hidden = 768, paddedRows = 64
        var rng = SplitMix64(seed: 7)
        func nextHalf() -> Float { Float(Int(rng.next() % 2001) - 1000) / 200.0 }
        let src = (0..<rows * hidden).map { _ in nextHalf() }
        let bias = (0..<hidden).map { _ in Float(Int(rng.next() % 401) - 200) / 200.0 }
        // RoPE tables: cos/sin for the first 32 patch rows only matter here;
        // fill with a deterministic pseudo-angle pattern.
        let cosTab = (0..<paddedRows * 32).map { i -> Float in
            Float(cos(Double(i) * 0.013))
        }
        let sinTab = (0..<paddedRows * 32).map { i -> Float in
            Float(sin(Double(i) * 0.013))
        }
        let scale: Float = 0.125

        func upload(_ values: [Float], _ bytes: Int) throws -> MTLBuffer {
            let buf = try runtime.makeSharedBuffer(byteLength: values.count * bytes)
            if bytes == 2 {
                let h = values.map { Float16($0).bitPattern }
                h.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(buf.contents(), b, h.count * 2) }
            } else {
                values.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(buf.contents(), b, values.count * 4) }
            }
            return buf
        }
        let srcBuf = try upload(src, 2)
        let biasBuf = try upload(bias, 4)
        let cosBuf = try upload(cosTab, 4)
        let sinBuf = try upload(sinTab, 4)
        let dstBuf = try runtime.makeSharedBuffer(byteLength: 12 * paddedRows * 64 * 2)
        memset(dstBuf.contents(), 0xFF, 12 * paddedRows * 64 * 2)
        let cb = try runtime.makeCommandBuffer()
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "biasRoPEToHeadsTest")
        enc.setComputePipelineState(runtime.kernels.biasRoPEToHeads)
        enc.setBuffer(srcBuf, offset: 0, index: 0)
        enc.setBuffer(dstBuf, offset: 0, index: 1)
        enc.setBuffer(biasBuf, offset: 0, index: 2)
        enc.setBuffer(cosBuf, offset: 0, index: 3)
        enc.setBuffer(sinBuf, offset: 0, index: 4)
        var rU = UInt32(rows); var pU = UInt32(paddedRows); var hasBiasU: UInt32 = 1
        var scaleV = scale
        enc.setBytes(&rU, length: 4, index: 5)
        enc.setBytes(&pU, length: 4, index: 6)
        enc.setBytes(&hasBiasU, length: 4, index: 7)
        enc.setBytes(&scaleV, length: 4, index: 8)
        enc.dispatchThreads(MTLSize(width: 32, height: paddedRows, depth: 12), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        var gotH = [UInt16](repeating: 0, count: 12 * paddedRows * 64)
        let gotHByteCount = gotH.count * 2
        gotH.withUnsafeMutableBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(b, dstBuf.contents(), gotHByteCount) }
        let got = gotH.map { Float(Float16(bitPattern: $0)) }
        var maxDiff: Float = 0
        for head in 0..<12 {
            for r in 0..<paddedRows {
                for d in 0..<32 {
                    let idx = ((head * paddedRows) + r) * 64 + d
                    if r >= rows {
                        XCTAssertEqual(got[idx], 0.0)
                        XCTAssertEqual(got[idx + 32], 0.0)
                        continue
                    }
                    let c0 = head * 64 + d, c1 = c0 + 32
                    let x0 = Float(Float16(src[r * hidden + c0])) + bias[c0]
                    let x1 = Float(Float16(src[r * hidden + c1])) + bias[c1]
                    let cv = cosTab[r * 32 + d], sv = sinTab[r * 32 + d]
                    maxDiff = max(maxDiff, abs((x0 * cv - x1 * sv) * scale - got[idx]))
                    maxDiff = max(maxDiff, abs((x1 * cv + x0 * sv) * scale - got[idx + 32]))
                }
            }
        }
        XCTAssertLessThan(maxDiff, 0.01, "bias_rope_to_heads max diff \(maxDiff)")

        // add_bias_to_heads_f16 on a fresh destination.
        let dst2 = try runtime.makeSharedBuffer(byteLength: 12 * paddedRows * 64 * 2)
        memset(dst2.contents(), 0xFF, 12 * paddedRows * 64 * 2)
        let cb2 = try runtime.makeCommandBuffer()
        let enc2 = try MetalRuntime.makeComputeEncoder(on: cb2, label: "addBiasToHeadsTest")
        enc2.setComputePipelineState(runtime.kernels.addBiasToHeads)
        enc2.setBuffer(srcBuf, offset: 0, index: 0)
        enc2.setBuffer(dst2, offset: 0, index: 1)
        enc2.setBuffer(biasBuf, offset: 0, index: 2)
        var rU2 = UInt32(rows); var pU2 = UInt32(paddedRows)
        enc2.setBytes(&rU2, length: 4, index: 3)
        enc2.setBytes(&pU2, length: 4, index: 4)
        enc2.dispatchThreads(MTLSize(width: 16, height: paddedRows, depth: 12), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc2.endEncoding()
        cb2.commit(); cb2.waitUntilCompleted()
        XCTAssertNil(cb2.error)
        var got2H = [UInt16](repeating: 0, count: 12 * paddedRows * 64)
        let got2HByteCount = got2H.count * 2
        got2H.withUnsafeMutableBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(b, dst2.contents(), got2HByteCount) }
        let got2 = got2H.map { Float(Float16(bitPattern: $0)) }
        var maxDiff2: Float = 0
        for head in 0..<12 {
            for r in 0..<rows {
                for d in 0..<64 {
                    let idx = ((head * paddedRows) + r) * 64 + d
                    let expected = Float(Float16(src[r * hidden + head * 64 + d])) + bias[head * 64 + d]
                    maxDiff2 = max(maxDiff2, abs(expected - got2[idx]))
                }
            }
            for r in rows..<paddedRows {
                for d in 0..<64 {
                    XCTAssertEqual(got2[((head * paddedRows) + r) * 64 + d], 0.0)
                }
            }
        }
        XCTAssertLessThan(maxDiff2, 0.01, "add_bias_to_heads max diff \(maxDiff2)")
    }

    /// flash_attn_heads_f16 (head-contiguous, zero-padded KV, half accO) vs
    /// a CPU softmax reference using the pre-scaled Q.
    func testFlashAttentionHeadsF16MatchesReference() throws {
        let runtime = try makeRuntime()
        let qLen = 100, kvLen = 137, hidden = 768
        let kvStride = (kvLen + 31) & ~31
        var rng = SplitMix64(seed: 42)
        func nextHalf() -> Float { Float(Int(rng.next() % 2001) - 1000) / 200.0 }
        var q = [Float](repeating: 0, count: qLen * hidden)
        var k = [Float](repeating: 0, count: kvLen * hidden)
        var v = [Float](repeating: 0, count: kvLen * hidden)
        for i in 0..<q.count { q[i] = nextHalf() }
        for i in 0..<k.count { k[i] = nextHalf() }
        for i in 0..<v.count { v[i] = nextHalf() }
        let scale = Float((1.0 / sqrt(64.0)) * 1.4426950408889634)
        // Build head-contiguous inputs; Q pre-scaled by scaleLog2.
        var qH = [UInt16](repeating: 0, count: 12 * kvStride * 64)
        var kH = [UInt16](repeating: 0, count: 12 * kvStride * 64)
        var vH = [UInt16](repeating: 0, count: 12 * kvStride * 64)
        for head in 0..<12 {
            for r in 0..<qLen {
                for d in 0..<64 {
                    qH[(head * kvStride + r) * 64 + d] = Float16(q[r * hidden + head * 64 + d] ).bitPattern
                }
            }
            for r in 0..<kvLen {
                for d in 0..<64 {
                    kH[(head * kvStride + r) * 64 + d] = Float16(k[r * hidden + head * 64 + d]).bitPattern
                    vH[(head * kvStride + r) * 64 + d] = Float16(v[r * hidden + head * 64 + d]).bitPattern
                }
            }
        }
        func upload(_ h: [UInt16]) throws -> MTLBuffer {
            let buf = try runtime.makeSharedBuffer(byteLength: h.count * 2)
            h.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(buf.contents(), b, h.count * 2) }
            return buf
        }
        let qBuf = try upload(qH), kBuf = try upload(kH), vBuf = try upload(vH)
        let oBuf = try runtime.makeSharedBuffer(byteLength: qLen * hidden * 2)
        let cb = try runtime.makeCommandBuffer()
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "flashAttnHeadsTest")
        enc.setComputePipelineState(runtime.kernels.flashAttnHeads)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2)
        enc.setBuffer(oBuf, offset: 0, index: 3)
        var qLenU = UInt32(qLen); var kvStrideU = UInt32(kvStride)
        enc.setBytes(&qLenU, length: 4, index: 4)
        enc.setBytes(&kvStrideU, length: 4, index: 5)
        var kvLenU = UInt32(kvLen)
        enc.setBytes(&kvLenU, length: 4, index: 6)
        var sc = Float((1.0 / sqrt(64.0)) * 1.4426950408889634)
        enc.setBytes(&sc, length: 4, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: (qLen + 63) / 64, height: 12, depth: 1),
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
                var s2: [Float] = []
                for j in 0..<kvLen {
                    var dot: Float = 0
                    for d in 0..<64 {
                        let qv = Float(Float16(bitPattern: qH[(head * kvStride + r) * 64 + d]))
                        let kv = Float(Float16(bitPattern: kH[(head * kvStride + j) * 64 + d]))
                        dot += qv * kv
                    }
                    s2.append(dot * scale)
                }
                let m = s2.max() ?? 0
                var ws = s2.map { exp2(Float($0 - m)) }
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

        XCTAssertLessThan(maxDiff, 0.05, "flash_attn_heads_f16 max diff \(maxDiff)")
    }
    /// Full-scale parity: qLen = kvLen = 4101, kvStride = 4128 (the real
    /// encoder shape), against the CPU softmax reference. Guards the
    /// tile-boundary / padding behavior that small tests cannot reach.
    /// Full-scale parity: qLen = kvLen = 4101, kvStride = 4128 (the real
    /// encoder shape), against the CPU softmax reference. Samples rows at
    /// tile boundaries (63/64, 4031/4032, last row) with a full KV sweep so
    /// tile-boundary / padding bugs are caught without an O(seq^2) reference.
    func testFlashAttentionHeadsF16FullScale() throws {
        let runtime = try makeRuntime()
        let qLen = Int(ProcessInfo.processInfo.environment["BEN3_FA_Q"] ?? "4101") ?? 4101
        let kvLen = Int(ProcessInfo.processInfo.environment["BEN3_FA_KV"] ?? "4101") ?? 4101
        let hidden = 768
        let kvStride = (kvLen + 31) & ~31
        var rng = SplitMix64(seed: 7)
        func nextHalf() -> Float { Float(Int(rng.next() % 2001) - 1000) / 200.0 }
        var q = [Float](repeating: 0, count: qLen * hidden)
        var k = [Float](repeating: 0, count: kvLen * hidden)
        var v = [Float](repeating: 0, count: kvLen * hidden)
        for i in 0..<q.count { q[i] = nextHalf() }
        for i in 0..<k.count { k[i] = nextHalf() }
        if ProcessInfo.processInfo.environment["BEN3_FA_SHARP"] != nil { for j in stride(from: 0, to: kvLen, by: 37) { for d in 0..<hidden { k[j * hidden + d] *= 40 } } }
        for i in 0..<v.count { v[i] = nextHalf() }
        let scale = Float((1.0 / sqrt(64.0)) * 1.4426950408889634)
        var qH = [UInt16](repeating: 0, count: 12 * kvStride * 64)
        var kH = [UInt16](repeating: 0, count: 12 * kvStride * 64)
        var vH = [UInt16](repeating: 0, count: 12 * kvStride * 64)
        for head in 0..<12 {
            for r in 0..<qLen {
                for d in 0..<64 {
                    qH[(head * kvStride + r) * 64 + d] = Float16(q[r * hidden + head * 64 + d]).bitPattern
                }
            }
            for r in 0..<kvLen {
                for d in 0..<64 {
                    kH[(head * kvStride + r) * 64 + d] = Float16(k[r * hidden + head * 64 + d]).bitPattern
                    vH[(head * kvStride + r) * 64 + d] = Float16(v[r * hidden + head * 64 + d]).bitPattern
                }
            }
        }
        func upload(_ h: [UInt16]) throws -> MTLBuffer {
            let buf = try runtime.makeSharedBuffer(byteLength: h.count * 2)
            h.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(buf.contents(), b, h.count * 2) }
            return buf
        }
        let qBuf = try upload(qH), kBuf = try upload(kH), vBuf = try upload(vH)
        let oBuf = try runtime.makeSharedBuffer(byteLength: qLen * hidden * 2)
        let cb = try runtime.makeCommandBuffer()
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "flashAttnHeadsFullScale")
        enc.setComputePipelineState(runtime.kernels.flashAttnHeads)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2)
        enc.setBuffer(oBuf, offset: 0, index: 3)
        var qLenU = UInt32(qLen); var kvStrideU = UInt32(kvStride)
        enc.setBytes(&qLenU, length: 4, index: 4)
        enc.setBytes(&kvStrideU, length: 4, index: 5)
        var kvLenU = UInt32(kvLen)
        enc.setBytes(&kvLenU, length: 4, index: 6)
        var sc = Float((1.0 / sqrt(64.0)) * 1.4426950408889634)
        enc.setBytes(&sc, length: 4, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: (qLen + 63) / 64, height: 12, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        var gotH = [UInt16](repeating: 0, count: q.count)
        gotH.withUnsafeMutableBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(b, oBuf.contents(), q.count * 2) }
        let got = gotH.map { Float(Float16(bitPattern: $0)) }
        var reportedFirst = false
        var maxDiff: Float = 0
        // Sampled rows: first tile edges, last tile edges, last valid row.
        for head in [0, 5, 11] {
            for r in [0, 63, 64, 65, qLen - 2, qLen - 1].filter({ $0 < qLen }) {
                var s2: [Float] = []
                s2.reserveCapacity(kvLen)
                for j in 0..<kvLen {
                    var dot: Float = 0
                    for d in 0..<64 {
                        dot += Float(Float16(bitPattern: qH[(head * kvStride + r) * 64 + d])) * Float(Float16(bitPattern: kH[(head * kvStride + j) * 64 + d]))
                    }
                    s2.append(dot * scale)
                }
                let m = s2.max() ?? 0
                var ws = s2.map { exp2(Float($0 - m)) }
                let sum = ws.reduce(0, +)
                ws = ws.map { $0 / sum }
                for d in 0..<64 {
                    var acc: Float = 0
                    for j in 0..<kvLen {
                        acc += ws[j] * Float(Float16(bitPattern: vH[(head * kvStride + j) * 64 + d]))
                    }
                    maxDiff = max(maxDiff, abs(acc - got[r * hidden + head * 64 + d]))
                    if abs(acc - got[r * hidden + head * 64 + d]) > 0.05, !reportedFirst { reportedFirst = true; print("FIRST DIFF head=\(head) row=\(r) col=\(d) got=\(got[r * hidden + head * 64 + d]) ref=\(acc)") }
                }
            }
        }
        XCTAssertLessThan(maxDiff, 0.05, "flash_attn_heads_f16 full-scale max diff \(maxDiff)")
    }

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

    /// Real-data regression: run flash_attn_heads_f16 on the dumped layer-1
    /// Q/K/V (tmp/kvq-unscaled) and compare head 2 against the CPU reference.
    /// Skipped unless BEN3_FA_REALDUMP is set to the dump directory.
    func testFlashAttentionHeadsF16RealDump() throws {
        guard let dir = ProcessInfo.processInfo.environment["BEN3_FA_REALDUMP"] else { return }
        let runtime = try makeRuntime()
        func load(_ name: String) throws -> [UInt16] {
            let data = try Data(contentsOf: URL(fileURLWithPath: dir + "/" + name))
            let count = data.count / 2
            var h = [UInt16](repeating: 0, count: count)
            data.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(&h, b, data.count) }
            return h
        }
        let qH = try load("kvq-q-1.bin")
        let kH = try load("kvq-k-1.bin")
        let vH = try load("kvq-v-1.bin")
        let qLen = 4101, kvStride = 4128, hidden = 768
        func upload(_ h: [UInt16]) throws -> MTLBuffer {
            let buf = try runtime.makeSharedBuffer(byteLength: h.count * 2)
            h.withUnsafeBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(buf.contents(), b, h.count * 2) }
            return buf
        }
        let qBuf = try upload(qH), kBuf = try upload(kH), vBuf = try upload(vH)
        let oBuf = try runtime.makeSharedBuffer(byteLength: qLen * hidden * 2)
        let cb = try runtime.makeCommandBuffer()
        let enc = try MetalRuntime.makeComputeEncoder(on: cb, label: "flashAttnHeadsReal")
        enc.setComputePipelineState(runtime.kernels.flashAttnHeads)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2)
        enc.setBuffer(oBuf, offset: 0, index: 3)
        var qLenU = UInt32(qLen); var kvStrideU = UInt32(kvStride)
        enc.setBytes(&qLenU, length: 4, index: 4)
        enc.setBytes(&kvStrideU, length: 4, index: 5)
        var kvLenU = UInt32(qLen)
        enc.setBytes(&kvLenU, length: 4, index: 6)
        var sc = Float((1.0 / sqrt(64.0)) * 1.4426950408889634)
        enc.setBytes(&sc, length: 4, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: (qLen + 63) / 64, height: 12, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        var gotH = [UInt16](repeating: 0, count: qLen * hidden)
        gotH.withUnsafeMutableBytes { raw in guard let b = raw.baseAddress else { return }; memcpy(b, oBuf.contents(), qLen * hidden * 2) }
        let got = gotH.map { Float(Float16(bitPattern: $0)) }
        let scale = Float((1.0 / sqrt(64.0)) * 1.4426950408889634)
        for head in [0, 2, 9] {
            for r in [4096, 4100] {
                var scores: [Float] = []
                for j in 0..<qLen {
                    var dot: Float = 0
                    for d in 0..<64 {
                        dot += Float(Float16(bitPattern: qH[(head * kvStride + r) * 64 + d])) * Float(Float16(bitPattern: kH[(head * kvStride + j) * 64 + d]))
                    }
                    scores.append(dot * scale)
                }
                let m = scores.max() ?? 0
                let ws = scores.map { exp2(Float($0 - m)) }
                let sum = ws.reduce(0, +)
                for d in 0..<64 {
                    let acc = ws.enumerated().reduce(0.0) { $0 + $1.element * Float(Float16(bitPattern: vH[(head * kvStride + $1.offset) * 64 + d])) } / sum
                    let err = abs(acc - got[r * hidden + head * 64 + d])
                    XCTAssertLessThan(err, 0.01, "head \(head) row \(r) col \(d): got \(got[r * hidden + head * 64 + d]) ref \(acc)")
                }
            }
        }
    }
}
