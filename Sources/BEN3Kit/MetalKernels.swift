import CryptoKit
import Foundation
import Metal

/// Compiled Metal compute pipeline states for all non-GEMM / non-MPSCNN operations
/// across DINOv3Encoder and DPTDecoder. Only the pipelines for the active
/// precision are compiled; the rest stay nil and are never dispatched.
final class MetalKernels {
    /// The active precision's pipelines, one per `Kernel` case. Exclusive
    /// kernels (FP16-only heads, FP32-only im2col) are separate cases, so a
    /// pipeline for a precision this instance never compiles cannot exist.
    private struct KernelSet {
        var patchPackRGBA8: MTLComputePipelineState?
        var quantizeFeaturesChI8: MTLComputePipelineState?
        var layerNorm: MTLComputePipelineState?
        var biasRoPE: MTLComputePipelineState?
        var addBias: MTLComputePipelineState?
        var flashAttn: MTLComputePipelineState?
        var flashAttnHeads: MTLComputePipelineState?
        var biasRoPEToHeads: MTLComputePipelineState?
        var addBiasToHeads: MTLComputePipelineState?
        var biasGelu: MTLComputePipelineState?
        var biasLayerScaleResidual: MTLComputePipelineState?
        var tokensToTex: MTLComputePipelineState?
        var tokensI8ToTex: MTLComputePipelineState?
        var texRelu: MTLComputePipelineState?
        var texAdd: MTLComputePipelineState?
        var texBilinear2x: MTLComputePipelineState?
        var texPixelShuffleBias: MTLComputePipelineState?
        var texCopyRows: MTLComputePipelineState?
        var texMaskedChannelSum: MTLComputePipelineState?
        var texHead1x1SigmoidU8: MTLComputePipelineState?
        var texIm2Col: MTLComputePipelineState?
        var nchwBiasReluToTex: MTLComputePipelineState?
        var dequantizeGroup64I8: MTLComputePipelineState?
        var texRCUSkipBilinearRelu: MTLComputePipelineState?
        var texAdd3: MTLComputePipelineState?

        init() {
            patchPackRGBA8 = nil
            quantizeFeaturesChI8 = nil
            layerNorm = nil
            biasRoPE = nil
            addBias = nil
            flashAttn = nil
            flashAttnHeads = nil
            biasRoPEToHeads = nil
            addBiasToHeads = nil
            biasGelu = nil
            biasLayerScaleResidual = nil
            tokensToTex = nil
            tokensI8ToTex = nil
            texRelu = nil
            texAdd = nil
            texBilinear2x = nil
            texPixelShuffleBias = nil
            texCopyRows = nil
            texMaskedChannelSum = nil
            texHead1x1SigmoidU8 = nil
            texIm2Col = nil
            nchwBiasReluToTex = nil
            dequantizeGroup64I8 = nil
            texRCUSkipBilinearRelu = nil
            texAdd3 = nil
        }
    }

    /// One row per pipeline: the MSL function names per precision and the
    /// `KernelSet` field it fills. This table is the only place a kernel
    /// name is written — the compile list and the bindings derive from it,
    /// so a name cannot drift between the two.
    private struct KernelEntry {
        let fp16Name: String?
        let fp32Name: String?
        let bind: (inout KernelSet, MTLComputePipelineState) -> Void
    }

    /// The active precision's bound pipelines. Shared kernels are
    /// non-optional; precision-exclusive kernels stay optional and are
    /// only bound when this instance compiled them.
    private let kernels: KernelSet

    /// Set by init from `precision`. Dispatch sites read through the
    /// accessors below, which select this precision's `KernelSet`.
    let isFP16Activation: Bool
    init(device: MTLDevice, precision: MetalRuntime.ComputePrecision) throws {
        let useFP16 = precision.isFP16Activation
        isFP16Activation = useFP16
        let library = try device.makeLibrary(source: Self.mslSource, options: nil)
        let archive = Self.loadBinaryArchive(device: device, precision: precision)

        // Compile every name the table names for this precision, in
        // parallel. A missing function or failed pipeline creation is
        let jobs: [(KernelEntry, String)] = Self.kernelTable.compactMap { entry in
            guard let name = useFP16 ? entry.fp16Name : entry.fp32Name else { return nil }
            return (entry, name)
        }
        var results: [(KernelEntry, String, MTLComputePipelineState)] = []
        let resultsLock = NSLock()
        var firstError: Error?
        let errorLock = NSLock()
        DispatchQueue.concurrentPerform(iterations: jobs.count) { index in
            let (entry, name) = jobs[index]
            guard let fn = library.makeFunction(name: name) else {
                errorLock.lock()
                if firstError == nil {
                    firstError = MetalRuntime.RuntimeError.gpuExecutionFailed("Missing Metal kernel function \(name).")
                }
                errorLock.unlock()
                return
            }
            let descriptor = MTLComputePipelineDescriptor()
            descriptor.computeFunction = fn
            if let archive { descriptor.binaryArchives = [archive] }
            do {
                let (pso, _) = try device.makeComputePipelineState(descriptor: descriptor, options: [])
                resultsLock.lock()
                results.append((entry, name, pso))
                resultsLock.unlock()
            } catch {
                errorLock.lock()
                if firstError == nil { firstError = error }
                errorLock.unlock()
            }
        }
        if let firstError { throw firstError }
        if archive == nil {
            Self.saveBinaryArchive(device: device, library: library,
                                   names: jobs.map(\.1), precision: precision)
        }

        // Build the set from the table alone: start all-nil, then bind
        // every compiled result through its row's `bind`. A kernel is
        // present exactly when the table names it for this precision;
        // there is no second roster to keep in sync.
        var kernels = KernelSet()
        for (entry, _, pso) in results {
            entry.bind(&kernels, pso)
        }
        // Shared kernels must be bound for every precision. Exclusive
        // kernels stay nil when this instance never compiled them.
        guard let patchPackRGBA8 = kernels.patchPackRGBA8,
              let layerNorm = kernels.layerNorm,
              let biasRoPE = kernels.biasRoPE,
              let addBias = kernels.addBias,
              let flashAttn = kernels.flashAttn,
              let biasGelu = kernels.biasGelu,
              let biasLayerScaleResidual = kernels.biasLayerScaleResidual,
              let tokensToTex = kernels.tokensToTex,
              let texRelu = kernels.texRelu,
              let texAdd = kernels.texAdd,
              let texBilinear2x = kernels.texBilinear2x,
              let texPixelShuffleBias = kernels.texPixelShuffleBias,
              let texCopyRows = kernels.texCopyRows,
              let texMaskedChannelSum = kernels.texMaskedChannelSum,
              let texHead1x1SigmoidU8 = kernels.texHead1x1SigmoidU8,
              let texRCUSkipBilinearRelu = kernels.texRCUSkipBilinearRelu,
              let texAdd3 = kernels.texAdd3 else {
            throw MetalRuntime.RuntimeError.gpuExecutionFailed("Metal kernel table did not bind every shared pipeline for this precision.")
        }
        kernels.patchPackRGBA8 = patchPackRGBA8
        kernels.layerNorm = layerNorm
        kernels.biasRoPE = biasRoPE
        kernels.addBias = addBias
        kernels.flashAttn = flashAttn
        kernels.biasGelu = biasGelu
        kernels.biasLayerScaleResidual = biasLayerScaleResidual
        kernels.tokensToTex = tokensToTex
        kernels.texRelu = texRelu
        kernels.texAdd = texAdd
        kernels.texBilinear2x = texBilinear2x
        kernels.texPixelShuffleBias = texPixelShuffleBias
        kernels.texCopyRows = texCopyRows
        kernels.texMaskedChannelSum = texMaskedChannelSum
        kernels.texHead1x1SigmoidU8 = texHead1x1SigmoidU8
        kernels.texRCUSkipBilinearRelu = texRCUSkipBilinearRelu
        kernels.texAdd3 = texAdd3
        self.kernels = kernels
    }


    private static let kernelTable: [KernelEntry] = [
        KernelEntry(fp16Name: "patch_pack_rgba8_f16", fp32Name: "patch_pack_rgba8_f32", bind: { $0.patchPackRGBA8 = $1 }),
        KernelEntry(fp16Name: "quantize_features_ch_i8", fp32Name: nil, bind: { $0.quantizeFeaturesChI8 = $1 }),
        KernelEntry(fp16Name: "layer_norm_f16", fp32Name: "layer_norm_f32", bind: { $0.layerNorm = $1 }),
        KernelEntry(fp16Name: "bias_rope_inplace_f16", fp32Name: "bias_rope_inplace_f32", bind: { $0.biasRoPE = $1 }),
        KernelEntry(fp16Name: "add_bias_inplace_f16", fp32Name: "add_bias_inplace_f32", bind: { $0.addBias = $1 }),
        KernelEntry(fp16Name: "flash_attn_f16", fp32Name: "flash_attn_f32", bind: { $0.flashAttn = $1 }),
        KernelEntry(fp16Name: "flash_attn_heads_f16", fp32Name: nil, bind: { $0.flashAttnHeads = $1 }),
        KernelEntry(fp16Name: "bias_rope_to_heads_f16", fp32Name: nil, bind: { $0.biasRoPEToHeads = $1 }),
        KernelEntry(fp16Name: "add_bias_to_heads_f16", fp32Name: nil, bind: { $0.addBiasToHeads = $1 }),
        KernelEntry(fp16Name: "bias_gelu_inplace_f16", fp32Name: "bias_gelu_inplace_f32", bind: { $0.biasGelu = $1 }),
        KernelEntry(fp16Name: "bias_ls_residual_inplace_f16", fp32Name: "bias_ls_residual_inplace_f32", bind: { $0.biasLayerScaleResidual = $1 }),
        KernelEntry(fp16Name: "tokens_to_tex_f16", fp32Name: "tokens_to_tex_f32", bind: { $0.tokensToTex = $1 }),
        KernelEntry(fp16Name: "tokens_i8_to_tex_f16", fp32Name: nil, bind: { $0.tokensI8ToTex = $1 }),
        KernelEntry(fp16Name: "tex_relu_f16", fp32Name: "tex_relu_f32", bind: { $0.texRelu = $1 }),
        KernelEntry(fp16Name: "tex_add_f16", fp32Name: "tex_add_f32", bind: { $0.texAdd = $1 }),
        KernelEntry(fp16Name: "tex_bilinear_2x_f16", fp32Name: "tex_bilinear_2x_f32", bind: { $0.texBilinear2x = $1 }),
        KernelEntry(fp16Name: "tex_pixel_shuffle_bias_f16", fp32Name: "tex_pixel_shuffle_bias_f32", bind: { $0.texPixelShuffleBias = $1 }),
        KernelEntry(fp16Name: "tex_copy_rows_f16", fp32Name: "tex_copy_rows_f32", bind: { $0.texCopyRows = $1 }),
        KernelEntry(fp16Name: "tex_masked_channel_sum_f16", fp32Name: "tex_masked_channel_sum_f32", bind: { $0.texMaskedChannelSum = $1 }),
        KernelEntry(fp16Name: "tex_head1x1_sigmoid_u8_f16", fp32Name: "tex_head1x1_sigmoid_u8_f32", bind: { $0.texHead1x1SigmoidU8 = $1 }),
        KernelEntry(fp16Name: nil, fp32Name: "tex_im2col_f32", bind: { $0.texIm2Col = $1 }),
        KernelEntry(fp16Name: nil, fp32Name: "nchw_bias_relu_to_tex_f32", bind: { $0.nchwBiasReluToTex = $1 }),
        KernelEntry(fp16Name: "dequantize_group64_i8_f16", fp32Name: nil, bind: { $0.dequantizeGroup64I8 = $1 }),
        KernelEntry(fp16Name: "tex_rcu_skip_bilinear_relu_f16", fp32Name: "tex_rcu_skip_bilinear_relu_f32", bind: { $0.texRCUSkipBilinearRelu = $1 }),
        KernelEntry(fp16Name: "tex_add_3_f16", fp32Name: "tex_add_3_f32", bind: { $0.texAdd3 = $1 }),
    ]

    // MARK: - Precision accessors
    //
    // All fields are optional in `KernelSet` because the set is built by
    // binding from `kernelTable`; init verifies every shared kernel is
    // bound before storing the set, so `required` below is an internal
    // invariant guard, not a fallback. Exclusive kernels are bound only
    // for their owning precision; `exclusive` precondition-fails on the
    // wrong precision, which init's throwing compile makes unreachable
    // on the owning path (FP16-only heads, FP32-only im2col fallback).

    var patchPackRGBA8: MTLComputePipelineState { required(kernels.patchPackRGBA8, "patch_pack_rgba8") }
    var quantizeFeaturesChI8PSO: MTLComputePipelineState { exclusive(kernels.quantizeFeaturesChI8, "quantize_features_ch_i8") }
    var layerNorm: MTLComputePipelineState { required(kernels.layerNorm, "layer_norm") }
    var biasRoPE: MTLComputePipelineState { required(kernels.biasRoPE, "bias_rope_inplace") }
    var addBias: MTLComputePipelineState { required(kernels.addBias, "add_bias_inplace") }
    var flashAttn: MTLComputePipelineState { required(kernels.flashAttn, "flash_attn") }
    var flashAttnHeads: MTLComputePipelineState { exclusive(kernels.flashAttnHeads, "flash_attn_heads_f16") }
    var biasRoPEToHeads: MTLComputePipelineState { exclusive(kernels.biasRoPEToHeads, "bias_rope_to_heads_f16") }
    var addBiasToHeads: MTLComputePipelineState { exclusive(kernels.addBiasToHeads, "add_bias_to_heads_f16") }
    var biasGelu: MTLComputePipelineState { required(kernels.biasGelu, "bias_gelu_inplace") }
    var biasLayerScaleResidual: MTLComputePipelineState { required(kernels.biasLayerScaleResidual, "bias_ls_residual_inplace") }
    var tokensToTex: MTLComputePipelineState { required(kernels.tokensToTex, "tokens_to_tex") }
    var tokensI8ToTex: MTLComputePipelineState { exclusive(kernels.tokensI8ToTex, "tokens_i8_to_tex_f16") }
    var texRelu: MTLComputePipelineState { required(kernels.texRelu, "tex_relu") }
    var texAdd: MTLComputePipelineState { required(kernels.texAdd, "tex_add") }
    var texBilinear2x: MTLComputePipelineState { required(kernels.texBilinear2x, "tex_bilinear_2x") }
    var texPixelShuffleBias: MTLComputePipelineState { required(kernels.texPixelShuffleBias, "tex_pixel_shuffle_bias") }
    var texCopyRows: MTLComputePipelineState { required(kernels.texCopyRows, "tex_copy_rows") }
    var texMaskedChannelSum: MTLComputePipelineState { required(kernels.texMaskedChannelSum, "tex_masked_channel_sum") }
    var texHead1x1SigmoidU8: MTLComputePipelineState { required(kernels.texHead1x1SigmoidU8, "tex_head1x1_sigmoid_u8") }
    var texIm2Col: MTLComputePipelineState { exclusive(kernels.texIm2Col, "tex_im2col_f32") }
    var nchwBiasReluToTex: MTLComputePipelineState { exclusive(kernels.nchwBiasReluToTex, "nchw_bias_relu_to_tex_f32") }
    var dequantizeGroup64I8: MTLComputePipelineState { exclusive(kernels.dequantizeGroup64I8, "dequantize_group64_i8_f16") }
    var texRCUSkipBilinearRelu: MTLComputePipelineState { required(kernels.texRCUSkipBilinearRelu, "tex_rcu_skip_bilinear_relu") }
    var texAdd3: MTLComputePipelineState { required(kernels.texAdd3, "tex_add_3") }

    private func exclusive(
        _ pso: MTLComputePipelineState?, _ name: String
    ) -> MTLComputePipelineState {
        guard let pso else {
            // init compiles and binds every exclusive row for its precision,
            // so nil here means dispatch reached a precision-exclusive kernel
            // on the wrong precision — an internal invariant violation.
            preconditionFailure("Metal kernel \(name) was not compiled for this precision")
        }
        return pso
    }

    /// Shared-kernel unwrap. init guards every shared field before the
    /// set is stored, so nil here is an internal invariant violation.
    private func required(
        _ pso: MTLComputePipelineState?, _ name: String
    ) -> MTLComputePipelineState {
        guard let pso else {
            preconditionFailure("Metal kernel \(name) was not bound for this precision")
        }
        return pso
    }

    // MARK: - Disk Binary Archive Cache (best-effort; failures fall back to JIT)

    private static func binaryArchiveURL(device: MTLDevice, precision: MetalRuntime.ComputePrecision) -> URL? {
        guard let caches = try? FileManager.default.url(for: .cachesDirectory, in: .userDomainMask, appropriateFor: nil, create: true) else {
            return nil
        }
        let dir = caches.appendingPathComponent("BEN3Native", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let os = ProcessInfo.processInfo.operatingSystemVersion
        let deviceKey = device.name.unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) }.map { String($0) }.joined(separator: "-")
        let hash = SHA256.hash(data: Data(Self.mslSource.utf8)).map { String(format: "%02x", $0) }.joined()
        return dir.appendingPathComponent("\(deviceKey)-\(os.majorVersion).\(os.minorVersion).\(os.patchVersion)-\(precision.rawValue)-\(hash).metallib")
    }

    private static func loadBinaryArchive(device: MTLDevice, precision: MetalRuntime.ComputePrecision) -> MTLBinaryArchive? {
        guard let url = binaryArchiveURL(device: device, precision: precision),
              FileManager.default.fileExists(atPath: url.path) else { return nil }
        let descriptor = MTLBinaryArchiveDescriptor()
        descriptor.url = url
        return try? device.makeBinaryArchive(descriptor: descriptor)
    }

    private static func saveBinaryArchive(device: MTLDevice, library: MTLLibrary, names: [String], precision: MetalRuntime.ComputePrecision) {
        guard let url = binaryArchiveURL(device: device, precision: precision),
              !FileManager.default.fileExists(atPath: url.path) else { return }
        let descriptor = MTLBinaryArchiveDescriptor()
        guard let archive = try? device.makeBinaryArchive(descriptor: descriptor) else { return }
        for name in names {
            guard let fn = library.makeFunction(name: name) else { continue }
            let pipelineDescriptor = MTLComputePipelineDescriptor()
            pipelineDescriptor.computeFunction = fn
            _ = try? archive.addComputePipelineFunctions(descriptor: pipelineDescriptor)
        }
        let tmp = url.deletingLastPathComponent().appendingPathComponent(".\(url.lastPathComponent).tmp-\(ProcessInfo.processInfo.processIdentifier)")
        guard (try? archive.serialize(to: tmp)) != nil,
              FileManager.default.fileExists(atPath: tmp.path) else { return }
        try? FileManager.default.moveItem(at: tmp, to: url)
    }

    /// Pure Swift mirror of the Abramowitz-Stegun 7.1.26 erf approximation used in `bias_gelu_inplace`
    /// so unit tests can directly verify exact GELU accuracy (< 1.5e-7).
    static func geluApprox(_ x: Float) -> Float {
        let scaled = x * Float(0.7071067811865475)
        let sign: Float = scaled < 0 ? -1.0 : 1.0
        let ax = abs(scaled)
        let erfVal: Float
        if ax > 6.0 {
            erfVal = sign
        } else {
            let t = 1.0 / (1.0 + 0.3275911 * ax)
            let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
            erfVal = sign * (1.0 - poly * exp(-ax * ax))
        }
        return 0.5 * x * (1.0 + erfVal)
    }

    private static let mslSource = """
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;

    // Abramowitz & Stegun 7.1.26 erf approximation (max abs error <= 1.5e-7 over all R).
    inline float erf_approx(float x) {
        float sign = (x < 0.0f) ? -1.0f : 1.0f;
        float ax = fabs(x);
        if (ax > 6.0f) return sign;
        float t = 1.0f / (1.0f + 0.3275911f * ax);
        float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
        return sign * (1.0f - poly * exp(-ax * ax));
    }

    // 1. Pack RGBA8 image [imgSize, imgSize, 4] directly into normalized patch rows [grid*grid, 768].
    // Vectorized: one thread per (x, y) pixel reads uchar4 once and writes
    // the R, G, B planes at cols c*256 + dy*16 + dx. Grid: (imgSize, imgSize) in pixel space.
    template<typename T>
    kernel void patch_pack_rgba8_impl(
        device const uchar* srcRGBA [[buffer(0)]],
        device T* dst [[buffer(1)]],
        constant uint& imgSize [[buffer(2)]],
        constant uint& gridSize [[buffer(3)]],
        constant float3& mean [[buffer(4)]],
        constant float3& invStd [[buffer(5)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint patchW = imgSize >> 4; // gridSize, == 64
        if (gid.x >= imgSize || gid.y >= imgSize) return;
        uint px = gid.x >> 4;
        uint py = gid.y >> 4;
        uint dx = gid.x & 15;
        uint dy = gid.y & 15;
        uint patch = py * patchW + px;
        uchar4 raw4 = *(device const uchar4*)(srcRGBA + (gid.y * imgSize + gid.x) * 4);
        uint colBase = dy * 16 + dx;
        float scale = 1.0f / 255.0f;
        dst[patch * 768 + colBase]               = T((float(raw4.x) * scale - mean.x) * invStd.x);
        dst[patch * 768 + 256 + colBase]         = T((float(raw4.y) * scale - mean.y) * invStd.y);
        dst[patch * 768 + 512 + colBase]         = T((float(raw4.z) * scale - mean.z) * invStd.z);
    }
    template [[host_name("patch_pack_rgba8_f16")]] kernel void patch_pack_rgba8_impl<half>(device const uchar*, device half*, constant uint&, constant uint&, constant float3&, constant float3&, uint2);
    template [[host_name("patch_pack_rgba8_f32")]] kernel void patch_pack_rgba8_impl<float>(device const uchar*, device float*, constant uint&, constant uint&, constant float3&, constant float3&, uint2);

    // 1b. Per-channel symmetric INT8 quantization of FP16 encoder features [4096, 768] -> 3 MiB int8 + 3 KB float scales.
    // Coalesced: Grid: (768/32, 1, 1) = 24 threadgroups; TG (32, 8, 1) = 256 threads.
    // ch = tgid.x*32 + tid.x (contiguous 32 channels across simd lanes), y = tid.y splits
    // tokenCount with stride 8. sharedMax[8][32] reduces localMax across the 8 rows.
    kernel void quantize_features_ch_i8(
        device const half* src [[buffer(0)]],
        device char* dst [[buffer(1)]],
        device float* scales [[buffer(2)]],
        constant uint& tokenCount [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint2 tid [[thread_position_in_threadgroup]],
        uint simdLane [[thread_index_in_simdgroup]],
        uint simdGroup [[simdgroup_index_in_threadgroup]]
    ) {
        uint ch = tgid.x * 32 + tid.x;
        if (ch >= 768) return;
        threadgroup float sharedMax[8][32];
        float localMax = 0.0f;
        for (uint t = tid.y; t < tokenCount; t += 8) {
            localMax = max(localMax, fabs(float(src[t * 768 + ch])));
        }
        sharedMax[tid.y][tid.x] = localMax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // One thread per channel folds the 8 row maxima.
        threadgroup float chanMax[32];
        if (tid.y == 0 && tid.x < 32) {
            float m = 0.0f;
            for (uint r = 0; r < 8; r++) m = max(m, sharedMax[r][tid.x]);
            chanMax[tid.x] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float maxAbs = chanMax[tid.x];
        float invScale = (maxAbs > 0.0f) ? (127.0f / maxAbs) : 0.0f;
        if (tid.x == 0 && tid.y == 0) {
            for (uint c = 0; c < 32; c++) {
                float m = chanMax[c];
                scales[tgid.x * 32 + c] = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 1.0f;
            }
        }
        for (uint t = tid.y; t < tokenCount; t += 8) {
            float q = clamp(rint(float(src[t * 768 + ch]) * invScale), -127.0f, 127.0f);
            dst[t * 768 + ch] = char(q);
        }
    }

    // 1d. GPU dequantize of group-64 INT8 weights [outer, inner] + FP32 scales
    // [outer, ceil(inner/64)] directly into an FP16 buffer. One thread per
    // 4-element vector inside a 64-element group; grid covers ceil(inner/4)
    // vectors per row, TG (256, 1, 1).
    kernel void dequantize_group64_i8_f16(
        device const char* src [[buffer(0)]],
        device const float* scales [[buffer(1)]],
        device half* dst [[buffer(2)]],
        constant uint& outer [[buffer(3)]],
        constant uint& inner [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint o = gid.y;
        uint col = gid.x << 2;
        if (o >= outer || col >= inner) return;
        uint group = col >> 6;
        float scale = scales[o * ((inner + 63) / 64) + group];
        char4 q = *(device const char4*)(src + o * inner + col);
        half4 v = half4(
            half(float(q.x) * scale),
            half(float(q.y) * scale),
            half(float(q.z) * scale),
            half(float(q.w) * scale)
        );
        *(device half4*)(dst + o * inner + col) = v;
    }

    // 1c. Dequantize per-channel INT8 encoder tokens [height * 64, 768] directly into texture2d_array<half>.
    kernel void tokens_i8_to_tex_f16(
        device const char* src [[buffer(0)]],
        device const float* scales [[buffer(1)]],
        texture2d_array<half, access::write> dst [[texture(0)]],
        constant uint& height [[buffer(2)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= 64 || gid.y >= height || gid.z >= 192) return;
        uint chBase = gid.z << 2;
        uint base = (gid.y * 64 + gid.x) * 768 + chBase;
        float4 v = float4(
            float(src[base])     * scales[chBase],
            float(src[base + 1]) * scales[chBase + 1],
            float(src[base + 2]) * scales[chBase + 2],
            float(src[base + 3]) * scales[chBase + 3]
        );
        dst.write(half4(v), uint2(gid.x, gid.y), gid.z);
    }

    // 2. LayerNorm over hidden=768 with FP32 mean/variance accumulation (eps = 1e-5).
    // Vectorized: TG (192, 1, 1) = 6 simdgroups, each thread owns 4 contiguous
    // elements (tid*4 ..< tid*4+4). 192*4 = 768.
    template<typename T, typename T4>
    kernel void layer_norm_impl(
        device const T* src [[buffer(0)]],
        device T* dst [[buffer(1)]],
        device const float* gamma [[buffer(2)]],
        device const float* beta [[buffer(3)]],
        constant uint& rows [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint simdLane [[thread_index_in_simdgroup]],
        uint simdGroup [[simdgroup_index_in_threadgroup]]
    ) {
        if (row >= rows) return;
        device const T* inRow = src + row * 768;
        device T* outRow = dst + row * 768;
        uint base = tid << 2;
        T4 v = *(device const T4*)(inRow + base);
        float4 fv = float4(v);
        float sum = simd_sum(dot(fv, float4(1.0f)));
        threadgroup float warpBuf[6];
        if (simdLane == 0) warpBuf[simdGroup] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totalSum = (simdLane < 6) ? warpBuf[simdLane] : 0.0f;
        float mean = simd_sum(totalSum) * (1.0f / 768.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 d = fv - float4(mean);
        float sq = simd_sum(dot(d, d));
        if (simdLane == 0) warpBuf[simdGroup] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totalSq = (simdLane < 6) ? warpBuf[simdLane] : 0.0f;
        float invStd = rsqrt(simd_sum(totalSq) * (1.0f / 768.0f) + 1e-5f);
        float4 g = float4(gamma[base], gamma[base + 1], gamma[base + 2], gamma[base + 3]);
        float4 b = float4(beta[base], beta[base + 1], beta[base + 2], beta[base + 3]);
        *(device T4*)(outRow + base) = T4(d * float4(invStd) * g + b);
    }
    template [[host_name("layer_norm_f16")]] kernel void layer_norm_impl<half, half4>(device const half*, device half*, device const float*, device const float*, constant uint&, uint, uint, uint, uint);
    template [[host_name("layer_norm_f32")]] kernel void layer_norm_impl<float, float4>(device const float*, device float*, device const float*, device const float*, constant uint&, uint, uint, uint, uint);

    // 3. In-place optional bias + exact DINOv3 half-RoPE on [rows, 768] starting at tokenOffset.
    // Grid: (384, rows, 1) -> each thread handles one (head, pairDim) = 12 * 32 = 384 pairs per row.
    template<typename T>
    kernel void bias_rope_inplace_impl(
        device T* data [[buffer(0)]],
        device const float* bias [[buffer(1)]],
        device const float* cosHalf [[buffer(2)]],
        device const float* sinHalf [[buffer(3)]],
        constant uint& rows [[buffer(4)]],
        constant uint& tokenOffset [[buffer(5)]],
        constant uint& hasBias [[buffer(6)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint pairIdx = gid.x; // 0..<384
        uint r = gid.y;
        if (pairIdx >= 384 || r >= rows) return;
        uint head = pairIdx >> 5;   // 0..<12
        uint d = pairIdx & 31;      // 0..<32
        uint c0 = (head << 6) + d;
        uint c1 = c0 + 32;
        device T* rowPtr = data + r * 768;
        float x0 = float(rowPtr[c0]) + (hasBias ? bias[c0] : 0.0f);
        float x1 = float(rowPtr[c1]) + (hasBias ? bias[c1] : 0.0f);
        uint ropeIdx = (tokenOffset + r) * 32 + d;
        float cv = cosHalf[ropeIdx];
        float sv = sinHalf[ropeIdx];
        rowPtr[c0] = T(x0 * cv - x1 * sv);
        rowPtr[c1] = T(x1 * cv + x0 * sv);
    }
    template [[host_name("bias_rope_inplace_f16")]] kernel void bias_rope_inplace_impl<half>(device half*, device const float*, device const float*, device const float*, constant uint&, constant uint&, constant uint&, uint2);
    template [[host_name("bias_rope_inplace_f32")]] kernel void bias_rope_inplace_impl<float>(device float*, device const float*, device const float*, device const float*, constant uint&, constant uint&, constant uint&, uint2);

    // 4. In-place row bias addition [rows, cols] += bias[cols]. Vectorized:
    // grid.x is in 4-column units; one thread handles 4 contiguous columns.
    template<typename T, typename T4>
    kernel void add_bias_inplace_impl(
        device T* data [[buffer(0)]],
        device const float* bias [[buffer(1)]],
        constant uint& rows [[buffer(2)]],
        constant uint& cols [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint c0 = gid.x << 2;
        if (c0 >= cols || gid.y >= rows) return;
        uint idx = gid.y * cols + c0;
        float4 b = float4(bias[c0], bias[c0 + 1], bias[c0 + 2], bias[c0 + 3]);
        *(device T4*)(data + idx) = T4(float4(*(device const T4*)(data + idx)) + b);
    }
    template [[host_name("add_bias_inplace_f16")]] kernel void add_bias_inplace_impl<half, half4>(device half*, device const float*, constant uint&, constant uint&, uint2);
    template [[host_name("add_bias_inplace_f32")]] kernel void add_bias_inplace_impl<float, float4>(device float*, device const float*, constant uint&, constant uint&, uint2);

    // 4b. FP16-only: optional bias + exact DINOv3 half-RoPE + optional pre-scale
    //     from [rows, 768] row-major src into head-contiguous dst
    //     [12, paddedRows, 64], zero-filling rows rows..<paddedRows.
    //     One thread per (head, row, pairDim): grid (32, paddedRows, 12).
    //     hasBias: 1 adds FP32 bias[768] before RoPE; scale multiplies the
    //     rotated pair (scaleLog2 for Q, 1.0 for K).
    kernel void bias_rope_to_heads_f16(
        device const half* src [[buffer(0)]],
        device half* dst [[buffer(1)]],
        device const float* bias [[buffer(2)]],
        device const float* cosHalf [[buffer(3)]],
        device const float* sinHalf [[buffer(4)]],
        constant uint& rows [[buffer(5)]],
        constant uint& paddedRows [[buffer(6)]],
        constant uint& hasBias [[buffer(7)]],
        constant float& scale [[buffer(8)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        uint d = gid.x;      // 0..<32 pair dim
        uint r = gid.y;      // 0..<paddedRows
        uint head = gid.z;   // 0..<12
        uint dstIdx = ((head * paddedRows) + r) << 6;
        uint c0 = (head << 6) + d;
        uint c1 = c0 + 32;
        if (r >= rows) {
            dst[dstIdx + d] = 0.0h;
            dst[dstIdx + d + 32] = 0.0h;
            return;
        }
        device const half* rowPtr = src + r * 768;
        float x0 = float(rowPtr[c0]) + (hasBias ? bias[c0] : 0.0f);
        float x1 = float(rowPtr[c1]) + (hasBias ? bias[c1] : 0.0f);
        uint ropeIdx = r * 32 + d;
        float cv = cosHalf[ropeIdx];
        float sv = sinHalf[ropeIdx];
        dst[dstIdx + d] = half((x0 * cv - x1 * sv) * scale);
        dst[dstIdx + d + 32] = half((x1 * cv + x0 * sv) * scale);
    }

    // 4c. FP16-only: [rows, 768] row-major src + FP32 bias[768] into
    //     head-contiguous dst [12, paddedRows, 64], zero-filling rows
    //     rows..<paddedRows. Grid (64, paddedRows, 12) in 4-column units.
    kernel void add_bias_to_heads_f16(
        device const half* src [[buffer(0)]],
        device half* dst [[buffer(1)]],
        device const float* bias [[buffer(2)]],
        constant uint& rows [[buffer(3)]],
        constant uint& paddedRows [[buffer(4)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        uint c0 = gid.x << 2;   // 0..<64 in 4-column units
        uint r = gid.y;         // 0..<paddedRows
        uint head = gid.z;      // 0..<12
        uint dstIdx = ((head * paddedRows) + r) << 6;
        if (r >= rows) {
            *(device half4*)(dst + dstIdx + c0) = half4(0.0h);
            return;
        }
        uint srcIdx = r * 768 + (head << 6) + c0;
        float4 b = float4(bias[head * 64 + c0], bias[head * 64 + c0 + 1],
                          bias[head * 64 + c0 + 2], bias[head * 64 + c0 + 3]);
        *(device half4*)(dst + dstIdx + c0) =
            half4(float4(*(device const half4*)(src + srcIdx)) + b);
    }

    // 5a. Direct-L1 head-contiguous FlashAttention-2 (FP16).
    //     Q/K/V are head-major [12, kvStride, 64] where kvStride = ceil(kvLen/32)*32;
    //     K and V rows kvLen..<kvStride are zero-padded by the conversion kernels,
    //     so simdgroup_load straight from device memory never reads OOB.
    //     Q_TILE=64, KV_TILE=32, 4 independent simdgroups (16 Q rows each, 2x reuse
    //     of every K/V tile across m=0,1), ZERO threadgroup_barriers in the entire
    //     kernel, 24 KB threadgroup memory (sAcc reused for initial Q load), exact
    //     FP32 Q@K^T, in-kernel FP32 scaleLog2, and FP32 accO.
    //     Dispatch: width = ceil(qLen / 64), height = 12, threadsPerTG = 128.
    kernel void flash_attn_heads_f16(
        device const half* Q [[buffer(0)]],
        device const half* K [[buffer(1)]],
        device const half* V [[buffer(2)]],
        device half* O [[buffer(3)]],
        constant uint& qLen [[buffer(4)]],
        constant uint& kvStride [[buffer(5)]],
        constant uint& kvLen [[buffer(6)]],
        constant float& scaleLog2 [[buffer(7)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint simdLane [[thread_index_in_simdgroup]],
        uint simdGroup [[simdgroup_index_in_threadgroup]]
    ) {
        constexpr uint HEAD_DIM = 64;
        constexpr uint Q_TILE = 64;
        constexpr uint KV_TILE = 32;

        uint qBlockStart = tgid.x * Q_TILE;
        uint headIdx = tgid.y;

        device const half* Qh = Q + headIdx * (kvStride * HEAD_DIM);
        device const half* Kh = K + headIdx * (kvStride * HEAD_DIM);
        device const half* Vh = V + headIdx * (kvStride * HEAD_DIM);

        threadgroup half sQ[Q_TILE * HEAD_DIM];     // 8 KB (2 KB / simdgroup)
        threadgroup float sBuf[Q_TILE * KV_TILE];   // 8 KB (2 KB / simdgroup = 16x32 OR 8x64 floats)

        uint sgRowStart = simdGroup * 16;
        threadgroup half* sgQ = sQ + sgRowStart * HEAD_DIM;
        threadgroup float* sgBuf = sBuf + sgRowStart * KV_TILE;

        // Each simdgroup loads its own 16 Q rows into sgQ (16 * 64 = 1024 halfs = 256 half4s).
        for (uint idx = simdLane; idx < (16 * HEAD_DIM) / 4; idx += 32) {
            uint elem = idx * 4;
            uint r = elem >> 6;
            uint c = elem & 63;
            uint gr = qBlockStart + sgRowStart + r;
            half4 v = (gr < qLen) ? *(device const half4*)(Qh + gr * HEAD_DIM + c) : half4(0.0h);
            *(threadgroup half4*)(sgQ + elem) = v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 accO[2][8];
        for (uint m = 0; m < 2; m++) {
            for (uint j = 0; j < 8; j++) accO[m][j] = simdgroup_float8x8(0.0f);
        }

        // 32 lanes cover 16 rows: 2 lanes per row, 16 KV columns per lane.
        uint localRow = simdLane >> 1;
        uint subLane = simdLane & 1;
        float rowMax = -INFINITY;
        float rowSum = 0.0f;

        uint numKVTiles = (kvLen + KV_TILE - 1) / KV_TILE;
        for (uint tile = 0; tile < numKVTiles; tile++) {
            uint kvStart = tile * KV_TILE;

            // Q @ K^T: load q0/q1 from fast TG SRAM (sgQ) and kMat once per (n,k) for 2x reuse.
            for (uint n = 0; n < 4; n++) {
                simdgroup_float8x8 s0 = simdgroup_float8x8(0.0f);
                simdgroup_float8x8 s1 = simdgroup_float8x8(0.0f);
                for (uint k = 0; k < 8; k++) {
                    simdgroup_half8x8 q0, q1, kMat;
                    simdgroup_load(q0, sgQ + k * 8, HEAD_DIM);
                    simdgroup_load(q1, sgQ + 8 * HEAD_DIM + k * 8, HEAD_DIM);
                    simdgroup_load(kMat, Kh + (kvStart + n * 8) * HEAD_DIM + k * 8, HEAD_DIM, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s0, q0, kMat, s0);
                    simdgroup_multiply_accumulate(s1, q1, kMat, s1);
                }
                simdgroup_store(s0, sgBuf + n * 8, KV_TILE);
                simdgroup_store(s1, sgBuf + 8 * KV_TILE + n * 8, KV_TILE);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup float* rowS = sgBuf + localRow * KV_TILE;
            float vals[16];
            float tileMax = -INFINITY;
            for (uint i = 0; i < 16; i++) {
                uint col = subLane + i * 2;
                float v = ((kvStart + col) < kvLen) ? (rowS[col] * scaleLog2) : -INFINITY;
                vals[i] = v;
                tileMax = max(tileMax, v);
            }
            tileMax = max(tileMax, simd_shuffle_xor(tileMax, 1));

            float newMax = max(rowMax, tileMax);
            float alpha = (tile == 0) ? 0.0f : exp2(rowMax - newMax);
            bool needRescale = (tile > 0) && (newMax > rowMax);

            float tileSum = 0.0f;
            for (uint i = 0; i < 16; i++) {
                uint col = subLane + i * 2;
                float e = ((kvStart + col) < kvLen) ? exp2(vals[i] - newMax) : 0.0f;
                vals[i] = e;
                tileSum += e;
            }
            tileSum += simd_shuffle_xor(tileSum, 1);

            rowMax = newMax;
            rowSum = (tile == 0) ? tileSum : (rowSum * alpha + tileSum);

            if (simd_any(needRescale)) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                // Rescale m=0 (rows 0..7) and m=1 (rows 8..15) sequentially in sgBuf (8x64 floats).
                for (uint m = 0; m < 2; m++) {
                    for (uint j = 0; j < 8; j++) {
                        simdgroup_store(accO[m][j], sgBuf + j * 8, HEAD_DIM);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (needRescale && (localRow >= m * 8) && (localRow < (m + 1) * 8)) {
                        threadgroup float* rowO = sgBuf + (localRow - m * 8) * HEAD_DIM;
                        for (uint c = subLane; c < HEAD_DIM; c += 2) rowO[c] *= alpha;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint j = 0; j < 8; j++) {
                        simdgroup_load(accO[m][j], sgBuf + j * 8, HEAD_DIM);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                // Ensure all lanes finish reading rowS from sgBuf before overwriting it with sgP.
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            // P @ V: write P row as half into sgP (aliases sgBuf), load each V tile once for m=0,1.
            threadgroup half* sgP = (threadgroup half*)sgBuf;
            for (uint i = 0; i < 16; i++) {
                sgP[localRow * KV_TILE + subLane + i * 2] = half(vals[i]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0; k < 4; k++) {
                simdgroup_half8x8 p0, p1;
                simdgroup_load(p0, sgP + k * 8, KV_TILE);
                simdgroup_load(p1, sgP + 8 * KV_TILE + k * 8, KV_TILE);
                for (uint j = 0; j < 8; j++) {
                    simdgroup_half8x8 vMat;
                    simdgroup_load(vMat, Vh + (kvStart + k * 8) * HEAD_DIM + j * 8, HEAD_DIM);
                    simdgroup_multiply_accumulate(accO[0][j], p0, vMat, accO[0][j]);
                    simdgroup_multiply_accumulate(accO[1][j], p1, vMat, accO[1][j]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Write m=0 (rows 0..7) and m=1 (rows 8..15) sequentially through sgBuf (8x64 floats).
        float invSum = 1.0f / rowSum;
        for (uint m = 0; m < 2; m++) {
            for (uint j = 0; j < 8; j++) {
                simdgroup_store(accO[m][j], sgBuf + j * 8, HEAD_DIM);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if ((localRow >= m * 8) && (localRow < (m + 1) * 8)) {
                uint globalRow = qBlockStart + sgRowStart + localRow;
                if (globalRow < qLen) {
                    threadgroup float* rowO = sgBuf + (localRow - m * 8) * HEAD_DIM;
                    device half* dstRow = O + (globalRow * 768 + headIdx * 64);
                    for (uint c = subLane; c < HEAD_DIM; c += 2) {
                        dstRow[c] = half(rowO[c] * invSum);
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // 5. FlashAttention-2 (FP16: Q_TILE=32, KV_TILE=64, 128 threads, 4 simdgroups,
    //    16 KB threadgroup memory, base-2 exp2 online softmax).
    //    Each simdgroup owns 8 disjoint Q rows: scores in sWork[sgRowStart..+8],
    //    rescale is 1-phase with simdgroup_barrier only (no 2-phase split).
    //    Supports chunked Q [qLen, 768], full K/V [kvLen, 768], writes O [qLen, 768].
    kernel void flash_attn_f16(
        device const half* Q [[buffer(0)]],
        device const half* K [[buffer(1)]],
        device const half* V [[buffer(2)]],
        device half* O [[buffer(3)]],
        constant uint& qLen [[buffer(4)]],
        constant uint& kvLen [[buffer(5)]],
        constant float& scaleLog2 [[buffer(6)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint simdLane [[thread_index_in_simdgroup]],
        uint simdGroup [[simdgroup_index_in_threadgroup]]
    ) {
        constexpr uint HEAD_DIM = 64;
        constexpr uint STRIDE = 768;
        constexpr uint Q_TILE = 32;
        constexpr uint KV_TILE = 64;

        uint qBlockStart = tgid.x * Q_TILE;
        uint headCol = tgid.y * HEAD_DIM;

        device const half* Q_h = Q + headCol;
        device const half* K_h = K + headCol;
        device const half* V_h = V + headCol;
        device half* O_h = O + headCol;

        threadgroup half sKV[KV_TILE * HEAD_DIM];        // 8 KB
        threadgroup float sWork[Q_TILE * KV_TILE];       // 8 KB (also holds sQ=4KB, sP=4KB)
        threadgroup half* sP = (threadgroup half*)sWork;
        threadgroup half* sQ = (threadgroup half*)sWork;

        uint sgRowStart = simdGroup * 8;
        for (uint idx = tid; idx < (Q_TILE * HEAD_DIM) / 4; idx += 128) {
            uint elem = idx * 4;
            uint r = elem / HEAD_DIM;
            uint c = elem % HEAD_DIM;
            uint globalR = qBlockStart + r;
            half4 v = (globalR < qLen) ? *(device const half4*)(Q_h + globalR * STRIDE + c) : half4(0.0h);
            *(threadgroup half4*)(sQ + r * HEAD_DIM + c) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 qMat[8];
        for (uint k = 0; k < 8; k++) {
            simdgroup_load(qMat[k], sQ + sgRowStart * HEAD_DIM + k * 8, HEAD_DIM);
        }

        simdgroup_float8x8 accO[8];
        for (uint j = 0; j < 8; j++) {
            accO[j] = simdgroup_float8x8(0.0f);
        }

        uint localRow = simdLane >> 2;
        uint subLane = simdLane & 3;
        float rowMax = -INFINITY;
        float rowSum = 0.0f;

        uint numKVTiles = (kvLen + KV_TILE - 1) / KV_TILE;

        for (uint tile = 0; tile < numKVTiles; tile++) {
            uint kvStart = tile * KV_TILE;
            uint kvValid = min(KV_TILE, kvLen - kvStart);

            for (uint idx = tid; idx < (KV_TILE * HEAD_DIM) / 4; idx += 128) {
                uint elem = idx * 4;
                uint r = elem / HEAD_DIM;
                uint c = elem % HEAD_DIM;
                uint globalR = kvStart + r;
                half4 v = (globalR < kvLen) ? *(device const half4*)(K_h + globalR * STRIDE + c) : half4(0.0h);
                *(threadgroup half4*)(sKV + r * HEAD_DIM + c) = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint n = 0; n < 8; n++) {
                simdgroup_float8x8 sAcc = simdgroup_float8x8(0.0f);
                for (uint k = 0; k < 8; k++) {
                    simdgroup_half8x8 kMat;
                    simdgroup_load(kMat, sKV + (n * 8) * HEAD_DIM + k * 8, HEAD_DIM, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(sAcc, qMat[k], kMat, sAcc);
                }
                simdgroup_store(sAcc, sWork + sgRowStart * KV_TILE + n * 8, KV_TILE);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup float* rowS = sWork + (sgRowStart + localRow) * KV_TILE;
            float vals[16];
            float tileMax = -INFINITY;
            for (uint i = 0; i < 16; i++) {
                uint col = subLane + i * 4;
                float v = (col < kvValid) ? (rowS[col] * scaleLog2) : -INFINITY;
                vals[i] = v;
                tileMax = max(tileMax, v);
            }
            tileMax = max(tileMax, simd_shuffle_xor(tileMax, 1));
            tileMax = max(tileMax, simd_shuffle_xor(tileMax, 2));

            float newMax = max(rowMax, tileMax);
            float alpha = (tile == 0) ? 0.0f : exp2(rowMax - newMax);
            bool needRescale = (tile > 0) && (newMax > rowMax);

            float tileSum = 0.0f;
            for (uint i = 0; i < 16; i++) {
                uint col = subLane + i * 4;
                float e = (col < kvValid) ? exp2(vals[i] - newMax) : 0.0f;
                vals[i] = e;
                tileSum += e;
            }
            tileSum += simd_shuffle_xor(tileSum, 1);
            tileSum += simd_shuffle_xor(tileSum, 2);

            rowMax = newMax;
            rowSum = (tile == 0) ? tileSum : (rowSum * alpha + tileSum);

            // Rescale via threadgroup memory in two phases (simdgroups 0-1,
            // then 2-3), mirroring the proven 8-simdgroup kernel: each phase
            // stores, threadgroup_barrier, rescales, threadgroup_barrier,
            // reloads. Phase split keeps every barrier unconditional.
            for (uint phase = 0; phase < 2; phase++) {
                bool inPhase = ((simdGroup >> 1) == phase);
                if (inPhase && simd_any(needRescale)) {
                    for (uint j = 0; j < 8; j++) {
                        simdgroup_store(accO[j], sWork + sgRowStart * HEAD_DIM + j * 8, HEAD_DIM);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (inPhase && needRescale) {
                    threadgroup float* rowO = sWork + (sgRowStart + localRow) * HEAD_DIM;
                    for (uint c = subLane; c < HEAD_DIM; c += 4) rowO[c] *= alpha;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (inPhase && simd_any(needRescale)) {
                    for (uint j = 0; j < 8; j++) {
                        simdgroup_load(accO[j], sWork + sgRowStart * HEAD_DIM + j * 8, HEAD_DIM);
                    }
                }
            }

            threadgroup half* rowP = sP + (sgRowStart + localRow) * KV_TILE;
            for (uint i = 0; i < 16; i++) {
                rowP[subLane + i * 4] = half(vals[i]);
            }
            for (uint idx = tid; idx < (KV_TILE * HEAD_DIM) / 4; idx += 128) {
                uint elem = idx * 4;
                uint r = elem / HEAD_DIM;
                uint c = elem % HEAD_DIM;
                uint globalR = kvStart + r;
                half4 v = (globalR < kvLen) ? *(device const half4*)(V_h + globalR * STRIDE + c) : half4(0.0h);
                *(threadgroup half4*)(sKV + r * HEAD_DIM + c) = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0; k < 8; k++) {
                simdgroup_half8x8 pMat;
                simdgroup_load(pMat, sP + sgRowStart * KV_TILE + k * 8, KV_TILE);
                for (uint j = 0; j < 8; j++) {
                    simdgroup_half8x8 vMat;
                    simdgroup_load(vMat, sKV + (k * 8) * HEAD_DIM + j * 8, HEAD_DIM);
                    simdgroup_multiply_accumulate(accO[j], pMat, vMat, accO[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint j = 0; j < 8; j++) {
            simdgroup_store(accO[j], sWork + sgRowStart * HEAD_DIM + j * 8, HEAD_DIM);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint globalRow = qBlockStart + sgRowStart + localRow;
        if (globalRow < qLen) {
            float invSum = 1.0f / rowSum;
            threadgroup float* rowO = sWork + (sgRowStart + localRow) * HEAD_DIM;
            device half* dstRow = O_h + globalRow * STRIDE;
            for (uint c = subLane; c < HEAD_DIM; c += 4) {
                dstRow[c] = half(rowO[c] * invSum);
            }
        }
    }

    // 6. FlashAttention-2 (FP32: Q_TILE=32, KV_TILE=32, 16 KB TG memory).
    kernel void flash_attn_f32(
        device const float* Q [[buffer(0)]],
        device const float* K [[buffer(1)]],
        device const float* V [[buffer(2)]],
        device float* O [[buffer(3)]],
        constant uint& qLen [[buffer(4)]],
        constant uint& kvLen [[buffer(5)]],
        constant float& scaleLog2 [[buffer(6)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint simdLane [[thread_index_in_simdgroup]],
        uint simdGroup [[simdgroup_index_in_threadgroup]]
    ) {
        constexpr uint HEAD_DIM = 64;
        constexpr uint STRIDE = 768;
        constexpr uint Q_TILE = 32;
        constexpr uint KV_TILE = 32;

        uint qBlockStart = tgid.x * Q_TILE;
        uint headCol = tgid.y * HEAD_DIM;

        device const float* Q_h = Q + headCol;
        device const float* K_h = K + headCol;
        device const float* V_h = V + headCol;
        device float* O_h = O + headCol;

        threadgroup float sKV[KV_TILE * HEAD_DIM];
        threadgroup float sWork[Q_TILE * HEAD_DIM];

        uint sgRowStart = simdGroup * 8;
        for (uint idx = tid; idx < (Q_TILE * HEAD_DIM) / 4; idx += 128) {
            uint elem = idx * 4;
            uint r = elem / HEAD_DIM;
            uint c = elem % HEAD_DIM;
            uint globalR = qBlockStart + r;
            float4 v = (globalR < qLen) ? *(device const float4*)(Q_h + globalR * STRIDE + c) : float4(0.0f);
            *(threadgroup float4*)(sWork + r * HEAD_DIM + c) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 qMat[8];
        for (uint k = 0; k < 8; k++) {
            simdgroup_load(qMat[k], sWork + sgRowStart * HEAD_DIM + k * 8, HEAD_DIM);
        }

        simdgroup_float8x8 accO[8];
        for (uint j = 0; j < 8; j++) {
            accO[j] = simdgroup_float8x8(0.0f);
        }

        uint localRow = simdLane >> 2;
        uint subLane = simdLane & 3;
        float rowMax = -INFINITY;
        float rowSum = 0.0f;

        uint numKVTiles = (kvLen + KV_TILE - 1) / KV_TILE;

        for (uint tile = 0; tile < numKVTiles; tile++) {
            uint kvStart = tile * KV_TILE;
            uint kvValid = min(KV_TILE, kvLen - kvStart);

            for (uint idx = tid; idx < (KV_TILE * HEAD_DIM) / 4; idx += 128) {
                uint elem = idx * 4;
                uint r = elem / HEAD_DIM;
                uint c = elem % HEAD_DIM;
                uint globalR = kvStart + r;
                float4 v = (globalR < kvLen) ? *(device const float4*)(K_h + globalR * STRIDE + c) : float4(0.0f);
                *(threadgroup float4*)(sKV + r * HEAD_DIM + c) = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint n = 0; n < 4; n++) {
                simdgroup_float8x8 sAcc = simdgroup_float8x8(0.0f);
                for (uint k = 0; k < 8; k++) {
                    simdgroup_float8x8 kMat;
                    simdgroup_load(kMat, sKV + (n * 8) * HEAD_DIM + k * 8, HEAD_DIM, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(sAcc, qMat[k], kMat, sAcc);
                }
                simdgroup_store(sAcc, sWork + sgRowStart * KV_TILE + n * 8, KV_TILE);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup float* rowS = sWork + (sgRowStart + localRow) * KV_TILE;
            float vals[8];
            float tileMax = -INFINITY;
            for (uint i = 0; i < 8; i++) {
                uint col = subLane + i * 4;
                float v = (col < kvValid) ? (rowS[col] * scaleLog2) : -INFINITY;
                vals[i] = v;
                tileMax = max(tileMax, v);
            }
            tileMax = max(tileMax, simd_shuffle_xor(tileMax, 1));
            tileMax = max(tileMax, simd_shuffle_xor(tileMax, 2));

            float newMax = max(rowMax, tileMax);
            float alpha = (tile == 0) ? 0.0f : exp2(rowMax - newMax);
            bool needRescale = (tile > 0) && (newMax > rowMax);

            float tileSum = 0.0f;
            for (uint i = 0; i < 8; i++) {
                uint col = subLane + i * 4;
                float e = (col < kvValid) ? exp2(vals[i] - newMax) : 0.0f;
                vals[i] = e;
                tileSum += e;
            }
            tileSum += simd_shuffle_xor(tileSum, 1);
            tileSum += simd_shuffle_xor(tileSum, 2);

            rowMax = newMax;
            rowSum = (tile == 0) ? tileSum : (rowSum * alpha + tileSum);

            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_any(needRescale)) {
                for (uint j = 0; j < 8; j++) {
                    simdgroup_store(accO[j], sWork + sgRowStart * HEAD_DIM + j * 8, HEAD_DIM);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (needRescale) {
                    threadgroup float* rowO = sWork + (sgRowStart + localRow) * HEAD_DIM;
                    for (uint c = subLane; c < HEAD_DIM; c += 4) rowO[c] *= alpha;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0; j < 8; j++) {
                    simdgroup_load(accO[j], sWork + sgRowStart * HEAD_DIM + j * 8, HEAD_DIM);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint i = 0; i < 8; i++) {
                rowS[subLane + i * 4] = vals[i];
            }
            for (uint idx = tid; idx < (KV_TILE * HEAD_DIM) / 4; idx += 128) {
                uint elem = idx * 4;
                uint r = elem / HEAD_DIM;
                uint c = elem % HEAD_DIM;
                uint globalR = kvStart + r;
                float4 v = (globalR < kvLen) ? *(device const float4*)(V_h + globalR * STRIDE + c) : float4(0.0f);
                *(threadgroup float4*)(sKV + r * HEAD_DIM + c) = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0; k < 4; k++) {
                simdgroup_float8x8 pMat;
                simdgroup_load(pMat, sWork + sgRowStart * KV_TILE + k * 8, KV_TILE);
                for (uint j = 0; j < 8; j++) {
                    simdgroup_float8x8 vMat;
                    simdgroup_load(vMat, sKV + (k * 8) * HEAD_DIM + j * 8, HEAD_DIM);
                    simdgroup_multiply_accumulate(accO[j], pMat, vMat, accO[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint j = 0; j < 8; j++) {
            simdgroup_store(accO[j], sWork + sgRowStart * HEAD_DIM + j * 8, HEAD_DIM);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint globalRow = qBlockStart + sgRowStart + localRow;
        if (globalRow < qLen) {
            float invSum = 1.0f / rowSum;
            threadgroup float* rowO = sWork + (sgRowStart + localRow) * HEAD_DIM;
            device float* dstRow = O_h + globalRow * STRIDE;
            for (uint c = subLane; c < HEAD_DIM; c += 4) {
                dstRow[c] = rowO[c] * invSum;
            }
        }
    }

    // 7. In-place bias + exact GELU on [rows, cols]. Vectorized (4 cols/thread).
    template<typename T, typename T4>
    kernel void bias_gelu_inplace_impl(
        device T* data [[buffer(0)]],
        device const float* bias [[buffer(1)]],
        constant uint& rows [[buffer(2)]],
        constant uint& cols [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint c0 = gid.x << 2;
        if (c0 >= cols || gid.y >= rows) return;
        uint idx = gid.y * cols + c0;
        float4 b = float4(bias[c0], bias[c0 + 1], bias[c0 + 2], bias[c0 + 3]);
        float4 x = float4(*(device const T4*)(data + idx)) + b;
        float4 g;
        g.x = 0.5f * x.x * (1.0f + erf_approx(x.x * 0.7071067811865475f));
        g.y = 0.5f * x.y * (1.0f + erf_approx(x.y * 0.7071067811865475f));
        g.z = 0.5f * x.z * (1.0f + erf_approx(x.z * 0.7071067811865475f));
        g.w = 0.5f * x.w * (1.0f + erf_approx(x.w * 0.7071067811865475f));
        *(device T4*)(data + idx) = T4(g);
    }
    template [[host_name("bias_gelu_inplace_f16")]] kernel void bias_gelu_inplace_impl<half, half4>(device half*, device const float*, constant uint&, constant uint&, uint2);
    template [[host_name("bias_gelu_inplace_f32")]] kernel void bias_gelu_inplace_impl<float, float4>(device float*, device const float*, constant uint&, constant uint&, uint2);

    // 8. In-place residual: dst[r, c] += (proj[r, c] + bias[c]) * lambda[c]. Vectorized (4 cols/thread).
    template<typename T, typename T4>
    kernel void bias_ls_residual_inplace_impl(
        device T* dst [[buffer(0)]],
        device const T* proj [[buffer(1)]],
        device const float* bias [[buffer(2)]],
        device const float* lambda [[buffer(3)]],
        constant uint& rows [[buffer(4)]],
        constant uint& cols [[buffer(5)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint c0 = gid.x << 2;
        if (c0 >= cols || gid.y >= rows) return;
        uint idx = gid.y * cols + c0;
        float4 d = float4(*(device const T4*)(dst + idx));
        float4 p = float4(*(device const T4*)(proj + idx));
        float4 b = float4(bias[c0], bias[c0 + 1], bias[c0 + 2], bias[c0 + 3]);
        float4 l = float4(lambda[c0], lambda[c0 + 1], lambda[c0 + 2], lambda[c0 + 3]);
        *(device T4*)(dst + idx) = T4(d + (p + b) * l);
    }
    template [[host_name("bias_ls_residual_inplace_f16")]] kernel void bias_ls_residual_inplace_impl<half, half4>(device half*, device const half*, device const float*, device const float*, constant uint&, constant uint&, uint2);
    template [[host_name("bias_ls_residual_inplace_f32")]] kernel void bias_ls_residual_inplace_impl<float, float4>(device float*, device const float*, device const float*, device const float*, constant uint&, constant uint&, uint2);

    // --- DPT Texture2DArray Kernels (4 channels per RGBA slice) ---

    // 9. Convert encoder patch tokens [height * 64, 768] -> texture2d_array [64, height, 192 slices].
    template<typename T, typename T4>
    kernel void tokens_to_tex_impl(
        device const T* src [[buffer(0)]],
        texture2d_array<T, access::write> dst [[texture(0)]],
        constant uint& height [[buffer(1)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= 64 || gid.y >= height || gid.z >= 192) return;
        uint base = (gid.y * 64 + gid.x) * 768 + (gid.z << 2);
        dst.write(T4(src[base], src[base + 1], src[base + 2], src[base + 3]), uint2(gid.x, gid.y), gid.z);
    }
    template [[host_name("tokens_to_tex_f16")]] kernel void tokens_to_tex_impl<half, half4>(device const half*, texture2d_array<half, access::write>, constant uint&, uint3);
    template [[host_name("tokens_to_tex_f32")]] kernel void tokens_to_tex_impl<float, float4>(device const float*, texture2d_array<float, access::write>, constant uint&, uint3);

    // 10. Texture ReLU: dst = max(src, 0).
    template<typename T, typename T4>
    kernel void tex_relu_impl(
        texture2d_array<T, access::read> src [[texture(0)]],
        texture2d_array<T, access::write> dst [[texture(1)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height() || gid.z >= dst.get_array_size()) return;
        T4 v = src.read(uint2(gid.x, gid.y), gid.z);
        dst.write(max(v, T4(0)), uint2(gid.x, gid.y), gid.z);
    }
    template [[host_name("tex_relu_f16")]] kernel void tex_relu_impl<half, half4>(texture2d_array<half, access::read>, texture2d_array<half, access::write>, uint3);
    template [[host_name("tex_relu_f32")]] kernel void tex_relu_impl<float, float4>(texture2d_array<float, access::read>, texture2d_array<float, access::write>, uint3);

    // 11. Texture elementwise addition: dst = a + b.
    template<typename T, typename T4>
    kernel void tex_add_impl(
        texture2d_array<T, access::read> a [[texture(0)]],
        texture2d_array<T, access::read> b [[texture(1)]],
        texture2d_array<T, access::write> dst [[texture(2)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height() || gid.z >= dst.get_array_size()) return;
        float4 va = float4(a.read(uint2(gid.x, gid.y), gid.z));
        float4 vb = float4(b.read(uint2(gid.x, gid.y), gid.z));
        dst.write(T4(va + vb), uint2(gid.x, gid.y), gid.z);
    }
    template [[host_name("tex_add_f16")]] kernel void tex_add_impl<half, half4>(texture2d_array<half, access::read>, texture2d_array<half, access::read>, texture2d_array<half, access::write>, uint3);
    template [[host_name("tex_add_f32")]] kernel void tex_add_impl<float, float4>(texture2d_array<float, access::read>, texture2d_array<float, access::read>, texture2d_array<float, access::write>, uint3);

    // 11b. Three-input texture addition: dst = a + b + c (Scale 3 residual
    //     + skip fusion; replaces two tex_add passes).
    template<typename T, typename T4>
    kernel void tex_add_3_impl(
        texture2d_array<T, access::read> a [[texture(0)]],
        texture2d_array<T, access::read> b [[texture(1)]],
        texture2d_array<T, access::read> c [[texture(2)]],
        texture2d_array<T, access::write> dst [[texture(3)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height() || gid.z >= dst.get_array_size()) return;
        float4 va = float4(a.read(uint2(gid.x, gid.y), gid.z));
        float4 vb = float4(b.read(uint2(gid.x, gid.y), gid.z));
        float4 vc = float4(c.read(uint2(gid.x, gid.y), gid.z));
        dst.write(T4(va + vb + vc), uint2(gid.x, gid.y), gid.z);
    }
    template [[host_name("tex_add_3_f16")]] kernel void tex_add_3_impl<half, half4>(texture2d_array<half, access::read>, texture2d_array<half, access::read>, texture2d_array<half, access::read>, texture2d_array<half, access::write>, uint3);
    template [[host_name("tex_add_3_f32")]] kernel void tex_add_3_impl<float, float4>(texture2d_array<float, access::read>, texture2d_array<float, access::read>, texture2d_array<float, access::read>, texture2d_array<float, access::write>, uint3);

    // 12. Exact 2x bilinear upsampling (PyTorch align_corners=False / MPSGraph centerResult=true).
    // `srcRowOffset` reads the source at row + srcRowOffset, so strip upsampling
    // reads directly from a full-size source texture without a tex_copy_rows pass.
    template<typename T, typename T4>
    kernel void tex_bilinear_2x_impl(
        texture2d_array<T, access::read> src [[texture(0)]],
        texture2d_array<T, access::write> dst [[texture(1)]],
        constant uint& srcRowOffset [[buffer(0)]],
        constant uint& srcHeight [[buffer(1)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        uint outW = dst.get_width();
        uint outH = dst.get_height();
        if (gid.x >= outW || gid.y >= outH || gid.z >= dst.get_array_size()) return;
        uint inW = src.get_width();

        float fx = clamp(0.5f * float(gid.x) - 0.25f, 0.0f, float(inW - 1));
        float fy = clamp(0.5f * float(gid.y) - 0.25f, 0.0f, float(srcHeight - 1));
        uint x0 = uint(floor(fx));
        uint y0 = uint(floor(fy));
        uint x1 = min(x0 + 1, inW - 1);
        uint y1 = min(y0 + 1, srcHeight - 1);
        float wx = fx - float(x0);
        float wy = fy - float(y0);

        float4 v00 = float4(src.read(uint2(x0, y0 + srcRowOffset), gid.z));
        float4 v10 = float4(src.read(uint2(x1, y0 + srcRowOffset), gid.z));
        float4 v01 = float4(src.read(uint2(x0, y1 + srcRowOffset), gid.z));
        float4 v11 = float4(src.read(uint2(x1, y1 + srcRowOffset), gid.z));

        float4 top = mix(v00, v10, wx);
        float4 bot = mix(v01, v11, wx);
        dst.write(T4(mix(top, bot, wy)), uint2(gid.x, gid.y), gid.z);
    }
    template [[host_name("tex_bilinear_2x_f16")]] kernel void tex_bilinear_2x_impl<half, half4>(texture2d_array<half, access::read>, texture2d_array<half, access::write>, constant uint&, constant uint&, uint3);
    template [[host_name("tex_bilinear_2x_f32")]] kernel void tex_bilinear_2x_impl<float, float4>(texture2d_array<float, access::read>, texture2d_array<float, access::write>, constant uint&, constant uint&, uint3);

    // 12b. Fused RCU1 skip: skip = (a + b) + bilinear2x(coarse, coarseRowOffset),
    // writes dstSkip = skip and dstRelu = max(skip, 0) in one pass. Replaces
    // texAdd + texCopyRows + texBilinear2x + texAdd + texRelu (5 passes).
    // `a` and `b` are the strip-sized textures; `coarse` is the full-resolution
    // coarse feature read at coarseRowOffset (in coarse rows).
    template<typename T, typename T4>
    kernel void tex_rcu_skip_bilinear_relu_impl(
        texture2d_array<T, access::read> a [[texture(0)]],
        texture2d_array<T, access::read> b [[texture(1)]],
        texture2d_array<T, access::read> coarse [[texture(2)]],
        texture2d_array<T, access::write> dstSkip [[texture(3)]],
        texture2d_array<T, access::write> dstRelu [[texture(4)]],
        constant uint& coarseRowOffset [[buffer(0)]],
        constant uint& coarseHeight [[buffer(1)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        uint outW = dstSkip.get_width();
        uint outH = dstSkip.get_height();
        if (gid.x >= outW || gid.y >= outH || gid.z >= dstSkip.get_array_size()) return;
        uint inW = coarse.get_width();
        float fx = clamp(0.5f * float(gid.x) - 0.25f, 0.0f, float(inW - 1));
        float fy = clamp(0.5f * float(gid.y) - 0.25f, 0.0f, float(coarseHeight - 1));
        uint x0 = uint(floor(fx));
        uint y0 = uint(floor(fy));
        uint x1 = min(x0 + 1, inW - 1);
        uint y1 = min(y0 + 1, coarseHeight - 1);
        float wx = fx - float(x0);
        float wy = fy - float(y0);
        float4 v00 = float4(coarse.read(uint2(x0, y0 + coarseRowOffset), gid.z));
        float4 v10 = float4(coarse.read(uint2(x1, y0 + coarseRowOffset), gid.z));
        float4 v01 = float4(coarse.read(uint2(x0, y1 + coarseRowOffset), gid.z));
        float4 v11 = float4(coarse.read(uint2(x1, y1 + coarseRowOffset), gid.z));
        float4 up = mix(mix(v00, v10, wx), mix(v01, v11, wx), wy);
        float4 skip = float4(a.read(uint2(gid.x, gid.y), gid.z)) + float4(b.read(uint2(gid.x, gid.y), gid.z)) + up;
        dstSkip.write(T4(skip), uint2(gid.x, gid.y), gid.z);
        dstRelu.write(T4(max(skip, float4(0.0f))), uint2(gid.x, gid.y), gid.z);
    }
    template [[host_name("tex_rcu_skip_bilinear_relu_f16")]] kernel void tex_rcu_skip_bilinear_relu_impl<half, half4>(texture2d_array<half, access::read>, texture2d_array<half, access::read>, texture2d_array<half, access::read>, texture2d_array<half, access::write>, texture2d_array<half, access::write>, constant uint&, constant uint&, uint3);
    template [[host_name("tex_rcu_skip_bilinear_relu_f32")]] kernel void tex_rcu_skip_bilinear_relu_impl<float, float4>(texture2d_array<float, access::read>, texture2d_array<float, access::read>, texture2d_array<float, access::read>, texture2d_array<float, access::write>, texture2d_array<float, access::write>, constant uint&, constant uint&, uint3);

    // 13. PixelShuffle(scale) + bias + optional ReLU on texture2d_array.
    // Input has cout*scale*scale channels; output has cout channels at (W*scale, H*scale).
    template<typename T, typename T4>
    kernel void tex_pixel_shuffle_bias_impl(
        texture2d_array<T, access::read> src [[texture(0)]],
        texture2d_array<T, access::write> dst [[texture(1)]],
        device const float* bias [[buffer(0)]],
        constant uint& scale [[buffer(1)]],
        constant uint& applyRelu [[buffer(2)]],
        constant uint& dstRowOffset [[buffer(3)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        uint outY = dstRowOffset + gid.y;
        if (gid.x >= dst.get_width() || outY >= dst.get_height() || gid.z >= dst.get_array_size()) return;
        uint ix = gid.x / scale;
        uint dx = gid.x % scale;
        uint iy = gid.y / scale;
        uint dy = gid.y % scale;
        uint s2 = scale * scale;
        uint subIdx = dy * scale + dx;

        float4 outVal;
        for (uint k = 0; k < 4; k++) {
            uint co = (gid.z << 2) + k;
            uint srcChan = co * s2 + subIdx;
            float4 sPix = float4(src.read(uint2(ix, iy), srcChan >> 2));
            float v = sPix[srcChan & 3] + bias[co];
            if (applyRelu && v < 0.0f) v = 0.0f;
            outVal[k] = v;
        }
        dst.write(T4(outVal), uint2(gid.x, outY), gid.z);
    }
    template [[host_name("tex_pixel_shuffle_bias_f16")]] kernel void tex_pixel_shuffle_bias_impl<half, half4>(texture2d_array<half, access::read>, texture2d_array<half, access::write>, device const float*, constant uint&, constant uint&, constant uint&, uint3);
    template [[host_name("tex_pixel_shuffle_bias_f32")]] kernel void tex_pixel_shuffle_bias_impl<float, float4>(texture2d_array<float, access::read>, texture2d_array<float, access::write>, device const float*, constant uint&, constant uint&, constant uint&, uint3);

    // 14. Copy vertical row slice [srcStartRow ..< srcStartRow + rowCount) into [dstStartRow ..< dstStartRow + rowCount).
    template<typename T, typename T4>
    kernel void tex_copy_rows_impl(
        texture2d_array<T, access::read> src [[texture(0)]],
        texture2d_array<T, access::write> dst [[texture(1)]],
        constant uint& srcStartRow [[buffer(0)]],
        constant uint& dstStartRow [[buffer(1)]],
        constant uint& rowCount [[buffer(2)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= dst.get_width() || gid.y >= rowCount || gid.z >= dst.get_array_size()) return;
        T4 v = src.read(uint2(gid.x, srcStartRow + gid.y), gid.z);
        dst.write(v, uint2(gid.x, dstStartRow + gid.y), gid.z);
    }
    template [[host_name("tex_copy_rows_f16")]] kernel void tex_copy_rows_impl<half, half4>(texture2d_array<half, access::read>, texture2d_array<half, access::write>, constant uint&, constant uint&, constant uint&, uint3);
    template [[host_name("tex_copy_rows_f32")]] kernel void tex_copy_rows_impl<float, float4>(texture2d_array<float, access::read>, texture2d_array<float, access::write>, constant uint&, constant uint&, constant uint&, uint3);

    // 15. Masked channel sum over valid rows [validStart ..< validEnd) -> writes
    // [256] FP32 sums at outSum + outOffset (in floats). Grid: (numSlices, 1, 1),
    // TG: (256, 1, 1) (each thread sums across valid rows at x=tid). `outOffset`
    // lets multiple strips accumulate into distinct slots of one buffer.
    template<typename T>
    kernel void tex_masked_channel_sum_impl(
        texture2d_array<T, access::read> src [[texture(0)]],
        device float* outSum [[buffer(0)]],
        constant uint& validStart [[buffer(1)]],
        constant uint& validEnd [[buffer(2)]],
        constant uint& outOffset [[buffer(3)]],
        uint slice [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint simdLane [[thread_index_in_simdgroup]],
        uint simdGroup [[simdgroup_index_in_threadgroup]]
    ) {
        uint width = src.get_width();
        float4 acc = float4(0.0f);
        if (tid < width) {
            for (uint y = validStart; y < validEnd; y++) {
                acc += float4(src.read(uint2(tid, y), slice));
            }
        }
        float4 warpSum = float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
        threadgroup float4 warpBuf[8];
        if (simdLane == 0) warpBuf[simdGroup] = warpSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simdGroup == 0) {
            float4 v = (simdLane < 8) ? warpBuf[simdLane] : float4(0.0f);
            float4 total = float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
            if (simdLane == 0) {
                uint c = outOffset + (slice << 2);
                outSum[c]     = total.x;
                outSum[c + 1] = total.y;
                outSum[c + 2] = total.z;
                outSum[c + 3] = total.w;
            }
        }
    }
    template [[host_name("tex_masked_channel_sum_f16")]] kernel void tex_masked_channel_sum_impl<half>(texture2d_array<half, access::read>, device float*, constant uint&, constant uint&, constant uint&, uint, uint, uint, uint);
    template [[host_name("tex_masked_channel_sum_f32")]] kernel void tex_masked_channel_sum_impl<float>(texture2d_array<float, access::read>, device float*, constant uint&, constant uint&, constant uint&, uint, uint, uint, uint);

    // 16. Fused mask_head.2 (32->1 1x1 conv) + bias + sigmoid + UInt8 quantization on valid rows.
    template<typename T>
    kernel void tex_head1x1_sigmoid_u8_impl(
        texture2d_array<T, access::read> src [[texture(0)]],
        device uchar* dst [[buffer(0)]],
        constant float4* weights8 [[buffer(1)]],
        constant float& bias [[buffer(2)]],
        constant uint& validStart [[buffer(3)]],
        constant uint& validHeight [[buffer(4)]],
        constant uint& width [[buffer(5)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= width || gid.y >= validHeight) return;
        uint srcY = validStart + gid.y;
        float acc = bias;
        for (uint s = 0; s < 8; s++) {
            acc += dot(float4(src.read(uint2(gid.x, srcY), s)), weights8[s]);
        }
        float prob = 1.0f / (1.0f + exp(-acc));
        float scaled = clamp(floor(prob * 255.0f + 0.5f), 0.0f, 255.0f);
        dst[gid.y * width + gid.x] = uchar(scaled);
    }
    template [[host_name("tex_head1x1_sigmoid_u8_f16")]] kernel void tex_head1x1_sigmoid_u8_impl<half>(texture2d_array<half, access::read>, device uchar*, constant float4*, constant float&, constant uint&, constant uint&, constant uint&, uint2);
    template [[host_name("tex_head1x1_sigmoid_u8_f32")]] kernel void tex_head1x1_sigmoid_u8_impl<float>(texture2d_array<float, access::read>, device uchar*, constant float4*, constant float&, constant uint&, constant uint&, constant uint&, uint2);

    // 17. Exact FP32 im2col reading texture2d_array<float> -> [cin*k*k, tileOutH*outW] for reference FP32 Conv2D.
    kernel void tex_im2col_f32(
        texture2d_array<float, access::read> src [[texture(0)]],
        device float* dst [[buffer(0)]],
        constant uint& cin [[buffer(1)]],
        constant uint& outRowStart [[buffer(2)]],
        constant uint& tileOutH [[buffer(3)]],
        constant uint& outW [[buffer(4)]],
        constant uint& kernelSize [[buffer(5)]],
        constant uint& stride [[buffer(6)]],
        constant uint& pad [[buffer(7)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        uint ox = gid.x;
        uint ty = gid.y;
        uint slice = gid.z;
        uint numSlices = (cin + 3) >> 2;
        if (ox >= outW || ty >= tileOutH || slice >= numSlices) return;

        uint inW = src.get_width();
        uint inH = src.get_height();
        uint oy = outRowStart + ty;
        uint tileHW = tileOutH * outW;
        uint outPos = ty * outW + ox;
        uint k2 = kernelSize * kernelSize;
        uint cBase = slice << 2;

        if (kernelSize == 1) {
            float4 pix = src.read(uint2(ox * stride, oy * stride), slice);
            for (uint ch = 0; ch < 4 && (cBase + ch) < cin; ch++) {
                dst[(cBase + ch) * tileHW + outPos] = pix[ch];
            }
            return;
        }

        int iyBase = int(oy * stride) - int(pad);
        int ixBase = int(ox * stride) - int(pad);
        for (uint ky = 0; ky < 3; ky++) {
            int iy = iyBase + int(ky);
            bool yOk = (iy >= 0 && iy < int(inH));
            for (uint kx = 0; kx < 3; kx++) {
                int ix = ixBase + int(kx);
                float4 pix = (yOk && ix >= 0 && ix < int(inW)) ? src.read(uint2(uint(ix), uint(iy)), slice) : float4(0.0f);
                uint kOff = ky * 3 + kx;
                for (uint ch = 0; ch < 4 && (cBase + ch) < cin; ch++) {
                    dst[((cBase + ch) * k2 + kOff) * tileHW + outPos] = pix[ch];
                }
            }
        }
    }

    // 18. Write FP32 GEMM output [cout, tileOutH*outW] + optional bias/ReLU directly into texture2d_array<float>.
    kernel void nchw_bias_relu_to_tex_f32(
        device const float* src [[buffer(0)]],
        device const float* bias [[buffer(1)]],
        texture2d_array<float, access::write> dst [[texture(0)]],
        constant uint& cout [[buffer(2)]],
        constant uint& dstSliceOffset [[buffer(3)]],
        constant uint& outRowStart [[buffer(4)]],
        constant uint& tileOutH [[buffer(5)]],
        constant uint& outW [[buffer(6)]],
        constant uint& hasBias [[buffer(7)]],
        constant uint& applyRelu [[buffer(8)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        uint ox = gid.x;
        uint ty = gid.y;
        uint localSlice = gid.z;
        uint numSlices = (cout + 3) >> 2;
        if (ox >= outW || ty >= tileOutH || localSlice >= numSlices) return;
        uint tileHW = tileOutH * outW;
        uint pos = ty * outW + ox;
        uint cBase = localSlice << 2;
        float4 v = float4(0.0f);
        for (uint ch = 0; ch < 4 && (cBase + ch) < cout; ch++) {
            uint c = cBase + ch;
            float val = src[c * tileHW + pos] + (hasBias ? bias[c] : 0.0f);
            if (applyRelu && val < 0.0f) val = 0.0f;
            v[ch] = val;
        }
        dst.write(v, uint2(ox, outRowStart + ty), dstSliceOffset + localSlice);
    }
    """
}
