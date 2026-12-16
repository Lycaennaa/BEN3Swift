import Foundation
import Metal

/// Compiled Metal compute pipeline states for all non-GEMM / non-MPSCNN operations
/// across DINOv3Encoder and DPTDecoder (both FP16 and FP32).
final class MetalKernels {
    let patchPackRGBA8F16: MTLComputePipelineState
    let patchPackRGBA8F32: MTLComputePipelineState
    let quantizeFeaturesChI8: MTLComputePipelineState
    let layerNormF16: MTLComputePipelineState
    let layerNormF32: MTLComputePipelineState
    let biasRoPEF16: MTLComputePipelineState
    let biasRoPEF32: MTLComputePipelineState
    let addBiasF16: MTLComputePipelineState
    let addBiasF32: MTLComputePipelineState
    let flashAttnF16: MTLComputePipelineState
    let flashAttnF32: MTLComputePipelineState
    let biasGeluF16: MTLComputePipelineState
    let biasGeluF32: MTLComputePipelineState
    let biasLayerScaleResidualF16: MTLComputePipelineState
    let biasLayerScaleResidualF32: MTLComputePipelineState

    let tokensToTexF16: MTLComputePipelineState
    let tokensToTexF32: MTLComputePipelineState
    let tokensI8ToTexF16: MTLComputePipelineState
    let texReluF16: MTLComputePipelineState
    let texReluF32: MTLComputePipelineState
    let texAddF16: MTLComputePipelineState
    let texAddF32: MTLComputePipelineState
    let texBilinear2xF16: MTLComputePipelineState
    let texBilinear2xF32: MTLComputePipelineState
    let texPixelShuffleBiasF16: MTLComputePipelineState
    let texPixelShuffleBiasF32: MTLComputePipelineState
    let texCopyRowsF16: MTLComputePipelineState
    let texCopyRowsF32: MTLComputePipelineState
    let texMaskedChannelSumF16: MTLComputePipelineState
    let texMaskedChannelSumF32: MTLComputePipelineState
    let texHead1x1SigmoidU8F16: MTLComputePipelineState
    let texHead1x1SigmoidU8F32: MTLComputePipelineState
    let texIm2ColF32: MTLComputePipelineState
    let nchwBiasReluToTexF32: MTLComputePipelineState

    init(device: MTLDevice) throws {
        let library = try device.makeLibrary(source: Self.mslSource, options: nil)
        func makePSO(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw MetalRuntime.RuntimeError.gpuExecutionFailed("Missing Metal kernel function \(name).")
            }
            return try device.makeComputePipelineState(function: fn)
        }

        patchPackRGBA8F16 = try makePSO("patch_pack_rgba8_f16")
        patchPackRGBA8F32 = try makePSO("patch_pack_rgba8_f32")
        quantizeFeaturesChI8 = try makePSO("quantize_features_ch_i8")
        layerNormF16 = try makePSO("layer_norm_f16")
        layerNormF32 = try makePSO("layer_norm_f32")
        biasRoPEF16 = try makePSO("bias_rope_inplace_f16")
        biasRoPEF32 = try makePSO("bias_rope_inplace_f32")
        addBiasF16 = try makePSO("add_bias_inplace_f16")
        addBiasF32 = try makePSO("add_bias_inplace_f32")
        flashAttnF16 = try makePSO("flash_attn_f16")
        flashAttnF32 = try makePSO("flash_attn_f32")
        biasGeluF16 = try makePSO("bias_gelu_inplace_f16")
        biasGeluF32 = try makePSO("bias_gelu_inplace_f32")
        biasLayerScaleResidualF16 = try makePSO("bias_ls_residual_inplace_f16")
        biasLayerScaleResidualF32 = try makePSO("bias_ls_residual_inplace_f32")

        tokensToTexF16 = try makePSO("tokens_to_tex_f16")
        tokensToTexF32 = try makePSO("tokens_to_tex_f32")
        tokensI8ToTexF16 = try makePSO("tokens_i8_to_tex_f16")
        texReluF16 = try makePSO("tex_relu_f16")
        texReluF32 = try makePSO("tex_relu_f32")
        texAddF16 = try makePSO("tex_add_f16")
        texAddF32 = try makePSO("tex_add_f32")
        texBilinear2xF16 = try makePSO("tex_bilinear_2x_f16")
        texBilinear2xF32 = try makePSO("tex_bilinear_2x_f32")
        texPixelShuffleBiasF16 = try makePSO("tex_pixel_shuffle_bias_f16")
        texPixelShuffleBiasF32 = try makePSO("tex_pixel_shuffle_bias_f32")
        texCopyRowsF16 = try makePSO("tex_copy_rows_f16")
        texCopyRowsF32 = try makePSO("tex_copy_rows_f32")
        texMaskedChannelSumF16 = try makePSO("tex_masked_channel_sum_f16")
        texMaskedChannelSumF32 = try makePSO("tex_masked_channel_sum_f32")
        texHead1x1SigmoidU8F16 = try makePSO("tex_head1x1_sigmoid_u8_f16")
        texHead1x1SigmoidU8F32 = try makePSO("tex_head1x1_sigmoid_u8_f32")
        texIm2ColF32 = try makePSO("tex_im2col_f32")
        nchwBiasReluToTexF32 = try makePSO("nchw_bias_relu_to_tex_f32")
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
        uint col = gid.x;   // 0..<768
        uint patch = gid.y; // 0..<4096
        if (col >= 768 || patch >= gridSize * gridSize) return;
        uint c = col >> 8;
        uint rem = col & 255;
        uint dy = rem >> 4;
        uint dx = rem & 15;
        uint py = patch / gridSize;
        uint px = patch % gridSize;
        uint y = (py << 4) + dy;
        uint x = (px << 4) + dx;
        uchar raw = srcRGBA[(y * imgSize + x) * 4 + c];
        float norm = (float(raw) * (1.0f / 255.0f) - mean[c]) * invStd[c];
        dst[patch * 768 + col] = T(norm);
    }
    template [[host_name("patch_pack_rgba8_f16")]] kernel void patch_pack_rgba8_impl<half>(device const uchar*, device half*, constant uint&, constant uint&, constant float3&, constant float3&, uint2);
    template [[host_name("patch_pack_rgba8_f32")]] kernel void patch_pack_rgba8_impl<float>(device const uchar*, device float*, constant uint&, constant uint&, constant float3&, constant float3&, uint2);

    // 1b. Per-channel symmetric INT8 quantization of FP16 encoder features [4096, 768] -> 3 MiB int8 + 3 KB float scales.
    // Grid: (768, 1, 1), TG: (256, 1, 1) -> 16 tokens per thread.
    kernel void quantize_features_ch_i8(
        device const half* src [[buffer(0)]],
        device char* dst [[buffer(1)]],
        device float* scales [[buffer(2)]],
        constant uint& tokenCount [[buffer(3)]],
        uint ch [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint simdLane [[thread_index_in_simdgroup]],
        uint simdGroup [[simdgroup_index_in_threadgroup]]
    ) {
        if (ch >= 768) return;
        float localMax = 0.0f;
        for (uint t = tid; t < tokenCount; t += 256) {
            localMax = max(localMax, fabs(float(src[t * 768 + ch])));
        }
        float warpMax = simd_max(localMax);
        threadgroup float warpBuf[8];
        if (simdLane == 0) warpBuf[simdGroup] = warpMax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totalMax = (simdLane < 8) ? warpBuf[simdLane] : 0.0f;
        float maxAbs = simd_max(totalMax);
        float scale = (maxAbs > 0.0f) ? (maxAbs * (1.0f / 127.0f)) : 1.0f;
        float invScale = (maxAbs > 0.0f) ? (127.0f / maxAbs) : 0.0f;
        if (tid == 0) scales[ch] = scale;
        for (uint t = tid; t < tokenCount; t += 256) {
            float q = clamp(rint(float(src[t * 768 + ch]) * invScale), -127.0f, 127.0f);
            dst[t * 768 + ch] = char(q);
        }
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
    // Grid: (rows, 1, 1), TG: (256, 1, 1) -> 3 elements per thread.
    template<typename T>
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

        float v0 = float(inRow[tid]);
        float v1 = float(inRow[tid + 256]);
        float v2 = float(inRow[tid + 512]);
        float sum = simd_sum(v0 + v1 + v2);

        threadgroup float warpBuf[8];
        if (simdLane == 0) warpBuf[simdGroup] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totalSum = (simdLane < 8) ? warpBuf[simdLane] : 0.0f;
        float mean = simd_sum(totalSum) * (1.0f / 768.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float d0 = v0 - mean;
        float d1 = v1 - mean;
        float d2 = v2 - mean;
        float sq = simd_sum(d0 * d0 + d1 * d1 + d2 * d2);
        if (simdLane == 0) warpBuf[simdGroup] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totalSq = (simdLane < 8) ? warpBuf[simdLane] : 0.0f;
        float invStd = rsqrt(simd_sum(totalSq) * (1.0f / 768.0f) + 1e-5f);

        outRow[tid]       = T(d0 * invStd * gamma[tid]       + beta[tid]);
        outRow[tid + 256] = T(d1 * invStd * gamma[tid + 256] + beta[tid + 256]);
        outRow[tid + 512] = T(d2 * invStd * gamma[tid + 512] + beta[tid + 512]);
    }
    template [[host_name("layer_norm_f16")]] kernel void layer_norm_impl<half>(device const half*, device half*, device const float*, device const float*, constant uint&, uint, uint, uint, uint);
    template [[host_name("layer_norm_f32")]] kernel void layer_norm_impl<float>(device const float*, device float*, device const float*, device const float*, constant uint&, uint, uint, uint, uint);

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

    // 4. In-place row bias addition [rows, cols] += bias[cols].
    template<typename T>
    kernel void add_bias_inplace_impl(
        device T* data [[buffer(0)]],
        device const float* bias [[buffer(1)]],
        constant uint& rows [[buffer(2)]],
        constant uint& cols [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= cols || gid.y >= rows) return;
        uint idx = gid.y * cols + gid.x;
        data[idx] = T(float(data[idx]) + bias[gid.x]);
    }
    template [[host_name("add_bias_inplace_f16")]] kernel void add_bias_inplace_impl<half>(device half*, device const float*, constant uint&, constant uint&, uint2);
    template [[host_name("add_bias_inplace_f32")]] kernel void add_bias_inplace_impl<float>(device float*, device const float*, constant uint&, constant uint&, uint2);

    // 5. FlashAttention-2 (FP16: Q_TILE=64, KV_TILE=32, 12 KB TG memory, base-2 exp2 online softmax).
    // Supports chunked Q [qLen, 768], full K/V [kvLen, 768], writes O [qLen, 768].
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
        constexpr uint Q_TILE = 64;
        constexpr uint KV_TILE = 32;

        uint qBlockStart = tgid.x * Q_TILE;
        uint headCol = tgid.y * HEAD_DIM;

        device const half* Q_h = Q + headCol;
        device const half* K_h = K + headCol;
        device const half* V_h = V + headCol;
        device half* O_h = O + headCol;

        threadgroup half sKV[KV_TILE * HEAD_DIM];        // 4 KB
        threadgroup float sWork[Q_TILE * KV_TILE];       // 8 KB (also holds sQ=8KB, sP=4KB, 2-phase sRescale=8KB)
        threadgroup half* sP = (threadgroup half*)sWork;
        threadgroup half* sQ = (threadgroup half*)sWork;

        uint sgRowStart = simdGroup * 8;
        for (uint idx = tid; idx < (Q_TILE * HEAD_DIM) / 4; idx += 256) {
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

            for (uint idx = tid; idx < (KV_TILE * HEAD_DIM) / 4; idx += 256) {
                uint elem = idx * 4;
                uint r = elem / HEAD_DIM;
                uint c = elem % HEAD_DIM;
                uint globalR = kvStart + r;
                half4 v = (globalR < kvLen) ? *(device const half4*)(K_h + globalR * STRIDE + c) : half4(0.0h);
                *(threadgroup half4*)(sKV + r * HEAD_DIM + c) = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint n = 0; n < 4; n++) {
                simdgroup_float8x8 sAcc = simdgroup_float8x8(0.0f);
                for (uint k = 0; k < 8; k++) {
                    simdgroup_half8x8 kMat;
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

            if (simdGroup < 4 && simd_any(needRescale)) {
                uint baseRow = simdGroup * 8;
                for (uint j = 0; j < 8; j++) {
                    simdgroup_store(accO[j], sWork + baseRow * HEAD_DIM + j * 8, HEAD_DIM);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (needRescale) {
                    threadgroup float* rowO = sWork + (baseRow + localRow) * HEAD_DIM;
                    for (uint c = subLane; c < HEAD_DIM; c += 4) rowO[c] *= alpha;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0; j < 8; j++) {
                    simdgroup_load(accO[j], sWork + baseRow * HEAD_DIM + j * 8, HEAD_DIM);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simdGroup >= 4 && simd_any(needRescale)) {
                uint baseRow = (simdGroup - 4) * 8;
                for (uint j = 0; j < 8; j++) {
                    simdgroup_store(accO[j], sWork + baseRow * HEAD_DIM + j * 8, HEAD_DIM);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (needRescale) {
                    threadgroup float* rowO = sWork + (baseRow + localRow) * HEAD_DIM;
                    for (uint c = subLane; c < HEAD_DIM; c += 4) rowO[c] *= alpha;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0; j < 8; j++) {
                    simdgroup_load(accO[j], sWork + baseRow * HEAD_DIM + j * 8, HEAD_DIM);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup half* rowP = sP + (sgRowStart + localRow) * KV_TILE;
            for (uint i = 0; i < 8; i++) {
                rowP[subLane + i * 4] = half(vals[i]);
            }
            for (uint idx = tid; idx < (KV_TILE * HEAD_DIM) / 4; idx += 256) {
                uint elem = idx * 4;
                uint r = elem / HEAD_DIM;
                uint c = elem % HEAD_DIM;
                uint globalR = kvStart + r;
                half4 v = (globalR < kvLen) ? *(device const half4*)(V_h + globalR * STRIDE + c) : half4(0.0h);
                *(threadgroup half4*)(sKV + r * HEAD_DIM + c) = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0; k < 4; k++) {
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

        for (uint phase = 0; phase < 2; phase++) {
            if ((simdGroup >> 2) == phase) {
                uint baseRow = (simdGroup & 3) * 8;
                for (uint j = 0; j < 8; j++) {
                    simdgroup_store(accO[j], sWork + baseRow * HEAD_DIM + j * 8, HEAD_DIM);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint globalRow = qBlockStart + sgRowStart + localRow;
                if (globalRow < qLen) {
                    float invSum = 1.0f / rowSum;
                    threadgroup float* rowO = sWork + (baseRow + localRow) * HEAD_DIM;
                    device half* dstRow = O_h + globalRow * STRIDE;
                    for (uint c = subLane; c < HEAD_DIM; c += 4) {
                        dstRow[c] = half(rowO[c] * invSum);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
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

    // 7. In-place bias + exact GELU on [rows, cols].
    template<typename T>
    kernel void bias_gelu_inplace_impl(
        device T* data [[buffer(0)]],
        device const float* bias [[buffer(1)]],
        constant uint& rows [[buffer(2)]],
        constant uint& cols [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= cols || gid.y >= rows) return;
        uint idx = gid.y * cols + gid.x;
        float x = float(data[idx]) + bias[gid.x];
        float g = 0.5f * x * (1.0f + erf_approx(x * 0.7071067811865475f));
        data[idx] = T(g);
    }
    template [[host_name("bias_gelu_inplace_f16")]] kernel void bias_gelu_inplace_impl<half>(device half*, device const float*, constant uint&, constant uint&, uint2);
    template [[host_name("bias_gelu_inplace_f32")]] kernel void bias_gelu_inplace_impl<float>(device float*, device const float*, constant uint&, constant uint&, uint2);

    // 8. In-place residual: dst[r, c] += (proj[r, c] + bias[c]) * lambda[c].
    template<typename T>
    kernel void bias_ls_residual_inplace_impl(
        device T* dst [[buffer(0)]],
        device const T* proj [[buffer(1)]],
        device const float* bias [[buffer(2)]],
        device const float* lambda [[buffer(3)]],
        constant uint& rows [[buffer(4)]],
        constant uint& cols [[buffer(5)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= cols || gid.y >= rows) return;
        uint idx = gid.y * cols + gid.x;
        float updated = float(dst[idx]) + (float(proj[idx]) + bias[gid.x]) * lambda[gid.x];
        dst[idx] = T(updated);
    }
    template [[host_name("bias_ls_residual_inplace_f16")]] kernel void bias_ls_residual_inplace_impl<half>(device half*, device const half*, device const float*, device const float*, constant uint&, constant uint&, uint2);
    template [[host_name("bias_ls_residual_inplace_f32")]] kernel void bias_ls_residual_inplace_impl<float>(device float*, device const float*, device const float*, device const float*, constant uint&, constant uint&, uint2);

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

    // 12. Exact 2x bilinear upsampling (PyTorch align_corners=False / MPSGraph centerResult=true).
    template<typename T, typename T4>
    kernel void tex_bilinear_2x_impl(
        texture2d_array<T, access::read> src [[texture(0)]],
        texture2d_array<T, access::write> dst [[texture(1)]],
        uint3 gid [[thread_position_in_grid]]
    ) {
        uint outW = dst.get_width();
        uint outH = dst.get_height();
        if (gid.x >= outW || gid.y >= outH || gid.z >= dst.get_array_size()) return;
        uint inW = src.get_width();
        uint inH = src.get_height();

        float fx = clamp(0.5f * float(gid.x) - 0.25f, 0.0f, float(inW - 1));
        float fy = clamp(0.5f * float(gid.y) - 0.25f, 0.0f, float(inH - 1));
        uint x0 = uint(floor(fx));
        uint y0 = uint(floor(fy));
        uint x1 = min(x0 + 1, inW - 1);
        uint y1 = min(y0 + 1, inH - 1);
        float wx = fx - float(x0);
        float wy = fy - float(y0);

        float4 v00 = float4(src.read(uint2(x0, y0), gid.z));
        float4 v10 = float4(src.read(uint2(x1, y0), gid.z));
        float4 v01 = float4(src.read(uint2(x0, y1), gid.z));
        float4 v11 = float4(src.read(uint2(x1, y1), gid.z));

        float4 top = mix(v00, v10, wx);
        float4 bot = mix(v01, v11, wx);
        dst.write(T4(mix(top, bot, wy)), uint2(gid.x, gid.y), gid.z);
    }
    template [[host_name("tex_bilinear_2x_f16")]] kernel void tex_bilinear_2x_impl<half, half4>(texture2d_array<half, access::read>, texture2d_array<half, access::write>, uint3);
    template [[host_name("tex_bilinear_2x_f32")]] kernel void tex_bilinear_2x_impl<float, float4>(texture2d_array<float, access::read>, texture2d_array<float, access::write>, uint3);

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

    // 15. Masked channel sum over valid rows [validStart ..< validEnd) -> writes [256] FP32 sums.
    // Grid: (numSlices, 1, 1), TG: (256, 1, 1) (each thread sums across valid rows at x=tid).
    template<typename T>
    kernel void tex_masked_channel_sum_impl(
        texture2d_array<T, access::read> src [[texture(0)]],
        device float* outSum [[buffer(0)]],
        constant uint& validStart [[buffer(1)]],
        constant uint& validEnd [[buffer(2)]],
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
                uint c = slice << 2;
                outSum[c]     = total.x;
                outSum[c + 1] = total.y;
                outSum[c + 2] = total.z;
                outSum[c + 3] = total.w;
            }
        }
    }
    template [[host_name("tex_masked_channel_sum_f16")]] kernel void tex_masked_channel_sum_impl<half>(texture2d_array<half, access::read>, device float*, constant uint&, constant uint&, uint, uint, uint, uint);
    template [[host_name("tex_masked_channel_sum_f32")]] kernel void tex_masked_channel_sum_impl<float>(texture2d_array<float, access::read>, device float*, constant uint&, constant uint&, uint, uint, uint, uint);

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
