import Accelerate
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// 8-bit sRGB color used for solid background replacement during cutout compositing.
public struct BEN3RGBColor: Equatable, Sendable {
    public let r: UInt8
    public let g: UInt8
    public let b: UInt8

    public init(r: UInt8, g: UInt8, b: UInt8) {
        self.r = r
        self.g = g
        self.b = b
    }

    public static let white = BEN3RGBColor(r: 255, g: 255, b: 255)
    public static let black = BEN3RGBColor(r: 0, g: 0, b: 0)

    /// Parses `#RRGGBB`, `RRGGBB`, `#RGB`, or common CSS color names (e.g. `white`, `black`, `green`).
    public static func parse(_ text: String) -> BEN3RGBColor? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch trimmed {
        case "white": return BEN3RGBColor(r: 255, g: 255, b: 255)
        case "black": return BEN3RGBColor(r: 0, g: 0, b: 0)
        case "red": return BEN3RGBColor(r: 255, g: 0, b: 0)
        case "green": return BEN3RGBColor(r: 0, g: 255, b: 0)
        case "blue": return BEN3RGBColor(r: 0, g: 0, b: 255)
        case "gray", "grey": return BEN3RGBColor(r: 128, g: 128, b: 128)
        case "cyan": return BEN3RGBColor(r: 0, g: 255, b: 255)
        case "magenta": return BEN3RGBColor(r: 255, g: 0, b: 255)
        case "yellow": return BEN3RGBColor(r: 255, g: 255, b: 0)
        default: break
        }

        let hex = trimmed.hasPrefix("#") ? String(trimmed.dropFirst()) : trimmed
        if hex.count == 3 {
            let chars = Array(hex)
            guard let r = UInt8(String([chars[0], chars[0]]), radix: 16),
                  let g = UInt8(String([chars[1], chars[1]]), radix: 16),
                  let b = UInt8(String([chars[2], chars[2]]), radix: 16) else {
                return nil
            }
            return BEN3RGBColor(r: r, g: g, b: b)
        }
        guard hex.count == 6, let value = UInt32(hex, radix: 16) else {
            return nil
        }
        return BEN3RGBColor(
            r: UInt8((value >> 16) & 0xFF),
            g: UInt8((value >> 8) & 0xFF),
            b: UInt8(value & 0xFF)
        )
    }
}

/// Resizes predicted masks to native image resolutions, removes background color spill along
/// semi-transparent foreground edges, and composites transparent RGBA or solid-background cutouts.
public enum ImageCompositor {
    public enum CompositorError: Error, CustomStringConvertible {
        case invalidDimensions
        case resizeFailed(Int)
        case blurFailed(Int)
        case formatDoesNotSupportAlpha(String)
        case couldNotCreateImage
        case couldNotWriteImage

        public var description: String {
            switch self {
            case .invalidDimensions:
                return "Image or mask byte buffer does not match its declared dimensions."
            case .resizeFailed(let code):
                return "Accelerate mask resize failed with code \(code)."
            case .blurFailed(let code):
                return "Accelerate edge decontamination failed with code \(code)."
            case .formatDoesNotSupportAlpha(let format):
                return "\(format) does not support transparency; use .png/.heic or pass --background #RRGGBB."
            case .couldNotCreateImage:
                return "Could not create a CGImage for the composited cutout."
            case .couldNotWriteImage:
                return "ImageIO could not write the composited image."
            }
        }
    }

    /// Resizes an 8-bit grayscale mask using high-quality Accelerate resampling.
    public static func resizeMask(
        _ maskBytes: Data,
        fromWidth: Int,
        fromHeight: Int,
        toWidth: Int,
        toHeight: Int
    ) throws -> Data {
        let (srcCount, srcOverflow) = fromWidth.multipliedReportingOverflow(by: fromHeight)
        let (dstCount, dstOverflow) = toWidth.multipliedReportingOverflow(by: toHeight)
        guard !srcOverflow, !dstOverflow,
              fromWidth > 0, fromHeight > 0, toWidth > 0, toHeight > 0,
              maskBytes.count == srcCount else {
            throw CompositorError.invalidDimensions
        }
        if fromWidth == toWidth && fromHeight == toHeight {
            return maskBytes
        }

        // `vImageScale_Planar8` overwrites every destination byte, so skip
        // zero-initializing large outputs. Small outputs keep `Data(count:)`
        // (zero-fill is cheaper than an uninitialized malloc + Data dance).
        if dstCount >= 65_536 {
            guard let dstBase = malloc(dstCount) else { throw CompositorError.resizeFailed(-1) }
            let err: vImage_Error = maskBytes.withUnsafeBytes { srcRaw in
                guard let srcBase = srcRaw.baseAddress else { return kvImageMemoryAllocationError }
                var src = vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: srcBase),
                    height: vImagePixelCount(fromHeight),
                    width: vImagePixelCount(fromWidth),
                    rowBytes: fromWidth
                )
                var dst = vImage_Buffer(
                    data: dstBase,
                    height: vImagePixelCount(toHeight),
                    width: vImagePixelCount(toWidth),
                    rowBytes: toWidth
                )
                return vImageScale_Planar8(&src, &dst, nil, vImage_Flags(kvImageHighQualityResampling))
            }
            guard err == kvImageNoError else {
                free(dstBase)
                throw CompositorError.resizeFailed(err)
            }
            return Data(bytesNoCopy: UnsafeMutableRawPointer(dstBase), count: dstCount, deallocator: .free)
        }
        var output = Data(count: dstCount)
        let err: vImage_Error = maskBytes.withUnsafeBytes { srcRaw in
            output.withUnsafeMutableBytes { dstRaw in
                guard let srcBase = srcRaw.baseAddress, let dstBase = dstRaw.baseAddress else {
                    return kvImageMemoryAllocationError
                }
                var src = vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: srcBase),
                    height: vImagePixelCount(fromHeight),
                    width: vImagePixelCount(fromWidth),
                    rowBytes: fromWidth
                )
                var dst = vImage_Buffer(
                    data: dstBase,
                    height: vImagePixelCount(toHeight),
                    width: vImagePixelCount(toWidth),
                    rowBytes: toWidth
                )
                return vImageScale_Planar8(&src, &dst, nil, vImage_Flags(kvImageHighQualityResampling))
            }
        }
        guard err == kvImageNoError else {
            throw CompositorError.resizeFailed(err)
        }
        return output
    }

    /// Suppresses background color bleed on semi-transparent boundary pixels (hair, fur, feathers)
    /// by propagating nearby high-confidence (`alpha^2`-weighted) foreground colors via a two-pass
    /// Accelerate box blur. Opaque interior pixels (`alpha == 255`) remain bit-exact.
    public static func decontaminateForeground(
        rgba8: UnsafeMutablePointer<UInt8>,
        mask: UnsafePointer<UInt8>,
        width: Int,
        height: Int
    ) throws {
        try decontaminateForeground(
            rgba8: rgba8,
            predictedMask: mask,
            weight: .mask(mask),
            width: width,
            height: height
        )
    }

    /// Division-free `(x * w + 127) / 255` for `x, w in 0...255`, proven
    /// for all 65,536 pairs by `CPUOptimizationParityTests`. Uses the
    /// same rounding (`.5` rounds up) as the integer division form.
    @inline(__always) static func div255(_ x: Int, _ w: Int) -> Int {
        let t = x * w &+ 128
        return (t &+ (t >> 8)) >> 8
    }

    // 256-entry lookup for `w = (a * a + 127) / 255`, replacing the per-pixel
    // integer division in the decontaminate fill pass. Indices `0...11`
    // yield `w == 0`; index `255` yields `w == 255`.
    static let alphaSqLUT: [UInt8] = (0...255).map { UInt8(($0 * $0 + 127) / 255) }

    private enum WeightSource {
        case mask(UnsafePointer<UInt8>)
        case rgbaAlpha(UnsafeMutablePointer<UInt8>)

        @inline(__always)
        func weight(_ i: Int) -> UInt8 {
            switch self {
            case .mask(let mask): return mask[i]
            case .rgbaAlpha(let rgba): return rgba[i << 2 | 3]
            }
        }
    }

    private static func decontaminateForeground(
        rgba8: UnsafeMutablePointer<UInt8>,
        predictedMask: UnsafePointer<UInt8>,
        weight: WeightSource,
        width: Int,
        height: Int
    ) throws {
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, width > 0, height > 0 else {
            throw CompositorError.invalidDimensions
        }
        let (_, byteOverflow) = pixelCount.multipliedReportingOverflow(by: 4)
        guard !byteOverflow else {
            throw CompositorError.invalidDimensions
        }
        let kernel = UInt32(max(3, min(31, ((min(width, height) / 80) | 1))))
        let rowBytes = width * 4
        // Two `kernel x kernel` box-blur passes have receptive radius
        // `kernel - 1` (2 * ((kernel - 1) / 2)). A strip of `stripHeight`
        // output rows therefore only needs `halo` input rows on each
        // side, and `kvImageEdgeExtend` clamps the strip's input edges
        // exactly as the full image clamps the image's edges. Sequential
        // strips with one reused pair of buffers: no full-image transients.
        let stripHeight = 128
        let halo = Int(kernel)
        let large = height > stripHeight && pixelCount >= 262_144

        // Query the convolve temp-buffer size once (it depends only on the
        // kernel and width, not on the strip height) so the per-strip calls
        // reuse a single allocation instead of allocating internally.
        let probeBase = UnsafeMutablePointer<UInt8>.allocate(capacity: 1)
        var probe = vImage_Buffer(data: probeBase, height: 1, width: 1, rowBytes: 4)
        let tempSize = vImageBoxConvolve_ARGB8888(&probe, &probe, nil, 0, 0,
                                                  kernel, kernel, nil,
                                                  vImage_Flags(kvImageGetTempBufferSize))
        probeBase.deallocate()
        let hasTempBuffer = tempSize > 0
        // One reusable pair of strip buffers, allocated once for the
        // largest strip (a full strip plus halo on both sides).
        let maxInHeight = min(height, stripHeight + 2 * halo)
        let stripBufA = UnsafeMutablePointer<UInt8>.allocate(capacity: maxInHeight * rowBytes)
        let stripBufB = UnsafeMutablePointer<UInt8>.allocate(capacity: maxInHeight * rowBytes)
        // Carry buffer: pristine (pre-blend) RGB/alpha of the last `halo`
        // output rows of the previous strip. The next strip's top halo
        // rows overlap those rows, whose rgba8 RGB has already been
        // blended by the previous strip; the pre-weight pass must read
        // the pristine values, so they are snapshotted here.
        let carry = UnsafeMutablePointer<UInt8>.allocate(capacity: halo * rowBytes)
        defer {
            stripBufA.deallocate()
            stripBufB.deallocate()
            carry.deallocate()
        }
        let tempBuffer = hasTempBuffer
            ? UnsafeMutablePointer<UInt8>.allocate(capacity: tempSize) : nil
        defer { tempBuffer?.deallocate() }
        let stripCount = (height + stripHeight - 1) / stripHeight
        for strip in 0..<stripCount {
            let yStart = strip * stripHeight
            let yEnd = min(height, yStart + stripHeight)
            let inStart = max(0, yStart - halo)
            let inEnd = min(height, yEnd + halo)
            let inHeight = inEnd - inStart
            // Pre-weight: every input row of the strip (incl. halo).
            let fillRange = inStart..<inEnd
            let fillBody: (Int) -> Void = { y in
                for x in 0..<width {
                    let i = y * width + x
                    let base = i << 2
                    let w = Int(alphaSqLUT[Int(weight.weight(i))])
                    let o = (y - inStart) * rowBytes + x * 4
                    if w == 0 {
                        // (c * 0 + 127) / 255 == 0 for every channel; store
                        // the zeroed pixel in one 4-byte word.
                        UnsafeMutableRawPointer(stripBufA.advanced(by: o)).assumingMemoryBound(to: UInt32.self)[0] = 0
                        continue
                    }
                    if w == 255 {
                        // div255(c, 255) == c. Copy RGB verbatim.
                        let srcRow: UnsafePointer<UInt8>
                        if y < yStart {
                            let co = (y - (yStart - halo)) * rowBytes + x * 4
                            srcRow = UnsafePointer(carry.advanced(by: co))
                        } else {
                            srcRow = UnsafePointer(rgba8.advanced(by: base))
                        }
                        stripBufA[o] = srcRow[0]
                        stripBufA[o &+ 1] = srcRow[1]
                        stripBufA[o &+ 2] = srcRow[2]
                        stripBufA[o &+ 3] = 255
                        continue
                    }
                    if y < yStart {
                        // Top halo row: pristine RGB from the carry snapshot
                        // (rgba8 RGB here was already blended by the
                        // previous strip; alpha is never modified).
                        let co = (y - (yStart - halo)) * rowBytes + x * 4
                        stripBufA[o] = UInt8(div255(Int(carry[co]), w))
                        stripBufA[o &+ 1] = UInt8(div255(Int(carry[co &+ 1]), w))
                        stripBufA[o &+ 2] = UInt8(div255(Int(carry[co &+ 2]), w))
                    } else {
                        stripBufA[o] = UInt8(div255(Int(rgba8[base]), w))
                        stripBufA[o &+ 1] = UInt8(div255(Int(rgba8[base &+ 1]), w))
                        stripBufA[o &+ 2] = UInt8(div255(Int(rgba8[base &+ 2]), w))
                    }
                    stripBufA[o &+ 3] = UInt8(w)
                }
            }
            if large && inHeight >= stripHeight {
                DispatchQueue.concurrentPerform(iterations: inHeight) { ly in
                    fillBody(inStart + ly)
                }
            } else {
                for y in fillRange { fillBody(y) }
            }
            var vA = vImage_Buffer(data: stripBufA, height: vImagePixelCount(inHeight),
                                   width: vImagePixelCount(width), rowBytes: rowBytes)
            var vB = vImage_Buffer(data: stripBufB, height: vImagePixelCount(inHeight),
                                   width: vImagePixelCount(width), rowBytes: rowBytes)
            let flags = vImage_Flags(kvImageEdgeExtend)
            let err1 = vImageBoxConvolve_ARGB8888(&vA, &vB, tempBuffer, 0, 0, kernel, kernel, nil, flags)
            guard err1 == kvImageNoError else { throw CompositorError.blurFailed(err1) }
            let err2 = vImageBoxConvolve_ARGB8888(&vB, &vA, tempBuffer, 0, 0, kernel, kernel, nil, flags)
            guard err2 == kvImageNoError else { throw CompositorError.blurFailed(err2) }
            // Snapshot the last `halo` output rows' pristine RGB/alpha
            // into carry BEFORE the blend below mutates rgba8.
            if yEnd - yStart >= 1 && halo > 0 {
                let carryRows = min(halo, yEnd - yStart)
                for r in 0..<carryRows {
                    let y = yEnd - carryRows + r
                    memcpy(carry.advanced(by: r * rowBytes),
                           rgba8.advanced(by: y * rowBytes), rowBytes)
                }
            }
            // Post-blend: only output rows [yStart, yEnd).
            let blendBody: (Int) -> Void = { y in
                for x in 0..<width {
                    let i = y * width + x
                    let base = i << 2
                    let effectiveA = Int(weight.weight(i))
                    if effectiveA == 0 {
                        // Zero only RGB: the alpha byte is left untouched so
                        // a public `decontaminateForeground` call with a
                        // separate mask preserves `rgba8[base+3]` exactly.
                        rgba8[base] = 0
                        rgba8[base &+ 1] = 0
                        rgba8[base &+ 2] = 0
                        continue
                    }
                    let predA = Int(predictedMask[i])
                    if predA == 255 { continue }
                    let o = (y - inStart) * rowBytes + x * 4
                    let bw = Int(stripBufA[o &+ 3])
                    guard bw > 0 else { continue }
                    let half = bw >> 1
                    let fR = min(255, (Int(stripBufA[o]) * 255 + half) / bw)
                    let fG = min(255, (Int(stripBufA[o &+ 1]) * 255 + half) / bw)
                    let fB = min(255, (Int(stripBufA[o &+ 2]) * 255 + half) / bw)
                    let alphaF = Float(predA) / 255.0
                    let conf = min(1.0, Float(bw) / 16.0)
                    let strength = (1.0 - alphaF) * conf
                    let keep = 1.0 - strength
                    rgba8[base] = UInt8(clamping: Int((Float(rgba8[base]) * keep + Float(fR) * strength).rounded()))
                    rgba8[base &+ 1] = UInt8(clamping: Int((Float(rgba8[base &+ 1]) * keep + Float(fG) * strength).rounded()))
                    rgba8[base &+ 2] = UInt8(clamping: Int((Float(rgba8[base &+ 2]) * keep + Float(fB) * strength).rounded()))
                }
            }
            if large && (yEnd - yStart) >= stripHeight {
                DispatchQueue.concurrentPerform(iterations: yEnd - yStart) { ly in
                    blendBody(yStart + ly)
                }
            } else {
                for y in yStart..<yEnd { blendBody(y) }
            }
        }
    }

    /// Produces a straight RGBA8 cutout buffer (transparent when `background == nil`, or blended
    /// onto a solid RGB background when `background` is provided), combining source alpha coverage
    /// with the predicted mask.
    public static func compositeCutout(
        sourceRGBA8: Data,
        mask: Data,
        width: Int,
        height: Int,
        background: BEN3RGBColor?,
        decontaminate: Bool
    ) throws -> Data {
        var result = sourceRGBA8
        try compositeCutoutInPlace(
            rgba8: &result,
            mask: mask,
            width: width,
            height: height,
            background: background,
            decontaminate: decontaminate
        )
        return result
    }

    /// In-place variant of `compositeCutout` that avoids cloning large 4K+ RGBA8 image buffers.
    public static func compositeCutoutInPlace(
        rgba8: inout Data,
        mask: Data,
        width: Int,
        height: Int,
        background: BEN3RGBColor?,
        decontaminate: Bool
    ) throws {
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        let (byteCount, byteOverflow) = pixelCount.multipliedReportingOverflow(by: 4)
        guard !overflow, !byteOverflow,
              width > 0, height > 0,
              rgba8.count == byteCount,
              mask.count == pixelCount else {
            throw CompositorError.invalidDimensions
        }

        try rgba8.withUnsafeMutableBytes { dstRaw in
            try mask.withUnsafeBytes { maskRaw in
                guard let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let m = maskRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                    throw CompositorError.invalidDimensions
                }
                // Combine source soft coverage with predicted opacity in place so transparent
                // source pixels stay 0 and opaque inputs (srcA == 255) reduce identically to m[i].
                // With `!decontaminate`, combine + finish (background
                // blend, or zeroing transparent pixels) fuse into one pass:
                // `blendBody`/`zeroBody` read only the freshly combined
                // alpha and the still-original RGB, so a fused pass
                // halves memory traffic on large images. With
                // `decontaminate`, alpha must be combined first because
                // decontaminate reads the combined alpha as its weight.
                if !decontaminate {
                    if let bg = background {
                        let bgR = Int(bg.r)
                        let bgG = Int(bg.g)
                        let bgB = Int(bg.b)
                        // Three-term /255 via the same shift-mul identity as
                        // div255, extended to a sum of two products: the
                        // result equals (c*a + bg*inv + 127) / 255 exactly
                        // for all c, a, bg, inv in 0...255 (proven
                        // exhaustively in CPUOptimizationParityTests).
                        let fusedBody: (Int) -> Void = { i in
                            let base = i << 2
                            let srcA = Int(dst[base &+ 3])
                            let a = srcA == 255 ? Int(m[i]) : div255(srcA, Int(m[i]))
                            dst[base &+ 3] = UInt8(a)
                            let inv = 255 - a
                            let tR = Int(dst[base]) * a &+ bgR * inv &+ 128
                            let tG = Int(dst[base &+ 1]) * a &+ bgG * inv &+ 128
                            let tB = Int(dst[base &+ 2]) * a &+ bgB * inv &+ 128
                            dst[base] = UInt8((tR &+ (tR >> 8)) >> 8)
                            dst[base &+ 1] = UInt8((tG &+ (tG >> 8)) >> 8)
                            dst[base &+ 2] = UInt8((tB &+ (tB >> 8)) >> 8)
                            dst[base &+ 3] = 255
                        }
                        if pixelCount >= 262_144 {
                            DispatchQueue.concurrentPerform(iterations: height) { y in
                                for x in 0..<width { fusedBody(y * width + x) }
                            }
                        } else {
                            for i in 0..<pixelCount { fusedBody(i) }
                        }
                    } else {
                        let fusedBody: (Int) -> Void = { i in
                            let base = i << 2
                            let srcA = Int(dst[base &+ 3])
                            let a = srcA == 255 ? Int(m[i]) : div255(srcA, Int(m[i]))
                            dst[base &+ 3] = UInt8(a)
                            if a == 0 {
                                // RGB already 0 when alpha was combined
                                // from 0; write all four bytes as one
                                // UInt32 store.
                                UnsafeMutableRawPointer(mutating: dst.advanced(by: base))
                                    .assumingMemoryBound(to: UInt32.self)[0] = 0
                            }
                        }
                        if pixelCount >= 262_144 {
                            DispatchQueue.concurrentPerform(iterations: height) { y in
                                for x in 0..<width { fusedBody(y * width + x) }
                            }
                        } else {
                            for i in 0..<pixelCount { fusedBody(i) }
                        }
                    }
                    return
                }
                // `decontaminate` path only: combine alpha first, then
                // decontaminate (which reads the combined alpha as its
                // weight), then blend onto a background if requested.
                let combineBody: (Int) -> Void = { i in
                    let base = i << 2
                    let srcA = Int(dst[base &+ 3])
                    let predA = Int(m[i])
                    dst[base &+ 3] = srcA == 255 ? UInt8(predA)
                        : UInt8(div255(srcA, predA))
                }
                if pixelCount >= 262_144 {
                    DispatchQueue.concurrentPerform(iterations: height) { y in
                        for x in 0..<width { combineBody(y * width + x) }
                    }
                } else {
                    for i in 0..<pixelCount { combineBody(i) }
                }
                try decontaminateForeground(
                    rgba8: dst,
                    predictedMask: m,
                    weight: .rgbaAlpha(dst),
                    width: width,
                    height: height
                )
                if let bg = background {
                    let bgR = Int(bg.r)
                    let bgG = Int(bg.g)
                    let bgB = Int(bg.b)
                    // Three-term /255 via the same shift-mul identity as
                    // div255, extended to a sum of two products: the result
                    // equals (c*a + bg*inv + 127) / 255 exactly for all
                    // c, a, bg, inv in 0...255 (proven exhaustively in
                    // CPUOptimizationParityTests).
                    let blendBody: (Int) -> Void = { i in
                        let base = i << 2
                        let a = Int(dst[base &+ 3])
                        let inv = 255 - a
                        let tR = Int(dst[base]) * a &+ bgR * inv &+ 128
                        let tG = Int(dst[base &+ 1]) * a &+ bgG * inv &+ 128
                        let tB = Int(dst[base &+ 2]) * a &+ bgB * inv &+ 128
                        dst[base] = UInt8((tR &+ (tR >> 8)) >> 8)
                        dst[base &+ 1] = UInt8((tG &+ (tG >> 8)) >> 8)
                        dst[base &+ 2] = UInt8((tB &+ (tB >> 8)) >> 8)
                        dst[base &+ 3] = 255
                    }
                    if pixelCount >= 262_144 {
                        DispatchQueue.concurrentPerform(iterations: height) { y in
                            for x in 0..<width { blendBody(y * width + x) }
                        }
                    } else {
                        for i in 0..<pixelCount { blendBody(i) }
                    }
                }
                }
        }
    }

    /// Writes a still cutout image as PNG (straight RGBA or opaque RGB), HEIC, or JPEG (opaque only).
    public static func writeStillImage(
        rgba8: Data,
        width: Int,
        height: Int,
        hasAlpha: Bool,
        to url: URL
    ) throws {
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        let (byteCount, byteOverflow) = pixelCount.multipliedReportingOverflow(by: 4)
        guard !overflow, !byteOverflow, width > 0, height > 0, rgba8.count == byteCount else {
            throw CompositorError.invalidDimensions
        }

        let targetURL = url.standardizedFileURL
        let ext = targetURL.pathExtension.lowercased()
        switch ext {
        case "jpg", "jpeg":
            guard !hasAlpha else {
                throw CompositorError.formatDoesNotSupportAlpha("JPEG")
            }
            try writeStillImageIO(rgba8: rgba8, width: width, height: height, hasAlpha: hasAlpha, to: targetURL, ext: ext)
        case "heic":
            try writeStillImageIO(rgba8: rgba8, width: width, height: height, hasAlpha: hasAlpha, to: targetURL, ext: ext)
        default:
            do {
                try FastPNGCodec.writeStillPNG(rgba8: rgba8, width: width, height: height, hasAlpha: hasAlpha, to: targetURL)
            } catch {
                throw CompositorError.couldNotWriteImage
            }
        }
    }

    /// ImageIO path for JPEG (opaque only) and HEIC, unchanged from before
    /// the PNG encoder split.
    private static func writeStillImageIO(
        rgba8: Data,
        width: Int,
        height: Int,
        hasAlpha: Bool,
        to targetURL: URL,
        ext: String
    ) throws {
        let utType: UTType
        var properties: CFDictionary?
        switch ext {
        case "jpg", "jpeg":
            utType = .jpeg
            properties = [kCGImageDestinationLossyCompressionQuality: 0.95] as CFDictionary
        case "heic":
            utType = .heic
            properties = [kCGImageDestinationLossyCompressionQuality: 0.92] as CFDictionary
        default:
            utType = .png
        }

        let alphaInfo: CGImageAlphaInfo = hasAlpha ? .last : .noneSkipLast
        let bitmapInfo = CGBitmapInfo(rawValue: alphaInfo.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
        guard let provider = CGDataProvider(data: rgba8 as CFData),
              let image = CGImage(
                width: width,
                height: height,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: width * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: bitmapInfo,
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent
              ) else {
            throw CompositorError.couldNotCreateImage
        }

        let stagingURL = targetURL.deletingLastPathComponent()
            .appendingPathComponent(".ben3-img-\(UUID().uuidString).\(ext.isEmpty ? "png" : ext)")
        guard let destination = CGImageDestinationCreateWithURL(
            stagingURL as CFURL,
            utType.identifier as CFString,
            1,
            nil
        ) else {
            throw CompositorError.couldNotWriteImage
        }
        CGImageDestinationAddImage(destination, image, properties)
        guard CGImageDestinationFinalize(destination) else {
            try? FileManager.default.removeItem(at: stagingURL)
            throw CompositorError.couldNotWriteImage
        }
        guard rename(stagingURL.path, targetURL.path) == 0 else {
            try? FileManager.default.removeItem(at: stagingURL)
            throw CompositorError.couldNotWriteImage
        }
    }
}
