import Accelerate
import Darwin
import Foundation

/// One source frame for direct (file-free) BEN3 processing.
///
/// `pixels` is row-major RGBA8, top-to-bottom, `width * height * 4`
/// bytes, straight alpha. `duration` is the display time in seconds
/// (must be > 0). The caller owns the bytes; BEN3Kit only reads them.
public struct BEN3RGBAFrame: Sendable {
    public var pixels: Data
    public var width: Int
    public var height: Int
    public var duration: Double

    public init(pixels: Data, width: Int, height: Int, duration: Double) {
        self.pixels = pixels
        self.width = width
        self.height = height
        self.duration = duration
    }
}

/// A composited cutout frame emitted by `BEN3Engine.processFrames`.
/// Same RGBA8 straight-alpha layout as `BEN3RGBAFrame`, already
/// resized to the source frame's dimensions, with `duration` in
/// seconds as supplied by the caller.
public struct BEN3CompositedFrame: Sendable, Equatable {
    public var pixels: Data
    public var width: Int
    public var height: Int
    public var duration: Double

    public init(pixels: Data, width: Int, height: Int, duration: Double) {
        self.pixels = pixels
        self.width = width
        self.height = height
        self.duration = duration
    }
}


/// `width * height * 4` with overflow checked, or nil when the
/// geometry is absurd or over `cap`. Callers reject nil before any
/// allocation, so hostile dimensions cannot trap the process.
func checkedRGBAByteCount(_ width: Int, _ height: Int, cap: Int = 400_000_000) -> Int? {
    guard width > 0, height > 0 else { return nil }
    let (area, areaOverflow) = width.multipliedReportingOverflow(by: height)
    guard !areaOverflow else { return nil }
    let (total, totalOverflow) = area.multipliedReportingOverflow(by: 4)
    guard !totalOverflow, total <= cap else { return nil }
    return total
}

public enum BEN3FrameError: Error, CustomStringConvertible {
    case emptyFrameSequence
    case invalidFrame(index: Int, detail: String)
    case noFrameEmitted

    public var description: String {
        switch self {
        case .emptyFrameSequence: return "frame sequence is empty"
        case .invalidFrame(let index, let detail): return "invalid frame at index \(index): \(detail)"
        case .noFrameEmitted: return "no frame was emitted for the supplied input"
        }
    }
}

public enum BEN3FrameValidation {
    public static func validate(_ frames: [BEN3RGBAFrame]) throws {
        guard !frames.isEmpty, let first = frames.first else {
            throw BEN3FrameError.emptyFrameSequence
        }
        for (index, frame) in frames.enumerated() {
            guard frame.width > 0, frame.height > 0,
                  frame.pixels.count == checkedRGBAByteCount(frame.width, frame.height),
                  frame.duration.isFinite, frame.duration > 0
            else { throw BEN3FrameError.invalidFrame(index: index, detail: "bad dimensions, byte count, or duration") }
            guard frame.width == first.width, frame.height == first.height
            else { throw BEN3FrameError.invalidFrame(index: index, detail: "frame size differs from first frame") }
        }
    }
}
/// Resizes one straight-alpha RGBA8 frame to the model's square
/// input (`size` x `size`), stretching the source across the full
/// canvas: aspect is NOT preserved and there is no letterbox
/// margin, so every source pixel maps to exactly one model-space
/// region. This is the single model-space preparation shared by
/// the file path (`ImagePreprocessor.prepareRGBA8`) and the
/// in-memory path, so identical straight RGBA pixels produce
/// identical model input on either route. A normalized guidance
/// point `(x, y)` in source space (top-left origin, `y` down)
/// therefore maps to model-space pixel `(Int(x * size),
/// Int(y * size))` with no offset.
/// Scans RGBA8 bytes for full opacity (`alpha == 255` for every
/// pixel). Vectorized on little-endian: each 8-byte word covers
/// two pixels; `0xFF00_0000_FF00_0000` masks the two alpha bytes.
func allPixelsOpaque(_ pixels: Data) -> Bool {
    pixels.withUnsafeBytes { raw in
        guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
            return false
        }
        let count = pixels.count
        // 4x unroll with unaligned-safe loads: each UInt64 covers two pixels;
        // the alpha bytes sit at offsets 3 and 7 of each word.
        let words = count >> 3
        var i = 0
        while i + 4 <= words {
            let w0 = UnsafeRawPointer(base.advanced(by: i << 3)).loadUnaligned(as: UInt64.self)
            let w1 = UnsafeRawPointer(base.advanced(by: (i + 1) << 3)).loadUnaligned(as: UInt64.self)
            let w2 = UnsafeRawPointer(base.advanced(by: (i + 2) << 3)).loadUnaligned(as: UInt64.self)
            let w3 = UnsafeRawPointer(base.advanced(by: (i + 3) << 3)).loadUnaligned(as: UInt64.self)
            let mask = (w0 & w1 & w2 & w3) & 0xFF00_0000_FF00_0000
            if mask != 0xFF00_0000_FF00_0000 { return false }
            i += 4
        }
        while i < words {
            let word = UnsafeRawPointer(base.advanced(by: i << 3)).loadUnaligned(as: UInt64.self)
            if word & 0xFF00_0000_FF00_0000 != 0xFF00_0000_FF00_0000 {
                return false
            }
            i += 1
        }
        var j = words << 3
        while j < count {
            if base[j &+ 3] != 255 { return false }
            j &+= 4
        }
        return true
    }
}

func prepareModelInput(pixels: Data, width: Int, height: Int,
                       size: Int = BEN3ModelSpec.inputSize) throws -> PreparedRGBA8Image {
    guard width > 0, height > 0, size > 0, size <= 4096,
          let byteCount = checkedRGBAByteCount(width, height),
          pixels.count == byteCount
    else { throw ImagePreprocessor.PreprocessingError.invalidRGBAData }
    if width == size, height == size {
        return PreparedRGBA8Image(size: size, rgba8: pixels)
    }
    // Uninitialized allocation: vImageScale_ARGB8888 overwrites every output byte
    // in both the opaque and premultiplied paths; fall back to zero-filled Data
    // when malloc fails or the buffer is small.
    let outByteCount = size * size * 4
    var out: Data
    if outByteCount >= 65_536, let ptr = malloc(outByteCount) {
        out = Data(bytesNoCopy: ptr, count: outByteCount, deallocator: .free)
    } else {
        out = Data(count: outByteCount)
    }
    // Premultiply, resample at high quality, then unpremultiply.
    // vImageScale treats each channel independently, so scaling
    // straight RGBA would let transparent pixels drag neighbours
    // toward black; premultiplied colors interpolate correctly
    // and unpremultiply restores straight alpha. One Accelerate
    // call handles both down- and upscales, so a small source
    // upscaled to 1024 gets interpolated gradients, not blocks.
    if allPixelsOpaque(pixels) {
        // Opaque fast-path: premultiply is a no-op on alpha-255
        // pixels and unpremultiply restores alpha 255, so scaling
        // straight RGBA from the read-only source is bit-identical
        // (verified by CPUOptimizationParityTests across sizes and
        // aspect ratios, including Lanczos ringing on constant 255).
        let error: vImage_Error = pixels.withUnsafeBytes { srcRaw in
            out.withUnsafeMutableBytes { dstRaw in
                guard let srcBase = srcRaw.baseAddress, let dstBase = dstRaw.baseAddress else {
                    return kvImageMemoryAllocationError
                }
                var src = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: srcBase),
                                        height: vImagePixelCount(height),
                                        width: vImagePixelCount(width), rowBytes: width * 4)
                var dst = vImage_Buffer(data: dstBase, height: vImagePixelCount(size),
                                        width: vImagePixelCount(size), rowBytes: size * 4)
                return vImageScale_ARGB8888(&src, &dst, nil,
                                            vImage_Flags(kvImageHighQualityResampling))
            }
        }
        guard error == kvImageNoError else {
            throw ImagePreprocessor.PreprocessingError.resizeFailed(Int(error))
        }
        return PreparedRGBA8Image(size: size, rgba8: out)
    }
    let error: vImage_Error = {
        // Premultiplied scratch via a transient page buffer so its
        // pages return to the kernel immediately, instead of a CoW
        // `var srcBytes = pixels` copy lingering in the malloc cache.
        do {
        return try MetalRuntime.withTransientPageBuffer(count: byteCount) { srcBase in
            pixels.withUnsafeBytes { srcRaw in
                guard let srcPtr = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                    return
                }
                memcpy(srcBase, srcPtr, byteCount)
            }
            return out.withUnsafeMutableBytes { dstRaw in
                guard let dstBase = dstRaw.baseAddress else {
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
                // Unpremultiply in place: src/dst alias is legal here.
                return vImageUnpremultiplyData_RGBA8888(&dst, &dst, vImage_Flags(kvImageNoFlags))
            }
        }
        } catch {
            return kvImageMemoryAllocationError
        }
    }()
    guard error == kvImageNoError else {
        throw ImagePreprocessor.PreprocessingError.resizeFailed(Int(error))
    }
    return PreparedRGBA8Image(size: size, rgba8: out)
}

