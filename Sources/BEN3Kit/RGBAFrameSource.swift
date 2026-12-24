import Accelerate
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
func prepareModelInput(pixels: Data, width: Int, height: Int,
                       size: Int = BEN3ModelSpec.inputSize) throws -> PreparedRGBA8Image {
    guard width > 0, height > 0, size > 0, size <= 4096,
          let byteCount = checkedRGBAByteCount(width, height),
          pixels.count == byteCount
    else { throw ImagePreprocessor.PreprocessingError.invalidRGBAData }
    if width == size, height == size {
        return PreparedRGBA8Image(size: size, rgba8: pixels)
    }
    var out = Data(count: size * size * 4)
    // Premultiply, resample at high quality, then unpremultiply.
    // vImageScale treats each channel independently, so scaling
    // straight RGBA would let transparent pixels drag neighbours
    // toward black; premultiplied colors interpolate correctly
    // and unpremultiply restores straight alpha. One Accelerate
    // call handles both down- and upscales, so a small source
    // upscaled to 1024 gets interpolated gradients, not blocks.
    let error: vImage_Error = {
        var srcBytes = pixels
        return srcBytes.withUnsafeMutableBytes { srcRaw in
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
            // Unpremultiply in place: src/dst alias is legal here.
            return vImageUnpremultiplyData_RGBA8888(&dst, &dst, vImage_Flags(kvImageNoFlags))
        }
    }
    }()
    guard error == kvImageNoError else {
        throw ImagePreprocessor.PreprocessingError.resizeFailed(Int(error))
    }
    return PreparedRGBA8Image(size: size, rgba8: out)
}

