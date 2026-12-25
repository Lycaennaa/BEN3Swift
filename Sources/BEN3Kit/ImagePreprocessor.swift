import Accelerate
import CoreGraphics
import Darwin
import Foundation
import ImageIO

public struct PreparedImage {
    public let size: Int
    public let chwFloat32: [Float]

    public func encoded() -> Data {
        var data = Data("BEN3F32\0".utf8)
        appendLittleEndian(UInt32(1), to: &data)
        appendLittleEndian(UInt32(size), to: &data)
        appendLittleEndian(UInt32(size), to: &data)
        appendLittleEndian(UInt32(3), to: &data)

        chwFloat32.withUnsafeBufferPointer { buffer in
            guard let baseAddress = buffer.baseAddress else { return }
            let bytes = UnsafeRawBufferPointer(
                start: baseAddress,
                count: buffer.count * MemoryLayout<Float>.size
            )
            data.append(contentsOf: bytes)
        }
        return data
    }

    private func appendLittleEndian(_ value: UInt32, to data: inout Data) {
        var littleEndian = value.littleEndian
        withUnsafeBytes(of: &littleEndian) { data.append(contentsOf: $0) }
    }
}

/// Compact 4 MiB (1024x1024x4) RGBA8 resized image for direct GPU upload + on-the-fly normalization,
/// avoiding a 12 MiB CPU Float32 planar buffer during Metal inference.
public struct PreparedRGBA8Image {
    public let size: Int
    public let rgba8: Data
}

public struct FullResolutionFrame {
    public let width: Int
    public let height: Int
    public var rgba8: Data
}

public enum ImagePreprocessor {
    private static let redLUT: [Float] = (0..<256).map {
        (Float($0) / 255.0 - BEN3ModelSpec.imageMean[0]) / BEN3ModelSpec.imageStandardDeviation[0]
    }
    private static let greenLUT: [Float] = (0..<256).map {
        (Float($0) / 255.0 - BEN3ModelSpec.imageMean[1]) / BEN3ModelSpec.imageStandardDeviation[1]
    }
    private static let blueLUT: [Float] = (0..<256).map {
        (Float($0) / 255.0 - BEN3ModelSpec.imageMean[2]) / BEN3ModelSpec.imageStandardDeviation[2]
    }

    public final class ImageSourceSession {
        let source: CGImageSource
        public let frameDelays: [Double]
        /// Per-frame (width, height, orientation) — oriented dims, already validated
        /// (positive, <= 100_000_000 px) — cached at init so session entry points
        /// never re-query CGImageSourceCopyPropertiesAtIndex.
        private let frameMetadatas: [(width: Int, height: Int, orientation: Int)]

        public init(path: String) throws {
            let inputURL = URL(fileURLWithPath: path).standardizedFileURL
            guard inputURL.isFileURL,
                  FileManager.default.fileExists(atPath: inputURL.path) else {
                throw PreprocessingError.invalidInputPath
            }
            let sourceOptions: [CFString: Any] = [kCGImageSourceShouldCache: false]
            guard let source = CGImageSourceCreateWithURL(inputURL as CFURL, sourceOptions as CFDictionary) else {
                throw PreprocessingError.imageCouldNotBeOpened
            }
            let frameCount = CGImageSourceGetCount(source)
            guard frameCount > 0 else {
                throw PreprocessingError.imageCouldNotBeOpened
            }
            guard frameCount <= 1000 else {
                throw PreprocessingError.tooManyFrames
            }
            self.source = source
            var delays: [Double] = []
            var metadatas: [(width: Int, height: Int, orientation: Int)] = []
            delays.reserveCapacity(frameCount)
            metadatas.reserveCapacity(frameCount)
            for frameIndex in 0..<frameCount {
                let properties = CGImageSourceCopyPropertiesAtIndex(source, frameIndex, nil) as? [CFString: Any]
                let gifProps = properties?[kCGImagePropertyGIFDictionary] as? [CFString: Any]
                let pngProps = properties?[kCGImagePropertyPNGDictionary] as? [CFString: Any]
                let delay = gifProps?[kCGImagePropertyGIFUnclampedDelayTime] as? Double
                    ?? gifProps?[kCGImagePropertyGIFDelayTime] as? Double
                    ?? pngProps?[kCGImagePropertyAPNGUnclampedDelayTime] as? Double
                    ?? pngProps?[kCGImagePropertyAPNGDelayTime] as? Double
                    ?? 0.1
                delays.append(min(max(delay, 0.02), 10.0))
                guard let width = properties?[kCGImagePropertyPixelWidth] as? Int,
                      let height = properties?[kCGImagePropertyPixelHeight] as? Int,
                      width > 0, height > 0 else {
                    throw PreprocessingError.imageDimensionsUnavailable
                }
                let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
                guard !overflow, pixelCount <= 100_000_000 else {
                    throw PreprocessingError.imageDimensionsTooLarge
                }
                let orientation = properties?[kCGImagePropertyOrientation] as? Int ?? 1
                if orientation >= 5 && orientation <= 8 {
                    metadatas.append((height, width, orientation))
                } else {
                    metadatas.append((width, height, orientation))
                }
            }
            self.frameDelays = delays
            self.frameMetadatas = metadatas
        }

        public func prepare(frameIndex: Int = 0, size: Int = BEN3ModelSpec.inputSize) throws -> PreparedImage {
            try autoreleasepool {
                try ImagePreprocessor.prepare(session: self, frameIndex: frameIndex, size: size)
            }
        }

        public func prepareRGBA8(frameIndex: Int = 0, size: Int = BEN3ModelSpec.inputSize) throws -> PreparedRGBA8Image {
            try autoreleasepool {
                try ImagePreprocessor.prepareRGBA8(session: self, frameIndex: frameIndex, size: size)
            }
        }

        /// Returns the EXIF-oriented pixel dimensions of the specified frame without decoding pixels.
        public func originalDimensions(frameIndex: Int = 0) throws -> (width: Int, height: Int) {
            let meta = try cachedMetadata(frameIndex: frameIndex)
            return (meta.width, meta.height)
        }

        /// Decodes the full native oriented RGBA8 pixels of a frame (no inference size cap) for compositing.
        public func decodeFullResolutionRGBA8(frameIndex: Int = 0) throws -> FullResolutionFrame {
            try autoreleasepool {
                try ImagePreprocessor.decodeFullResolutionRGBA8(session: self, frameIndex: frameIndex)
            }
        }

        fileprivate func cachedMetadata(frameIndex: Int) throws -> (width: Int, height: Int, orientation: Int) {
            guard frameIndex >= 0, frameIndex < frameMetadatas.count else {
                throw PreprocessingError.frameIndexOutOfRange(frameIndex)
            }
            return frameMetadatas[frameIndex]
        }
    }

    public enum PreprocessingError: Error, CustomStringConvertible {
        case invalidInputPath
        case imageCouldNotBeOpened
        case imageDimensionsUnavailable
        case frameIndexOutOfRange(Int)
        case tooManyFrames
        case imageDimensionsTooLarge
        case bitmapContextCouldNotBeCreated
        case resizeFailed(Int)
        /// Caller-supplied straight-alpha RGBA8 did not match its
        /// declared dimensions (or the dimensions were invalid).
        case invalidRGBAData
        public var description: String {
            switch self {
            case .invalidInputPath:
                return "Input must be a local file path."
            case .imageCouldNotBeOpened:
                return "ImageIO could not decode the input image."
            case .imageDimensionsUnavailable:
                return "Image dimensions are missing or invalid."
            case .frameIndexOutOfRange(let index):
                return "Frame index \(index) is out of range."
            case .tooManyFrames:
                return "Animated inputs may contain at most 1000 frames."
            case .imageDimensionsTooLarge:
                return "Input image exceeds the 100-megapixel safety limit."
            case .bitmapContextCouldNotBeCreated:
                return "Could not create an RGB bitmap for the input image."
            case .resizeFailed(let code):
                return "Accelerate image resize failed with code \(code)."
            case .invalidRGBAData:
                return "RGBA8 data does not match its declared dimensions."
            }
        }
    }

    public static func frameDelays(path: String) throws -> [Double] {
        try ImageSourceSession(path: path).frameDelays
    }

    public static func prepare(
        path: String,
        frameIndex: Int = 0,
        size: Int = BEN3ModelSpec.inputSize
    ) throws -> PreparedImage {
        let session = try ImageSourceSession(path: path)
        return try session.prepare(frameIndex: frameIndex, size: size)
    }

    public static func prepareRGBA8(
        path: String,
        frameIndex: Int = 0,
        size: Int = BEN3ModelSpec.inputSize
    ) throws -> PreparedRGBA8Image {
        let session = try ImageSourceSession(path: path)
        return try session.prepareRGBA8(frameIndex: frameIndex, size: size)
    }

    /// Session entry point: O(1) cached-metadata lookup (see `ImageSourceSession.init`).
    fileprivate static func orientedMetadata(
        session: ImageSourceSession,
        frameIndex: Int
    ) throws -> (width: Int, height: Int, orientation: Int) {
        try session.cachedMetadata(frameIndex: frameIndex)
    }

    fileprivate static func decodeFullResolutionRGBA8(
        session: ImageSourceSession,
        frameIndex: Int
    ) throws -> FullResolutionFrame {
        let meta = try session.cachedMetadata(frameIndex: frameIndex)
        return try decodeFullResolutionRGBA8(source: session.source, frameIndex: frameIndex, meta: meta)
    }

    fileprivate static func decodeFullResolutionRGBA8(
        source: CGImageSource,
        frameIndex: Int,
        meta: (width: Int, height: Int, orientation: Int)
    ) throws -> FullResolutionFrame {
        var image: CGImage?
        if meta.orientation == 1 {
            // pixels avoid thumbnail premultiplication quantization.
            let options: [CFString: Any] = [
                kCGImageSourceShouldCache: false,
                kCGImageSourceShouldCacheImmediately: false
            ]
            image = CGImageSourceCreateImageAtIndex(source, frameIndex, options as CFDictionary)
        } else {
            let options: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceShouldCache: false,
                kCGImageSourceShouldCacheImmediately: false,
                kCGImageSourceThumbnailMaxPixelSize: max(meta.width, meta.height)
            ]
            image = CGImageSourceCreateThumbnailAtIndex(source, frameIndex, options as CFDictionary)
        }
        guard let image else {
            throw PreprocessingError.imageCouldNotBeOpened
        }
        if frameIndex > 0 {
            CGImageSourceRemoveCacheAtIndex(source, frameIndex - 1)
        }
        let rgba8 = try decodeCGImageToRGBA8(image)
        return FullResolutionFrame(width: image.width, height: image.height, rgba8: rgba8)
    }

    /// Decodes one CGImage to straight-alpha RGBA8 bytes. `vImageBuffer_InitWithCGImage`
    /// is tried first; on failure the premultiplied CGContext fallback is drawn and
    /// unpremultiplied. Shared by the full-resolution and thumbnail paths so the two
    /// can never diverge in alpha handling.
    fileprivate static func decodeCGImageToRGBA8(_ image: CGImage) throws -> Data {
        let width = image.width
        let height = image.height
        let (rowBytes, rowOverflow) = width.multipliedReportingOverflow(by: 4)
        let (byteCount, byteOverflow) = rowBytes.multipliedReportingOverflow(by: height)
        guard !rowOverflow, !byteOverflow, width > 0, height > 0, byteCount <= 400_000_000 else {
            throw PreprocessingError.imageDimensionsTooLarge
        }
        // Uninitialized allocation for large buffers: both the vImage path and the
        // CGContext fallback write every byte before returning (see decode below).
        // Falls back to zero-filled Data when malloc fails or the buffer is small.
        var rgba: Data
        if byteCount >= 65_536, let ptr = malloc(byteCount) {
            rgba = Data(bytesNoCopy: ptr, count: byteCount, deallocator: .free)
        } else {
            rgba = Data(count: byteCount)
        }
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let decoded = withExtendedLifetime(colorSpace) {
            rgba.withUnsafeMutableBytes { dstRaw -> Bool in
                guard let base = dstRaw.baseAddress else { return false }
                var dstBuffer = vImage_Buffer(
                    data: base,
                    height: vImagePixelCount(height),
                    width: vImagePixelCount(width),
                    rowBytes: rowBytes
                )
                var format = vImage_CGImageFormat(
                    bitsPerComponent: 8,
                    bitsPerPixel: 32,
                    colorSpace: Unmanaged.passUnretained(colorSpace),
                    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue | CGBitmapInfo.byteOrder32Big.rawValue),
                    version: 0,
                    decode: nil,
                    renderingIntent: .defaultIntent
                )
                if vImageBuffer_InitWithCGImage(
                    &dstBuffer,
                    &format,
                    nil,
                    image,
                    vImage_Flags(kvImageNoAllocate)
                ) == kvImageNoError {
                    return true
                }
                guard let context = CGContext(
                    data: base,
                    width: width,
                    height: height,
                    bitsPerComponent: 8,
                    bytesPerRow: rowBytes,
                    space: colorSpace,
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
                ) else {
                    return false
                }
                context.interpolationQuality = .none
                context.setBlendMode(.copy)
                context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
                return vImageUnpremultiplyData_RGBA8888(&dstBuffer, &dstBuffer, vImage_Flags(kvImageNoFlags)) == kvImageNoError
            }
        }
        guard decoded else {
            throw PreprocessingError.bitmapContextCouldNotBeCreated
        }
        return rgba
    }

    fileprivate static func prepareRGBA8(
        session: ImageSourceSession,
        frameIndex: Int,
        size: Int
    ) throws -> PreparedRGBA8Image {
        try prepareRGBA8(source: session.source, frameIndex: frameIndex,
                         meta: try session.cachedMetadata(frameIndex: frameIndex),
                         size: size)
    }

    fileprivate static func prepareRGBA8(
        source: CGImageSource,
        frameIndex: Int,
        meta: (width: Int, height: Int, orientation: Int),
        size: Int
    ) throws -> PreparedRGBA8Image {
        // Preserve the original CLI's downsample-at-decode benefit
        // only where it matters: a source whose long edge exceeds
        // 2x the model size is pre-downsampled by ImageIO (its
        // high-quality thumbnail path, as the original
        // `prepareRGBA8` did) to at most 2x the model size, then
        // finished through the one shared preparation
        // (`prepareModelInput`) so the file path and the in-memory
        // path feed the model identical pixels for identical
        // straight RGBA input. Sources at or below that bound
        // decode at full resolution, so their model input is
        // byte-identical to the direct path's.
        if max(meta.width, meta.height) > 2 * size {
            let options: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceShouldCache: false,
                kCGImageSourceShouldCacheImmediately: false,
                kCGImageSourceThumbnailMaxPixelSize: 2 * size
            ]
            guard let image = CGImageSourceCreateThumbnailAtIndex(
                source, frameIndex, options as CFDictionary) else {
                throw PreprocessingError.imageCouldNotBeOpened
            }
            if frameIndex > 0 {
                CGImageSourceRemoveCacheAtIndex(source, frameIndex - 1)
            }
            let rgba = try decodeCGImageToRGBA8(image)
            return try prepareModelInput(pixels: rgba, width: image.width, height: image.height, size: size)
        }
        let decoded = try decodeFullResolutionRGBA8(
            source: source, frameIndex: frameIndex, meta: meta)
        return try prepareModelInput(pixels: decoded.rgba8, width: decoded.width,
                                    height: decoded.height, size: size)
    }

    fileprivate static func prepare(
        session: ImageSourceSession,
        frameIndex: Int,
        size: Int
    ) throws -> PreparedImage {
        let preparedRGBA = try prepareRGBA8(session: session, frameIndex: frameIndex, size: size)
        let targetPixelCount = size * size

        let planar = [Float](unsafeUninitializedCapacity: targetPixelCount * 3) { buffer, initializedCount in
            guard let dst = buffer.baseAddress else {
                initializedCount = 0
                return
            }
            let rPlane = dst
            let gPlane = dst.advanced(by: targetPixelCount)
            let bPlane = dst.advanced(by: targetPixelCount * 2)
            preparedRGBA.rgba8.withUnsafeBytes { rawSrc in
                redLUT.withUnsafeBufferPointer { rTable in
                    greenLUT.withUnsafeBufferPointer { gTable in
                        blueLUT.withUnsafeBufferPointer { bTable in
                            guard let src = rawSrc.baseAddress?.assumingMemoryBound(to: UInt8.self),
                                  let rL = rTable.baseAddress,
                                  let gL = gTable.baseAddress,
                                  let bL = bTable.baseAddress else { return }
                            if size >= 256 {
                                // Row-parallel: each iteration writes disjoint rows of
                                // all three planes, so the result is bit-identical to
                                // the scalar loop (same LUT lookups, same order per pixel).
                                DispatchQueue.concurrentPerform(iterations: size) { y in
                                    let rowStart = y * size
                                    for x in 0..<size {
                                        let pixel = rowStart + x
                                        let base = pixel << 2
                                        rPlane[pixel] = rL[Int(src[base])]
                                        gPlane[pixel] = gL[Int(src[base &+ 1])]
                                        bPlane[pixel] = bL[Int(src[base &+ 2])]
                                    }
                                }
                            } else {
                                for pixel in 0..<targetPixelCount {
                                    let base = pixel << 2
                                    rPlane[pixel] = rL[Int(src[base])]
                                    gPlane[pixel] = gL[Int(src[base &+ 1])]
                                    bPlane[pixel] = bL[Int(src[base &+ 2])]
                                }
                            }
                        }
                    }
                }
            }
            initializedCount = targetPixelCount * 3
        }

        return PreparedImage(size: size, chwFloat32: planar)
    }
}
