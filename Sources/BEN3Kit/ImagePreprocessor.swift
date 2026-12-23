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
            self.frameDelays = (0..<frameCount).map { frameIndex in
                let properties = CGImageSourceCopyPropertiesAtIndex(source, frameIndex, nil) as? [CFString: Any]
                let gifProps = properties?[kCGImagePropertyGIFDictionary] as? [CFString: Any]
                let pngProps = properties?[kCGImagePropertyPNGDictionary] as? [CFString: Any]
                let delay = gifProps?[kCGImagePropertyGIFUnclampedDelayTime] as? Double
                    ?? gifProps?[kCGImagePropertyGIFDelayTime] as? Double
                    ?? pngProps?[kCGImagePropertyAPNGUnclampedDelayTime] as? Double
                    ?? pngProps?[kCGImagePropertyAPNGDelayTime] as? Double
                    ?? 0.1
                return min(max(delay, 0.02), 10.0)
            }
        }

        public func prepare(frameIndex: Int = 0, size: Int = BEN3ModelSpec.inputSize) throws -> PreparedImage {
            try autoreleasepool {
                try ImagePreprocessor.prepare(source: source, frameCount: frameDelays.count, frameIndex: frameIndex, size: size)
            }
        }

        public func prepareRGBA8(frameIndex: Int = 0, size: Int = BEN3ModelSpec.inputSize) throws -> PreparedRGBA8Image {
            try autoreleasepool {
                try ImagePreprocessor.prepareRGBA8(source: source, frameCount: frameDelays.count, frameIndex: frameIndex, size: size)
            }
        }

        /// Returns the EXIF-oriented pixel dimensions of the specified frame without decoding pixels.
        public func originalDimensions(frameIndex: Int = 0) throws -> (width: Int, height: Int) {
            let meta = try ImagePreprocessor.orientedMetadata(source: source, frameCount: frameDelays.count, frameIndex: frameIndex)
            return (meta.width, meta.height)
        }

        /// Decodes the full native oriented RGBA8 pixels of a frame (no inference size cap) for compositing.
        public func decodeFullResolutionRGBA8(frameIndex: Int = 0) throws -> FullResolutionFrame {
            try autoreleasepool {
                try ImagePreprocessor.decodeFullResolutionRGBA8(source: source, frameCount: frameDelays.count, frameIndex: frameIndex)
            }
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

    fileprivate static func orientedMetadata(
        source: CGImageSource,
        frameCount: Int,
        frameIndex: Int
    ) throws -> (width: Int, height: Int, orientation: Int) {
        guard frameIndex >= 0, frameIndex < frameCount else {
            throw PreprocessingError.frameIndexOutOfRange(frameIndex)
        }
        let properties = CGImageSourceCopyPropertiesAtIndex(source, frameIndex, nil) as? [CFString: Any]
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
            return (height, width, orientation)
        }
        return (width, height, orientation)
    }


    fileprivate static func decodeFullResolutionRGBA8(
        source: CGImageSource,
        frameCount: Int,
        frameIndex: Int
    ) throws -> FullResolutionFrame {
        let meta = try orientedMetadata(source: source, frameCount: frameCount, frameIndex: frameIndex)
        let image: CGImage?
        if meta.orientation == 1 {
            // Decode full frames directly when no EXIF rotation is needed so straight-alpha PNG/APNG/GIF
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
        let width = image.width
        let height = image.height
        let (rowBytes, rowOverflow) = width.multipliedReportingOverflow(by: 4)
        let (byteCount, byteOverflow) = rowBytes.multipliedReportingOverflow(by: height)
        guard !rowOverflow, !byteOverflow, width > 0, height > 0, byteCount <= 400_000_000 else {
            throw PreprocessingError.imageDimensionsTooLarge
        }
        var rgba = Data(count: byteCount)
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
        return FullResolutionFrame(width: width, height: height, rgba8: rgba)
    }

    fileprivate static func prepareRGBA8(
        source: CGImageSource,
        frameCount: Int,
        frameIndex: Int,
        size: Int
    ) throws -> PreparedRGBA8Image {
        let meta = try orientedMetadata(source: source, frameCount: frameCount, frameIndex: frameIndex)
        let width = meta.width
        let height = meta.height
        guard size > 0, size <= 4096 else {
            throw PreprocessingError.imageDimensionsTooLarge
        }

        let thumbnailOptions: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCache: false,
            kCGImageSourceShouldCacheImmediately: false,
            kCGImageSourceThumbnailMaxPixelSize: min(max(width, height), size * 2)
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(
            source,
            frameIndex,
            thumbnailOptions as CFDictionary
        ) else {
            throw PreprocessingError.imageCouldNotBeOpened
        }
        if frameIndex > 0 {
            CGImageSourceRemoveCacheAtIndex(source, frameIndex - 1)
        }

        let sourceWidth = image.width
        let sourceHeight = image.height
        let (rowBytes, rowOverflow) = sourceWidth.multipliedReportingOverflow(by: 4)
        let (sourceByteCount, sourceOverflow) = rowBytes.multipliedReportingOverflow(by: sourceHeight)
        guard !rowOverflow, !sourceOverflow, sourceByteCount > 0 else {
            throw PreprocessingError.imageDimensionsTooLarge
        }
        let (targetRowBytes, targetRowOverflow) = size.multipliedReportingOverflow(by: 4)
        let (targetByteCount, targetByteOverflow) = targetRowBytes.multipliedReportingOverflow(by: size)
        guard !targetRowOverflow, !targetByteOverflow else {
            throw PreprocessingError.imageDimensionsTooLarge
        }

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue

        if sourceWidth == size && sourceHeight == size {
            var rgba = Data(count: targetByteCount)
            let ok = rgba.withUnsafeMutableBytes { dst -> Bool in
                guard let base = dst.baseAddress,
                      let context = CGContext(
                        data: base,
                        width: size,
                        height: size,
                        bitsPerComponent: 8,
                        bytesPerRow: targetRowBytes,
                        space: colorSpace,
                        bitmapInfo: bitmapInfo
                      ) else {
                    return false
                }
                context.interpolationQuality = .high
                context.draw(image, in: CGRect(x: 0, y: 0, width: size, height: size))
                return true
            }
            guard ok else { throw PreprocessingError.bitmapContextCouldNotBeCreated }
            return PreparedRGBA8Image(size: size, rgba8: rgba)
        }

        // Allocate the temporary decode bitmap via mmap/munmap so 100% of its pages (up to 16 MiB)
        // return to the OS immediately after vImageScale_ARGB8888 instead of lingering in malloc caches.
        let rawSrc = mmap(nil, sourceByteCount, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0)
        guard rawSrc != MAP_FAILED, let srcBase = rawSrc else {
            throw PreprocessingError.bitmapContextCouldNotBeCreated
        }
        defer { munmap(srcBase, sourceByteCount) }

        guard let context = CGContext(
            data: srcBase,
            width: sourceWidth,
            height: sourceHeight,
            bitsPerComponent: 8,
            bytesPerRow: rowBytes,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            throw PreprocessingError.bitmapContextCouldNotBeCreated
        }
        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: sourceWidth, height: sourceHeight))

        var rgba = Data(count: targetByteCount)
        let resizeError: vImage_Error = rgba.withUnsafeMutableBytes { dstBuf in
            guard let dstBase = dstBuf.baseAddress else { return kvImageMemoryAllocationError }
            var src = vImage_Buffer(
                data: srcBase,
                height: vImagePixelCount(sourceHeight),
                width: vImagePixelCount(sourceWidth),
                rowBytes: rowBytes
            )
            var dst = vImage_Buffer(
                data: dstBase,
                height: vImagePixelCount(size),
                width: vImagePixelCount(size),
                rowBytes: targetRowBytes
            )
            return vImageScale_ARGB8888(&src, &dst, nil, vImage_Flags(kvImageHighQualityResampling))
        }
        guard resizeError == kvImageNoError else {
            throw PreprocessingError.resizeFailed(resizeError)
        }
        return PreparedRGBA8Image(size: size, rgba8: rgba)
    }

    fileprivate static func prepare(
        source: CGImageSource,
        frameCount: Int,
        frameIndex: Int,
        size: Int
    ) throws -> PreparedImage {
        let preparedRGBA = try prepareRGBA8(source: source, frameCount: frameCount, frameIndex: frameIndex, size: size)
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
            initializedCount = targetPixelCount * 3
        }

        return PreparedImage(size: size, chwFloat32: planar)
    }
}
