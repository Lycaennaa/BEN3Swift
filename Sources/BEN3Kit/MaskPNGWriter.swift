import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

public struct MaskPNGWriter {
    public enum WriterError: Error, CustomStringConvertible {
        case invalidMaskDimensions
        case couldNotCreateImage
        case couldNotCreateDestination
        case couldNotWriteImage

        public var description: String {
            switch self {
            case .invalidMaskDimensions:
                return "Mask values do not match the requested image dimensions."
            case .couldNotCreateImage:
                return "Could not create a grayscale image from the selected mask."
            case .couldNotCreateDestination:
                return "Could not create the PNG output file."
            case .couldNotWriteImage:
                return "ImageIO could not finish writing the PNG output."
            }
        }
    }

    public static func write(maskBytes: Data, size: Int, to url: URL) throws {
        try write(maskBytes: maskBytes, width: size, height: size, to: url)
    }

    public static func write(maskBytes: Data, width: Int, height: Int, to url: URL) throws {
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, width > 0, height > 0, maskBytes.count == pixelCount else {
            throw WriterError.invalidMaskDimensions
        }
        guard let provider = CGDataProvider(data: maskBytes as CFData),
              let image = CGImage(
                width: width,
                height: height,
                bitsPerComponent: 8,
                bitsPerPixel: 8,
                bytesPerRow: width,
                space: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent
              ) else {
            throw WriterError.couldNotCreateImage
        }
        let outputURL = url.standardizedFileURL
        guard let destination = CGImageDestinationCreateWithURL(
            outputURL as CFURL,
            UTType.png.identifier as CFString,
            1,
            nil
        ) else {
            throw WriterError.couldNotCreateDestination
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw WriterError.couldNotWriteImage
        }
    }
}
