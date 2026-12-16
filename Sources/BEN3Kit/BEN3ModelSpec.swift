import Foundation

public struct BEN3ModelSpec {
    public static let inputSize = 1024
    public static let patchSize = 16
    public static let hiddenSize = 768
    public static let intermediateSize = 3072
    public static let layerCount = 12
    public static let headCount = 12
    public static let headSize = hiddenSize / headCount
    public static let registerTokenCount = 4
    public static let selectedFeatureLayers = [2, 5, 8, 11]
    public static let candidateMaskCount = 3
    public static let imageMean: [Float] = [0.485, 0.456, 0.406]
    public static let imageStandardDeviation: [Float] = [0.229, 0.224, 0.225]

    public static var patchGridSize: Int {
        inputSize / patchSize
    }

    public static var imageTokenCount: Int {
        patchGridSize * patchGridSize
    }

    public static var sequenceTokenCount: Int {
        imageTokenCount + registerTokenCount + 1
    }
}
