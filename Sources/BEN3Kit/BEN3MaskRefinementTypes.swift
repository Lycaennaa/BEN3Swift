import Foundation

/// What a brush stroke does to the mask.
/// Erase pushes alpha toward 0; restore pulls alpha back up
/// toward the original source's alpha. Neither runs inference.
public enum BEN3BrushMode: Sendable, Equatable {
    case erase
    case restore
}

/// Brush shape for one stroke.
///
/// `radius` is normalized: a fraction of the frame's *shorter*
/// side, so the brush is round on non-square frames. `hardness`
/// is 0...1: 1 is a hard disc of radius `radius`, 0 falls off
/// linearly from the stroke centre to radius `radius`, values
/// in between keep a flat core out to `hardness * radius` and
/// feather linearly to zero at `radius`.
public struct BEN3BrushSettings: Sendable, Equatable {
    public var mode: BEN3BrushMode
    public var radius: Double
    public var hardness: Double

    public init(mode: BEN3BrushMode = .erase, radius: Double = 0.04, hardness: Double = 0.75) {
        self.mode = mode
        self.radius = radius
        self.hardness = hardness
    }

    public static var erase: BEN3BrushSettings { BEN3BrushSettings(mode: .erase) }
    public static var restore: BEN3BrushSettings { BEN3BrushSettings(mode: .restore) }
}

/// One continuous brush gesture: a polyline of normalized
/// points (top-left origin, `y` down, in the source frame's
/// pixel space, before any model-space resize) plus the brush
/// settings in effect for the whole gesture. A single point is
/// a tap. The host owns gestures and cropping; this type only
/// describes where the brush went.
public struct BEN3BrushStroke: Sendable, Equatable {
    public var points: [BEN3GuidedPoint]
    public var settings: BEN3BrushSettings

    public init(points: [BEN3GuidedPoint], settings: BEN3BrushSettings = .erase) {
        self.points = points
        self.settings = settings
    }

    public func validate() throws {
        guard !points.isEmpty else { throw BEN3MaskRefinementError.emptyStroke }
        guard points.count <= BEN3MaskRefinementError.maxStrokePoints else {
            throw BEN3MaskRefinementError.strokeTooManyPoints(points.count)
        }
        for point in points {
            guard point.x.isFinite, point.y.isFinite,
                  (0...1).contains(point.x), (0...1).contains(point.y)
            else { throw BEN3MaskRefinementError.pointOutOfRange(point) }
        }
        try BEN3MaskRefinementError.validateSettings(settings)
    }
}

/// Opt-in short-range propagation of one committed stroke to
/// neighbouring frames, in both directions. Propagation only
/// ever shifts the stroke by a single locally-matched offset
/// (constant-velocity assumption): the first neighbour in each
/// direction must match the anchor patch well, and every
/// further frame must match at that same offset or the chain
/// stops. It never touches pixels a manual stroke already
/// edited, and propagated strokes are applied at reduced
/// strength so they cannot fully override a manual decision.
public struct BEN3MaskPropagationOptions: Sendable, Equatable {
    public var enabled: Bool
    /// Maximum number of frames to walk in *each* direction.
    public var maxFrames: Int
    /// Integer pixel search window around the anchor, ±.
    public var searchRadiusPixels: Int
    /// Mean per-channel absolute RGBA difference (0...255)
    /// more permissive; the default rejects scene cuts.
    public var maxMeanDifference: Double

    public init(enabled: Bool = false, maxFrames: Int = 3,
                searchRadiusPixels: Int = 24, maxMeanDifference: Double = 24) {
        self.enabled = enabled
        self.maxFrames = maxFrames
        self.searchRadiusPixels = searchRadiusPixels
        self.maxMeanDifference = maxMeanDifference
    }

    public func validate() throws {
        guard (0...16).contains(maxFrames) else {
            throw BEN3MaskRefinementError.invalidPropagation("maxFrames \(maxFrames) outside 0...16")
        }
        guard (1...64).contains(searchRadiusPixels) else {
            throw BEN3MaskRefinementError.invalidPropagation("searchRadiusPixels \(searchRadiusPixels) outside 1...64")
        }
        guard maxMeanDifference.isFinite, (0...255).contains(maxMeanDifference) else {
            throw BEN3MaskRefinementError.invalidPropagation("maxMeanDifference \(maxMeanDifference) outside 0...255")
        }
    }
}

public enum BEN3MaskRefinementError: Error, CustomStringConvertible, Equatable {
    case emptySources
    case mismatchedInitialFrames(expected: Int, actual: Int)
    case initialFrameMismatch(Int)
    case frameIndexOutOfRange(Int)
    case emptyStroke
    case strokeTooManyPoints(Int)
    case pointOutOfRange(BEN3GuidedPoint)
    case invalidSettings(String)
    case invalidPropagation(String)
    case invalidFrameRange(ClosedRange<Int>)

    static let maxStrokePoints = 2048

    static func validateSettings(_ settings: BEN3BrushSettings) throws {
        guard settings.radius.isFinite, settings.radius > 0, settings.radius <= 0.5 else {
            throw BEN3MaskRefinementError.invalidSettings("radius \(settings.radius) outside (0, 0.5]")
        }
        guard settings.hardness.isFinite, (0...1).contains(settings.hardness) else {
            throw BEN3MaskRefinementError.invalidSettings("hardness \(settings.hardness) outside 0...1")
        }
    }

    public var description: String {
        switch self {
        case .emptySources: return "mask refinement requires at least one source frame"
        case .mismatchedInitialFrames(let expected, let actual):
            return "expected \(expected) initial cutout frames, got \(actual)"
        case .initialFrameMismatch(let index):
            return "initial cutout frame \(index) does not match its source frame in size, bytes, or duration"
        case .frameIndexOutOfRange(let index): return "frame index \(index) out of range"
        case .emptyStroke: return "brush stroke has no points"
        case .strokeTooManyPoints(let count): return "brush stroke has \(count) points, maximum is \(Self.maxStrokePoints)"
        case .pointOutOfRange(let p): return "brush point (\(p.x), \(p.y)) outside 0...1"
        case .invalidSettings(let message): return "invalid brush settings: \(message)"
        case .invalidPropagation(let message): return "invalid propagation options: \(message)"
        case .invalidFrameRange(let range): return "frame range \(range) outside available frames"
        }
    }
}
