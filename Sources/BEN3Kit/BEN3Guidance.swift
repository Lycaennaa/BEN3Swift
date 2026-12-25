import Foundation

/// Optional, explicit foreground/background guidance for one job.
///
/// Coordinates are normalized: `x` and `y` in `0...1`, measured in
/// the *source frame's* pixel space (top-left origin, `y` down),
/// before any model-space resize. The model input is the source
/// stretched across the full 1024x1024 canvas, so a normalized
/// point maps to model-space pixel `(Int(x * 1024), Int(y * 1024))`
/// with no letterbox offset. Guidance never paints, crops, or
/// multiplies alpha: it only re-scores the three candidate heads
/// the model already produces, picking the head whose mask best
/// agrees with the supplied points (and, when given, a rough
/// region). With no guidance (the default) selection is exactly
/// the model's classifier choice, byte-for-byte.
public struct BEN3Guidance: Sendable, Equatable {
    /// Points that must be inside the subject.
    public var foregroundPoints: [BEN3GuidedPoint]
    /// Points that must be outside the subject.
    public var backgroundPoints: [BEN3GuidedPoint]
    /// Rough region of the subject (normalized rect, optional).
    /// Used as a soft prior only: it contributes a small bonus to
    /// a head whose mask mass concentrates inside the region.
    public var region: BEN3NormalizedRect?

    public init(foregroundPoints: [BEN3GuidedPoint] = [],
                backgroundPoints: [BEN3GuidedPoint] = [],
                region: BEN3NormalizedRect? = nil) {
        self.foregroundPoints = foregroundPoints
        self.backgroundPoints = backgroundPoints
        self.region = region
    }

    public var isEmpty: Bool {
        foregroundPoints.isEmpty && backgroundPoints.isEmpty && region == nil
    }

    public func validate() throws {
        for point in foregroundPoints + backgroundPoints {
            guard (0...1).contains(point.x), (0...1).contains(point.y) else {
                throw BEN3GuidanceError.pointOutOfRange(point)
            }
        }
        if let region {
            guard (0...1).contains(region.x), (0...1).contains(region.y),
                  (0...1).contains(region.width), (0...1).contains(region.height),
                  region.width > 0, region.height > 0,
                  region.x + region.width <= 1.0 + 1e-9,
                  region.y + region.height <= 1.0 + 1e-9
            else { throw BEN3GuidanceError.regionOutOfRange(region) }
        }
    }
}

public struct BEN3GuidedPoint: Sendable, Equatable {
    /// Normalized x in 0...1 (left to right).
    public var x: Double
    /// Normalized y in 0...1 (top to bottom).
    public var y: Double
    public init(x: Double, y: Double) { self.x = x; self.y = y }
}

/// Normalized axis-aligned rectangle, top-left origin.
public struct BEN3NormalizedRect: Sendable, Equatable {
    public var x: Double
    public var y: Double
    public var width: Double
    public var height: Double
    public init(x: Double, y: Double, width: Double, height: Double) {
        self.x = x; self.y = y; self.width = width; self.height = height
    }
}

public enum BEN3GuidanceError: Error, CustomStringConvertible, Equatable {
    case pointOutOfRange(BEN3GuidedPoint)
    case regionOutOfRange(BEN3NormalizedRect)
    case noCandidates
    case invalidMaskSize(Int)

    public var description: String {
        switch self {
        case .pointOutOfRange(let p): return "guidance point (\(p.x), \(p.y)) outside 0...1"
        case .regionOutOfRange(let r): return "guidance region (\(r.x), \(r.y), \(r.width)x\(r.height)) outside 0...1"
        case .noCandidates: return "guidance scoring requires at least one candidate mask"
        case .invalidMaskSize(let n): return "candidate mask has \(n) bytes, expected 1024x1024"
        }
    }
}

/// Pure scoring of candidate heads against guidance. Foreground
/// points reward mask > 128; background points reward mask <= 128.
/// The region contributes a small mass bonus (≤ 0.25 per head) so
/// points dominate. Ties keep the earliest head — i.e. the
/// classifier's choice is only overridden by clear evidence.
enum BEN3GuidanceScorer {
    static func selectHead(
        candidates: [Data],
        guidance: BEN3Guidance,
        fallback: Int
    ) throws -> Int {
        try guidance.validate()
        guard !candidates.isEmpty else { throw BEN3GuidanceError.noCandidates }
        guard guidance.foregroundPoints.count + guidance.backgroundPoints.count > 0
                || guidance.region != nil else { return fallback }
        let side = BEN3ModelSpec.inputSize
        // Seed from the classifier's pick so ties keep it: only a
        // strictly better score overrides, per the contract above.
        var best = fallback
        var bestScore: Double = -.infinity
        if candidates.indices.contains(fallback) {
            bestScore = try scoreCandidate(candidates[fallback], guidance: guidance, side: side)
        }
        for (head, candidate) in candidates.enumerated() {
            let score = try scoreCandidate(candidate, guidance: guidance, side: side)
            if score > bestScore {
                bestScore = score
                best = head
            }
        }
        return best
    }

    /// Guidance score for one candidate mask. Points dominate;
    /// the region bonus stays within ±0.25.
    private static func scoreCandidate(_ candidate: Data, guidance: BEN3Guidance, side: Int) throws -> Double {
        guard candidate.count == side * side else {
            throw BEN3GuidanceError.invalidMaskSize(candidate.count)
        }
        var score = 0.0
        for point in guidance.foregroundPoints {
            score += maskValue(candidate, x: point.x, y: point.y, side: side) > 128 ? 1 : -1
        }
        for point in guidance.backgroundPoints {
            score += maskValue(candidate, x: point.x, y: point.y, side: side) <= 128 ? 1 : -1
        }
        if let region = guidance.region {
            score += regionMassBonus(candidate, region: region, side: side)
        }
        return score
    }

    private static func maskValue(_ mask: Data, x: Double, y: Double, side: Int) -> UInt8 {
        let px = min(side - 1, max(0, Int(x * Double(side))))
        let py = min(side - 1, max(0, Int(y * Double(side))))
        return mask[py * side + px]
    }

    /// Fraction of the mask's mass inside the region, scaled to
    /// [-0.25, 0.25] so it can break near-ties but never override
    /// a point vote.
    static func regionMassBonus(_ mask: Data, region: BEN3NormalizedRect, side: Int) -> Double {
        let x0 = Int(region.x * Double(side)), x1 = min(side, max(x0 + 1, Int((region.x + region.width) * Double(side))))
        let y0 = Int(region.y * Double(side)), y1 = min(side, max(y0 + 1, Int((region.y + region.height) * Double(side))))
        // Integer accumulators: the sums are exact regardless of loop
        // order, so the Double conversion at the end is bit-identical
        // to accumulating `Double(v)` in row-major order (every partial
        // sum stays far below 2^53, so no rounding ever occurs).
        var inside: UInt64 = 0
        var total: UInt64 = 0
        mask.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for y in 0..<side {
                let row = y * side
                for x in 0..<side { total &+= UInt64(ptr[row + x]) }
            }
            for y in y0..<y1 {
                let row = y * side
                for x in x0..<x1 { inside &+= UInt64(ptr[row + x]) }
            }
        }
        guard total > 0 else { return 0 }
        return (Double(inside) / Double(total) - 0.5) * 0.5
    }
}
