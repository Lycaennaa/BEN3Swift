enum BEN3Half {
    typealias Storage = UInt16

    static let byteCount = MemoryLayout<Storage>.size

    /// Encodes binary32 as binary16, using the native conversion where the target supports it.
    static func encodedBits(of value: Float) -> Storage {
#if arch(arm64)
        return Swift.Float16(value).bitPattern
#else
        return softwareEncodedBits(of: value)
#endif
    }

    /// Portable IEEE 754 conversion with round-to-nearest, ties-to-even.
    static func softwareEncodedBits(of value: Float) -> Storage {
        let bits = value.bitPattern
        let sign = Storage((bits >> 16) & 0x8000)
        let exponent = Int((bits >> 23) & 0xff)
        let mantissa = bits & 0x7f_ffff

        if exponent == 0xff {
            guard mantissa != 0 else { return sign | 0x7c00 }
            return sign | 0x7e00
        }

        let halfExponent = exponent - 112
        if halfExponent >= 31 { return sign | 0x7c00 }
        if halfExponent <= 0 {
            guard halfExponent >= -10 else { return sign }
            let significand = mantissa | 0x0080_0000
            let roundedMantissa = roundedRightShift(significand, by: 14 - halfExponent)
            return sign | Storage(roundedMantissa)
        }

        var roundedMantissa = mantissa >> 13
        let discardedBits = mantissa & 0x1fff
        if discardedBits > 0x1000
            || (discardedBits == 0x1000 && (roundedMantissa & 1) == 1) {
            roundedMantissa += 1
        }

        let roundedExponent = halfExponent + (roundedMantissa == 0x400 ? 1 : 0)
        guard roundedExponent < 31 else { return sign | 0x7c00 }
        if roundedMantissa == 0x400 { roundedMantissa = 0 }
        return sign | (Storage(roundedExponent) << 10) | Storage(roundedMantissa)
    }

    private static func roundedRightShift(_ value: UInt32, by shift: Int) -> UInt32 {
        let truncated = value >> shift
        let remainder = value & ((UInt32(1) << shift) - 1)
        let halfway = UInt32(1) << (shift - 1)
        let roundUp = remainder > halfway || (remainder == halfway && (truncated & 1) == 1)
        return truncated + (roundUp ? 1 : 0)
    }
}
