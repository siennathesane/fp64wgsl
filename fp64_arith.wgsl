// Software IEEE-754 binary64 arithmetic operations.
// 
// Normalize, add, sub, mul, div, sqrt and basic unary helpers.

// Normalization
// ---------------------------------------------------------------------------

const FP64_MANTISSA_MASK: u64 = u64(0x1fffffu, 0xffffffffu);

fn leading_zero_count_u64(v: u64) -> u32 {
    if v.x != 0u {
        return countLeadingZeros(v.x);
    }
    return 32u + countLeadingZeros(v.y);
}

fn round_to_nearest_even(mantissa: u64, remainder: u64, half_ulp: u64) -> u64 {
    var result = mantissa;
    let round_up = u64_gt(remainder, half_ulp) ||
                   (u64_eq(remainder, half_ulp) && (result.y & 1u) == 1u);
    if round_up {
        result = u64_add(result, u64_from_u32(1u));
    }
    return result;
}

// General normalization from a 128-bit integer.
// `value` represents the unrounded result scaled by 2^ref_bit, i.e. the real
// value is value * 2^(exponent - 52 - ref_bit).
fn fp64_normalize_u128(sign: u32, exponent: i32, value: u128, ref_bit: u32) -> Fp64 {
    if u128_is_zero(value) {
        return fp64_zero();
    }

    let L = u128_leading_bit(value);
    var e = exponent + i32(L) - i32(ref_bit) - 52;

    // Overflow to infinity.
    if e > FP64_EXPONENT_MAX {
        return fp64_inf(sign);
    }

    // Underflow into the denormal range.
    if e < FP64_EXPONENT_MIN {
        let total_shift = u32(i32(ref_bit) + FP64_EXPONENT_MIN - exponent);
        if total_shift >= 128u {
            return Fp64(0u, 0u, 0, sign & 1u);
        }

        let mantissa = u128_shr(value, total_shift);
        var m = u64_and(u128_low_u64(mantissa), FP64_MANTISSA_MASK);

        if total_shift <= 64u {
            let remainder = u128_low_bits_u64(value, total_shift);
            let half_ulp = u64_shl_u32(u64_from_u32(1u), total_shift - 1u);
            m = round_to_nearest_even(m, remainder, half_ulp);
        }

        // If rounding pushed the mantissa to 2^52 it becomes a normal number.
        if m.x == FP64_MANTISSA_IMPLICIT && m.y == 0u {
            return Fp64(m.x, m.y, FP64_EXPONENT_MIN, sign & 1u);
        }
        return Fp64(m.x, m.y, FP64_EXPONENT_MIN, sign & 1u);
    }

    if L >= 52u {
        let shift = L - 52u;
        let shifted = u128_shr(value, shift);
        var m = u64_and(u128_low_u64(shifted), FP64_MANTISSA_MASK);

        if shift > 0u {
            let remainder = u128_low_bits_u64(value, shift);
            let half_ulp = u64_shl_u32(u64_from_u32(1u), shift - 1u);
            m = round_to_nearest_even(m, remainder, half_ulp);
        }

        if m.x == (FP64_MANTISSA_IMPLICIT << 1u) && m.y == 0u {
            m = u64(FP64_MANTISSA_IMPLICIT, 0u);
            if e + 1 > FP64_EXPONENT_MAX {
                return fp64_inf(sign);
            }
            return Fp64(m.x, m.y, e + 1, sign & 1u);
        }

        return Fp64(m.x, m.y, e, sign & 1u);
    }

    // L < 52: shift left to place the implicit bit at position 52. No bits are
    // discarded, so rounding is not required.
    let shift = 52u - L;
    let shifted = u128_shl(value, shift);
    let m = u64_and(u128_low_u64(shifted), FP64_MANTISSA_MASK);
    return Fp64(m.x, m.y, e, sign & 1u);
}

// General normalization from a 192-bit integer.
// `value` represents the unrounded result scaled by 2^ref_bit, i.e. the real
// value is value * 2^(exponent - 52 - ref_bit).
fn fp64_normalize_u192(sign: u32, exponent: i32, value: u192, ref_bit: u32) -> Fp64 {
    if u192_is_zero(value) {
        return fp64_zero();
    }

    let L = u192_leading_bit(value);
    var e = exponent + i32(L) - i32(ref_bit) - 52;

    // Overflow to infinity.
    if e > FP64_EXPONENT_MAX {
        return fp64_inf(sign);
    }

    // Underflow into the denormal range.
    if e < FP64_EXPONENT_MIN {
        let total_shift = u32(i32(ref_bit) + FP64_EXPONENT_MIN - exponent);
        if total_shift >= 192u {
            return Fp64(0u, 0u, 0, sign & 1u);
        }

        let mantissa = u192_shr(value, total_shift);
        var m = u64_and(u192_low_u64(mantissa), FP64_MANTISSA_MASK);

        if total_shift <= 64u {
            let remainder = u192_low_bits_u64(value, total_shift);
            let half_ulp = u64_shl_u32(u64_from_u32(1u), total_shift - 1u);
            m = round_to_nearest_even(m, remainder, half_ulp);
        }

        // If rounding pushed the mantissa to 2^52 it becomes a normal number.
        if m.x == FP64_MANTISSA_IMPLICIT && m.y == 0u {
            return Fp64(m.x, m.y, FP64_EXPONENT_MIN, sign & 1u);
        }
        return Fp64(m.x, m.y, FP64_EXPONENT_MIN, sign & 1u);
    }

    if L >= 52u {
        let shift = L - 52u;
        let shifted = u192_shr(value, shift);
        var m = u64_and(u192_low_u64(shifted), FP64_MANTISSA_MASK);

        if shift > 0u {
            if shift >= 64u {
                // The half-ulp bit does not fit in a u64; decide rounding from
                // the discarded bits of the full u192 value.
                let half_bit = shift - 1u;
                if u192_test_bit(value, half_bit) {
                    let lower_bits_zero = u192_low_bits_are_zero(value, half_bit);
                    let round_up = !lower_bits_zero || (m.y & 1u) == 1u;
                    if round_up {
                        m = u64_add(m, u64_from_u32(1u));
                    }
                }
            } else {
                let remainder = u192_low_bits_u64(value, shift);
                let half_ulp = u64_shl_u32(u64_from_u32(1u), shift - 1u);
                m = round_to_nearest_even(m, remainder, half_ulp);
            }
        }

        if m.x == (FP64_MANTISSA_IMPLICIT << 1u) && m.y == 0u {
            m = u64(FP64_MANTISSA_IMPLICIT, 0u);
            if e + 1 > FP64_EXPONENT_MAX {
                return fp64_inf(sign);
            }
            return Fp64(m.x, m.y, e + 1, sign & 1u);
        }

        return Fp64(m.x, m.y, e, sign & 1u);
    }

    // L < 52: shift left to place the implicit bit at position 52. No bits are
    // discarded, so rounding is not required.
    let shift = 52u - L;
    let shifted = u192_shl_u32(value, shift);
    let m = u64_and(u192_low_u64(shifted), FP64_MANTISSA_MASK);
    return Fp64(m.x, m.y, e, sign & 1u);
}

// General normalization from a 256-bit integer.
// `value` represents the unrounded result scaled by 2^ref_bit.
fn fp64_normalize_u256(sign: u32, exponent: i32, value: u256, ref_bit: u32) -> Fp64 {
    if u256_is_zero(value) {
        return fp64_zero();
    }

    let L = u256_leading_bit(value);
    var e = exponent + i32(L) - i32(ref_bit) - 52;

    // Overflow to infinity.
    if e > FP64_EXPONENT_MAX {
        return fp64_inf(sign);
    }

    // Underflow into the denormal range.
    if e < FP64_EXPONENT_MIN {
        let total_shift = u32(i32(ref_bit) + FP64_EXPONENT_MIN - exponent);
        if total_shift >= 256u {
            return Fp64(0u, 0u, 0, sign & 1u);
        }

        let mantissa = u256_shr(value, total_shift);
        var m = u64_and(u256_low_u64(mantissa), FP64_MANTISSA_MASK);

        if total_shift <= 64u {
            let remainder = u256_low_bits_u64(value, total_shift);
            let half_ulp = u64_shl_u32(u64_from_u32(1u), total_shift - 1u);
            m = round_to_nearest_even(m, remainder, half_ulp);
        }

        if m.x == FP64_MANTISSA_IMPLICIT && m.y == 0u {
            return Fp64(m.x, m.y, FP64_EXPONENT_MIN, sign & 1u);
        }
        return Fp64(m.x, m.y, FP64_EXPONENT_MIN, sign & 1u);
    }

    if L >= 52u {
        let shift = L - 52u;
        let shifted = u256_shr(value, shift);
        var m = u64_and(u256_low_u64(shifted), FP64_MANTISSA_MASK);

        if shift > 0u {
            if shift >= 64u {
                let half_bit = shift - 1u;
                if u256_test_bit(value, half_bit) {
                    let lower_bits_zero = u256_low_bits_are_zero(value, half_bit);
                    let round_up = !lower_bits_zero || (m.y & 1u) == 1u;
                    if round_up {
                        m = u64_add(m, u64_from_u32(1u));
                    }
                }
            } else {
                let remainder = u256_low_bits_u64(value, shift);
                let half_ulp = u64_shl_u32(u64_from_u32(1u), shift - 1u);
                m = round_to_nearest_even(m, remainder, half_ulp);
            }
        }

        if m.x == (FP64_MANTISSA_IMPLICIT << 1u) && m.y == 0u {
            m = u64(FP64_MANTISSA_IMPLICIT, 0u);
            if e + 1 > FP64_EXPONENT_MAX {
                return fp64_inf(sign);
            }
            return Fp64(m.x, m.y, e + 1, sign & 1u);
        }

        return Fp64(m.x, m.y, e, sign & 1u);
    }

    let shift = 52u - L;
    let shifted = u256_shl_u32(value, shift);
    let m = u64_and(u256_low_u64(shifted), FP64_MANTISSA_MASK);
    return Fp64(m.x, m.y, e, sign & 1u);
}

// ---------------------------------------------------------------------------
// Basic unary operations
// ---------------------------------------------------------------------------

fn fp64_neg(a: Fp64) -> Fp64 {
    var out = a;
    out.sign ^= 1u;
    return out;
}

fn fp64_abs(a: Fp64) -> Fp64 {
    var out = a;
    out.sign = 0u;
    return out;
}

// ---------------------------------------------------------------------------
// Addition and subtraction
// ---------------------------------------------------------------------------

fn fp64_add(a: Fp64, b: Fp64) -> Fp64 {
    if fp64_is_nan(a) || fp64_is_nan(b) {
        return fp64_nan();
    }

    if fp64_is_inf(a) {
        if fp64_is_inf(b) && a.sign != b.sign {
            return fp64_nan();
        }
        return fp64_inf(a.sign);
    }
    if fp64_is_inf(b) {
        return fp64_inf(b.sign);
    }

    if fp64_is_zero(a) {
        if fp64_is_zero(b) {
            // +0 + -0 = +0; same sign keeps that sign.
            return Fp64(0u, 0u, 0, a.sign & b.sign);
        }
        return b;
    }
    if fp64_is_zero(b) {
        return a;
    }

    // Work with the operand that has the larger exponent as `av`.
    var av = a;
    var bv = b;
    if a.exponent < b.exponent {
        av = b;
        bv = a;
    }
    let exp_diff = u32(av.exponent - bv.exponent);

    let mx = fp64_mantissa(av);
    let my = fp64_mantissa(bv);

    // If the smaller operand is too small to affect the result, drop it.
    if exp_diff >= 128u {
        return av;
    }

    var large = u128_from_u64_shl(mx, FP64_REF_BIT_ADD);
    var small = u128_from_u64_shl(my, FP64_REF_BIT_ADD);
    if exp_diff > 0u {
        small = u128_shr(small, exp_diff);
    }

    if av.sign == bv.sign {
        let sum = u128_add(large, small);
        return fp64_normalize_u128(av.sign, av.exponent, sum, FP64_REF_BIT_ADD);
    }

    if u128_lt(large, small) {
        let diff = u128_sub(small, large);
        return fp64_normalize_u128(bv.sign, bv.exponent, diff, FP64_REF_BIT_ADD);
    }

    let diff = u128_sub(large, small);
    return fp64_normalize_u128(av.sign, av.exponent, diff, FP64_REF_BIT_ADD);
}

fn fp64_sub(a: Fp64, b: Fp64) -> Fp64 {
    return fp64_add(a, fp64_neg(b));
}

// ---------------------------------------------------------------------------
// Multiplication
// ---------------------------------------------------------------------------

fn fp64_mul(a: Fp64, b: Fp64) -> Fp64 {
    if fp64_is_nan(a) || fp64_is_nan(b) {
        return fp64_nan();
    }
    if fp64_is_inf(a) || fp64_is_inf(b) {
        if fp64_is_zero(a) || fp64_is_zero(b) {
            return fp64_nan();
        }
        return fp64_inf(a.sign ^ b.sign);
    }
    if fp64_is_zero(a) || fp64_is_zero(b) {
        return Fp64(0u, 0u, 0, a.sign ^ b.sign);
    }

    let sign = a.sign ^ b.sign;
    let mx = fp64_mantissa(a);
    let my = fp64_mantissa(b);

    let product = mul_u64_u64(mx, my);
    let exponent = a.exponent + b.exponent;

    return fp64_normalize_u128(sign, exponent, product, 52u);
}

// ---------------------------------------------------------------------------
// Division
// ---------------------------------------------------------------------------

fn fp64_div(a: Fp64, b: Fp64) -> Fp64 {
    if fp64_is_nan(a) || fp64_is_nan(b) {
        return fp64_nan();
    }
    if fp64_is_inf(a) && fp64_is_inf(b) {
        return fp64_nan();
    }
    if fp64_is_inf(a) {
        return fp64_inf(a.sign ^ b.sign);
    }
    if fp64_is_inf(b) {
        return Fp64(0u, 0u, 0, a.sign ^ b.sign);
    }
    if fp64_is_zero(b) {
        if fp64_is_zero(a) {
            return fp64_nan();
        }
        return fp64_inf(a.sign ^ b.sign);
    }
    if fp64_is_zero(a) {
        return Fp64(0u, 0u, 0, a.sign ^ b.sign);
    }

    let sign = a.sign ^ b.sign;
    let mx = fp64_mantissa(a);
    let my = fp64_mantissa(b);

    // Normal numbers already have bit 52 set. Subnormals do not, so shift them
    // left until the implicit bit is set and compensate the exponent.
    let mx_shift = leading_zero_count_u64(mx) - 11u;
    let my_shift = leading_zero_count_u64(my) - 11u;
    let mx_norm = u64_shl_u32(mx, mx_shift);
    let my_norm = u64_shl_u32(my, my_shift);

    // Compute q = floor(mx_norm * 2^57 / my_norm) using binary long division.
    // The dividend is aligned so that the first quotient bit (weight 2^57)
    // is decided by comparing mx_norm against my_norm.
    var remainder = u128_from_u64_shl(mx_norm, 64u);
    let divisor = my_norm;
    var quotient = u64(0u, 0u);

    for (var i = 0u; i < 58u; i = i + 1u) {
        quotient = u64_shl_u32(quotient, 1u);
        // Compare remainder (bits 64..127) with divisor.
        let remainder_hi = u64(remainder.x, remainder.y);
        if !u64_lt(remainder_hi, divisor) {
            remainder = u128_sub(remainder, u128_from_u64_shl(divisor, 64u));
            quotient = u64_add(quotient, u64_from_u32(1u));
        }
        remainder = u128_shl(remainder, 1u);
    }

    // The loop produced the floor quotient. Round to nearest even using the
    // true remainder of mx_norm * 2^57 divided by my_norm; the low bits of the
    // floor quotient alone are not a reliable rounding indicator.
    let dividend = u128_from_u64_shl(mx_norm, 57u);
    let q_times_divisor = mul_u64_u64(quotient, my_norm);
    let actual_remainder = u128_sub(dividend, q_times_divisor);

    let quotient_u128 = u128_from_u64(quotient);
    let L = u128_leading_bit(quotient_u128);
    let shift = L - 52u;
    var mantissa = u64_shr_u32(quotient, shift);

    let low_q = quotient.y & ((1u << shift) - 1u);
    let threshold = 1u << (shift - 1u);
    let lhs = u64_add(
        u128_low_u64(mul_u64_u64(u64(0u, low_q), my_norm)),
        u128_low_u64(actual_remainder)
    );
    let rhs = u128_low_u64(mul_u64_u64(u64(0u, threshold), my_norm));

    if u64_gt(lhs, rhs) || (u64_eq(lhs, rhs) && (mantissa.y & 1u) == 1u) {
        mantissa = u64_add(mantissa, u64_from_u32(1u));
    }

    var e = a.exponent - b.exponent - i32(mx_shift) + i32(my_shift) + i32(L) - 57;

    // Rounding may have overflowed the mantissa into the implicit bit.
    if mantissa.x == (FP64_MANTISSA_IMPLICIT << 1u) && mantissa.y == 0u {
        mantissa = u64(FP64_MANTISSA_IMPLICIT, 0u);
        e = e + 1;
    }

    // Overflow to infinity.
    if e > FP64_EXPONENT_MAX {
        return fp64_inf(sign);
    }

    // Underflow into the denormal range.
    if e < FP64_EXPONENT_MIN {
        let total_shift = u32(FP64_EXPONENT_MIN - e);
        if total_shift >= 64u {
            return Fp64(0u, 0u, 0, sign & 1u);
        }

        let shifted = u64_shr_u32(mantissa, total_shift);
        var m = u64_and(shifted, FP64_MANTISSA_MASK);

        if total_shift <= 32u {
            let remainder_den = u64(0u, mantissa.y & ((1u << total_shift) - 1u));
            let half_ulp = u64(0u, 1u << (total_shift - 1u));
            m = round_to_nearest_even(m, remainder_den, half_ulp);
        } else {
            let low_mask = (1u << (total_shift - 32u)) - 1u;
            let remainder_den = u64(mantissa.y & low_mask, mantissa.x);
            let half_ulp_hi = 1u << (total_shift - 32u - 1u);
            let half_ulp = u64(half_ulp_hi, 0u);
            m = round_to_nearest_even(m, remainder_den, half_ulp);
        }

        if m.x == FP64_MANTISSA_IMPLICIT && m.y == 0u {
            return Fp64(m.x, m.y, FP64_EXPONENT_MIN, sign & 1u);
        }
        return Fp64(m.x, m.y, FP64_EXPONENT_MIN, sign & 1u);
    }

    let m = u64_and(mantissa, FP64_MANTISSA_MASK);
    return Fp64(m.x, m.y, e, sign & 1u);
}

// ---------------------------------------------------------------------------
// Square root
// ---------------------------------------------------------------------------

fn fp64_sqrt(a: Fp64) -> Fp64 {
    if fp64_is_nan(a) {
        return fp64_nan();
    }
    if a.sign == 1u && !fp64_is_zero(a) {
        return fp64_nan();
    }
    if fp64_is_inf(a) {
        return fp64_inf(0u);
    }
    if fp64_is_zero(a) {
        return Fp64(0u, 0u, 0, a.sign);
    }

    let mx = fp64_mantissa(a);

    // Normal numbers already have bit 52 set. Subnormals do not, so shift them
    // left until the implicit bit is set and compensate the exponent.
    let mx_shift = leading_zero_count_u64(mx) - 11u;
    let mx_norm = u64_shl_u32(mx, mx_shift);
    let exponent = a.exponent - i32(mx_shift);

    var result_exponent: i32;
    var radicand_mantissa: u64;
    if (exponent & 1) == 0 {
        result_exponent = exponent / 2;
        radicand_mantissa = mx_norm;
    } else {
        result_exponent = (exponent - 1) / 2;
        radicand_mantissa = u64_shl_u32(mx_norm, 1u);
    }

    let radicand = u128_from_u64_shl(radicand_mantissa, 54u);
    let radicand_top = u128_leading_bit(radicand);
    var shift: i32;
    var remainder = u64(0u, 0u);
    var result = u64(0u, 0u);
    var loop_count: u32;
    // If the top bit is at an even position, the first group contains only that
    // single 1 bit. Otherwise the first group is a pair.
    if (radicand_top & 1u) == 0u {
        result = u64_from_u32(1u);
        shift = i32(radicand_top) - 2;
        loop_count = 53u;
    } else {
        shift = i32(radicand_top) - 1;
        loop_count = 54u;
    }

    for (var i = 0u; i < loop_count; i = i + 1u) {
        result = u64_shl_u32(result, 1u);
        remainder = u64_shl_u32(remainder, 2u);
        var next_two: u64;
        if shift >= 0 {
            next_two = u128_low_bits_u64(u128_shr(radicand, u32(shift)), 2u);
        } else if shift == -1 {
            next_two = u128_low_bits_u64(radicand, 1u);
        } else {
            next_two = u64(0u, 0u);
        }
        remainder = u64_add(remainder, next_two);
        shift -= 2;
        let d = u64_add(u64_shl_u32(result, 1u), u64_from_u32(1u));
        if !u64_lt(remainder, d) {
            remainder = u64_sub(remainder, d);
            result = u64_add(result, u64_from_u32(1u));
        }
    }

    // result is in [2^53, 2^54). The true sqrt is between result and result+1.
    let round_bit = result.y & 1u;
    var m = u64_shr_u32(result, 1u);
    let result_sq = mul_u64_u64(result, result);
    let is_exact = u128_eq(result_sq, radicand);
    let round_up = (round_bit == 1u) && (!is_exact || (m.y & 1u) == 1u);
    if round_up {
        m = u64_add(m, u64_from_u32(1u));
    }
    if m.x == (FP64_MANTISSA_IMPLICIT << 1u) && m.y == 0u {
        m = u64(FP64_MANTISSA_IMPLICIT, 0u);
        result_exponent += 1;
    }

    return Fp64(m.x, m.y, result_exponent, 0u);
}
