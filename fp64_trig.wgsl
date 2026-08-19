// Software IEEE-754 binary64 trigonometric and inverse trigonometric
// functions.
// 
// The implementation follows argument reduction and minimax
// polynomial kernels.

// Mathematical constants, exact to the last bit of the stored Fp64 value.
// ---------------------------------------------------------------------------

const FP64_PI: Fp64 = Fp64(0x001921fbu, 0x54442d18u, 1, 0u);
const FP64_PI_2: Fp64 = Fp64(0x001921fbu, 0x54442d18u, 0, 0u);
const FP64_PI_4: Fp64 = Fp64(0x001921fbu, 0x54442d18u, -1, 0u);
const FP64_TWO_OVER_PI: Fp64 = Fp64(0x00145f30u, 0x6dc9c883u, -1, 0u);

// Double-double representation of pi/2 (hi is the nearest f64, lo is the
// remainder). Used by Cody-Waite reduction to produce a double-double residual.
const FP64_PI_2_HI: Fp64 = Fp64(0x001921fbu, 0x54442d18u, 0, 0u);
const FP64_PI_2_LO: Fp64 = Fp64(0x0011a626u, 0x33145c07u, -54, 0u);

// pi/2 scaled by 2^127 and rounded to the nearest 128-bit integer. Used by
// Payne-Hanek reduction to reconstruct the residual with a single 192-bit
// integer product, avoiding the intermediate rounding of a 64-bit fraction.
const FP64_PI_OVER_2_FIXED: u128 = vec4(
    0xc90fdaa2u, 0x2168c234u,
    0xc4c6628bu, 0x80dc1cd1u
);

// Split pi/2 constants for Cody-Waite argument reduction.
const FP64_PIO2_1: Fp64 = Fp64(0x001921fbu, 0x54400000u, 0, 0u);
const FP64_PIO2_1T: Fp64 = Fp64(0x0010b461u, 0x1a626331u, -34, 0u);
const FP64_PIO2_2: Fp64 = Fp64(0x0010b461u, 0x1a600000u, -34, 0u);
const FP64_PIO2_2T: Fp64 = Fp64(0x0013198au, 0x2e037073u, -69, 0u);
const FP64_PIO2_3: Fp64 = Fp64(0x0013198au, 0x2e000000u, -69, 0u);
const FP64_PIO2_3T: Fp64 = Fp64(0x001b839au, 0x252049c1u, -104, 0u);

// atan constants.
const FP64_ATAN_HI_0: Fp64 = Fp64(0x001dac67u, 0x0561bb4fu, -2, 0u);
const FP64_ATAN_HI_1: Fp64 = Fp64(0x001921fbu, 0x54442d18u, -1, 0u);
const FP64_ATAN_HI_2: Fp64 = Fp64(0x001f730bu, 0xd281f69bu, -1, 0u);
const FP64_ATAN_HI_3: Fp64 = Fp64(0x001921fbu, 0x54442d18u, 0, 0u);
const FP64_ATAN_LO_0: Fp64 = Fp64(0x001a2b7fu, 0x222f65e2u, -56, 0u);
const FP64_ATAN_LO_1: Fp64 = Fp64(0x0011a626u, 0x33145c07u, -55, 0u);
const FP64_ATAN_LO_2: Fp64 = Fp64(0x00100788u, 0x7af0cbbdu, -56, 0u);
const FP64_ATAN_LO_3: Fp64 = Fp64(0x0011a626u, 0x33145c07u, -54, 0u);

// asin coefficients for |x| < 0.5 (minimax rational p/q).
// Coefficients include the implicit leading bit in the mantissa high word.
const FP64_ASIN_PS0: Fp64 = Fp64(0x00155555u, 0x55555555u, -3, 0u);
const FP64_ASIN_PS1: Fp64 = Fp64(0x0014d612u, 0x03eb6f7du, -2, 1u);
const FP64_ASIN_PS2: Fp64 = Fp64(0x0019c155u, 0x0e884455u, -3, 0u);
const FP64_ASIN_PS3: Fp64 = Fp64(0x00148228u, 0xb5688f3bu, -5, 1u);
const FP64_ASIN_PS4: Fp64 = Fp64(0x0019efe0u, 0x7501b288u, -11, 0u);
const FP64_ASIN_PS5: Fp64 = Fp64(0x00123de1u, 0x0dfdf709u, -15, 0u);
const FP64_ASIN_QS1: Fp64 = Fp64(0x00133a27u, 0x1c8a2d4bu, 1, 1u);
const FP64_ASIN_QS2: Fp64 = Fp64(0x00102ae5u, 0x9c598ac8u, 1, 0u);
const FP64_ASIN_QS3: Fp64 = Fp64(0x0016066cu, 0x1b8d0159u, -1, 1u);
const FP64_ASIN_QS4: Fp64 = Fp64(0x0013b8c5u, 0xb12e9282u, -4, 0u);

// Thresholds.
const FP64_ASIN_SMALL: Fp64 = Fp64(0x00100000u, 0x00000000u, -26, 0u); // 2^-26
const FP64_ASIN_THRESH: Fp64 = Fp64(0x001f3333u, 0x33333333u, -1, 0u); // 0.975
const FP64_REDUCTION_TINY: Fp64 = Fp64(0x00100000u, 0x00000000u, -27, 0u); // 2^-27
const FP64_REDUCTION_VERY_TINY: Fp64 = Fp64(0x00100000u, 0x00000000u, -60, 0u); // 2^-60

// sin polynomial coefficients on [-pi/4, pi/4].
const FP64_S1: Fp64 = Fp64(0x00155555u, 0x55555549u, -3, 1u);
const FP64_S2: Fp64 = Fp64(0x00111111u, 0x1110f8a6u, -7, 0u);
const FP64_S3: Fp64 = Fp64(0x001a01a0u, 0x19c161d5u, -13, 1u);
const FP64_S4: Fp64 = Fp64(0x00171de3u, 0x57b1fe7du, -19, 0u);
const FP64_S5: Fp64 = Fp64(0x001ae5e6u, 0x8a2b9cebu, -26, 1u);
const FP64_S6: Fp64 = Fp64(0x0015d93au, 0x5acfd57cu, -33, 0u);

// cos polynomial coefficients on [-pi/4, pi/4].
const FP64_C1: Fp64 = Fp64(0x00155555u, 0x5555554cu, -5, 0u);
const FP64_C2: Fp64 = Fp64(0x0016c16cu, 0x16c15177u, -10, 1u);
const FP64_C3: Fp64 = Fp64(0x001a01a0u, 0x19cb1590u, -16, 0u);
const FP64_C4: Fp64 = Fp64(0x00127e4fu, 0x809c52adu, -22, 1u);
const FP64_C5: Fp64 = Fp64(0x0011ee9eu, 0xbdb4b1c4u, -29, 0u);
const FP64_C6: Fp64 = Fp64(0x0018fae9u, 0xbe8838d4u, -37, 1u);

// atan polynomial coefficients on [-7/16, 7/16].
const FP64_AT_0: Fp64 = Fp64(0x00155555u, 0x5555550du, -2, 0u);
const FP64_AT_1: Fp64 = Fp64(0x00199999u, 0x9998ebc4u, -3, 1u);
const FP64_AT_2: Fp64 = Fp64(0x00124924u, 0x920083ffu, -3, 0u);
const FP64_AT_3: Fp64 = Fp64(0x001c71c6u, 0xfe231671u, -4, 1u);
const FP64_AT_4: Fp64 = Fp64(0x001745cdu, 0xc54c206eu, -4, 0u);
const FP64_AT_5: Fp64 = Fp64(0x0013b0f2u, 0xaf749a6du, -4, 1u);
const FP64_AT_6: Fp64 = Fp64(0x00110d66u, 0xa0d03d51u, -4, 0u);
const FP64_AT_7: Fp64 = Fp64(0x001dde2du, 0x52defd9au, -5, 1u);
const FP64_AT_8: Fp64 = Fp64(0x00197b4bu, 0x24760debu, -5, 0u);
const FP64_AT_9: Fp64 = Fp64(0x0012b444u, 0x2c6a6c2fu, -5, 1u);
const FP64_AT_10: Fp64 = Fp64(0x0010ad3au, 0xe322da11u, -6, 0u);

// tan coefficients on [-pi/4, pi/4].
const FP64_T0: Fp64 = Fp64(0x00155555u, 0x55555563u, -2, 0u);
const FP64_T1: Fp64 = Fp64(0x00111111u, 0x1110fe7au, -3, 0u);
const FP64_T2: Fp64 = Fp64(0x001ba1bau, 0x1bb341feu, -5, 0u);
const FP64_T3: Fp64 = Fp64(0x001664f4u, 0x8406d637u, -6, 0u);
const FP64_T4: Fp64 = Fp64(0x001226e3u, 0xe96e8493u, -7, 0u);
const FP64_T5: Fp64 = Fp64(0x001d6d22u, 0xc9560328u, -9, 0u);
const FP64_T6: Fp64 = Fp64(0x0017dbc8u, 0xfee08315u, -10, 0u);
const FP64_T7: Fp64 = Fp64(0x001344d8u, 0xf2f26501u, -11, 0u);
const FP64_T8: Fp64 = Fp64(0x001026f7u, 0x1a8d1068u, -12, 0u);
const FP64_T9: Fp64 = Fp64(0x00147e88u, 0xa03792a6u, -14, 0u);
const FP64_T10: Fp64 = Fp64(0x0012b80fu, 0x32f0a7e9u, -14, 0u);
const FP64_T11: Fp64 = Fp64(0x001375cbu, 0xdb605373u, -16, 1u);
const FP64_T12: Fp64 = Fp64(0x001b2a70u, 0x74bf7ad4u, -16, 0u);
const FP64_TAN_ONE: Fp64 = Fp64(0x00100000u, 0x00000000u, 0, 0u);
const FP64_TAN_PIO4: Fp64 = Fp64(0x001921fbu, 0x54442d18u, -1, 0u);
const FP64_TAN_PIO4LO: Fp64 = Fp64(0x0011a626u, 0x33145c07u, -55, 0u);
const FP64_TAN_THRESH: Fp64 = Fp64(0x00159428u, 0x00000000u, -1, 0u);
const FP64_TAN_RECIP_THRESH: Fp64 = Fp64(0x00180000u, 0x00000000u, -1, 0u); // 0.75

// 2/pi in 24-bit chunks stored in u32 elements, starting at the first bit
// after the binary point. 60 chunks (1440 bits) covers arguments up to the
// largest finite f64 exponent.
const TWO_OVER_PI: array<u32, 60> = array<u32, 60>(
    0xa2f983u, 0x6e4e44u, 0x1529fcu, 0x2757d1u, 0xf534ddu, 0xc0db62u,
    0x95993cu, 0x439041u, 0xfe5163u, 0xabdebbu, 0xc561b7u, 0x246e3au,
    0x424dd2u, 0xe00649u, 0x2eea09u, 0xd1921cu, 0xfe1debu, 0x1cb129u,
    0xa73ee8u, 0x8235f5u, 0x2ebb44u, 0x84e99cu, 0x7026b4u, 0x5f7e41u,
    0x3991d6u, 0x398353u, 0x39f49cu, 0x845f8bu, 0xbdf928u, 0x3b1ff8u,
    0x97ffdeu, 0x05980fu, 0xef2f11u, 0x8b5a0au, 0x6d1f6du, 0x367ecfu,
    0x27cb09u, 0xb74f46u, 0x3f669eu, 0x5fea2du, 0x7527bau, 0xc7ebe5u,
    0xf17b3du, 0x0739f7u, 0x8a5292u, 0xea6bfbu, 0x5fb11fu, 0x8d5d08u,
    0x560330u, 0x46fc7bu, 0x6babf0u, 0xcfbc20u, 0x9af436u, 0x1da9e3u,
    0x91615eu, 0xe61b08u, 0x659985u, 0x5f14a0u, 0x68408du, 0xffd880u
);

// Argument-reduction result for sin/cos/tan: |x| = n*pi/2 + y, |y| <= pi/4.
// The reduced value is represented as a double-double y + y_tail so the
// trigonometric kernels can apply tail corrections.
struct Fp64RemPio2 {
    y: Fp64,
    y_tail: Fp64,
    n: u32,
}

// Cody-Waite reduction for moderate arguments.
// Accurate to ~1 ulp for |x| < 2^22 * pi/2.
fn fp64_rem_pio2_cody_waite(x: Fp64) -> Fp64RemPio2 {
    let n = fp64_round_to_i32(fp64_mul(x, FP64_TWO_OVER_PI));
    let n_fp = fp64_from_i32(n);

    // First reduction step: r = x - n*pio2_1, w = n*pio2_1t.
    // This is accurate to about 85 bits.
    let r = fp64_sub(x, fp64_mul(n_fp, FP64_PIO2_1));
    var w = fp64_mul(n_fp, FP64_PIO2_1T);

    var y = fp64_sub(r, w);
    var y_tail = fp64_sub(fp64_sub(r, y), w);

    // If the residual is tiny the first step lost too much precision.
    // Refine with pio2_2/pio2_2t (about 125 bits) and, if still tiny,
    // with pio2_3/pio2_3t.
    if fp64_lt(fp64_abs(y), FP64_REDUCTION_TINY) {
        let t = r;
        let w2 = fp64_mul(n_fp, FP64_PIO2_2);
        let r2 = fp64_sub(t, w2);
        let w2t_correction = fp64_sub(fp64_sub(t, r2), w2);
        w = fp64_sub(fp64_mul(n_fp, FP64_PIO2_2T), w2t_correction);
        y = fp64_sub(r2, w);
        y_tail = fp64_sub(fp64_sub(r2, y), w);

        if fp64_lt(fp64_abs(y), FP64_REDUCTION_VERY_TINY) {
            let t2 = r2;
            let w3 = fp64_mul(n_fp, FP64_PIO2_3);
            let r3 = fp64_sub(t2, w3);
            let w3t_correction = fp64_sub(fp64_sub(t2, r3), w3);
            w = fp64_sub(fp64_mul(n_fp, FP64_PIO2_3T), w3t_correction);
            y = fp64_sub(r3, w);
            y_tail = fp64_sub(fp64_sub(r3, y), w);
        }
    }

    return Fp64RemPio2(y, y_tail, u32(n) & 7u);
}

// Convert a normal Fp64 back to fixed point scaled by 2^255.
// The caller must ensure y is not subnormal; for the trig reduction path the
// reduced argument is always normal when non-zero.
fn fp64_to_u256_fixed(y: Fp64) -> u256 {
    if fp64_is_zero(y) {
        return u256_zero();
    }
    let m = fp64_mantissa(y);
    let shift = u32(y.exponent + 203);
    return u256_shl_u32(u256_from_u128_u128(u128_from_u64(m), u128_zero()), shift);
}

// Reconstruct the reduced argument y = frac * pi/2 from a signed 128-bit
// fixed-point fraction. frac_sign selects the sign and frac_mag is the
// magnitude, so the exact value is (frac_sign ? -frac_mag : frac_mag) * 2^-128
// * pi/2. The multiplication is performed with a 256-bit integer product
// against a 128-bit fixed-point pi/2, producing both a correctly-rounded y
// and a double-double tail y_tail so the trig kernels keep 1-ulp accuracy.
fn fp64_frac_times_pi_over_2(frac_sign: u32, frac_mag: u128) -> Fp64RemPio2 {
    // T = frac_mag * pi/2_fixed, scaled by 2^255.
    let T = mul_u128_u128(frac_mag, FP64_PI_OVER_2_FIXED);

    // Round the full 256-bit product directly to Fp64.
    let y = fp64_normalize_u256(frac_sign, 52, T, 255u);

    // Reconstruct the exact fixed-point value K = y * 2^255 and form the
    // signed residual (frac_sign ? K - T : T - K). The residual is at most
    // half an ulp of T, so it fits comfortably in 256 bits.
    let K = fp64_to_u256_fixed(y);
    var residual: u256;
    var residual_sign: u32;
    if frac_sign == 0u {
        if u256_lt(T, K) {
            residual = u256_sub(K, T);
            residual_sign = 1u;
        } else {
            residual = u256_sub(T, K);
            residual_sign = 0u;
        }
    } else {
        if u256_lt(K, T) {
            residual = u256_sub(T, K);
            residual_sign = 1u;
        } else {
            residual = u256_sub(K, T);
            residual_sign = 0u;
        }
    }

    let y_tail = fp64_normalize_u256(residual_sign, 52, residual, 255u);
    return Fp64RemPio2(y, y_tail, 0u);
}

// Payne-Hanek reduction for very large arguments.
// Returns (y, n mod 8) such that |x| = n*pi/2 + y with |y| <= pi/4.
// 
// The accumulator uses fixed-point scale 2^128. This keeps enough guard bits
// that the right-shifted low-order terms of the 2/pi product are not lost to
// truncation, which is what causes 1-ulp failures for moderately large inputs
// when scale 2^64 is used.
fn fp64_rem_pio2_payne_hanek(x: Fp64) -> Fp64RemPio2 {
    let abs_x = fp64_abs(x);

    // Normalize subnormals so M is in [2^52, 2^53).
    var E = abs_x.exponent;
    var M = fp64_mantissa(abs_x);
    if E == FP64_EXPONENT_MIN && M.x < FP64_MANTISSA_IMPLICIT {
        let shift = leading_zero_count_u64(M) - 11u;
        M = u64_shl_u32(M, shift);
        E = E - i32(shift);
    }

    var acc = u192_zero();
    for (var i = 0u; i < 60u; i = i + 1u) {
        // Scale 2^128: shift = E + 128 - 76 - 24*i = E + 52 - 24*i.
        let k = E + 52 - i32(i) * 24;
        if k < -192 || k >= 192 {
            continue;
        }
        let term = mul_u64_u64(M, u64(0u, TWO_OVER_PI[i]));
        // Place the 128-bit product at bits 0..127 of a u192, then shift.
        let term_low = u128_low_u64(term);
        let term_high = u128_from_u64(u128_high_u64(term));
        let term_u192 = u192_from_u128_u64(term_high, term_low);
        var shifted: u192;
        if k >= 0 {
            shifted = u192_shl_u32(term_u192, u32(k));
        } else {
            shifted = u192_shr(term_u192, u32(-k));
        }
        acc = u192_add(acc, shifted);
    }

    // frac is the low 128 bits of the accumulator; n mod 8 is bits 128..130.
    let frac_mag_u128 = u128(acc[3], acc[2], acc[1], acc[0]);
    let n_mod8 = acc[4] & 0x7u;
    let half = u128(0x80000000u, 0u, 0u, 0u);

    var frac_mag: u128;
    var frac_sign: u32;
    var n_out: u32;
    if u128_lt(frac_mag_u128, half) {
        frac_mag = frac_mag_u128;
        frac_sign = 0u;
        n_out = n_mod8;
    } else {
        frac_mag = u128_sub(u128(0u, 0u, 0u, 0u), frac_mag_u128);
        frac_sign = 1u;
        n_out = (n_mod8 + 1u) & 0x7u;
    }

    // y = (frac_sign ? -frac_mag : frac_mag) * 2^-128 * pi/2.
    // Reconstruct with a 256-bit integer product so y is correctly rounded.
    let r = fp64_frac_times_pi_over_2(frac_sign, frac_mag);
    return Fp64RemPio2(r.y, r.y_tail, n_out);
}

// Argument reduction for sin/cos/tan.
// Works on |x|; the caller applies the sign of x to the final result.
// Returns (y, n mod 8) such that |x| = n*pi/2 + y, |y| <= pi/4.
fn fp64_rem_pio2(x: Fp64) -> Fp64RemPio2 {
    let abs_x = fp64_abs(x);

    // Small arguments need no reduction.
    if fp64_lt(abs_x, FP64_PI_4) {
        return Fp64RemPio2(abs_x, FP64_ZERO, 0u);
    }

    // Cody-Waite is faster for moderate arguments. Once the quotient
    // n = round(x*2/pi) grows large enough that Cody-Waite's double-double
    // tail can no longer keep tan within 1 ulp, switch to Payne-Hanek.
    if abs_x.exponent < 14 {
        return fp64_rem_pio2_cody_waite(abs_x);
    }

    // Payne-Hanek for the remaining very large arguments.
    return fp64_rem_pio2_payne_hanek(abs_x);
}

const FP64_ONE: Fp64 = Fp64(0x00100000u, 0x00000000u, 0, 0u);
const FP64_ZERO: Fp64 = Fp64(0x00000000u, 0x00000000u, 0, 0u);
const FP64_HALF: Fp64 = Fp64(0x00100000u, 0x00000000u, -1, 0u);
const FP64_TWO: Fp64 = Fp64(0x00100000u, 0x00000000u, 1, 0u);
const FP64_THREE_HALVES: Fp64 = Fp64(0x00180000u, 0x00000000u, 0, 0u);
const FP64_0_3: Fp64 = Fp64(0x00133333u, 0x33333333u, -2, 0u);

const FP64_ATAN_CUTOFF_0: Fp64 = Fp64(0x001c0000u, 0x00000000u, -2, 0u); // 7/16
const FP64_ATAN_CUTOFF_1: Fp64 = Fp64(0x00160000u, 0x00000000u, -1, 0u); // 11/16
const FP64_ATAN_CUTOFF_2: Fp64 = Fp64(0x00130000u, 0x00000000u, 0, 0u);  // 19/16
const FP64_ATAN_CUTOFF_3: Fp64 = Fp64(0x00138000u, 0x00000000u, 1, 0u);  // 39/16

const FP64_3PI_4: Fp64 = Fp64(0x0012d97cu, 0x7f3321d2u, 1, 0u);

// Sin kernel on [-pi/4, pi/4]. The reduced argument is x + y_tail, where
// y_tail is the tail of the argument reduction (zero when no reduction was needed).
fn fp64_sin_kernel(x: Fp64, y_tail: Fp64) -> Fp64 {
    let z = fp64_mul(x, x);
    let w = fp64_mul(z, z);

    // r = S2 + z*(S3 + z*S4) + z*w*(S5 + z*S6)
    let term1 = fp64_add(FP64_S2, fp64_mul(z, fp64_add(FP64_S3, fp64_mul(z, FP64_S4))));
    let term2 = fp64_mul(fp64_mul(z, w), fp64_add(FP64_S5, fp64_mul(z, FP64_S6)));
    let r = fp64_add(term1, term2);

    let v = fp64_mul(z, x);
    let s1_part = fp64_add(FP64_S1, fp64_mul(z, r));

    if fp64_is_zero(y_tail) {
        // No tail: sin(x) ~ x + v*(S1 + z*r).
        return fp64_add(x, fp64_mul(v, s1_part));
    } else {
        // Correct for the argument-reduction tail:
        // sin(x+y) = x - ((z*(0.5*y - v*r) - y) - v*S1)
        let half_y = fp64_mul(FP64_HALF, y_tail);
        let v_r = fp64_mul(v, r);
        let bracket = fp64_sub(
            fp64_sub(fp64_mul(z, fp64_sub(half_y, v_r)), y_tail),
            fp64_mul(v, FP64_S1)
        );
        return fp64_sub(x, bracket);
    }
}

// Cos kernel on [-pi/4, pi/4]. The reduced argument is x + y_tail.
fn fp64_cos_kernel(x: Fp64, y_tail: Fp64) -> Fp64 {
    let z = fp64_mul(x, x);
    let z2 = fp64_mul(z, z);

    // r = z*(C1 + z*(C2 + z*C3)) + z2*z2*(C4 + z*(C5 + z*C6))
    let term1 = fp64_mul(z, fp64_add(FP64_C1, fp64_mul(z, fp64_add(FP64_C2, fp64_mul(z, FP64_C3)))));
    let term2 = fp64_mul(fp64_mul(z2, z2), fp64_add(FP64_C4, fp64_mul(z, fp64_add(FP64_C5, fp64_mul(z, FP64_C6)))));
    let r = fp64_add(term1, term2);

    let hz = fp64_mul(FP64_HALF, z);
    let w = fp64_sub(FP64_ONE, hz);

    // cos(x+y) ~ w + (((one-w)-hz) + (z*r - x*y))
    let one_minus_w = fp64_sub(FP64_ONE, w);
    let one_minus_w_minus_hz = fp64_sub(one_minus_w, hz);
    let zr_minus_xy = fp64_sub(fp64_mul(z, r), fp64_mul(x, y_tail));
    let correction = fp64_add(one_minus_w_minus_hz, zr_minus_xy);
    return fp64_add(w, correction);
}

// Tan kernel on [-pi/4, pi/4].
// The reduced argument is x + y_tail, and iy selects between tan(x+y)
// (iy = 1) and -1/tan(x+y) (iy = -1).
// 
// This is a . It uses an odd
// minimax polynomial of degree 27 on [0, 0.67434] and a pi/4 reflection
// for larger |x|, plus an accurate reciprocal for the cotangent branch.
fn fp64_tan_kernel(x: Fp64, y_tail: Fp64, iy: i32) -> Fp64 {
    var xv = x;
    var yv = y_tail;
    var neg = false;
    if xv.sign == 1u {
        xv = fp64_neg(xv);
        yv = fp64_neg(yv);
        neg = true;
    }

    // Apply the pi/4 reflection for arguments close to pi/4. After this,
    // (xv, yv) is the reflected argument and the polynomial approximates
    // tan(reflected_argument).
    var near_pi4 = false;
    if !fp64_lt(xv, FP64_TAN_THRESH) {
        near_pi4 = true;
        let z1 = fp64_sub(FP64_TAN_PIO4, xv);
        let w1 = fp64_sub(FP64_TAN_PIO4LO, yv);
        xv = fp64_add(z1, w1);
        yv = FP64_ZERO;
    }

    let z = fp64_mul(xv, xv);
    let w = fp64_mul(z, z);

    // r = T1 + w*(T3 + w*(T5 + w*(T7 + w*(T9 + w*T11))))
    let r = fp64_add(
        FP64_T1,
        fp64_mul(
            w,
            fp64_add(
                FP64_T3,
                fp64_mul(
                    w,
                    fp64_add(
                        FP64_T5,
                        fp64_mul(
                            w,
                            fp64_add(
                                FP64_T7,
                                fp64_mul(w, fp64_add(FP64_T9, fp64_mul(w, FP64_T11)))
                            )
                        )
                    )
                )
            )
        )
    );

    // v = z*(T2 + w*(T4 + w*(T6 + w*(T8 + w*(T10 + w*T12)))))
    let vpoly = fp64_mul(
        z,
        fp64_add(
            FP64_T2,
            fp64_mul(
                w,
                fp64_add(
                    FP64_T4,
                    fp64_mul(
                        w,
                        fp64_add(
                            FP64_T6,
                            fp64_mul(
                                w,
                                fp64_add(
                                    FP64_T8,
                                    fp64_mul(w, fp64_add(FP64_T10, fp64_mul(w, FP64_T12)))
                                )
                            )
                        )
                    )
                )
            )
        )
    );

    let s = fp64_mul(z, xv);
    var r_corr = fp64_add(yv, fp64_mul(z, fp64_add(fp64_mul(s, fp64_add(r, vpoly)), yv)));
    r_corr = fp64_add(r_corr, fp64_mul(FP64_T0, s));
    let w_val = fp64_add(xv, r_corr);

    var result: Fp64;
    if near_pi4 {
        // For the reflection near pi/4, v is iy: +1 for tan and -1 for
        // -1/tan. The identity gives tan(pi/4 - y) = (1 - tan(y)) /
        // (1 + tan(y)) and -1/tan(pi/4 - y) = (1 + tan(y)) / (1 - tan(y)).
        var v: Fp64;
        if iy == 1 {
            v = FP64_TAN_ONE;
        } else {
            v = fp64_neg(FP64_TAN_ONE);
        }
        let wv = fp64_add(w_val, v);
        let wwv = fp64_div(fp64_mul(w_val, w_val), wv);
        let inner = fp64_sub(wwv, r_corr);
        let term = fp64_sub(xv, inner);
        result = fp64_sub(v, fp64_mul(FP64_TWO, term));
    } else if iy == 1 {
        result = w_val;
    } else {
        // Cotangent branch: -1/tan(xv+yv). The polynomial estimate w_val and
        // the sin/cos ratio -c/s are each within a few ulp of the true
        // cotangent, but neither is uniformly correctly rounded. For small
        // |w_val| accurate reciprocal is best; for larger |w_val| the
        // ratio is more robust against a slightly rounded w_val.
        let s = fp64_sin_kernel(xv, yv);
        let c = fp64_cos_kernel(xv, yv);

        if fp64_lt(fp64_abs(w_val), FP64_TAN_RECIP_THRESH) {
            // Accurate reciprocal from . Split w_val and the
            // approximate reciprocal into a coarse head (low mantissa word
            // cleared) and a small tail, then add a first-order correction.
            let z = Fp64(w_val.mantissa_hi, 0u, w_val.exponent, w_val.sign);
            let v = fp64_sub(r_corr, fp64_sub(z, xv));
            let a = fp64_neg(fp64_div(FP64_ONE, w_val));
            let t = Fp64(a.mantissa_hi, 0u, a.exponent, a.sign);
            let one_plus_t_z = fp64_add(FP64_ONE, fp64_mul(t, z));
            let correction = fp64_add(one_plus_t_z, fp64_mul(t, v));
            result = fp64_add(t, fp64_mul(a, correction));
        } else {
            result = fp64_neg(fp64_div(c, s));
        }
    }

    if neg {
        result = fp64_neg(result);
    }
    return result;
}

fn fp64_sin(x: Fp64) -> Fp64 {
    if fp64_is_nan(x) || fp64_is_inf(x) {
        return fp64_nan();
    }
    if fp64_is_zero(x) {
        return x;
    }
    let sign = x.sign;
    let r = fp64_rem_pio2(fp64_abs(x));
    let y = r.y;
    let y_tail = r.y_tail;
    let n = r.n;
    var s: Fp64;
    if (n & 1u) == 1u {
        s = fp64_cos_kernel(y, y_tail);
    } else {
        s = fp64_sin_kernel(y, y_tail);
    }
    if (n & 2u) != 0u {
        s = fp64_neg(s);
    }
    if sign == 1u {
        s = fp64_neg(s);
    }
    return s;
}

fn fp64_cos(x: Fp64) -> Fp64 {
    if fp64_is_nan(x) || fp64_is_inf(x) {
        return fp64_nan();
    }
    if fp64_is_zero(x) {
        return FP64_ONE;
    }
    let r = fp64_rem_pio2(fp64_abs(x));
    let y = r.y;
    let y_tail = r.y_tail;
    let n = r.n;
    var c: Fp64;
    if (n & 1u) == 1u {
        c = fp64_sin_kernel(y, y_tail);
    } else {
        c = fp64_cos_kernel(y, y_tail);
    }
    if ((n + 1u) & 2u) != 0u {
        c = fp64_neg(c);
    }
    return c;
}

fn fp64_tan(x: Fp64) -> Fp64 {
    if fp64_is_nan(x) || fp64_is_inf(x) {
        return fp64_nan();
    }
    if fp64_is_zero(x) {
        return x;
    }
    // Reduce |x|, then compute tan(|x|) from the reduced argument and quadrant.
    // The final sign is applied once because tan is odd.
    let r = fp64_rem_pio2(fp64_abs(x));
    let y = r.y;
    let y_tail = r.y_tail;
    let n = r.n & 3u;
    var result: Fp64;
    if (n & 1u) == 1u {
        result = fp64_tan_kernel(y, y_tail, -1);
    } else {
        result = fp64_tan_kernel(y, y_tail, 1);
    }
    if x.sign == 1u {
        result = fp64_neg(result);
    }
    return result;
}

fn fp64_atan(x: Fp64) -> Fp64 {
    if fp64_is_nan(x) {
        return fp64_nan();
    }
    if fp64_is_inf(x) {
        if x.sign == 0u {
            return FP64_PI_2;
        }
        return fp64_neg(FP64_PI_2);
    }
    if fp64_is_zero(x) {
        return x;
    }

    let ax = fp64_abs(x);
    let sign = x.sign;

    // Very large arguments are rounded to +/- pi/2.
    if ax.exponent >= 66 {
        if sign == 0u {
            return FP64_PI_2;
        }
        return fp64_neg(FP64_PI_2);
    }

    var id: i32 = -1;
    var z_arg = ax;

    if fp64_lt(ax, FP64_ATAN_CUTOFF_0) {
        id = -1;
    } else if fp64_lt(ax, FP64_ATAN_CUTOFF_2) {
        if fp64_lt(ax, FP64_ATAN_CUTOFF_1) {
            id = 0;
            let two_ax = fp64_add(ax, ax);
            z_arg = fp64_div(fp64_sub(two_ax, FP64_ONE), fp64_add(FP64_TWO, ax));
        } else {
            id = 1;
            z_arg = fp64_div(fp64_sub(ax, FP64_ONE), fp64_add(ax, FP64_ONE));
        }
    } else if fp64_lt(ax, FP64_ATAN_CUTOFF_3) {
        id = 2;
        let one_point_five_ax = fp64_mul(FP64_THREE_HALVES, ax);
        z_arg = fp64_div(fp64_sub(ax, FP64_THREE_HALVES), fp64_add(FP64_ONE, one_point_five_ax));
    } else {
        id = 3;
        z_arg = fp64_neg(fp64_div(FP64_ONE, ax));
    }

    let z = fp64_mul(z_arg, z_arg);
    let w = fp64_mul(z, z);

    var t1 = FP64_AT_10;
    t1 = fp64_add(FP64_AT_8, fp64_mul(w, t1));
    t1 = fp64_add(FP64_AT_6, fp64_mul(w, t1));
    t1 = fp64_add(FP64_AT_4, fp64_mul(w, t1));
    t1 = fp64_add(FP64_AT_2, fp64_mul(w, t1));
    let s1 = fp64_mul(z, fp64_add(FP64_AT_0, fp64_mul(w, t1)));

    var t2 = FP64_AT_9;
    t2 = fp64_add(FP64_AT_7, fp64_mul(w, t2));
    t2 = fp64_add(FP64_AT_5, fp64_mul(w, t2));
    t2 = fp64_add(FP64_AT_3, fp64_mul(w, t2));
    let s2 = fp64_mul(w, fp64_add(FP64_AT_1, fp64_mul(w, t2)));

    let ss = fp64_add(s1, s2);

    var result: Fp64;
    if id == -1 {
        result = fp64_sub(z_arg, fp64_mul(z_arg, ss));
    } else {
        var hi: Fp64;
        var lo: Fp64;
        if id == 0 {
            hi = FP64_ATAN_HI_0;
            lo = FP64_ATAN_LO_0;
        } else if id == 1 {
            hi = FP64_ATAN_HI_1;
            lo = FP64_ATAN_LO_1;
        } else if id == 2 {
            hi = FP64_ATAN_HI_2;
            lo = FP64_ATAN_LO_2;
        } else {
            hi = FP64_ATAN_HI_3;
            lo = FP64_ATAN_LO_3;
        }
        let temp = fp64_sub(fp64_sub(fp64_mul(z_arg, ss), lo), z_arg);
        result = fp64_sub(hi, temp);
    }

    if sign == 1u {
        result = fp64_neg(result);
    }
    return result;
}

fn fp64_atan2(y: Fp64, x: Fp64) -> Fp64 {
    if fp64_is_nan(y) || fp64_is_nan(x) {
        return fp64_nan();
    }
    let y_sign = y.sign;
    let x_sign = x.sign;

    if fp64_is_inf(y) {
        if fp64_is_inf(x) {
            if x_sign == 0u {
                if y_sign == 0u {
                    return FP64_PI_4;
                }
                return fp64_neg(FP64_PI_4);
            }
            if y_sign == 0u {
                return FP64_3PI_4;
            }
            return fp64_neg(FP64_3PI_4);
        }
        if y_sign == 0u {
            return FP64_PI_2;
        }
        return fp64_neg(FP64_PI_2);
    }

    if fp64_is_inf(x) {
        if x_sign == 0u {
            if fp64_is_zero(y) {
                return y;
            }
            return FP64_ZERO; // positive zero
        }
        if y_sign == 0u {
            return FP64_PI;
        }
        return fp64_neg(FP64_PI);
    }

    if fp64_is_zero(x) {
        if fp64_is_zero(y) {
            if x_sign == 0u {
                return y;
            }
            if y_sign == 0u {
                return FP64_PI;
            }
            return fp64_neg(FP64_PI);
        }
        if y_sign == 0u {
            return FP64_PI_2;
        }
        return fp64_neg(FP64_PI_2);
    }

    if fp64_is_zero(y) {
        if x_sign == 0u {
            return y;
        }
        if y_sign == 0u {
            return FP64_PI;
        }
        return fp64_neg(FP64_PI);
    }

    let ax = fp64_abs(x);
    let ay = fp64_abs(y);
    var result: Fp64;
    if fp64_lt(ax, ay) {
        let r = fp64_div(ax, ay);
        result = fp64_atan(r);
        result = fp64_sub(FP64_PI_2, result);
    } else {
        let r = fp64_div(ay, ax);
        result = fp64_atan(r);
    }

    if x_sign == 1u {
        result = fp64_sub(FP64_PI, result);
    }
    if y_sign == 1u {
        result = fp64_neg(result);
    }
    return result;
}

// asin rational correction R(z) = p/q on [0, 0.5].
// asin(x) = x + x*R(x^2) for |x| < 0.5.
fn fp64_asin_rational(z: Fp64) -> Fp64 {
    var p = FP64_ASIN_PS5;
    p = fp64_add(FP64_ASIN_PS4, fp64_mul(z, p));
    p = fp64_add(FP64_ASIN_PS3, fp64_mul(z, p));
    p = fp64_add(FP64_ASIN_PS2, fp64_mul(z, p));
    p = fp64_add(FP64_ASIN_PS1, fp64_mul(z, p));
    p = fp64_add(FP64_ASIN_PS0, fp64_mul(z, p));
    p = fp64_mul(z, p);

    var q = FP64_ASIN_QS4;
    q = fp64_add(FP64_ASIN_QS3, fp64_mul(z, q));
    q = fp64_add(FP64_ASIN_QS2, fp64_mul(z, q));
    q = fp64_add(FP64_ASIN_QS1, fp64_mul(z, q));
    q = fp64_add(FP64_ONE, fp64_mul(z, q));

    return fp64_div(p, q);
}

fn fp64_asin(x: Fp64) -> Fp64 {
    if fp64_is_nan(x) || fp64_is_inf(x) {
        return fp64_nan();
    }
    let ax = fp64_abs(x);
    if fp64_gt(ax, FP64_ONE) {
        return fp64_nan();
    }
    if fp64_eq(ax, FP64_ONE) {
        if x.sign == 0u {
            return FP64_PI_2;
        }
        return fp64_neg(FP64_PI_2);
    }
    if fp64_is_zero(x) {
        return x;
    }

    var result: Fp64;
    if fp64_lt(ax, FP64_ASIN_SMALL) {
        // For very small |x|, asin(x) rounds to x.
        result = x;
    } else if fp64_lt(ax, FP64_HALF) {
        // Minimax rational approximation on |x| < 0.5.
        let t = fp64_mul(ax, ax);
        let r = fp64_asin_rational(t);
        let ax_result = fp64_add(ax, fp64_mul(ax, r));
        result = ax_result;
        if x.sign == 1u {
            result = fp64_neg(result);
        }
    } else {
        // asin for 0.5 <= |x| <= 1.
        // asin(x) = pi/2 - 2*asin(sqrt((1-|x|)/2)).
        let w = fp64_sub(FP64_ONE, ax);
        let t = fp64_mul(w, FP64_HALF);
        let s = fp64_sqrt(t);
        let r = fp64_asin_rational(t);

        var asin_abs: Fp64;
        if fp64_gt(ax, FP64_ASIN_THRESH) {
            // |x| > 0.975: direct form avoids loss when s is tiny.
            let w_val = r;
            let two_s_w = fp64_mul(FP64_TWO, fp64_add(s, fp64_mul(s, w_val)));
            asin_abs = fp64_sub(FP64_PI_2_HI, fp64_sub(two_s_w, FP64_PI_2_LO));
        } else {
            // Split sqrt into head df and tail c for accuracy.
            let df = Fp64(s.mantissa_hi, 0u, s.exponent, s.sign);
            let c = fp64_div(fp64_sub(t, fp64_mul(df, df)), fp64_add(s, df));
            let p = fp64_sub(fp64_mul(FP64_TWO, fp64_mul(s, r)), fp64_sub(FP64_PI_2_LO, fp64_mul(FP64_TWO, c)));
            let q = fp64_sub(FP64_PI_4, fp64_mul(FP64_TWO, df));
            asin_abs = fp64_sub(FP64_PI_4, fp64_sub(p, q));
        }

        if x.sign == 1u {
            result = fp64_neg(asin_abs);
        } else {
            result = asin_abs;
        }
    }
    return result;
}

fn fp64_acos(x: Fp64) -> Fp64 {
    if fp64_is_nan(x) || fp64_is_inf(x) {
        return fp64_nan();
    }
    let ax = fp64_abs(x);
    if fp64_gt(ax, FP64_ONE) {
        return fp64_nan();
    }
    if fp64_eq(ax, FP64_ONE) {
        if x.sign == 0u {
            return fp64_zero();
        }
        return FP64_PI;
    }
    if fp64_is_zero(x) {
        return FP64_PI_2;
    }

    var result: Fp64;
    if fp64_lt(ax, FP64_HALF) {
        // acos(x) = pi/2 - asin(x); acos(-x) = pi/2 + asin(|x|).
        let t = fp64_mul(ax, ax);
        let r = fp64_asin_rational(t);
        let asin_ax = fp64_add(ax, fp64_mul(ax, r));
        if x.sign == 1u {
            result = fp64_add(FP64_PI_2, asin_ax);
        } else {
            result = fp64_sub(FP64_PI_2, asin_ax);
        }
    } else if x.sign == 1u {
        // x < -0.5: acos(x) = pi - 2*asin(sqrt((1+x)/2)).
        let z = fp64_mul(fp64_sub(FP64_ONE, ax), FP64_HALF);
        let s = fp64_sqrt(z);
        let r = fp64_asin_rational(z);
        let w = fp64_sub(fp64_mul(r, s), FP64_PI_2_LO);
        result = fp64_sub(FP64_PI, fp64_mul(FP64_TWO, fp64_add(s, w)));
    } else {
        // x > 0.5: acos(x) = 2*asin(sqrt((1-x)/2)).
        // Split sqrt into a head df and a correction c for extra accuracy.
        let z = fp64_mul(fp64_sub(FP64_ONE, ax), FP64_HALF);
        let s = fp64_sqrt(z);
        let df = Fp64(s.mantissa_hi, 0u, s.exponent, s.sign);
        let c = fp64_div(fp64_sub(z, fp64_mul(df, df)), fp64_add(s, df));
        let r = fp64_asin_rational(z);
        let w = fp64_add(fp64_mul(r, s), c);
        result = fp64_mul(FP64_TWO, fp64_add(df, w));
    }
    return result;
}
