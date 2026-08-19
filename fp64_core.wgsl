// Software IEEE-754 binary64 floating-point arithmetic for WGSL.
// 
// This file contains the type definition, integer helpers, constructors,
// classification, comparisons and integer conversion helpers. It is
// intended to be concatenated with fp64_arith.wgsl and fp64_trig.wgsl.

const FP64_EXPONENT_BIAS: i32 = 1023;
const FP64_EXPONENT_MIN: i32 = -1022;
const FP64_EXPONENT_MAX: i32 = 1023;
const FP64_EXPONENT_SPECIAL: i32 = 1024;
const FP64_MANTISSA_IMPLICIT: u32 = 1u << 20u; // bit 52 in the 53-bit mantissa
const FP64_REF_BIT_ADD: u32 = 60u;

struct Fp64 {
    mantissa_hi: u32,
    mantissa_lo: u32,
    exponent: i32,
    sign: u32,
}

// ---------------------------------------------------------------------------
// 64-bit unsigned integer helpers, stored as (hi, lo).
// ---------------------------------------------------------------------------

alias u64 = vec2<u32>;

fn u64_from_u32(v: u32) -> u64 {
    return u64(0u, v);
}

fn u64_add(a: u64, b: u64) -> u64 {
    let lo = a.y + b.y;
    let carry = select(0u, 1u, lo < a.y);
    let hi = a.x + b.x + carry;
    return u64(hi, lo);
}

fn u64_sub(a: u64, b: u64) -> u64 {
    let lo = a.y - b.y;
    let borrow = select(0u, 1u, a.y < b.y);
    let hi = a.x - b.x - borrow;
    return u64(hi, lo);
}

fn u64_lt(a: u64, b: u64) -> bool {
    if a.x != b.x {
        return a.x < b.x;
    }
    return a.y < b.y;
}

fn u64_gt(a: u64, b: u64) -> bool {
    return !u64_lt(a, b) && !u64_eq(a, b);
}

fn u64_eq(a: u64, b: u64) -> bool {
    return a.x == b.x && a.y == b.y;
}

fn u64_and(a: u64, b: u64) -> u64 {
    return u64(a.x & b.x, a.y & b.y);
}

fn u64_or(a: u64, b: u64) -> u64 {
    return u64(a.x | b.x, a.y | b.y);
}

fn u64_shl_u32(a: u64, n: u32) -> u64 {
    if n == 0u {
        return a;
    }
    if n >= 64u {
        return u64(0u, 0u);
    }
    if n >= 32u {
        let k = n - 32u;
        return u64(a.y << k, 0u);
    }
    let hi = (a.x << n) | (a.y >> (32u - n));
    let lo = a.y << n;
    return u64(hi, lo);
}

fn u64_shr_u32(a: u64, n: u32) -> u64 {
    if n == 0u {
        return a;
    }
    if n >= 64u {
        return u64(0u, 0u);
    }
    if n >= 32u {
        let k = n - 32u;
        return u64(0u, a.x >> k);
    }
    let hi = a.x >> n;
    let lo = (a.x << (32u - n)) | (a.y >> n);
    return u64(hi, lo);
}

// 32x32 -> 64 bit multiplication.
fn mul_u32_u32(a: u32, b: u32) -> u64 {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;

    let p0 = a0 * b0;
    let p1 = a0 * b1;
    let p2 = a1 * b0;
    let p3 = a1 * b1;

    let mid = (p0 >> 16u) + (p1 & 0xffffu) + (p2 & 0xffffu);
    let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
    let lo = (mid << 16u) | (p0 & 0xffffu);
    return u64(hi, lo);
}

// Multiply two u64 values, returning a 128-bit result.
fn mul_u64_u64(a: u64, b: u64) -> vec4<u32> {
    let t0 = mul_u32_u32(a.y, b.y);
    let t1a = mul_u32_u32(a.x, b.y);
    let t1b = mul_u32_u32(a.y, b.x);
    let t2 = mul_u32_u32(a.x, b.x);

    // t1a + t1b may overflow 64 bits; capture the carry into the high word.
    let term1_wide = u128_add(u128_from_u64(t1a), u128_from_u64(t1b));
    let term1 = u64(term1_wide.z, term1_wide.w);
    let t1_carry = term1_wide.x;

    let p0 = t0.y;
    let p1_pair = u64_add(vec2(0u, t0.x), vec2(0u, term1.y));
    let p1 = p1_pair.y;
    let c1 = p1_pair.x;

    let p2_temp = u64_add(vec2(0u, term1.x), vec2(0u, t2.y));
    let p2_pair = u64_add(p2_temp, vec2(0u, c1));
    let p2 = p2_pair.y;
    let c2 = p2_pair.x;

    let p3 = t2.x + c2 + t1_carry;

    return vec4(p3, p2, p1, p0);
}

// ---------------------------------------------------------------------------
// 128-bit unsigned helpers, stored as (d, c, b, a) where a is bits 0..31.
// ---------------------------------------------------------------------------

alias u128 = vec4<u32>;

fn u128_zero() -> u128 {
    return vec4(0u, 0u, 0u, 0u);
}

fn u128_is_zero(v: u128) -> bool {
    return v.x == 0u && v.y == 0u && v.z == 0u && v.w == 0u;
}

fn u128_eq(a: u128, b: u128) -> bool {
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

fn u128_and(a: u128, b: u128) -> u128 {
    return vec4(a.x & b.x, a.y & b.y, a.z & b.z, a.w & b.w);
}

fn u128_from_u64(v: u64) -> u128 {
    return vec4(0u, 0u, v.x, v.y);
}

fn u128_from_u64_shl(v: u64, n: u32) -> u128 {
    if n >= 128u {
        return u128_zero();
    }
    if n >= 96u {
        if n == 96u { return vec4(v.y, 0u, 0u, 0u); }
        let k = n - 96u;
        return vec4(v.y << k, 0u, 0u, 0u);
    }
    if n >= 64u {
        if n == 64u { return vec4(v.x, v.y, 0u, 0u); }
        let k = n - 64u;
        let hi = (v.x << k) | (v.y >> (32u - k));
        let lo = v.y << k;
        return vec4(hi, lo, 0u, 0u);
    }
    if n >= 32u {
        if n == 32u { return vec4(0u, v.x, v.y, 0u); }
        let k = n - 32u;
        let low_shifted = u64_shl_u32(u64(0u, v.y), k);
        let high_shifted = u64_shl_u32(u64(0u, v.x), k);
        let c_pair = u64_add(u64(0u, low_shifted.x), u64(0u, high_shifted.y));
        let d = high_shifted.x + c_pair.x;
        return vec4(d, c_pair.y, low_shifted.y, 0u);
    }
    let low_shifted = u64_shl_u32(u64(0u, v.y), n);
    let high_shifted = u64_shl_u32(u64(0u, v.x), n);
    let b_pair = u64_add(u64(0u, low_shifted.x), u64(0u, high_shifted.y));
    let c = high_shifted.x + b_pair.x;
    return vec4(0u, c, b_pair.y, low_shifted.y);
}

fn u128_add(a: u128, b: u128) -> u128 {
    let s0 = a.w + b.w;
    let c0 = select(0u, 1u, s0 < a.w);
    let s1 = a.z + b.z + c0;
    let c1 = select(0u, 1u, s1 < a.z);
    let s2 = a.y + b.y + c1;
    let c2 = select(0u, 1u, s2 < a.y);
    let s3 = a.x + b.x + c2;
    return vec4(s3, s2, s1, s0);
}

fn u128_sub(a: u128, b: u128) -> u128 {
    let d0 = a.w - b.w;
    let b0 = select(0u, 1u, a.w < b.w);
    let d1 = a.z - b.z - b0;
    let b1 = select(0u, 1u, (a.z < b.z) || (a.z == b.z && b0 == 1u));
    let d2 = a.y - b.y - b1;
    let b2 = select(0u, 1u, (a.y < b.y) || (a.y == b.y && b1 == 1u));
    let d3 = a.x - b.x - b2;
    return vec4(d3, d2, d1, d0);
}

fn u128_lt(a: u128, b: u128) -> bool {
    if a.x != b.x { return a.x < b.x; }
    if a.y != b.y { return a.y < b.y; }
    if a.z != b.z { return a.z < b.z; }
    return a.w < b.w;
}

fn u128_shl(v: u128, n: u32) -> u128 {
    if n >= 128u { return u128_zero(); }
    if n >= 96u {
        if n == 96u { return vec4(v.w, 0u, 0u, 0u); }
        let k = n - 96u;
        return vec4(v.w << k, 0u, 0u, 0u);
    }
    if n >= 64u {
        if n == 64u { return vec4(v.z, v.w, 0u, 0u); }
        let k = n - 64u;
        return vec4(
            (v.z << k) | (v.w >> (32u - k)),
            v.w << k,
            0u,
            0u
        );
    }
    if n >= 32u {
        if n == 32u { return vec4(v.y, v.z, v.w, 0u); }
        let k = n - 32u;
        return vec4(
            (v.y << k) | (v.z >> (32u - k)),
            (v.z << k) | (v.w >> (32u - k)),
            v.w << k,
            0u
        );
    }
    let k = n;
    return vec4(
        (v.x << k) | (v.y >> (32u - k)),
        (v.y << k) | (v.z >> (32u - k)),
        (v.z << k) | (v.w >> (32u - k)),
        v.w << k
    );
}

fn u128_shr(v: u128, n: u32) -> u128 {
    if n >= 128u { return u128_zero(); }
    let d = v.x;
    let c = v.y;
    let b = v.z;
    let a = v.w;
    if n >= 96u {
        if n == 96u { return vec4(0u, 0u, 0u, d); }
        let k = n - 96u;
        return vec4(0u, 0u, 0u, d >> k);
    }
    if n >= 64u {
        if n == 64u { return vec4(0u, 0u, d, c); }
        let k = n - 64u;
        return vec4(
            0u,
            0u,
            d >> k,
            (c >> k) | (d << (32u - k))
        );
    }
    if n >= 32u {
        if n == 32u { return vec4(0u, d, c, b); }
        let k = n - 32u;
        return vec4(
            0u,
            d >> k,
            (c >> k) | (d << (32u - k)),
            (b >> k) | (c << (32u - k))
        );
    }
    let k = n;
    return vec4(
        d >> k,
        (c >> k) | (d << (32u - k)),
        (b >> k) | (c << (32u - k)),
        (a >> k) | (b << (32u - k))
    );
}

fn u128_leading_bit(v: u128) -> u32 {
    if v.x != 0u { return 96u + 31u - countLeadingZeros(v.x); }
    if v.y != 0u { return 64u + 31u - countLeadingZeros(v.y); }
    if v.z != 0u { return 32u + 31u - countLeadingZeros(v.z); }
    return 31u - countLeadingZeros(v.w);
}

// Extract the low n bits of a u128 as a u64 (n must be <= 64).
fn u128_low_bits_u64(v: u128, n: u32) -> u64 {
    let low64 = vec2(v.z, v.w);
    if n >= 64u { return low64; }
    if n == 0u { return u64(0u, 0u); }
    if n == 32u { return u64(0u, low64.y); }
    if n < 32u {
        let mask = (1u << n) - 1u;
        return u64(0u, low64.y & mask);
    }
    let hi_mask = (1u << (n - 32u)) - 1u;
    return u64(hi_mask & low64.x, low64.y);
}

fn u128_low_u64(v: u128) -> u64 {
    return vec2(v.z, v.w);
}

fn u128_high_u64(v: u128) -> u64 {
    return vec2(v.x, v.y);
}

fn u64_ge(a: u64, b: u64) -> bool {
    return !u64_lt(a, b);
}

// Low n bits of a u64 (0 <= n <= 64).
fn u64_low_bits(v: u64, n: u32) -> u64 {
    if n == 0u {
        return u64(0u, 0u);
    }
    if n >= 64u {
        return v;
    }
    if n <= 32u {
        return u64(0u, v.y & ((1u << n) - 1u));
    }
    let hi_mask = (1u << (n - 32u)) - 1u;
    return u64(v.x & hi_mask, v.y);
}

// ---------------------------------------------------------------------------
// 192-bit unsigned helpers, stored as array<u32,6> with index 0 holding bits
// 0..31 and index 5 holding bits 160..191.
// ---------------------------------------------------------------------------

alias u192 = array<u32, 6>;

fn u192_zero() -> u192 {
    return u192(0u, 0u, 0u, 0u, 0u, 0u);
}

fn u192_is_zero(v: u192) -> bool {
    return v[0] == 0u && v[1] == 0u && v[2] == 0u && v[3] == 0u && v[4] == 0u && v[5] == 0u;
}

fn u192_from_u64(v: u64) -> u192 {
    return u192(v.y, v.x, 0u, 0u, 0u, 0u);
}

fn u192_from_u128_u64(high: u128, low: u64) -> u192 {
    return u192(low.y, low.x, high.w, high.z, high.y, high.x);
}

fn u192_add(a: u192, b: u192) -> u192 {
    var out: u192;
    var carry: u32 = 0u;
    for (var i = 0u; i < 6u; i = i + 1u) {
        let s = u64_add(u64(0u, a[i]), u64(0u, b[i]));
        let s2 = u64_add(s, u64(0u, carry));
        out[i] = s2.y;
        carry = s2.x;
    }
    return out;
}

fn u192_sub(a: u192, b: u192) -> u192 {
    var out: u192;
    var borrow: u32 = 0u;
    for (var i = 0u; i < 6u; i = i + 1u) {
        let diff = a[i] - b[i] - borrow;
        let borrow_out = (a[i] < b[i]) || (a[i] == b[i] && borrow == 1u);
        borrow = select(0u, 1u, borrow_out);
        out[i] = diff;
    }
    return out;
}

fn u192_neg(v: u192) -> u192 {
    var out: u192;
    for (var i = 0u; i < 6u; i = i + 1u) {
        out[i] = ~v[i];
    }
    return u192_add(out, u192_from_u64(u64_from_u32(1u)));
}

fn u192_lt(a: u192, b: u192) -> bool {
    if a[5] != b[5] { return a[5] < b[5]; }
    if a[4] != b[4] { return a[4] < b[4]; }
    if a[3] != b[3] { return a[3] < b[3]; }
    if a[2] != b[2] { return a[2] < b[2]; }
    if a[1] != b[1] { return a[1] < b[1]; }
    return a[0] < b[0];
}

fn u192_leading_bit(v: u192) -> u32 {
    if v[5] != 0u { return 160u + 31u - countLeadingZeros(v[5]); }
    if v[4] != 0u { return 128u + 31u - countLeadingZeros(v[4]); }
    if v[3] != 0u { return 96u + 31u - countLeadingZeros(v[3]); }
    if v[2] != 0u { return 64u + 31u - countLeadingZeros(v[2]); }
    if v[1] != 0u { return 32u + 31u - countLeadingZeros(v[1]); }
    return 31u - countLeadingZeros(v[0]);
}

fn u192_shl_u32(v: u192, n: u32) -> u192 {
    if n == 0u {
        return v;
    }
    if n >= 192u {
        return u192_zero();
    }
    let word_shift = n >> 5u;
    let bit_shift = n & 0x1fu;
    var out = u192_zero();
    for (var i = word_shift; i < 6u; i = i + 1u) {
        let j = i - word_shift;
        out[i] = v[j] << bit_shift;
        if j > 0u && bit_shift != 0u {
            out[i] = out[i] | (v[j - 1u] >> (32u - bit_shift));
        }
    }
    return out;
}

fn u192_shr(v: u192, n: u32) -> u192 {
    if n == 0u {
        return v;
    }
    if n >= 192u {
        return u192_zero();
    }
    let word_shift = n >> 5u;
    let bit_shift = n & 0x1fu;
    var out = u192_zero();
    for (var i = word_shift; i < 6u; i = i + 1u) {
        let j = i - word_shift;
        out[j] = v[i] >> bit_shift;
        if i + 1u < 6u && bit_shift != 0u {
            out[j] = out[j] | (v[i + 1u] << (32u - bit_shift));
        }
    }
    return out;
}

fn u192_low_u64(v: u192) -> u64 {
    return u64(v[1], v[0]);
}

// Extract the low n bits of a u192 as a u64 (n must be <= 64).
fn u192_low_bits_u64(v: u192, n: u32) -> u64 {
    if n == 0u { return u64(0u, 0u); }
    if n >= 64u { return u64(v[1], v[0]); }
    if n <= 32u {
        return u64(0u, v[0] & ((1u << n) - 1u));
    }
    let hi_mask = (1u << (n - 32u)) - 1u;
    return u64(v[1] & hi_mask, v[0]);
}

fn u192_test_bit(v: u192, n: u32) -> bool {
    let word = n >> 5u;
    let bit = n & 0x1fu;
    return ((v[word] >> bit) & 1u) == 1u;
}

fn u192_low_bits_are_zero(v: u192, n: u32) -> bool {
    if n == 0u { return true; }
    if n >= 192u { return u192_is_zero(v); }
    let full_words = n >> 5u;
    let rem_bits = n & 0x1fu;
    for (var i = 0u; i < full_words; i = i + 1u) {
        if v[i] != 0u { return false; }
    }
    if rem_bits == 0u { return true; }
    let mask = (1u << rem_bits) - 1u;
    return (v[full_words] & mask) == 0u;
}

// ---------------------------------------------------------------------------
// 256-bit unsigned helpers, stored as array<u32,8> with index 0 holding bits
// 0..31 and index 7 holding bits 224..255.
// ---------------------------------------------------------------------------

alias u256 = array<u32, 8>;

fn u256_zero() -> u256 {
    return u256(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
}

fn u256_is_zero(v: u256) -> bool {
    for (var i = 0u; i < 8u; i = i + 1u) {
        if v[i] != 0u { return false; }
    }
    return true;
}

fn u256_from_u128_u128(low: u128, high: u128) -> u256 {
    return u256(low.w, low.z, low.y, low.x, high.w, high.z, high.y, high.x);
}

fn u256_add(a: u256, b: u256) -> u256 {
    var out: u256;
    var carry: u32 = 0u;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let s = u64_add(u64(0u, a[i]), u64(0u, b[i]));
        let s2 = u64_add(s, u64(0u, carry));
        out[i] = s2.y;
        carry = s2.x;
    }
    return out;
}

fn u256_sub(a: u256, b: u256) -> u256 {
    var out: u256;
    var borrow: u32 = 0u;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let diff = a[i] - b[i] - borrow;
        let borrow_out = (a[i] < b[i]) || (a[i] == b[i] && borrow == 1u);
        borrow = select(0u, 1u, borrow_out);
        out[i] = diff;
    }
    return out;
}

fn u256_lt(a: u256, b: u256) -> bool {
    for (var i = 7u; i > 0u; i = i - 1u) {
        if a[i] != b[i] { return a[i] < b[i]; }
    }
    return a[0] < b[0];
}

fn u256_shl_u32(v: u256, n: u32) -> u256 {
    if n == 0u { return v; }
    if n >= 256u { return u256_zero(); }
    let word_shift = n >> 5u;
    let bit_shift = n & 0x1fu;
    var out = u256_zero();
    for (var i = word_shift; i < 8u; i = i + 1u) {
        let j = i - word_shift;
        out[i] = v[j] << bit_shift;
        if j > 0u && bit_shift != 0u {
            out[i] = out[i] | (v[j - 1u] >> (32u - bit_shift));
        }
    }
    return out;
}

fn u256_shr(v: u256, n: u32) -> u256 {
    if n == 0u { return v; }
    if n >= 256u { return u256_zero(); }
    let word_shift = n >> 5u;
    let bit_shift = n & 0x1fu;
    var out = u256_zero();
    for (var i = word_shift; i < 8u; i = i + 1u) {
        let j = i - word_shift;
        out[j] = v[i] >> bit_shift;
        if i + 1u < 8u && bit_shift != 0u {
            out[j] = out[j] | (v[i + 1u] << (32u - bit_shift));
        }
    }
    return out;
}

fn u256_leading_bit(v: u256) -> u32 {
    for (var i = 7u; i > 0u; i = i - 1u) {
        if v[i] != 0u {
            return (i << 5u) + 31u - countLeadingZeros(v[i]);
        }
    }
    return 31u - countLeadingZeros(v[0]);
}

fn u256_low_u64(v: u256) -> u64 {
    return u64(v[1], v[0]);
}

// Extract the low n bits of a u256 as a u64 (n must be <= 64).
fn u256_low_bits_u64(v: u256, n: u32) -> u64 {
    if n == 0u { return u64(0u, 0u); }
    if n >= 64u { return u64(v[1], v[0]); }
    if n <= 32u {
        return u64(0u, v[0] & ((1u << n) - 1u));
    }
    let hi_mask = (1u << (n - 32u)) - 1u;
    return u64(v[1] & hi_mask, v[0]);
}

fn u256_test_bit(v: u256, n: u32) -> bool {
    let word = n >> 5u;
    let bit = n & 0x1fu;
    return ((v[word] >> bit) & 1u) == 1u;
}

fn u256_low_bits_are_zero(v: u256, n: u32) -> bool {
    if n == 0u { return true; }
    if n >= 256u { return u256_is_zero(v); }
    let full_words = n >> 5u;
    let rem_bits = n & 0x1fu;
    for (var i = 0u; i < full_words; i = i + 1u) {
        if v[i] != 0u { return false; }
    }
    if rem_bits == 0u { return true; }
    let mask = (1u << rem_bits) - 1u;
    return (v[full_words] & mask) == 0u;
}

// Multiply two u128 values, returning a 256-bit result.
fn mul_u128_u128(a: u128, b: u128) -> u256 {
    let a_low = u128_low_u64(a);
    let a_high = u128_high_u64(a);
    let b_low = u128_low_u64(b);
    let b_high = u128_high_u64(b);

    let p0 = u256_from_u128_u128(mul_u64_u64(a_low, b_low), u128_zero());
    let p1 = u256_shl_u32(u256_from_u128_u128(mul_u64_u64(a_low, b_high), u128_zero()), 64u);
    let p2 = u256_shl_u32(u256_from_u128_u128(mul_u64_u64(a_high, b_low), u128_zero()), 64u);
    let p3 = u256_shl_u32(u256_from_u128_u128(mul_u64_u64(a_high, b_high), u128_zero()), 128u);

    var acc = u256_add(p0, p1);
    acc = u256_add(acc, p2);
    acc = u256_add(acc, p3);
    return acc;
}

// ---------------------------------------------------------------------------
// Fp64 constructors and classification
// ---------------------------------------------------------------------------

fn fp64_zero() -> Fp64 {
    return Fp64(0u, 0u, 0, 0u);
}

fn fp64_neg_zero() -> Fp64 {
    return Fp64(0u, 0u, 0, 1u);
}

fn fp64_inf(sign: u32) -> Fp64 {
    return Fp64(0u, 0u, FP64_EXPONENT_SPECIAL, sign & 1u);
}

fn fp64_nan() -> Fp64 {
    return Fp64(0x80000u, 0u, FP64_EXPONENT_SPECIAL, 0u);
}

fn fp64_is_nan(v: Fp64) -> bool {
    return v.exponent == FP64_EXPONENT_SPECIAL && (v.mantissa_hi != 0u || v.mantissa_lo != 0u);
}

fn fp64_is_inf(v: Fp64) -> bool {
    return v.exponent == FP64_EXPONENT_SPECIAL && v.mantissa_hi == 0u && v.mantissa_lo == 0u;
}

fn fp64_is_zero(v: Fp64) -> bool {
    return v.mantissa_hi == 0u && v.mantissa_lo == 0u && v.exponent == 0;
}

fn fp64_mantissa(v: Fp64) -> u64 {
    return u64(v.mantissa_hi, v.mantissa_lo);
}

fn fp64_from_f32(v: f32) -> Fp64 {
    let bits = bitcast<u32>(v);
    let sign = (bits >> 31u) & 1u;
    let stored_exp = (bits >> 23u) & 0xffu;
    let frac = bits & 0x7fffffu;

    if stored_exp == 0u {
        if frac == 0u {
            if sign == 0u {
                return fp64_zero();
            }
            return fp64_neg_zero();
        }
        let p = 31u - countLeadingZeros(frac);
        let shift = 52u - p;
        let mantissa = u64_shl_u32(u64(0u, frac), shift);
        let exponent = i32(p) - 149;
        return Fp64(mantissa.x, mantissa.y, exponent, sign);
    }
    if stored_exp == 255u {
        if frac == 0u {
            return fp64_inf(sign);
        }
        return fp64_nan();
    }
    let mantissa = u64_shl_u32(u64(0u, (1u << 23u) | frac), 29u);
    let exponent = i32(stored_exp) - 127;
    return Fp64(mantissa.x, mantissa.y, exponent, sign);
}


fn fp64_lt(a: Fp64, b: Fp64) -> bool {
    if fp64_is_nan(a) || fp64_is_nan(b) { return false; }
    if fp64_is_zero(a) && fp64_is_zero(b) { return false; }
    if a.sign != b.sign {
        return a.sign == 1u;
    }
    if a.exponent != b.exponent {
        if a.sign == 0u { return a.exponent < b.exponent; }
        return a.exponent > b.exponent;
    }
    let ma = fp64_mantissa(a);
    let mb = fp64_mantissa(b);
    if a.sign == 0u { return u64_lt(ma, mb); }
    return u64_lt(mb, ma);
}

fn fp64_le(a: Fp64, b: Fp64) -> bool {
    return fp64_lt(a, b) || fp64_eq(a, b);
}

fn fp64_gt(a: Fp64, b: Fp64) -> bool {
    return fp64_lt(b, a);
}

fn fp64_ge(a: Fp64, b: Fp64) -> bool {
    return fp64_le(b, a);
}

fn fp64_eq(a: Fp64, b: Fp64) -> bool {
    if fp64_is_nan(a) || fp64_is_nan(b) { return false; }
    if fp64_is_zero(a) && fp64_is_zero(b) { return true; }
    return a.sign == b.sign && a.exponent == b.exponent &&
           a.mantissa_hi == b.mantissa_hi && a.mantissa_lo == b.mantissa_lo;
}

// ---------------------------------------------------------------------------
// Integer conversion helpers
// ---------------------------------------------------------------------------

fn fp64_from_i32(v: i32) -> Fp64 {
    if v == 0 {
        return fp64_zero();
    }
    let sign = select(0u, 1u, v < 0);
    var uv = u32(v);
    if v < 0 {
        uv = u32(-v);
    }
    let p = 31u - countLeadingZeros(uv);
    let shift = 52u - p;
    let mantissa = u64_shl_u32(u64(0u, uv), shift);
    return Fp64(mantissa.x, mantissa.y, i32(p), sign);
}

// Round a finite Fp64 value to the nearest i32. Caller must ensure the value
// is within i32 range and non-negative.
fn fp64_round_to_i32(v: Fp64) -> i32 {
    let half = Fp64(0x00100000u, 0u, -1, 0u); // 0.5
    let rounded = fp64_add(v, half);
    let m = fp64_mantissa(rounded);
    let exp = rounded.exponent;
    if exp < 0 {
        return 0;
    }
    if exp >= 52 {
        return 2147483647;
    }
    let shift = 52u - u32(exp);
    let m_shifted = u64_shr_u32(m, shift);
    if m_shifted.x != 0u {
        return 2147483647;
    }
    return i32(m_shifted.y);
}
