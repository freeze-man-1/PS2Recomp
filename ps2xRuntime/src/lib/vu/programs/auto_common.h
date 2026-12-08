#ifndef PS2_VU1_AUTO_COMMON_H
#define PS2_VU1_AUTO_COMMON_H

// Support for the C++ written by tools/vu1/lift_vu1.py. Runs with SSE rounding toward zero, FTZ and DAZ.
#include "../ps2_vu1_native.h"
#include "runtime/ps2_vu1.h"

#include <bit>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <limits>
#if defined(__EMSCRIPTEN__)
#include <wasm_simd128.h>
#endif

// The VU multiplies and adds in two steps: never fuse them.
#pragma GCC optimize("fp-contract=off")

namespace ps2x::vu1
{
    struct CodeRange
    {
        uint32_t start, bytes;
    };

    struct AutoProgram
    {
        const char *name;
        uint64_t hash; // FNV-1a over kRanges
        const CodeRange *ranges;
        uint32_t rangeCount;
        const uint32_t *entries;
        uint32_t entryCount;
        NativeFn run;
    };

    // Set when the program left through a path that was not translated; the interpreter continues at state.pc.
    extern thread_local bool autoBailed;

    namespace
    {
        inline float F(uint32_t bits)
        {
            // Operand rules: exponent 0 is zero, exponent 255 is the largest float.
            const uint32_t e = bits & 0x7F800000u;
            return std::bit_cast<float>(e == 0u ? bits & 0x80000000u : e == 0x7F800000u ? (bits & 0x80000000u) | 0x7F7FFFFFu : bits);
        }
        // Exponent 255 becomes +-FLT_MAX; denormals are handled by DAZ.
        inline __m128 N(__m128 x)
        {
            const __m128i i = _mm_min_epi32(_mm_castps_si128(x), _mm_set1_epi32(0x7F7FFFFF));
#if defined(__EMSCRIPTEN__)
            // WebAssembly has no DAZ: denormal operands (small integers the VU keeps in float registers, such as
            // bone indices in w) would reach the multiplier as denormals, and each such SIMD op costs the x86 CPU a
            // microcode assist of ~100+ cycles. Flush them to signed zero here, as DAZ does natively.
            const __m128i c = _mm_min_epu32(i, _mm_set1_epi32(int(0xFF7FFFFFu)));
            const __m128i den = _mm_cmpeq_epi32(_mm_and_si128(c, _mm_set1_epi32(0x7F800000)), _mm_setzero_si128());
            return _mm_castsi128_ps(_mm_andnot_si128(_mm_and_si128(den, _mm_set1_epi32(0x7FFFFFFF)), c));
#else
            return _mm_castsi128_ps(_mm_min_epu32(i, _mm_set1_epi32(int(0xFF7FFFFFu))));
#endif
        }
        // For results that forward an operand: denormals become signed zero.
        inline __m128 Z(__m128 x)
        {
            const __m128i i = _mm_castps_si128(x);
            const __m128i zero = _mm_cmpeq_epi32(_mm_and_si128(i, _mm_set1_epi32(0x7F800000)), _mm_setzero_si128());
            return _mm_castsi128_ps(_mm_andnot_si128(_mm_and_si128(zero, _mm_set1_epi32(0x7FFFFFFF)), i));
        }
        template <int C>
        inline __m128 B(__m128 x)
        {
            return N(_mm_shuffle_ps(x, x, _MM_SHUFFLE(C, C, C, C)));
        }
        inline __m128 R1(__m128 x) { return _mm_shuffle_ps(x, x, _MM_SHUFFLE(3, 0, 2, 1)); }
        inline __m128 R2(__m128 x) { return _mm_shuffle_ps(x, x, _MM_SHUFFLE(3, 1, 0, 2)); }
        template <int C>
        inline float lane(__m128 x)
        {
            return _mm_cvtss_f32(_mm_shuffle_ps(x, x, _MM_SHUFFLE(C, C, C, C)));
        }
        inline __m128 fmac(__m128 x) { return x; }

        // Zero and sign flags (and overflow as +-FLT_MAX); underflow is not distinguished from zero.
        template <uint32_t Dest>
        inline uint32_t macFlags(__m128 r)
        {
            constexpr uint8_t rev[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
            const uint32_t z = rev[_mm_movemask_ps(_mm_cmpeq_ps(r, _mm_setzero_ps()))] & Dest;
            const uint32_t s = rev[_mm_movemask_ps(r)] & Dest;
            return z | (s << 4);
        }
        inline uint32_t clipFlags(__m128 fs, __m128 ft)
        {
            const uint32_t w = uint32_t(_mm_extract_epi32(_mm_castps_si128(ft), 3));
            const __m128i limit = _mm_set1_epi32((w & 0x7F800000u) != 0u ? int(w & 0x7FFFFFFFu) : 0x007FFFFF);
            const __m128i x = _mm_castps_si128(fs);
            const uint32_t p = uint32_t(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(x, limit))));
            const uint32_t n = uint32_t(_mm_movemask_ps(_mm_castsi128_ps(
                _mm_cmpgt_epi32(_mm_xor_si128(x, _mm_set1_epi32(int(0x80000000u))), limit))));
            return (p & 1u) | ((n & 1u) << 1) | ((p & 2u) << 1) | ((n & 2u) << 2) | ((p & 4u) << 2) | ((n & 4u) << 3);
        }
        inline __m128 ftoi(__m128 x)
        {
#if defined(__EMSCRIPTEN__)
            // Emscripten's _mm_cvttps_epi32 is a scalar loop over lrint(). The wasm saturating truncation gives the
            // same values here (>= 2^31: 0x7FFFFFFF, below -2^31: 0x80000000) except NaN (0), which becomes 0x80000000.
            const v128_t r = wasm_i32x4_trunc_sat_f32x4((v128_t)x);
            return (__m128)wasm_v128_bitselect(wasm_i32x4_splat(int32_t(0x80000000u)), r, wasm_f32x4_ne((v128_t)x, (v128_t)x));
#else
            // cvttps gives 0x80000000 out of range; positive values saturate to 0x7FFFFFFF.
            const __m128i i = _mm_cvttps_epi32(x);
            return _mm_castsi128_ps(_mm_xor_si128(i, _mm_castps_si128(_mm_cmpge_ps(x, _mm_set1_ps(2147483648.0f)))));
#endif
        }
        inline float vuClampResult(float x) { return F(std::bit_cast<uint32_t>(x)); }
        inline float vuDiv(float num, float den)
        {
            if (den == 0.0f)
                return std::signbit(num) != std::signbit(den) ? -std::numeric_limits<float>::max() : std::numeric_limits<float>::max();
            return vuClampResult(num / den);
        }
        inline float vuSqrt(float x) { return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(std::fabs(x)))); }
        inline float vuRsqrt(float num, float x)
        {
            const float den = vuSqrt(x);
            if (den == 0.0f)
                return std::signbit(num) ? -std::numeric_limits<float>::max() : std::numeric_limits<float>::max();
            return vuClampResult(num / den);
        }
        inline float sum3(__m128 v)
        {
            const float x = lane<0>(v), y = lane<1>(v), z = lane<2>(v);
            return x * x + y * y + z * z;
        }
        inline float efuESADD(__m128 v) { return vuClampResult(sum3(v)); }
        inline float efuERSADD(__m128 v)
        {
            const float s = sum3(v);
            return vuClampResult(s != 0.0f ? 1.0f / s : s);
        }
        inline float efuELENG(__m128 v) { return vuClampResult(vuSqrt(sum3(v))); }
        inline float efuERLENG(__m128 v)
        {
            const float s = vuSqrt(sum3(v));
            return vuClampResult(s != 0.0f ? 1.0f / s : s);
        }
        inline float efuESUM(__m128 v) { return vuClampResult(lane<0>(v) + lane<1>(v) + lane<2>(v) + lane<3>(v)); }
        inline float efuPick(__m128 v, int c)
        {
            alignas(16) float a[4];
            _mm_store_ps(a, v);
            return F(std::bit_cast<uint32_t>(a[c]));
        }
        inline float efuERSQRT(__m128 v, int c)
        {
            float r = efuPick(v, c);
            if (r >= 0.0f)
            {
                r = vuSqrt(r);
                if (r != 0.0f)
                    r = 1.0f / r;
            }
            return vuClampResult(r);
        }
        inline float efuESQRT(__m128 v, int c)
        {
            const float r = efuPick(v, c);
            return vuClampResult(r >= 0.0f ? vuSqrt(r) : r);
        }
        inline float efuERCPR(__m128 v, int c)
        {
            const float r = efuPick(v, c);
            return vuClampResult(r != 0.0f ? 1.0f / r : r);
        }
    }
}

#define ADDR(q) ((uint32_t(int32_t(q)) * 16u) & (dataSize - 1u))
#define KICK(q) (context.kick(context.owner, uint32_t(uint16_t(q))) != 0u)
#define AUTO_PROLOGUE                                                                                       \
    VU1State &st = context.state;                                                                           \
    uint8_t *const data = context.data;                                                                     \
    const uint32_t dataSize = context.dataSize;                                                             \
    __m128 v[32];                                                                                           \
    for (int r = 0; r < 32; ++r)                                                                            \
        v[r] = _mm_loadu_ps(st.vf[r]);                                                                      \
    __m128 acc = _mm_loadu_ps(st.acc);                                                                      \
    int32_t vi[16];                                                                                         \
    std::memcpy(vi, st.vi, sizeof(vi));                                                                     \
    float q = F(std::bit_cast<uint32_t>(st.q)), qp = q, p = st.p, pp = p, pp0 = p;                          \
    float ival = F(std::bit_cast<uint32_t>(st.i));                                                          \
    uint32_t mac = st.mac, clip = st.clip, wc = clip, jump = 0u, guard = 0u;                                \
    uint32_t M0 = 0, M1 = 0, M2 = 0, M3 = 0, M4 = 0, C0 = 0, C1 = 0, C2 = 0, C3 = 0, C4 = 0;                \
    int32_t vb1 = 0, vb2 = 0, vb3 = 0, vb4 = 0, vb5 = 0, vb6 = 0, vb7 = 0, vb8 = 0, vb9 = 0, vb10 = 0,      \
            vb11 = 0, vb12 = 0, vb13 = 0, vb14 = 0, vb15 = 0;                                               \
    (void)M0, (void)M1, (void)M2, (void)M3, (void)M4, (void)C0, (void)C1, (void)C2, (void)C3, (void)C4;     \
    (void)vb1, (void)vb2, (void)vb3, (void)vb4, (void)vb5, (void)vb6, (void)vb7, (void)vb8, (void)vb9;      \
    (void)vb10, (void)vb11, (void)vb12, (void)vb13, (void)vb14, (void)vb15, (void)pp0, (void)jump;          \
    bool taken = false;                                                                                     \
    uint64_t cycles = 0;                                                                                    \
    const auto load = [data](uint32_t a) { return _mm_loadu_ps(reinterpret_cast<const float *>(data + a)); }; \
    const auto word = [data](uint32_t a) { uint32_t w; std::memcpy(&w, data + a, 4u); return w; };          \
    const auto store = [data](uint32_t a, __m128 x, int lanes) {                                            \
        alignas(16) uint32_t w[4]; _mm_store_ps(reinterpret_cast<float *>(w), x);                           \
        for (int k = 0; k < 4; ++k) if (lanes >> k & 1) std::memcpy(data + a + k * 4, &w[k], 4u); };        \
    const auto storeInt = [data](uint32_t a, uint32_t x, int lanes) {                                       \
        for (int k = 0; k < 4; ++k) if (lanes >> k & 1) std::memcpy(data + a + k * 4, &x, 4u); };           \
    (void)load, (void)word, (void)store, (void)storeInt;

#define AUTO_EPILOGUE                                                                                       \
    bail:                                                                                                   \
    autoBailed = true;                                                                                      \
    q = qp;                                                                                                 \
    p = pp;                                                                                                 \
    clip = wc;                                                                                              \
    leave:                                                                                                  \
    for (int r = 1; r < 32; ++r)                                                                            \
        _mm_storeu_ps(st.vf[r], v[r]);                                                                      \
    _mm_storeu_ps(st.acc, acc);                                                                             \
    for (int r = 1; r < 16; ++r)                                                                            \
        st.vi[r] = int16_t(vi[r]);                                                                          \
    st.q = q;                                                                                               \
    st.p = p;                                                                                               \
    st.i = ival;                                                                                            \
    st.mac = mac;                                                                                           \
    st.clip = clip;                                                                                         \
    return cycles;

#endif
