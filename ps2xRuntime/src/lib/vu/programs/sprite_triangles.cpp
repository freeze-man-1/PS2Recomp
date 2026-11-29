// Native port of VU1 program b8208de1e1872327 (47 pairs, entry 0x0000).
//
// Textured triangle setup for 2D/sprite geometry. Input at TOP: ITOP triangles, three vertices
// of four qwords each (+0 XYZ, +1 STQ, +2 RGBA; the fourth is unused). For every triangle it
// writes a GIFtag plus three ST/RGBAQ/XYZ2 vertices at TOP+192, then an empty EOP tag, and
// kicks the lot. Constants: 1017 = XY offset, 1018.yzw = GIFtag, 1019 = colour scale.
// 1023.w holds the kick address.
#include "../ps2_vu1_native.h"
#include "runtime/ps2_vu1.h"

#include <cfenv>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <limits>

namespace ps2x::vu1
{
    namespace
    {
        // Interpreter timing: the program has no data-dependent stalls before the kick.
        constexpr uint64_t kEmptyCycles = 8u;
        constexpr uint64_t kPrologueCycles = 18u;
        constexpr uint64_t kLoopCycles = 27u;

        // Lane masks in VU order: x = element 0.
        inline __m128 laneMask(bool x, bool y, bool z, bool w)
        {
            return _mm_castsi128_ps(_mm_setr_epi32(-int(x), -int(y), -int(z), -int(w)));
        }

        inline __m128 load(const float *vf) { return _mm_loadu_ps(vf); }

        inline void store(float *vf, __m128 value, __m128 mask)
        {
            _mm_storeu_ps(vf, _mm_blendv_ps(_mm_loadu_ps(vf), value, mask));
        }

        // VU1Interpreter::normalizeOperand on four lanes.
        inline __m128 normalize(__m128 value)
        {
            const __m128i bits = _mm_castps_si128(value);
            const __m128i sign = _mm_and_si128(bits, _mm_set1_epi32(int(0x80000000u)));
            const __m128i exponent = _mm_and_si128(bits, _mm_set1_epi32(0x7F800000));
            const __m128i zero = _mm_cmpeq_epi32(exponent, _mm_setzero_si128());
            const __m128i huge = _mm_cmpeq_epi32(exponent, _mm_set1_epi32(0x7F800000));
            __m128i result = _mm_blendv_epi8(bits, sign, zero);
            result = _mm_blendv_epi8(result, _mm_or_si128(sign, _mm_set1_epi32(0x7F7FFFFF)), huge);
            return _mm_castsi128_ps(result);
        }

        struct FmacFlags
        {
            uint32_t mac = 0;
            uint32_t status = 0;
            bool any = false;
        };

        // movemask has x in bit 0; MAC flags have x in bit 3.
        inline uint32_t toMacOrder(uint32_t mask)
        {
            return ((mask & 1u) << 3) | ((mask & 2u) << 1) | ((mask & 4u) >> 1) | ((mask & 8u) >> 3);
        }

        // Whether the exact result exceeds the largest float, for lanes that came out as +-FLT_MAX.
        // The interpreter decides this in x87 precision, rounding toward zero.
        uint32_t overflowLanes(__m128 a, __m128 b, bool multiply, uint32_t candidates)
        {
            float left[4], right[4];
            _mm_storeu_ps(left, a);
            _mm_storeu_ps(right, b);
            // fegetround() reports the x87 mode, and fesetround() changes SSE too: keep MXCSR apart.
            const unsigned int sse = _mm_getcsr();
            const int previous = std::fegetround();
            std::fesetround(FE_TOWARDZERO);
            uint32_t result = 0;
            for (uint32_t lane = 0; lane < 4u; ++lane)
            {
                if (!(candidates & (1u << lane)))
                    continue;
                const volatile long double l = left[lane], r = right[lane];
                const volatile long double exact = multiply ? l * r : l + r;
                if (std::fabs(exact) > static_cast<long double>(std::numeric_limits<float>::max()))
                    result |= 1u << lane;
            }
            std::fesetround(previous);
            _mm_setcsr(sse);
            return result;
        }

        // One FMAC instruction: MUL or ADD of normalised operands, with its MAC/status flags.
        template <bool Multiply>
        inline __m128 fmac(__m128 a, __m128 b, uint32_t lanes, FmacFlags &flags, uint32_t &sticky)
        {
            const __m128 signBit = _mm_castsi128_ps(_mm_set1_epi32(int(0x80000000u)));
            const __m128 value = Multiply ? _mm_mul_ps(a, b) : _mm_add_ps(a, b);
            const __m128 magnitude = _mm_andnot_ps(signBit, value);
            // Rounding toward zero, the float is below FLT_MIN exactly when the true result is.
            const __m128 tiny = _mm_cmplt_ps(magnitude, _mm_set1_ps(std::numeric_limits<float>::min()));
            __m128 zero;
            if (Multiply) // a product is exactly zero only if an operand is
                zero = _mm_or_ps(_mm_cmpeq_ps(a, _mm_setzero_ps()), _mm_cmpeq_ps(b, _mm_setzero_ps()));
            else // a sum below FLT_MIN is exact
                zero = _mm_cmpeq_ps(value, _mm_setzero_ps());
            const __m128 result = _mm_blendv_ps(value, _mm_and_ps(value, signBit), tiny);

            const uint32_t z = uint32_t(_mm_movemask_ps(tiny)) & lanes;
            const uint32_t s = uint32_t(_mm_movemask_ps(value)) & lanes;
            const uint32_t u = z & ~uint32_t(_mm_movemask_ps(zero));
            uint32_t o = uint32_t(_mm_movemask_ps(_mm_cmpeq_ps(
                             magnitude, _mm_set1_ps(std::numeric_limits<float>::max())))) & lanes;
            if (o != 0u) [[unlikely]]
                o = overflowLanes(a, b, Multiply, o);

            flags.status = (z ? 1u : 0u) | (s ? 2u : 0u) | (u ? 4u : 0u) | (o ? 8u : 0u);
            flags.mac = toMacOrder(z) | (toMacOrder(s) << 4) | (toMacOrder(u) << 8) | (toMacOrder(o) << 12);
            flags.any = true;
            sticky |= flags.status;
            return result;
        }

        // FTOI0 / FTOI4: truncate, saturating.
        inline __m128 toInt(__m128 value, float scale)
        {
            const __m128 scaled = _mm_mul_ps(normalize(value), _mm_set1_ps(scale));
            const __m128i integer = _mm_cvttps_epi32(scaled); // 0x80000000 when out of range
            const __m128 above = _mm_cmpge_ps(scaled, _mm_set1_ps(2147483648.0f));
            return _mm_blendv_ps(_mm_castsi128_ps(integer), _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF)), above);
        }

        inline float bitsToFloat(int32_t bits)
        {
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        }
    }

    bool acceptsSpriteTriangles(const VU1State &state)
    {
        // Longer runs could reach the interpreter's cycle budget or wrap data memory.
        return (state.itop & 0x3FFu) <= 64u;
    }

    uint64_t nativeSpriteTriangles(NativeContext &context)
    {
        VU1State &state = context.state;
        uint8_t *const data = context.data;
        auto &vf = state.vf;
        auto &vi = state.vi;
        const __m128 xy = laneMask(1, 1, 0, 0);
        const __m128 xyz = laneMask(1, 1, 1, 0);
        const auto address = [&](int32_t base, int32_t offset)
        { return data + ((uint32_t(base + offset) * 16u) & (context.dataSize - 1u)); };
        const auto lq = [&](int32_t base, int32_t offset)
        { return _mm_loadu_ps(reinterpret_cast<const float *>(address(base, offset))); };
        const auto sq = [&](int32_t base, int32_t offset, const float *reg)
        { _mm_storeu_ps(reinterpret_cast<float *>(address(base, offset)), _mm_loadu_ps(reg)); };
        const auto sqXyz = [&](int32_t base, int32_t offset, const float *reg)
        { std::memcpy(address(base, offset), reg, 12u); };

        // 0000-0028
        vi[14] = 4080;
        vi[10] = int32_t(state.top & 0x3FFu);
        vi[12] = int32_t(state.itop & 0x3FFu);
        vi[11] = vi[10] + 192;
        const uint32_t kickAddress = uint32_t(uint16_t(vi[11]));
        std::memcpy(address(0, 1023) + 12, &kickAddress, 4u);
        state.pc = 0x168u;
        if (vi[12] == 0)
            return kEmptyCycles;

        // 0030-0050
        _mm_storeu_ps(vf[28], lq(0, 1019));
        store(vf[29], lq(0, 1017), xy);
        vi[13] = 3;
        store(vf[31], lq(0, 1018), laneMask(0, 1, 1, 1));
        vf[31][0] = bitsToFloat(vi[13]);

        const uint32_t count = uint32_t(vi[12]);
        FmacFlags flags;
        uint32_t sticky = 0u;
        const __m128 offset = normalize(load(vf[29]));
        const __m128 scale = normalize(load(vf[28]));
        do
        {
            // 0058-00b8: load three vertices, STQ.xy * Q, XY + offset, RGBA * scale
            for (uint32_t v = 0; v < 3u; ++v)
            {
                store(vf[15 + v], lq(vi[10], int32_t(v * 4u + 1u)), xyz);
                _mm_storeu_ps(vf[8 + v], lq(vi[10], int32_t(v * 4u)));
                _mm_storeu_ps(vf[22 + v], lq(vi[10], int32_t(v * 4u + 2u)));
            }
            for (uint32_t v = 0; v < 3u; ++v)
            {
                const __m128 st = normalize(load(vf[15 + v]));
                store(vf[15 + v], fmac<true>(st, _mm_shuffle_ps(st, st, _MM_SHUFFLE(2, 2, 2, 2)), 0x3u, flags, sticky), xy);
            }
            for (uint32_t v = 0; v < 3u; ++v)
                store(vf[8 + v], fmac<false>(normalize(load(vf[8 + v])), offset, 0x3u, flags, sticky), xy);
            vi[12] = int16_t(vi[12] - 1);
            for (uint32_t v = 0; v < 3u; ++v)
                _mm_storeu_ps(vf[22 + v], fmac<true>(normalize(load(vf[22 + v])), scale, 0xFu, flags, sticky));
            vi[10] = int16_t(vi[10] + 12);

            // 00b0-00e8: fixed point, ADC-free w = 4080
            for (uint32_t v = 0; v < 3u; ++v)
            {
                vf[8 + v][3] = bitsToFloat(vi[14]);
                store(vf[8 + v], toInt(load(vf[8 + v]), 16.0f), xyz);
                _mm_storeu_ps(vf[22 + v], toInt(load(vf[22 + v]), 1.0f));
            }

            // 00c8-0110, in program order (the output may overlap itself only by address wrap)
            sq(vi[11], 0, vf[31]);
            sqXyz(vi[11], 1, vf[15]);
            sqXyz(vi[11], 4, vf[16]);
            sqXyz(vi[11], 7, vf[17]);
            sq(vi[11], 3, vf[8]);
            sq(vi[11], 6, vf[9]);
            sq(vi[11], 9, vf[10]);
            sq(vi[11], 2, vf[22]);
            sq(vi[11], 5, vf[23]);
            sq(vi[11], 8, vf[24]);
            vi[11] = int16_t(vi[11] + 10);
        } while (vi[12] > 0);

        // Only the last FMAC's flags stay current; sticky bits accumulate over all of them.
        state.mac = flags.mac;
        state.status = (state.status & 0xFF0u) | flags.status | (sticky << 6);

        // 0130-0150: empty EOP tag, then kick
        vi[1] = int16_t(0x8000);
        const uint32_t eop = 0x8000u;
        std::memcpy(data + ((uint32_t(uint16_t(vi[11])) * 16u) & (context.dataSize - 1u)), &eop, 4u);
        int16_t kick;
        std::memcpy(&kick, address(0, 1023) + 12, 2u);
        vi[13] = kick;
        const uint32_t qwords = context.kick(context.owner, uint32_t(uint16_t(vi[13])));
        if (qwords == 0u)
            return kPrologueCycles + count * kLoopCycles;
        // PATH1 takes two cycles per qword from the kick; the E-bit pair and its delay slot overlap it.
        const uint64_t transfer = 1u + 2u * uint64_t(qwords - 1u);
        return kPrologueCycles + count * kLoopCycles + (transfer > 3u ? transfer : 3u);
    }
}
