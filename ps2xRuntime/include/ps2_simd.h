#ifndef PS2_SIMD_H
#define PS2_SIMD_H

// The SSE intrinsics (SSE2 to SSE4.1) the runtime and the code made from a game use, on any processor.
//
// x86: the compiler's own headers, as before. ARM (64-bit Android, Linux, macOS, Windows): sse2neon
// (third_party/sse2neon, MIT), which maps each intrinsic to NEON. The precise variants are on so that results match
// x86 where NEON differs: min/max with a NaN operand (PS2 values that are NaN to an x86 or ARM processor are ordinary
// large numbers to the game), reciprocals, square roots and dot products. _mm_setcsr's rounding mode and FTZ/DAZ map
// to FPCR (FZ covers both).

#if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm__) || defined(_M_ARM)
#define PS2X_SIMD_SSE2NEON 1
#endif

#if defined(PS2X_SIMD_SSE2NEON) || (defined(USE_SSE2NEON) && !defined(__EMSCRIPTEN__))
#ifndef SSE2NEON_PRECISE_MINMAX
#define SSE2NEON_PRECISE_MINMAX 1
#endif
#ifndef SSE2NEON_PRECISE_DIV
#define SSE2NEON_PRECISE_DIV 1
#endif
// 32-bit ARM only: there it makes the square root more exact, but on 64-bit ARM it replaces the exact fsqrt (what
// x86's sqrtps gives) with an estimate and two refinements, which are a bit off and broke VU1 geometry.
#if !defined(SSE2NEON_PRECISE_SQRT) && !(defined(__aarch64__) || defined(_M_ARM64))
#define SSE2NEON_PRECISE_SQRT 1
#endif
#ifndef SSE2NEON_PRECISE_DP
#define SSE2NEON_PRECISE_DP 1
#endif
#include "../third_party/sse2neon/sse2neon.h"
#elif defined(_MSC_VER)
#include <intrin.h>
#else
#include <immintrin.h> // SSE/AVX
#include <smmintrin.h> // SSE4.1
#endif

#endif // PS2_SIMD_H
