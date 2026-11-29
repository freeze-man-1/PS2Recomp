// The uncommon guest memory accesses: everything but main memory below its end (see ps2_runtime_macros.h).
#include "ps2_runtime_macros.h"
#include "ps2_runtime.h"

// Why the inline form is exact: nothing below the end of main memory is special, and there the offset is the address itself.
static_assert(PS2_BIOS_BASE >= PS2_RAM_SIZE && PS2_SCRATCHPAD_BASE >= PS2_RAM_SIZE && PS2_IO_BASE >= PS2_RAM_SIZE &&
              PS2_GS_PRIV_REG_BASE >= PS2_RAM_SIZE && PS2_VU0_DATA_BASE >= PS2_RAM_SIZE && PS2_KSEG0_BASE >= PS2_RAM_SIZE);
static_assert(!Ps2IsSpecialAddress(0u) && !Ps2IsSpecialAddress(PS2_RAM_SIZE - 1u) && PS2_RAM_MASK == PS2_RAM_SIZE - 1u);

uint8_t Ps2SlowRead8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr) { return PS2_ANY_READ8(addr); }
void Ps2SlowWrite8(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr, uint8_t value) { PS2_ANY_WRITE8(addr, value); }
uint16_t Ps2SlowRead16(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr) { return PS2_ANY_READ16(addr); }
void Ps2SlowWrite16(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr, uint16_t value) { PS2_ANY_WRITE16(addr, value); }
uint32_t Ps2SlowRead32(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr) { return PS2_ANY_READ32(addr); }
void Ps2SlowWrite32(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr, uint32_t value) { PS2_ANY_WRITE32(addr, value); }
uint64_t Ps2SlowRead64(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr) { return PS2_ANY_READ64(addr); }
void Ps2SlowWrite64(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr, uint64_t value) { PS2_ANY_WRITE64(addr, value); }
__m128i Ps2SlowRead128(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr) { return PS2_ANY_READ128(addr); }
void Ps2SlowWrite128(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime, uint32_t addr, __m128i value) { PS2_ANY_WRITE128(addr, value); }
