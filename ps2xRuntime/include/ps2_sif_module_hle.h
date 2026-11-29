#pragma once

// HLE for the EE-side loadfile/sysmem query helpers that otherwise spin in _lf_bind
// waiting for the IOP LOADFILE RPC server (0x80000006), which the IOP emulation does
// not provide. Not part of PS2_SYSCALL_LIST/PS2_STUB_LIST; bind per game with
// PS2Runtime::replaceFunction from a game override.

#include <cstdint>

class PS2Runtime;
struct R5900Context;

namespace ps2_sif_module_hle
{
    // int sceSifSearchModuleByName(const char *name) -> module id, or -202 (KE_UNKNOWN_MODULE)
    void sceSifSearchModuleByName(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    // int sceSifSearchModuleByAddress(const void *addr) -> -202 (no address tracking)
    void sceSifSearchModuleByAddress(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    // int sceSifUnloadModule(int modid) -> modid, or -202
    void sceSifUnloadModule(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    // IOP memory queries (2 MB IOP RAM model)
    void sceSifQueryMemSize(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void sceSifQueryMaxFreeMemSize(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void sceSifQueryTotalFreeMemSize(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
}
