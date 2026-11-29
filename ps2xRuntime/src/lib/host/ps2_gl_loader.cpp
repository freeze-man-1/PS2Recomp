// Fills the GL function pointers of runtime/ps2_gl.h (PS2X_GL_LOADER builds).
#include "runtime/ps2_gl.h"

#include <SDL3/SDL.h>

namespace ps2x::gl
{
    TextureBarrierFn textureBarrier()
    {
        auto fn = reinterpret_cast<TextureBarrierFn>(SDL_GL_GetProcAddress("glTextureBarrier"));
        if (!fn)
            fn = reinterpret_cast<TextureBarrierFn>(SDL_GL_GetProcAddress("glTextureBarrierNV"));
        return fn;
    }
}

#if defined(PS2X_GL_LOADER)

#define PS2X_GL_DEFINE(name, type) type ps2x_##name = nullptr;
PS2X_GL_FUNCTIONS(PS2X_GL_DEFINE)
#undef PS2X_GL_DEFINE

namespace ps2x::gl
{
    bool load(std::string *missing)
    {
        bool ok = true;
#define PS2X_GL_LOAD(name, type)                                                                   \
    ps2x_##name = reinterpret_cast<type>(SDL_GL_GetProcAddress(#name));                            \
    if (!ps2x_##name)                                                                              \
    {                                                                                              \
        ok = false;                                                                                \
        if (missing)                                                                               \
            *missing += (missing->empty() ? "" : " ") + std::string(#name);                        \
    }
        PS2X_GL_FUNCTIONS(PS2X_GL_LOAD)
#undef PS2X_GL_LOAD
        return ok;
    }
}
#endif
