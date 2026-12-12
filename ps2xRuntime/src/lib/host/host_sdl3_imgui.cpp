// Debug-UI hooks for the SDL3 host backend (Dear ImGui SDL3 platform + OpenGL ES 3 renderer).
// Linked only with PS2X_ENABLE_DEBUG_UI.
#include "ps2_host_backend.h"
#include "host_sdl3_internal.h"

#include <cstring>

#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_opengl3.h"

#if defined(__EMSCRIPTEN__)
#include <GLES3/gl3.h>
#include <vector>
#endif

namespace ps2x::host
{
    namespace
    {
        bool g_active = false;
    }

    bool debugUiSetup()
    {
        if (g_active || !sdl3::window() || !sdl3::glContext())
        {
            return g_active;
        }
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        // No imgui.ini in the current folder (unwritable on a phone; the overlays keep no window state).
        ImGui::GetIO().IniFilename = nullptr;
        ImGui::StyleColorsDark();
        if (!ImGui_ImplSDL3_InitForOpenGL(sdl3::window(), sdl3::glContext()) ||
            !ImGui_ImplOpenGL3_Init("#version 300 es"))
        {
            ImGui::DestroyContext();
            return false;
        }
        sdl3::setEventHook(&ImGui_ImplSDL3_ProcessEvent);
        g_active = true;
        return true;
    }

    void debugUiShutdown()
    {
        if (!g_active)
        {
            return;
        }
        sdl3::setEventHook(nullptr);
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        g_active = false;
    }

    void debugUiBegin()
    {
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();
    }

#if defined(__EMSCRIPTEN__)
    namespace
    {
        // Web build: this thread's GL calls are proxied to the browser's main thread, and Emscripten's proxied
        // glTexSubImage2D copies width*height pixels as if packed, ignoring GL_UNPACK_ROW_LENGTH. The OpenGL3
        // backend uploads new glyphs with ROW_LENGTH = atlas width, so every glyph added after the first atlas
        // (the frame-rate digits, say) arrived scrambled. Upload those regions packed here instead.
        void uploadTextureUpdatesPacked(ImDrawData *drawData)
        {
            if (!drawData || !drawData->Textures)
                return;
            std::vector<unsigned char> packed;
            for (ImTextureData *tex : *drawData->Textures)
            {
                if (tex->Status != ImTextureStatus_WantUpdates || tex->TexID == ImTextureID_Invalid)
                    continue;
                GLint lastTexture = 0;
                glGetIntegerv(GL_TEXTURE_BINDING_2D, &lastTexture);
                glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(static_cast<intptr_t>(tex->TexID)));
                glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
                glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
                for (const ImTextureRect &r : tex->Updates)
                {
                    const size_t pitch = static_cast<size_t>(r.w) * static_cast<size_t>(tex->BytesPerPixel);
                    packed.resize(pitch * r.h);
                    for (int y = 0; y < r.h; ++y)
                        std::memcpy(packed.data() + pitch * static_cast<size_t>(y), tex->GetPixelsAt(r.x, r.y + y), pitch);
                    glTexSubImage2D(GL_TEXTURE_2D, 0, r.x, r.y, r.w, r.h, GL_RGBA, GL_UNSIGNED_BYTE, packed.data());
                }
                glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
                glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(lastTexture));
                tex->SetStatus(ImTextureStatus_OK);
            }
        }
    }
#endif

    void debugUiEnd()
    {
        ImGui::Render();
#if defined(__EMSCRIPTEN__)
        uploadTextureUpdatesPacked(ImGui::GetDrawData());
        sdl3::prepareOverlayOnlyTarget();
#endif
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    }
}
