// Debug-UI hooks for the SDL3 host backend (Dear ImGui SDL3 platform + OpenGL ES 3 renderer).
// Linked only with PS2X_ENABLE_DEBUG_UI.
#include "ps2_host_backend.h"
#include "host_sdl3_internal.h"

#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_opengl3.h"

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

    void debugUiEnd()
    {
        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    }
}
