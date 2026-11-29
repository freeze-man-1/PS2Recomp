// Debug-UI hooks for the raylib host backend (rlImGui). Linked only with PS2X_ENABLE_DEBUG_UI.
#include "ps2_host_backend.h"
#include "rlImGui.h"
#include "runtime/ps2_options_ui.h"

namespace ps2x::host
{
    bool debugUiSetup()
    {
        rlImGuiSetup(true);
        return true;
    }

    void debugUiShutdown() { rlImGuiShutdown(); }
    void debugUiBegin() { rlImGuiBegin(); }
    void debugUiEnd() { rlImGuiEnd(); }
}

// The options overlay is an SDL3-host feature.
namespace ps2x::options
{
    void applySaved() {}
    bool update() { return false; }
    void draw() {}
    void noteFrame(uint64_t, uint64_t) {}
}
