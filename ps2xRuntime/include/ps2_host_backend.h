#pragma once

// Backend-neutral host platform layer: window + frame presentation, input, one-shot PCM audio,
// PNG frame dumps and the debug-UI (Dear ImGui) frame hooks.
//
// Implementations (selected with the PS2X_HOST_BACKEND CMake option):
//   src/lib/host/host_raylib.cpp  raylib 5.5 (desktop default, Vita, Android)
//   src/lib/host/host_sdl3.cpp    SDL3 + SDL_Renderer (desktop; Emscripten-capable)
//
// Threading: window, presentation, audio-device and debug-UI calls belong to the host (main)
// thread. Input queries (keyDown, gamepad*) are also made from the guest GameThread; backends
// must make those safe to call concurrently with the host thread's event processing.

#include <cstddef>
#include <cstdint>

namespace ps2x::host
{
    struct WindowConfig
    {
        const char *title = "PS2";
        int width = 1280;
        int height = 720;
        bool resizable = true;
        bool hidden = false; // no visible window (tools that only render off screen)
        bool audio = true;
    };

    // Window lifecycle. initWindow also opens the audio device when config.audio is set.
    bool initWindow(const WindowConfig &config);
    void closeWindow();
    bool windowReady();

    // Host-thread frame loop: beginFrame() processes pending window/input events and must run
    // once per iteration before shouldClose()/presentFrame().
    void beginFrame();
    bool shouldClose();

    using OverlayFn = void (*)(void *user);

    // Uploads an RGBA8 frame (texWidth x texHeight, tightly packed) and draws its top-left
    // srcWidth x srcHeight region letterboxed into the window, then calls overlay (debug UI)
    // and presents. Paces the loop to the display refresh (or ~60 Hz without vsync).
    void presentFrame(const uint8_t *rgba,
                      uint32_t texWidth,
                      uint32_t texHeight,
                      uint32_t srcWidth,
                      uint32_t srcHeight,
                      OverlayFn overlay,
                      void *user);

    // True when the host owns a GLES 3.0 (WebGL2) context current on the host thread that GPU
    // rendering paths may use. False for hosts without one (raylib).
    bool gpuAvailable();

    // Makes a second GLES context, sharing textures/buffers/syncs with the presentation
    // context, current on the calling thread without a surface (it renders only into
    // framebuffer objects). For a GPU rasterizer driven from the guest's GS thread. Call once
    // per thread; false when unsupported.
    bool gpuWorkerMakeCurrent();

    // Like presentFrame(), but draws the srcWidth x srcHeight region at (srcX, srcY) of an
    // existing GL texture (name glTexture) owned by the caller. Texture row 0 is the top row
    // unless flipY.
    void presentTexture(uint32_t glTexture,
                        uint32_t texWidth,
                        uint32_t texHeight,
                        uint32_t srcX,
                        uint32_t srcY,
                        uint32_t srcWidth,
                        uint32_t srcHeight,
                        bool flipY,
                        OverlayFn overlay,
                        void *user);

    // Writes an RGBA8 image as PNG. Safe from any thread.
    bool writePng(const char *path, const uint8_t *rgba, int width, int height);

    enum class Key : uint8_t
    {
        Up,
        Down,
        Left,
        Right,
        W,
        A,
        S,
        D,
        X,
        C,
        Z,
        V,
        Q,
        E,
        One,
        Three,
        Space,
        Escape,
        Enter,
        Tab,
        LeftShift,
        RightShift,
        LeftControl,
        RightControl,
        Kp0,
        Kp1,
        F1,
        I,
        J,
        K,
        L,
        F9,
        Count
    };

    bool keyDown(Key key);
    // True once per press (edge since the previous beginFrame()). Host thread only.
    bool keyPressed(Key key);

    // Standard (Xbox-layout) gamepad naming; South = PS2 Cross, East = Circle, etc.
    enum class PadButton : uint8_t
    {
        DpadUp,
        DpadDown,
        DpadLeft,
        DpadRight,
        South,
        East,
        West,
        North,
        L1,
        R1,
        L2,
        R2,
        Select,
        Start,
        L3,
        R3,
        Count
    };

    enum class PadAxis : uint8_t
    {
        LeftX,
        LeftY,
        RightX,
        RightY,
        Count
    };

    constexpr int kMaxGamepads = 4;
    bool gamepadAvailable(int index);
    bool gamepadButtonDown(int index, PadButton button);
    float gamepadAxis(int index, PadAxis axis); // -1..1

    // One-shot PCM voices (mono/stereo s16). Returns 0 on failure.
    using SoundHandle = uint32_t;
    bool audioReady();
    SoundHandle playPcm16(const int16_t *samples,
                          size_t frames,
                          int sampleRate,
                          int channels,
                          float pitch,
                          float volume);
    bool soundPlaying(SoundHandle handle);
    // The emulated SPU2's continuous output: interleaved stereo s16 at 48 kHz, appended to one long-lived stream.
    void streamPcm16(const int16_t *stereo, size_t frames);
    void stopSound(SoundHandle handle);

    // Debug UI: Dear ImGui platform/renderer backend for the current window. Call debugUiBegin()
    // / debugUiEnd() around ImGui widget code inside a presentFrame() overlay. No-ops when the
    // runtime is built without PS2X_ENABLE_DEBUG_UI.
    bool debugUiSetup();
    void debugUiShutdown();
    void debugUiBegin();
    void debugUiEnd();

    // Player-facing display, audio and input settings (the in-game options). Host thread only. Backends that cannot
    // honour one ignore it (raylib keeps its defaults).
    enum class WindowMode : uint8_t
    {
        Windowed,
        Borderless, // desktop-sized fullscreen window
        Fullscreen, // exclusive fullscreen at fullscreenWidth x fullscreenHeight (0 = desktop mode)
    };
    enum class Scaling : uint8_t
    {
        Aspect43,  // 4:3, as a television shows the PS2's picture
        Source,    // the frame's own pixel aspect (640x448 looks a little wide)
        Integer43, // 4:3 at a whole multiple of the frame's height, black borders around
        Stretch,   // fill the window
    };
    struct DisplaySettings
    {
        WindowMode mode = WindowMode::Windowed;
        int windowWidth = 1280;
        int windowHeight = 960;
        int fullscreenWidth = 0;
        int fullscreenHeight = 0;
        int fullscreenRefresh = 0; // Hz; 0 = any
        bool vsync = true;
        Scaling scaling = Scaling::Aspect43;
        bool smooth = true; // bilinear filtering of the presented picture (false: nearest)
    };
    void applyDisplay(const DisplaySettings &settings);
    void setMasterVolume(float volume); // 0..1 (whole output)
    // Remaps a keyboard slot (the Key values the pad reads) to a backend scancode; -1 restores the default.
    void setKeyBinding(Key key, int scancode);
    int keyBinding(Key key);
    // Remaps a pad slot to a backend gamepad button (backend-defined code; -1 restores the default).
    void setPadBinding(PadButton button, int code);
    int padBinding(PadButton button);
    void setStickDeadzone(float deadzone); // 0..0.9 of full deflection
    // While blocked, keyDown / gamepad queries report nothing pressed (the options overlay has the input).
    void setGameInputBlocked(bool blocked);
    // True once per press of the options hotkey (F10, or the gamepad's Guide button). Host thread only.
    bool optionsHotkeyPressed();
    // The fast-forward key (` , the key left of 1): held now, and true once per press. Host thread only.
    bool fastForwardKeyDown();
    bool fastForwardKeyPressed();
    // True once per Escape press while the window is fullscreen. That press is kept from the game (no Circle).
    bool leaveFullscreenPressed();
    // What the game is showing, for the touch controls (hidden during movies and story scenes until the screen is
    // touched). Any thread.
    void noteVideoFrame();         // a movie picture was decoded (sceMpegGetPicture)
    void setStoryScene(bool on);   // a game override: a story scene (cut-scene) runs
    // A message box for errors a player must see (no console on Windows). Works before initWindow().
    void showErrorDialog(const char *title, const char *message);
}
