// raylib implementation of the host platform layer (ps2_host_backend.h).
#include "ps2_host_backend.h"
#include "raylib.h"

#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace ps2x::host
{
    namespace
    {
        Texture2D g_frameTex{};
        uint32_t g_texWidth = 0u;
        uint32_t g_texHeight = 0u;
        bool g_audioOpen = false;

        std::mutex g_soundMutex;
        std::unordered_map<SoundHandle, Sound> g_sounds;
        SoundHandle g_nextSound = 1u;

        int toRaylib(Key key)
        {
            switch (key)
            {
            case Key::Up: return KEY_UP;
            case Key::Down: return KEY_DOWN;
            case Key::Left: return KEY_LEFT;
            case Key::Right: return KEY_RIGHT;
            case Key::W: return KEY_W;
            case Key::A: return KEY_A;
            case Key::S: return KEY_S;
            case Key::D: return KEY_D;
            case Key::I: return KEY_I;
            case Key::J: return KEY_J;
            case Key::K: return KEY_K;
            case Key::L: return KEY_L;
            case Key::X: return KEY_X;
            case Key::C: return KEY_C;
            case Key::Z: return KEY_Z;
            case Key::V: return KEY_V;
            case Key::Q: return KEY_Q;
            case Key::E: return KEY_E;
            case Key::One: return KEY_ONE;
            case Key::Three: return KEY_THREE;
            case Key::Space: return KEY_SPACE;
            case Key::Escape: return KEY_ESCAPE;
            case Key::Enter: return KEY_ENTER;
            case Key::Tab: return KEY_TAB;
            case Key::LeftShift: return KEY_LEFT_SHIFT;
            case Key::RightShift: return KEY_RIGHT_SHIFT;
            case Key::LeftControl: return KEY_LEFT_CONTROL;
            case Key::RightControl: return KEY_RIGHT_CONTROL;
            case Key::Kp0: return KEY_KP_0;
            case Key::Kp1: return KEY_KP_1;
            case Key::F1: return KEY_F1;
            case Key::F9: return KEY_F9;
            case Key::Count: break;
            }
            return KEY_NULL;
        }

        int toRaylib(PadButton button)
        {
            switch (button)
            {
            case PadButton::DpadUp: return GAMEPAD_BUTTON_LEFT_FACE_UP;
            case PadButton::DpadDown: return GAMEPAD_BUTTON_LEFT_FACE_DOWN;
            case PadButton::DpadLeft: return GAMEPAD_BUTTON_LEFT_FACE_LEFT;
            case PadButton::DpadRight: return GAMEPAD_BUTTON_LEFT_FACE_RIGHT;
            case PadButton::South: return GAMEPAD_BUTTON_RIGHT_FACE_DOWN;
            case PadButton::East: return GAMEPAD_BUTTON_RIGHT_FACE_RIGHT;
            case PadButton::West: return GAMEPAD_BUTTON_RIGHT_FACE_LEFT;
            case PadButton::North: return GAMEPAD_BUTTON_RIGHT_FACE_UP;
            case PadButton::L1: return GAMEPAD_BUTTON_LEFT_TRIGGER_1;
            case PadButton::R1: return GAMEPAD_BUTTON_RIGHT_TRIGGER_1;
            case PadButton::L2: return GAMEPAD_BUTTON_LEFT_TRIGGER_2;
            case PadButton::R2: return GAMEPAD_BUTTON_RIGHT_TRIGGER_2;
            case PadButton::Select: return GAMEPAD_BUTTON_MIDDLE_LEFT;
            case PadButton::Start: return GAMEPAD_BUTTON_MIDDLE_RIGHT;
            case PadButton::L3: return GAMEPAD_BUTTON_LEFT_THUMB;
            case PadButton::R3: return GAMEPAD_BUTTON_RIGHT_THUMB;
            case PadButton::Count: break;
            }
            return GAMEPAD_BUTTON_UNKNOWN;
        }

        int toRaylib(PadAxis axis)
        {
            switch (axis)
            {
            case PadAxis::LeftX: return GAMEPAD_AXIS_LEFT_X;
            case PadAxis::LeftY: return GAMEPAD_AXIS_LEFT_Y;
            case PadAxis::RightX: return GAMEPAD_AXIS_RIGHT_X;
            case PadAxis::RightY: return GAMEPAD_AXIS_RIGHT_Y;
            case PadAxis::Count: break;
            }
            return GAMEPAD_AXIS_LEFT_X;
        }
    }

    bool initWindow(const WindowConfig &config)
    {
        if (config.resizable)
        {
            SetConfigFlags(FLAG_WINDOW_RESIZABLE);
        }
        InitWindow(config.width, config.height, config.title);
        if (config.audio)
        {
            InitAudioDevice();
            g_audioOpen = IsAudioDeviceReady();
        }
        SetTargetFPS(60);
        return IsWindowReady();
    }

    void closeWindow()
    {
        {
            std::lock_guard lock(g_soundMutex);
            for (auto &[handle, sound] : g_sounds)
            {
                StopSound(sound);
                UnloadSound(sound);
            }
            g_sounds.clear();
        }
        if (g_audioOpen && IsAudioDeviceReady())
        {
            CloseAudioDevice();
        }
        g_audioOpen = false;
        if (g_texWidth != 0u)
        {
            UnloadTexture(g_frameTex);
            g_texWidth = g_texHeight = 0u;
        }
        if (IsWindowReady())
        {
            CloseWindow();
        }
    }

    bool windowReady() { return IsWindowReady(); }

    void beginFrame()
    {
        // raylib polls input inside EndDrawing().
    }

    bool shouldClose() { return WindowShouldClose(); }

    void presentFrame(const uint8_t *rgba,
                      uint32_t texWidth,
                      uint32_t texHeight,
                      uint32_t srcWidth,
                      uint32_t srcHeight,
                      OverlayFn overlay,
                      void *user)
    {
        if (texWidth != g_texWidth || texHeight != g_texHeight)
        {
            if (g_texWidth != 0u)
            {
                UnloadTexture(g_frameTex);
            }
            Image blank = GenImageColor(static_cast<int>(texWidth), static_cast<int>(texHeight), BLANK);
            g_frameTex = LoadTextureFromImage(blank);
            UnloadImage(blank);
            g_texWidth = texWidth;
            g_texHeight = texHeight;
        }
        if (rgba)
        {
            UpdateTexture(g_frameTex, rgba);
        }

        BeginDrawing();
        ClearBackground(BLACK);
        const float srcW = static_cast<float>(std::max<uint32_t>(1u, srcWidth));
        const float srcH = static_cast<float>(std::max<uint32_t>(1u, srcHeight));
        const float screenW = static_cast<float>(GetScreenWidth());
        const float screenH = static_cast<float>(GetScreenHeight());
        const float scale = std::min(screenW / srcW, screenH / srcH);
        const float dstW = srcW * scale;
        const float dstH = srcH * scale;
        DrawTexturePro(g_frameTex,
                       Rectangle{0.0f, 0.0f, srcW, srcH},
                       Rectangle{(screenW - dstW) * 0.5f, (screenH - dstH) * 0.5f, dstW, dstH},
                       Vector2{0.0f, 0.0f}, 0.0f, WHITE);
        if (overlay)
        {
            overlay(user);
        }
        EndDrawing();
    }

    bool gpuAvailable() { return false; }
    bool gpuWorkerMakeCurrent() { return false; }

    void presentTexture(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, OverlayFn, void *) {}

    bool writePng(const char *path, const uint8_t *rgba, int width, int height)
    {
        Image img{};
        img.data = const_cast<uint8_t *>(rgba);
        img.width = width;
        img.height = height;
        img.mipmaps = 1;
        img.format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8;
        return ExportImage(img, path);
    }

    bool keyDown(Key key) { return IsWindowReady() && IsKeyDown(toRaylib(key)); }
    bool keyPressed(Key key) { return IsWindowReady() && IsKeyPressed(toRaylib(key)); }

    bool gamepadAvailable(int index) { return IsWindowReady() && IsGamepadAvailable(index); }
    bool gamepadButtonDown(int index, PadButton button) { return IsGamepadButtonDown(index, toRaylib(button)); }
    float gamepadAxis(int index, PadAxis axis) { return GetGamepadAxisMovement(index, toRaylib(axis)); }

    bool audioReady() { return g_audioOpen; }

    SoundHandle playPcm16(const int16_t *samples, size_t frames, int sampleRate, int channels, float pitch, float volume)
    {
        if (!g_audioOpen || !samples || frames == 0u || channels < 1 || channels > 2)
        {
            return 0u;
        }
        Wave wave{};
        wave.frameCount = static_cast<unsigned int>(frames);
        wave.sampleRate = static_cast<unsigned int>(sampleRate);
        wave.sampleSize = 16u;
        wave.channels = static_cast<unsigned int>(channels);
        wave.data = const_cast<int16_t *>(samples);
        Sound sound = LoadSoundFromWave(wave); // copies the samples
        if (sound.frameCount == 0u)
        {
            return 0u;
        }
        SetSoundPitch(sound, pitch);
        SetSoundVolume(sound, volume);
        PlaySound(sound);

        std::lock_guard lock(g_soundMutex);
        // Reap finished voices so the map does not grow without bound.
        for (auto it = g_sounds.begin(); it != g_sounds.end();)
        {
            if (!IsSoundPlaying(it->second))
            {
                UnloadSound(it->second);
                it = g_sounds.erase(it);
            }
            else
            {
                ++it;
            }
        }
        SoundHandle handle = g_nextSound++;
        if (handle == 0u) // skip 0 (failure value) on wrap-around
        {
            handle = g_nextSound++;
        }
        g_sounds.emplace(handle, sound);
        return handle;
    }

    bool soundPlaying(SoundHandle handle)
    {
        std::lock_guard lock(g_soundMutex);
        const auto it = g_sounds.find(handle);
        return it != g_sounds.end() && IsSoundPlaying(it->second);
    }

    void streamPcm16(const int16_t *stereo, size_t frames)
    {
        (void)stereo;
        (void)frames;
    }

    void stopSound(SoundHandle handle)
    {
        std::lock_guard lock(g_soundMutex);
        const auto it = g_sounds.find(handle);
        if (it == g_sounds.end())
        {
            return;
        }
        StopSound(it->second);
        UnloadSound(it->second);
        g_sounds.erase(it);
    }

    // Player settings are an SDL3-host feature; raylib keeps its defaults.
    void applyDisplay(const DisplaySettings &) {}
    void setMasterVolume(float volume) { SetMasterVolume(std::clamp(volume, 0.0f, 1.0f)); }
    void setKeyBinding(Key, int) {}
    int keyBinding(Key key) { return toRaylib(key); }
    void setPadBinding(PadButton, int) {}
    int padBinding(PadButton) { return -1; }
    void setStickDeadzone(float) {}
    void setGameInputBlocked(bool) {}
    bool optionsHotkeyPressed() { return false; }
    bool fastForwardKeyDown() { return false; }
    void noteVideoFrame() {}
    void setStoryScene(bool) {}
    bool fastForwardKeyPressed() { return false; }
    bool leaveFullscreenPressed() { return false; }
    void showErrorDialog(const char *, const char *) {}
}
