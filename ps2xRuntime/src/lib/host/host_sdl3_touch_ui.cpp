// Touch controls, drawn: a DualShock 2 made of vector shapes, the layout editor and the settings rows
// (host_sdl3_touch.h has the input side). Linked with the options overlay (ImGui).
#include "host_sdl3_touch.h"
#include "host_sdl3_internal.h"
#include "runtime/ps2_settings.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace ps2x::host::sdl3::touchui
{
    namespace
    {
        using namespace ps2x::host::sdl3::touch;

        // The PS2 pad's colours: the symbols on dark buttons, a grey shell.
        constexpr ImVec4 kTriangle{0.36f, 0.82f, 0.66f, 1.0f};
        constexpr ImVec4 kCircle{0.93f, 0.36f, 0.42f, 1.0f};
        constexpr ImVec4 kCross{0.48f, 0.65f, 0.95f, 1.0f};
        constexpr ImVec4 kSquare{0.92f, 0.52f, 0.80f, 1.0f};

        float g_alpha = 0.6f;
        int g_selected = -1; // editor: the control being moved or sized
        bool g_dragging = false;
        ImVec2 g_dragOffset{};

        ImU32 col(float r, float g, float b, float a) { return ImGui::GetColorU32(ImVec4(r, g, b, a * g_alpha)); }
        ImU32 col(const ImVec4 &c, float a) { return ImGui::GetColorU32(ImVec4(c.x, c.y, c.z, a * g_alpha)); }
        ImU32 shellFill(bool down) { return down ? col(0.42f, 0.42f, 0.47f, 0.85f) : col(0.10f, 0.10f, 0.12f, 0.62f); }
        ImU32 rim() { return col(0.82f, 0.83f, 0.87f, 0.85f); }
        ImU32 ink() { return col(0.95f, 0.95f, 0.97f, 1.0f); }

        void text(ImDrawList *d, ImVec2 c, float size, ImU32 colour, const char *s)
        {
            ImFont *font = ImGui::GetFont();
            const ImVec2 sz = font->CalcTextSizeA(size, 1e9f, 0.0f, s);
            d->AddText(font, size, ImVec2(c.x - sz.x * 0.5f, c.y - sz.y * 0.5f), colour, s);
        }

        // One face button: a dark disc with its symbol in the symbol's colour (filled in that colour when held).
        void faceButton(ImDrawList *d, ImVec2 c, float r, int which, bool down)
        {
            const ImVec4 &tint = which == 0 ? kTriangle : which == 1 ? kCircle : which == 2 ? kCross : kSquare;
            d->AddCircleFilled(c, r, down ? col(tint, 0.55f) : shellFill(false), 32);
            d->AddCircle(c, r, rim(), 32, std::max(1.0f, r * 0.07f));
            const ImU32 sym = down ? ink() : col(tint, 1.0f);
            const float s = r * 0.48f, t = std::max(1.5f, r * 0.13f);
            switch (which)
            {
            case 0:
                d->AddTriangle(ImVec2(c.x, c.y - s), ImVec2(c.x + s * 0.95f, c.y + s * 0.62f),
                               ImVec2(c.x - s * 0.95f, c.y + s * 0.62f), sym, t);
                break;
            case 1:
                d->AddCircle(c, s * 0.85f, sym, 28, t);
                break;
            case 2:
                d->AddLine(ImVec2(c.x - s * 0.75f, c.y - s * 0.75f), ImVec2(c.x + s * 0.75f, c.y + s * 0.75f), sym, t);
                d->AddLine(ImVec2(c.x + s * 0.75f, c.y - s * 0.75f), ImVec2(c.x - s * 0.75f, c.y + s * 0.75f), sym, t);
                break;
            default:
                d->AddRect(ImVec2(c.x - s * 0.7f, c.y - s * 0.7f), ImVec2(c.x + s * 0.7f, c.y + s * 0.7f), sym, 0.0f, 0, t);
                break;
            }
        }

        void drawFace(ImDrawList *d, const Rect &b, uint8_t bits)
        {
            const ImVec2 c(b.x + b.w * 0.5f, b.y + b.h * 0.5f);
            const float half = b.w * 0.5f, r = half * 0.30f;
            constexpr float kPos[4][2] = {{0.0f, -0.6f}, {0.6f, 0.0f}, {0.0f, 0.6f}, {-0.6f, 0.0f}};
            for (int k = 0; k < 4; ++k)
                faceButton(d, ImVec2(c.x + kPos[k][0] * half, c.y + kPos[k][1] * half), r, k, (bits >> k) & 1u);
        }

        // The DualShock 2's D-pad: four arrow-ended pads in a round recess, each pointing inwards.
        void drawDPad(ImDrawList *d, const Rect &b, uint8_t bits)
        {
            const ImVec2 c(b.x + b.w * 0.5f, b.y + b.h * 0.5f);
            const float r = b.w * 0.5f;
            d->AddCircleFilled(c, r * 0.98f, col(0.06f, 0.06f, 0.07f, 0.35f), 40);
            d->AddCircle(c, r * 0.98f, col(0.82f, 0.83f, 0.87f, 0.35f), 40, std::max(1.0f, r * 0.03f));
            // Directions: up, down, left, right as (dx, dy) unit vectors; bit order 1 up, 2 down, 4 left, 8 right.
            constexpr float kDir[4][2] = {{0, -1}, {0, 1}, {-1, 0}, {1, 0}};
            for (int k = 0; k < 4; ++k)
            {
                const float ux = kDir[k][0], uy = kDir[k][1]; // outward
                const float vx = -uy, vy = ux;                // across
                const float w = r * 0.25f, inner = r * 0.22f, tip = r * 0.10f, outer = r * 0.90f;
                auto P = [&](float along, float acrossAmt) {
                    return ImVec2(c.x + ux * along + vx * acrossAmt, c.y + uy * along + vy * acrossAmt);
                };
                const ImVec2 pts[5] = {P(tip, 0.0f), P(inner + w * 0.5f, w), P(outer, w), P(outer, -w), P(inner + w * 0.5f, -w)};
                const bool down = (bits >> k) & 1u;
                d->AddConvexPolyFilled(pts, 5, shellFill(down));
                d->AddPolyline(pts, 5, rim(), ImDrawFlags_Closed, std::max(1.0f, r * 0.035f));
                // A small arrow on each pad.
                const float a = r * 0.11f, m = r * 0.62f;
                d->AddTriangleFilled(P(m + a, 0.0f), P(m - a * 0.6f, a), P(m - a * 0.6f, -a), down ? ink() : col(0.82f, 0.83f, 0.87f, 0.9f));
            }
        }

        // An analog stick: the ring it sits in and the thumb cap, ridged at the edge and dished in the middle.
        void drawStick(ImDrawList *d, const Rect &b, const float *pos, bool down)
        {
            const ImVec2 c(b.x + b.w * 0.5f, b.y + b.h * 0.5f);
            const float r = b.w * 0.5f;
            d->AddCircleFilled(c, r, col(0.06f, 0.06f, 0.07f, 0.40f), 48);
            d->AddCircle(c, r, rim(), 48, std::max(1.0f, r * 0.04f));
            const ImVec2 k(c.x + pos[0] * r * 0.75f, c.y + pos[1] * r * 0.75f);
            const float kr = r * 0.48f;
            d->AddCircleFilled(k, kr, down ? col(0.40f, 0.40f, 0.45f, 0.95f) : col(0.22f, 0.22f, 0.25f, 0.85f), 40);
            d->AddCircle(k, kr, rim(), 40, std::max(1.0f, kr * 0.08f));
            for (int i = 0; i < 24; ++i) // the ridged rubber edge
            {
                const float a = i * 6.2831853f / 24.0f;
                d->AddCircleFilled(ImVec2(k.x + std::cos(a) * kr * 0.82f, k.y + std::sin(a) * kr * 0.82f), kr * 0.05f,
                                   col(0.75f, 0.76f, 0.80f, 0.55f), 6);
            }
            d->AddCircleFilled(k, kr * 0.58f, down ? col(0.30f, 0.30f, 0.34f, 0.95f) : col(0.14f, 0.14f, 0.16f, 0.9f), 32);
        }

        void drawShoulder(ImDrawList *d, const Rect &b, const char *label, bool down)
        {
            const ImVec2 a(b.x, b.y), z(b.x + b.w, b.y + b.h);
            d->AddRectFilled(a, z, shellFill(down), b.h * 0.45f);
            d->AddRect(a, z, rim(), b.h * 0.45f, 0, std::max(1.0f, b.h * 0.06f));
            text(d, ImVec2(b.x + b.w * 0.5f, b.y + b.h * 0.5f), b.h * 0.52f, ink(), label);
        }

        void drawPill(ImDrawList *d, const Rect &b, bool start, bool down)
        {
            const ImVec2 a(b.x, b.y), z(b.x + b.w, b.y + b.h);
            d->AddRectFilled(a, z, shellFill(down), b.h * 0.5f);
            d->AddRect(a, z, rim(), b.h * 0.5f, 0, std::max(1.0f, b.h * 0.07f));
            // The PS2's own marks: a bar for Select, an arrowhead for Start, with the word beside them.
            const float s = b.h * 0.2f, ix = b.x + b.h * 0.6f, cy = b.y + b.h * 0.5f;
            if (start)
                d->AddTriangleFilled(ImVec2(ix - s, cy - s), ImVec2(ix + s, cy), ImVec2(ix - s, cy + s), ink());
            else
                d->AddRectFilled(ImVec2(ix - s, cy - s * 0.55f), ImVec2(ix + s, cy + s * 0.55f), ink(), s * 0.3f);
            // The word in the room right of the mark.
            text(d, ImVec2((ix + s + b.x + b.w - b.h * 0.3f) * 0.5f, cy), b.h * 0.4f, ink(), start ? "START" : "SELECT");
        }

        void drawRound(ImDrawList *d, const Rect &b, Id id, bool down)
        {
            const ImVec2 c(b.x + b.w * 0.5f, b.y + b.h * 0.5f);
            const float r = b.w * 0.5f, t = std::max(1.5f, r * 0.11f), s = r * 0.45f;
            d->AddCircleFilled(c, r, shellFill(down), 32);
            d->AddCircle(c, r, rim(), 32, std::max(1.0f, r * 0.07f));
            const ImU32 k = ink();
            switch (id)
            {
            case Id::Menu: // three bars
                for (int i = -1; i <= 1; ++i)
                    d->AddLine(ImVec2(c.x - s, c.y + i * s * 0.6f), ImVec2(c.x + s, c.y + i * s * 0.6f), k, t);
                break;
            case Id::SaveState: // an arrow down into a tray
            case Id::LoadState: // an arrow up out of it
            {
                const bool save = id == Id::SaveState;
                d->AddLine(ImVec2(c.x - s, c.y + s * 0.35f), ImVec2(c.x - s, c.y + s), k, t);
                d->AddLine(ImVec2(c.x - s, c.y + s), ImVec2(c.x + s, c.y + s), k, t);
                d->AddLine(ImVec2(c.x + s, c.y + s), ImVec2(c.x + s, c.y + s * 0.35f), k, t);
                const float top = c.y - s, bottom = c.y + s * 0.45f, head = s * 0.45f;
                d->AddLine(ImVec2(c.x, top), ImVec2(c.x, bottom), k, t);
                const float hy = save ? bottom : top, dir = save ? -1.0f : 1.0f;
                d->AddLine(ImVec2(c.x, hy), ImVec2(c.x - head, hy + dir * head), k, t);
                d->AddLine(ImVec2(c.x, hy), ImVec2(c.x + head, hy + dir * head), k, t);
                break;
            }
            case Id::FastForward: // two arrowheads
                for (int i = 0; i < 2; ++i)
                {
                    const float x0 = c.x - s * 0.95f + i * s * 0.95f;
                    d->AddTriangleFilled(ImVec2(x0, c.y - s * 0.7f), ImVec2(x0 + s * 0.95f, c.y), ImVec2(x0, c.y + s * 0.7f), k);
                }
                break;
            case Id::StateSlot: // the slot number under a small "SLOT"
            {
                char n[4];
                std::snprintf(n, sizeof(n), "%d", stateSlot());
                text(d, ImVec2(c.x, c.y - r * 0.32f), r * 0.36f, k, "SLOT");
                text(d, ImVec2(c.x, c.y + r * 0.18f), r * 0.85f, k, n);
                break;
            }
            default:
                text(d, c, r * 0.8f, k, id == Id::L3 ? "L3" : "R3");
                break;
            }
        }

        void drawControl(ImDrawList *d, Id id, const Layout &l, const View &v)
        {
            const Rect b = bounds(id, l);
            const int i = static_cast<int>(id);
            switch (info(id).shape)
            {
            case Shape::DPad:
                drawDPad(d, b, v.dpad);
                break;
            case Shape::Face:
                drawFace(d, b, v.face);
                break;
            case Shape::Stick:
                drawStick(d, b, v.stick[id == Id::LStick ? 0 : 1], v.pressed[i]);
                break;
            case Shape::Shoulder:
                drawShoulder(d, b, info(id).label, v.pressed[i]);
                break;
            case Shape::Pill:
                drawPill(d, b, id == Id::Start, v.pressed[i]);
                break;
            case Shape::Round:
                drawRound(d, b, id, v.pressed[i]);
                break;
            }
        }

        bool hit(const Rect &b, ImVec2 p)
        {
            const float pad = std::max(b.w, b.h) * 0.08f;
            return p.x >= b.x - pad && p.x <= b.x + b.w + pad && p.y >= b.y - pad && p.y <= b.y + b.h + pad;
        }
    }

    void draw()
    {
        if (!visible())
            return;
        ImDrawList *d = ImGui::GetBackgroundDrawList();
        const Layout &l = layout();
        const View v = view();
        const bool edit = editing();
        for (int i = 0; i < kCount; ++i)
        {
            if (!l.e[i].shown && !edit)
                continue;
            g_alpha = opacity() * (l.e[i].shown ? 1.0f : 0.35f);
            if (edit)
                g_alpha = l.e[i].shown ? std::max(0.75f, opacity()) : 0.35f;
            drawControl(d, static_cast<Id>(i), l, v);
            if (edit && i == g_selected)
            {
                const Rect b = bounds(static_cast<Id>(i), l);
                d->AddRect(ImVec2(b.x - 4, b.y - 4), ImVec2(b.x + b.w + 4, b.y + b.h + 4), IM_COL32(255, 210, 60, 255), 6.0f, 0, 3.0f);
            }
        }
    }

    bool drawEditor()
    {
        Layout &l = layout();
        const Rect safe = safeArea();
        ImGuiIO &io = ImGui::GetIO();
        bool done = false;

        // Moving: press on a control and drag it. Taps on the toolbar go to the toolbar.
        const bool overWindow = ImGui::IsWindowHovered(ImGuiHoveredFlags_AnyWindow) || ImGui::IsAnyItemActive();
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !overWindow)
        {
            g_dragging = false;
            for (int i = kCount - 1; i >= 0; --i) // small controls are later in the list and sit on top
            {
                const Rect b = bounds(static_cast<Id>(i), l);
                if (hit(b, io.MousePos))
                {
                    g_selected = i;
                    g_dragging = true;
                    g_dragOffset = ImVec2(io.MousePos.x - (b.x + b.w * 0.5f), io.MousePos.y - (b.y + b.h * 0.5f));
                    break;
                }
            }
        }
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left))
            g_dragging = false;
        if (g_dragging && g_selected >= 0 && safe.w > 0.0f && safe.h > 0.0f)
        {
            Element &e = l.e[g_selected];
            e.x = std::clamp((io.MousePos.x - g_dragOffset.x - safe.x) / safe.w, 0.0f, 1.0f);
            e.y = std::clamp((io.MousePos.y - g_dragOffset.y - safe.y) / safe.h, 0.0f, 1.0f);
        }

        // The toolbar: in the middle of the picture (the top part in portrait), movable.
        const ImGuiViewport *vp = ImGui::GetMainViewport();
        const float scale = std::clamp(std::min(vp->Size.x, vp->Size.y) / 720.0f, 1.0f, 3.0f);
        ImGui::PushFont(nullptr, 22.0f * scale);
        // Finger-sized buttons and boxes.
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(14.0f * scale, 10.0f * scale));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(12.0f * scale, 12.0f * scale));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(16.0f * scale, 14.0f * scale));
        ImGui::PushStyleVar(ImGuiStyleVar_GrabMinSize, 24.0f * scale);
        ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0.25f, 0.27f, 0.33f, 1.0f));
        const ImVec2 at(vp->Pos.x + vp->Size.x * 0.5f, vp->Pos.y + (portrait() ? vp->Size.x * 0.375f : vp->Size.y * 0.42f));
        ImGui::SetNextWindowPos(at, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
        ImGui::SetNextWindowBgAlpha(0.85f);
        if (ImGui::Begin(portrait() ? "Touch layout (portrait)" : "Touch layout (landscape)", nullptr,
                         ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoCollapse))
        {
            if (g_selected < 0)
                ImGui::TextUnformatted("Drag a control to move it. Tap one to size or hide it.\nDimmed controls are hidden: tap one to show it.");
            else
            {
                Element &e = l.e[g_selected];
                ImGui::Text("%s", info(static_cast<Id>(g_selected)).label);
                int pct = static_cast<int>(std::lround(e.size * 100.0f));
                if (ImGui::Button(" - "))
                    pct -= 2;
                ImGui::SameLine();
                ImGui::SetNextItemWidth(220.0f * scale);
                ImGui::SliderInt("##size", &pct, 4, 80, "Size %d");
                ImGui::SameLine();
                if (ImGui::Button(" + "))
                    pct += 2;
                e.size = std::clamp(pct, 4, 80) / 100.0f;
                ImGui::Checkbox("Shown", &e.shown);
                ImGui::SameLine();
                if (ImGui::Button("Reset this one"))
                    e = defaults(portrait()).e[g_selected];
            }
            ImGui::Separator();
            if (ImGui::Button("Reset all"))
                l = defaults(portrait());
            ImGui::SameLine();
            if (ImGui::Button("Done"))
                done = true;
            ImGui::TextDisabled("Turn the device to edit the %s layout.", portrait() ? "landscape" : "portrait");
        }
        ImGui::End();
        ImGui::PopStyleColor();
        ImGui::PopStyleVar(4);
        ImGui::PopFont();
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false))
            done = true;
        if (done)
        {
            g_selected = -1;
            g_dragging = false;
            saveLayout();
        }
        return done;
    }

    bool drawSettings(settings::Settings &s)
    {
        bool changed = false, edit = false;
        static const char *const kModes[] = {"Automatic", "Always", "Never"};
        static const char *const kModeIds[] = {"auto", "on", "off"};
        const std::string mode = s.get("input.touch_overlay", "auto");
        int m = mode == "on" ? 1 : mode == "off" ? 2 : 0;
        if (ImGui::Combo("Show touch controls", &m, kModes, 3))
        {
            s.set("input.touch_overlay", kModeIds[m]);
            changed = true;
        }
        ImGui::TextDisabled("Automatic: once the screen is touched, while no controller is connected.");
        int opacity = std::clamp(s.getInt("input.touch_opacity", 60), 10, 100);
        if (ImGui::SliderInt("Opacity", &opacity, 10, 100, "%d%%"))
        {
            s.setInt("input.touch_opacity", opacity);
            changed = true;
        }
        int size = std::clamp(s.getInt("input.touch_scale", 100), 50, 150);
        if (ImGui::SliderInt("Size", &size, 50, 150, "%d%%"))
        {
            s.setInt("input.touch_scale", size);
            changed = true;
        }
        bool hideInScenes = s.getBool("input.touch_hide_in_scenes", true);
        if (ImGui::Checkbox("Hide during movies and story scenes", &hideInScenes))
        {
            s.setBool("input.touch_hide_in_scenes", hideInScenes);
            changed = true;
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Touch the screen to bring them back for a few seconds.");
#if defined(__ANDROID__)
        bool haptics = s.getBool("input.touch_haptics", true);
        if (ImGui::Checkbox("Vibrate on press", &haptics))
        {
            s.setBool("input.touch_haptics", haptics);
            changed = true;
        }
#endif
        if (ImGui::Button("Edit layout..."))
            edit = true;
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Move, size, show or hide each control, including the save state,\n"
                              "load state, fast-forward and L3/R3 buttons (hidden at first).\n"
                              "Landscape and portrait each keep their own layout.");
        ImGui::SameLine();
        if (ImGui::Button("Restore default layout"))
        {
            s.eraseSection("touch_landscape");
            s.eraseSection("touch_portrait");
            s.erase("input.touch_opacity");
            s.erase("input.touch_scale");
            changed = true;
        }
        if (changed)
            reloadSettings();
        if (edit)
        {
            g_selected = -1;
            setEditing(true);
        }
        return changed || edit;
    }
}
