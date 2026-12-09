#pragma once

// User settings shared by the launcher and the runtime: one INI file (settings.ini) in the config folder.
//
//   Config folder: PS2X_CONFIG_DIR, else the executable's folder when a file named portable.txt sits beside it, else
//                  %APPDATA%\<app> (Windows), ~/Library/Application Support/<app> (macOS),
//                  $XDG_CONFIG_HOME/<app> or ~/.config/<app> (others).
//   Data folder:   PS2X_DATA_DIR, else the config folder when portable, else %LOCALAPPDATA%\<app> (Windows),
//                  ~/Library/Application Support/<app> (macOS), $XDG_DATA_HOME/<app> or ~/.local/share/<app> (others).
//
// The file is "[section]" headers and "key = value" lines; values are kept as text and read through typed getters with
// a default, so an older file without a key still works. Environment variables (PS2X_*) win over the file: see
// applyToEnvironment().
//
// Only the standard library is used, so tools without the runtime (the launcher) can compile this file on its own.

#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace ps2x::settings
{
    inline constexpr const char *kAppName = "sfc-recomp";

    std::filesystem::path executableDir();
    bool portable();
    std::filesystem::path configDir();
    std::filesystem::path dataDir();
    std::filesystem::path settingsPath(); // configDir() / "settings.ini"

    class Settings
    {
    public:
        // Keys are "section.name".
        std::string get(const std::string &key, const std::string &fallback = {}) const;
        int getInt(const std::string &key, int fallback) const;
        float getFloat(const std::string &key, float fallback) const;
        bool getBool(const std::string &key, bool fallback) const;
        bool has(const std::string &key) const;

        void set(const std::string &key, const std::string &value);
        void setInt(const std::string &key, int value);
        void setFloat(const std::string &key, float value);
        void setBool(const std::string &key, bool value);
        void erase(const std::string &key);
        void eraseSection(const std::string &section); // every "section.*" key

        bool load(const std::filesystem::path &path);
        bool save(const std::filesystem::path &path) const; // writes a temporary file, then renames it over

        const std::map<std::string, std::string> &values() const { return m_values; }

    private:
        std::map<std::string, std::string> m_values;
    };

    // The process-wide settings, loaded from settingsPath() on first use.
    Settings &global();
    bool saveGlobal();

    // Sets the PS2X_* variables the runtime and game overrides read at start-up from the settings, for every variable
    // that is not already set (so a variable given on the command line still wins):
    //   display.renderer     -> PS2X_GS          (gpu | cpu, default gpu)
    //   display.render_scale -> PS2X_GS_SCALE    (1..4)
    //   display.vsync        -> PS2X_VSYNC       (1 | 0)
    //   game.language        -> PS2X_LANG        (ja = the disc as it is)
    //   paths.lang_dir       -> PS2X_LANG_DIR
    //   paths.memcard_dir    -> PS2X_MC_DIR      (default: mc0 beside the disc folder's ELF)
    //   paths.state_dir      -> PS2X_STATE_DIR   (default: states beside the disc folder)
    //   switches.<variable>  -> that variable    (see switches() below)
    void applyToEnvironment(const Settings &s);

    void setEnv(const char *name, const std::string &value); // portable setenv (overwrites)

    // Runtime switches the options menu shows as checkboxes (Performance tab), saved as "switches.<variable> = 1 | 0".
    // applyToEnvironment() sets a variable only when the choice differs from what the runtime does with it unset, so
    // an untouched switch leaves the runtime's own default (and a variable given on the command line or in the page
    // address still wins). All of them are read at start-up: a change applies after a restart (a page reload on the
    // web).
    struct Switch
    {
        const char *env;   // the PS2X_* variable
        const char *group; // heading in the menu
        const char *label;
        const char *tip;
        bool builtin;      // what the runtime does with the variable unset
        int webDefault;    // the web build's default: -1 = builtin
        const char *needs; // another switch that must be on for this one to matter, or nullptr
        int platform;      // 0 both, 1 native only, 2 web only
        bool presence;     // the runtime turns it on whenever the variable exists (even "0")
    };
    const std::vector<Switch> &switches();          // this build's switches (platform filtered)
    bool switchDefault(const Switch &w);              // this build's default
    bool switchValue(const Settings &s, const Switch &w); // the saved choice, else the default
    bool switchRunning(const Switch &w);              // what the running game started with (its environment)
    bool switchFromOutside(const Switch &w);          // set on the command line or in the page address

    // Options "Restart now": main() records its arguments; restartProcess() saves the settings, clears the variables
    // applyToEnvironment() set (so the saved settings apply again; variables given on the command line stay) and
    // starts the program again with the same arguments. Returns only if that failed.
    void rememberLaunch(int argc, char *argv[]);
    bool canRestart();
    void restartProcess();

    // Paths are stored as UTF-8 text; these convert without the Windows ANSI code page getting in the way.
    std::filesystem::path pathFromUtf8(const std::string &text);
    std::string pathToUtf8(const std::filesystem::path &path);

    // Languages the player can choose: "ja" (always) plus every <lang dir>/<code>/build folder. Each entry is
    // {code, display name}; the name comes from <code>/language.ini ("name = ...") when there is one.
    struct Language
    {
        std::string code;
        std::string name;
    };
    std::vector<Language> availableLanguages(const std::filesystem::path &langDir);
}
