cmake_minimum_required(VERSION 3.20)

project(PS2Runtime VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(PS2X_ENABLE_RUNNER_UNITY_BUILD "Build ps2EntryRunner with CMake unity build" ON)
set(PS2X_RUNNER_UNITY_BUILD_BATCH_SIZE 32 CACHE STRING "Unity build batch size for ps2EntryRunner")
option(PS2X_ENABLE_RUNNER_PCH "Precompile the heavy runtime headers for ps2EntryRunner" ON)
option(PS2X_ENABLE_SCCACHE "Use sccache as compiler launcher when available" ON)

option(PS2X_ENABLE_RUNTIME_LOGS "Enable PS2 runtime logs" ON)
option(PS2X_ENABLE_AGRESSIVE_LOGS "Enable very verbose/agressive PS2 runtime logs" ON)
option(PS2X_ENABLE_IOP_RPC_TRACE "Log unhandled IOP/SIF RPC trace suggestions" ON)
option(PS2X_STRICT_RETURN_DIAGNOSTICS "Route generated JR $ra returns through runtime branch diagnostics" OFF)
option(PS2X_SHOW_WINDOWS_CONSOLE "Show a console window for ps2EntryRunner on Windows release builds" ON)
option(PS2X_ENABLE_DEBUG_UI "Build the desktop runtime debug UI" ON)
set(PS2X_HOST_BACKEND "raylib" CACHE STRING "Host platform layer (window, input, audio): raylib or sdl3")
set_property(CACHE PS2X_HOST_BACKEND PROPERTY STRINGS raylib sdl3)

if(PS2X_ENABLE_SCCACHE)
    find_program(PS2X_SCCACHE_PROGRAM sccache)

    if(PS2X_SCCACHE_PROGRAM)
        if(CMAKE_C_COMPILER)
            set(CMAKE_C_COMPILER_LAUNCHER "${PS2X_SCCACHE_PROGRAM}")
        endif()

        set(CMAKE_CXX_COMPILER_LAUNCHER "${PS2X_SCCACHE_PROGRAM}")
        message(STATUS "Using sccache: ${PS2X_SCCACHE_PROGRAM}")
    else()
        message(STATUS "sccache not found; continuing without compiler launcher")
    endif()
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ReleaseMode.cmake")

set(PS2X_IS_VITA OFF)

if((CMAKE_C_COMPILER MATCHES "arm-vita-eabi") OR
    (CMAKE_CXX_COMPILER MATCHES "arm-vita-eabi"))
    set(PS2X_IS_VITA ON)
endif()

set(PS2X_IS_ANDROID OFF)

if(ANDROID)
    set(PS2X_IS_ANDROID ON)
endif()

option(PS2X_VITA_CREATE_PACKAGE "Create Vita eboot/vpk targets" ON)
set(PS2X_VITA_APP_NAME "PS2 Retro X" CACHE STRING "Display name for the Vita bubble")
set(PS2X_VITA_TITLEID "RANJ00001" CACHE STRING "9-character Vita title id")
set(PS2X_VITA_VERSION "01.00" CACHE STRING "Vita app version")
set(PS2X_DEFAULT_BOOT_ELF "" CACHE STRING "Guest ELF path passed directly to main() when argv is unavailable")

# Android: raylib's NativeActivity, or sdl3 for a game library that SDL's Java glue runs (the SFC Android app).
if(PS2X_IS_VITA AND NOT PS2X_HOST_BACKEND STREQUAL "raylib")
    message(STATUS "PS2X_HOST_BACKEND=${PS2X_HOST_BACKEND} is desktop-only here; using raylib")
    set(PS2X_HOST_BACKEND "raylib" CACHE STRING "" FORCE)
endif()
if(NOT PS2X_HOST_BACKEND MATCHES "^(raylib|sdl3)$")
    message(FATAL_ERROR "PS2X_HOST_BACKEND must be raylib or sdl3 (got '${PS2X_HOST_BACKEND}')")
endif()
message(STATUS "PS2X host backend: ${PS2X_HOST_BACKEND}")
# Android with SDL3: the game is a shared library that uses the app's own libSDL3.so (one SDL in the process: its
# Java side talks to that copy), so SDL is linked as a shared library there.
set(PS2X_ANDROID_SDL OFF)
set(PS2X_SDL3_TARGET SDL3::SDL3-static)
if(PS2X_IS_ANDROID AND PS2X_HOST_BACKEND STREQUAL "sdl3")
    set(PS2X_ANDROID_SDL ON)
    set(PS2X_SDL3_TARGET SDL3::SDL3-shared)
endif()
# The desktop debug UI and the player options (ImGui); on Android only with SDL3, where the touch controls need it.
set(PS2X_DEBUG_UI_PLATFORM ON)
if(PS2X_IS_VITA OR (PS2X_IS_ANDROID AND NOT PS2X_ANDROID_SDL))
    set(PS2X_DEBUG_UI_PLATFORM OFF)
endif()

if(PS2X_IS_VITA)
    if(NOT DEFINED ENV{VITASDK})
        message(FATAL_ERROR "VITASDK is not defined. Configure inside the VitaSDK environment or pass the Vita toolchain file.")
    endif()

    set(PS2X_VITASDK "$ENV{VITASDK}")

    if(NOT EXISTS "${PS2X_VITASDK}/share/vita.cmake")
        message(FATAL_ERROR "Could not find vita.cmake under ${PS2X_VITASDK}/share.")
    endif()

    include("${PS2X_VITASDK}/share/vita.cmake" REQUIRED)
else()
    include(FetchContent)
    set(FETCHCONTENT_QUIET FALSE)
    set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(BUILD_GAMES OFF CACHE BOOL "" FORCE)

    if(PS2X_IS_ANDROID)
        set(PLATFORM "Android" CACHE STRING "" FORCE)
    endif()

    if(PS2X_HOST_BACKEND STREQUAL "sdl3")
        set(SDL_SHARED ${PS2X_ANDROID_SDL} CACHE BOOL "" FORCE)
        if(PS2X_ANDROID_SDL)
            set(SDL_STATIC OFF CACHE BOOL "" FORCE)
        else()
            set(SDL_STATIC ON CACHE BOOL "" FORCE)
        endif()
        set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
        set(SDL_TESTS OFF CACHE BOOL "" FORCE)
        set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            SDL3
            GIT_REPOSITORY "https://github.com/libsdl-org/SDL.git"
            GIT_TAG "release-3.2.8"
            GIT_SHALLOW TRUE
            GIT_PROGRESS TRUE
        )
        FetchContent_MakeAvailable(SDL3)

        # stb_image_write for PNG frame dumps (header-only).
        FetchContent_Declare(
            stb
            GIT_REPOSITORY "https://github.com/nothings/stb.git"
            GIT_TAG "fe3a2a73bfd5f38f8117d223896de72cc2aea30c"
        )
        FetchContent_GetProperties(stb)
        if(NOT stb_POPULATED)
            FetchContent_Populate(stb)
        endif()
        set(PS2X_STB_SOURCE_DIR "${stb_SOURCE_DIR}")
    else()
        FetchContent_Declare(
            raylib
            GIT_REPOSITORY "https://github.com/raysan5/raylib.git"
            GIT_TAG "5.5" # we will migrate to 4.2.0 later, trust me it will be better
            GIT_PROGRESS TRUE
        )
        FetchContent_MakeAvailable(raylib)
    endif()

    if(PS2X_ENABLE_DEBUG_UI AND PS2X_DEBUG_UI_PLATFORM)
        FetchContent_Declare(
            imgui
            GIT_REPOSITORY https://github.com/ocornut/imgui.git
            GIT_TAG "v1.92.7-docking"
            GIT_SHALLOW TRUE
        )
        FetchContent_GetProperties(imgui)

        if(NOT imgui_POPULATED)
            FetchContent_Populate(imgui)
        endif()

        set(PS2X_IMGUI_SOURCE_DIR "${imgui_SOURCE_DIR}")

        add_library(imgui STATIC
            "${PS2X_IMGUI_SOURCE_DIR}/imgui.cpp"
            "${PS2X_IMGUI_SOURCE_DIR}/imgui_draw.cpp"
            "${PS2X_IMGUI_SOURCE_DIR}/imgui_tables.cpp"
            "${PS2X_IMGUI_SOURCE_DIR}/imgui_widgets.cpp"
            "${PS2X_IMGUI_SOURCE_DIR}/imgui_demo.cpp"
        )
        target_include_directories(imgui PUBLIC "${PS2X_IMGUI_SOURCE_DIR}")

        # Debug-UI glue for the selected host backend (ps2x::host::debugUi*).
        if(PS2X_HOST_BACKEND STREQUAL "sdl3")
            add_library(ps2_host_imgui STATIC
                "${PS2X_IMGUI_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp"
                "${PS2X_IMGUI_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp"
                src/lib/host/host_sdl3_imgui.cpp
                src/lib/host/host_sdl3_options.cpp
                src/lib/host/host_sdl3_touch_ui.cpp
            )
            if(NOT WIN32)
                target_compile_definitions(ps2_host_imgui PRIVATE IMGUI_IMPL_OPENGL_ES3)
            endif() # Windows: ImGui's own loader, with the "#version 300 es" shaders asked for at init
            target_include_directories(ps2_host_imgui PUBLIC "${PS2X_IMGUI_SOURCE_DIR}/backends")
            target_link_libraries(ps2_host_imgui PUBLIC imgui ${PS2X_SDL3_TARGET} ps2_host_backend ps2_settings)
        else()
            FetchContent_Declare(
                rlImGui
                GIT_REPOSITORY https://github.com/raylib-extras/rlImGui.git
                GIT_TAG "Raylib_5_5"
                GIT_SHALLOW TRUE
            )
            FetchContent_GetProperties(rlImGui)

            if(NOT rlimgui_POPULATED)
                FetchContent_Populate(rlImGui)
            endif()

            set(PS2X_RLIMGUI_SOURCE_DIR "${rlimgui_SOURCE_DIR}")

            add_library(rlImGui STATIC
                "${PS2X_RLIMGUI_SOURCE_DIR}/rlImGui.cpp"
            )
            target_include_directories(rlImGui PUBLIC "${PS2X_RLIMGUI_SOURCE_DIR}")
            target_link_libraries(rlImGui PUBLIC raylib imgui)

            add_library(ps2_host_imgui STATIC src/lib/host/host_raylib_imgui.cpp)
            target_link_libraries(ps2_host_imgui PUBLIC rlImGui)
        endif()
        target_include_directories(ps2_host_imgui PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/lib/host")
    endif()
endif()

# Look up the GL functions while running instead of linking libGLESv2 (runtime/ps2_gl.h). Needed on Windows;
# elsewhere it is there to test that path.
if(WIN32)
    option(PS2X_GL_LOADER "Look up OpenGL ES functions at run time" ON)
else()
    option(PS2X_GL_LOADER "Look up OpenGL ES functions at run time" OFF)
endif()

add_library(ps2_host_backend INTERFACE)

# Player settings file (standard library only; the launcher builds the same source).
add_library(ps2_settings STATIC src/lib/ps2_settings.cpp)
target_include_directories(ps2_settings PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(ps2_settings PUBLIC cxx_std_20)

set(PS2X_DEFAULT_BOOT_ELF_DEFINE "")

if(PS2X_DEFAULT_BOOT_ELF)
    set(PS2X_DEFAULT_BOOT_ELF_DEFINE "${PS2X_DEFAULT_BOOT_ELF}")
    string(REPLACE "\\" "\\\\" PS2X_DEFAULT_BOOT_ELF_DEFINE "${PS2X_DEFAULT_BOOT_ELF_DEFINE}")
    string(REPLACE "\"" "\\\"" PS2X_DEFAULT_BOOT_ELF_DEFINE "${PS2X_DEFAULT_BOOT_ELF_DEFINE}")
endif()

if(PS2X_IS_VITA)
    set(PS2X_VITA_PREFIX "${PS2X_VITASDK}/arm-vita-eabi")
    set(PS2X_VITA_EXTRA_INCLUDE_DIRS "" CACHE STRING "Extra include directories for Vita host dependencies")
    set(PS2X_VITA_LIBRARY_DIR "${PS2X_VITA_PREFIX}/lib")
    set(PS2X_VITA_REQUIRED_LIBRARY_NAMES
        raylib
        SDL2
        OpenSLES
        taihen_stub
        SceAppMgr_stub
        SceCtrl_stub
        SceGxm_stub
        SceCommonDialog_stub
        SceLibKernel_stub
        SceAudio_stub
        SceTouch_stub
        SceHid_stub
        SceMotion_stub
        SceSysmodule_stub
        SceIofilemgr_stub
        SceNetCtl_stub
        SceNet_stub
        SceDisplay_stub
        SceAppUtil_stub
        SceAudioIn_stub
        ScePower_stub
        SceProcessmgr_stub
        SceIme_stub
        libIMGEGL_stub_weak
        libgpu_es4_ext_stub_weak
        libGLESv2_stub_weak
        libGL_stub_weak
        libGLESv1_CM_stub_weak
    )

    set(PS2X_VITA_INCLUDE_DIRS
        "${PS2X_VITA_PREFIX}/include"
    )

    foreach(PS2X_VITA_OPTIONAL_INCLUDE_DIR IN ITEMS
        "${PS2X_VITA_PREFIX}/include/raylib"
        "${PS2X_VITA_PREFIX}/include/SDL2")
        if(EXISTS "${PS2X_VITA_OPTIONAL_INCLUDE_DIR}")
            list(APPEND PS2X_VITA_INCLUDE_DIRS "${PS2X_VITA_OPTIONAL_INCLUDE_DIR}")
        endif()
    endforeach()

    if(PS2X_VITA_EXTRA_INCLUDE_DIRS)
        list(APPEND PS2X_VITA_INCLUDE_DIRS ${PS2X_VITA_EXTRA_INCLUDE_DIRS})
    endif()

    if(NOT EXISTS "${PS2X_VITA_PREFIX}/include/SDL2/SDL.h")
        message(FATAL_ERROR
            "Missing SDL2 headers under ${PS2X_VITA_PREFIX}/include/SDL2. "
            "Quenom/raylib-5.5-vita requires SDL2 with PVR support installed into VitaSDK.")
    endif()

    if(NOT EXISTS "${PS2X_VITA_LIBRARY_DIR}")
        message(FATAL_ERROR "Missing Vita library directory: ${PS2X_VITA_LIBRARY_DIR}")
    endif()

    function(ps2x_find_vita_library out_var library_name)
        string(MAKE_C_IDENTIFIER "${library_name}" library_id)
        set(cache_var "PS2X_VITA_LIB_${library_id}")

        find_library(${cache_var}
            NAMES "${library_name}" "${library_name}.a" "lib${library_name}.a"
            PATHS "${PS2X_VITA_LIBRARY_DIR}"
            NO_DEFAULT_PATH
        )

        if(NOT ${cache_var})
            message(FATAL_ERROR
                "Could not find Vita library '${library_name}' under ${PS2X_VITA_LIBRARY_DIR}. "
                "Install Quenom/raylib-5.5-vita and its SDL2/PVR dependencies into VitaSDK first.")
        endif()

        set(${out_var} "${${cache_var}}" PARENT_SCOPE)
    endfunction()

    set(PS2X_VITA_RESOLVED_LIBRARIES "")

    foreach(PS2X_VITA_LIBRARY_NAME IN LISTS PS2X_VITA_REQUIRED_LIBRARY_NAMES)
        ps2x_find_vita_library(PS2X_VITA_LIBRARY_PATH "${PS2X_VITA_LIBRARY_NAME}")
        list(APPEND PS2X_VITA_RESOLVED_LIBRARIES "${PS2X_VITA_LIBRARY_PATH}")
    endforeach()

    target_compile_definitions(ps2_host_backend INTERFACE PLATFORM_VITA)
    target_include_directories(ps2_host_backend INTERFACE ${PS2X_VITA_INCLUDE_DIRS})
    target_link_libraries(ps2_host_backend INTERFACE
        ${PS2X_VITA_RESOLVED_LIBRARIES}
        m
        c
        pthread
    )
elseif(PS2X_HOST_BACKEND STREQUAL "sdl3")
    if(EMSCRIPTEN)
        target_link_libraries(ps2_host_backend INTERFACE SDL3::SDL3-static)
        target_link_options(ps2_host_backend INTERFACE -sMAX_WEBGL_VERSION=2 -sMIN_WEBGL_VERSION=2)
    else()
        if(WIN32)
            # No GLES library on Windows: runtime/ps2_gl.h looks the functions up (PS2X_GL_LOADER).
            target_link_libraries(ps2_host_backend INTERFACE SDL3::SDL3-static)
        else()
            find_library(PS2X_GLESV2_LIBRARY NAMES GLESv2 REQUIRED)
            target_link_libraries(ps2_host_backend INTERFACE ${PS2X_SDL3_TARGET} ${PS2X_GLESV2_LIBRARY})
            if(PS2X_ANDROID_SDL)
                # The NDK's libGLESv2 has only ES 2.0's functions; ES 3.x's are in libGLESv3.
                target_link_libraries(ps2_host_backend INTERFACE GLESv3 log android)
                target_compile_definitions(ps2_host_backend INTERFACE PS2X_ANDROID_SDL=1)
            endif()
        endif()
    endif()
else()
    target_link_libraries(ps2_host_backend INTERFACE raylib)

    if(PS2X_IS_ANDROID)
        target_link_libraries(ps2_host_backend INTERFACE log android)
    endif()
endif()

if(PS2X_IS_ANDROID)
    set(PS2X_ENABLE_FFMPEG_DEFAULT OFF)
else()
    set(PS2X_ENABLE_FFMPEG_DEFAULT ON)
endif()

option(PS2X_ENABLE_FFMPEG "Enable FFmpeg-backed MPEG video decoding" ${PS2X_ENABLE_FFMPEG_DEFAULT})

if(NOT PS2X_ENABLE_FFMPEG)
    message(STATUS "FFmpeg disabled; MPEG video decode falls back to stub frames")
    add_library(ffmpeg INTERFACE)
elseif(PS2X_IS_ANDROID)
    # Static libraries from tools/release/build_ffmpeg.py --android (deps/ffmpeg-android), linked into the game library.
    set(PS2X_FFMPEG_DIR "" CACHE PATH "FFmpeg built for Android (include/, lib/lib*.a)")
    if(NOT EXISTS "${PS2X_FFMPEG_DIR}/lib/libavcodec.a")
        message(FATAL_ERROR "PS2X_ENABLE_FFMPEG on Android needs PS2X_FFMPEG_DIR with lib/libavcodec.a (build_ffmpeg.py --android)")
    endif()
    add_library(ffmpeg INTERFACE)
    target_include_directories(ffmpeg INTERFACE "${PS2X_FFMPEG_DIR}/include")
    target_link_libraries(ffmpeg INTERFACE
        "${PS2X_FFMPEG_DIR}/lib/libavformat.a" "${PS2X_FFMPEG_DIR}/lib/libavcodec.a"
        "${PS2X_FFMPEG_DIR}/lib/libswscale.a" "${PS2X_FFMPEG_DIR}/lib/libswresample.a"
        "${PS2X_FFMPEG_DIR}/lib/libavutil.a" m)
elseif(WIN32)
    include(ExternalProject)

    set(FFMPEG_PREBUILT_TAG "n7.1-241205")
    set(FFMPEG_PREBUILT_URL
        "https://github.com/System233/ffmpeg-msvc-prebuilt/releases/download/${FFMPEG_PREBUILT_TAG}/ffmpeg-${FFMPEG_PREBUILT_TAG}-lgpl-amd64-shared.zip")

    set(PS2X_FFMPEG_DIR "" CACHE PATH
        "A local FFmpeg install (include/, lib/*.lib or lib/lib*.dll.a, bin/*.dll); empty downloads a prebuilt one")
    set(PS2X_FFMPEG_LIBS avcodec avformat avutil swresample swscale)

    if(PS2X_FFMPEG_DIR)
        set(FFMPEG_INCLUDE_DIR "${PS2X_FFMPEG_DIR}/include")
        set(FFMPEG_BIN_DIR "${PS2X_FFMPEG_DIR}/bin")
        # MSVC import libraries (name.lib) or MinGW ones (libname.dll.a), in lib/ or bin/.
        foreach(lib IN LISTS PS2X_FFMPEG_LIBS)
            unset(FFMPEG_IMPLIB_${lib})
            foreach(candidate "lib/${lib}.lib" "bin/${lib}.lib" "lib/lib${lib}.dll.a")
                if(NOT FFMPEG_IMPLIB_${lib} AND EXISTS "${PS2X_FFMPEG_DIR}/${candidate}")
                    set(FFMPEG_IMPLIB_${lib} "${PS2X_FFMPEG_DIR}/${candidate}")
                endif()
            endforeach()
            if(NOT FFMPEG_IMPLIB_${lib})
                message(FATAL_ERROR "PS2X_FFMPEG_DIR=${PS2X_FFMPEG_DIR} has no import library for ${lib}")
            endif()
        endforeach()
        add_custom_target(ffmpeg_external)
    else()
        set(FFMPEG_PREFIX_DIR "${CMAKE_BINARY_DIR}/ThirdParty/ffmpeg-prefix")
        set(FFMPEG_SOURCE_DIR "${FFMPEG_PREFIX_DIR}/src/ffmpeg_external")
        set(FFMPEG_INCLUDE_DIR "${FFMPEG_SOURCE_DIR}/include")
        set(FFMPEG_LIB_DIR "${FFMPEG_SOURCE_DIR}/bin")
        set(FFMPEG_BIN_DIR "${FFMPEG_SOURCE_DIR}/bin")
        foreach(lib IN LISTS PS2X_FFMPEG_LIBS)
            set(FFMPEG_IMPLIB_${lib} "${FFMPEG_LIB_DIR}/${lib}.lib")
        endforeach()

        ExternalProject_Add(ffmpeg_external
            URL "${FFMPEG_PREBUILT_URL}"
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
            PREFIX "${FFMPEG_PREFIX_DIR}"
            CONFIGURE_COMMAND ""
            BUILD_COMMAND ""
            INSTALL_COMMAND ""
            BUILD_BYPRODUCTS
            "${FFMPEG_LIB_DIR}/avcodec.lib"
            "${FFMPEG_LIB_DIR}/avformat.lib"
            "${FFMPEG_LIB_DIR}/avutil.lib"
            "${FFMPEG_LIB_DIR}/swresample.lib"
            "${FFMPEG_LIB_DIR}/swscale.lib"
        )
    endif()

    # Link against the import libraries shipped with the Windows DLLs.
    add_library(ffmpeg_avcodec STATIC IMPORTED GLOBAL)
    set_target_properties(ffmpeg_avcodec PROPERTIES
        IMPORTED_LOCATION "${FFMPEG_IMPLIB_avcodec}"
        INTERFACE_INCLUDE_DIRECTORIES "${FFMPEG_INCLUDE_DIR}"
    )
    add_dependencies(ffmpeg_avcodec ffmpeg_external)

    add_library(ffmpeg_avformat STATIC IMPORTED GLOBAL)
    set_target_properties(ffmpeg_avformat PROPERTIES
        IMPORTED_LOCATION "${FFMPEG_IMPLIB_avformat}"
        INTERFACE_INCLUDE_DIRECTORIES "${FFMPEG_INCLUDE_DIR}"
    )
    add_dependencies(ffmpeg_avformat ffmpeg_external)

    add_library(ffmpeg_avutil STATIC IMPORTED GLOBAL)
    set_target_properties(ffmpeg_avutil PROPERTIES
        IMPORTED_LOCATION "${FFMPEG_IMPLIB_avutil}"
        INTERFACE_INCLUDE_DIRECTORIES "${FFMPEG_INCLUDE_DIR}"
    )
    add_dependencies(ffmpeg_avutil ffmpeg_external)

    add_library(ffmpeg_swresample STATIC IMPORTED GLOBAL)
    set_target_properties(ffmpeg_swresample PROPERTIES
        IMPORTED_LOCATION "${FFMPEG_IMPLIB_swresample}"
        INTERFACE_INCLUDE_DIRECTORIES "${FFMPEG_INCLUDE_DIR}"
    )
    add_dependencies(ffmpeg_swresample ffmpeg_external)

    add_library(ffmpeg_swscale STATIC IMPORTED GLOBAL)
    set_target_properties(ffmpeg_swscale PROPERTIES
        IMPORTED_LOCATION "${FFMPEG_IMPLIB_swscale}"
        INTERFACE_INCLUDE_DIRECTORIES "${FFMPEG_INCLUDE_DIR}"
    )
    add_dependencies(ffmpeg_swscale ffmpeg_external)

    add_library(ffmpeg INTERFACE)
    target_link_libraries(ffmpeg INTERFACE
        ffmpeg_avcodec
        ffmpeg_avformat
        ffmpeg_avutil
        ffmpeg_swresample
        ffmpeg_swscale
        bcrypt
        secur32
        ws2_32
        user32
        advapi32
        ole32
        shell32
    )

    set(PS2X_FFMPEG_BIN_DIR "${FFMPEG_BIN_DIR}" CACHE INTERNAL "Directory containing FFmpeg runtime DLLs")
    set(PS2X_COPY_FFMPEG_DLLS_SCRIPT
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CopyFfmpegDlls.cmake"
        CACHE INTERNAL
        "Script used to stage FFmpeg runtime DLLs beside executables")
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET GLOBAL
        libavcodec
        libavformat
        libavutil
        libswresample
        libswscale
    )

    add_library(ffmpeg INTERFACE)
    target_link_libraries(ffmpeg INTERFACE PkgConfig::FFMPEG)
endif()

function(ps2x_stage_ffmpeg_runtime_dlls target_name)
    if(NOT WIN32)
        return()
    endif()

    if(NOT PS2X_FFMPEG_BIN_DIR OR NOT PS2X_COPY_FFMPEG_DLLS_SCRIPT)
        return()
    endif()

    if(TARGET ffmpeg_external)
        add_dependencies(${target_name} ffmpeg_external)
    endif()

    add_custom_command(
        TARGET ${target_name} POST_BUILD
        COMMAND "${CMAKE_COMMAND}"
        "-Dsource_dir=${PS2X_FFMPEG_BIN_DIR}"
        "-Ddest_dir=$<TARGET_FILE_DIR:${target_name}>"
        -P "${PS2X_COPY_FFMPEG_DLLS_SCRIPT}"
        VERBATIM
    )
endfunction()

# VU1 programs of the game, translated by tools/vu1/lift_all.py (named in tools/vu1/program_names.py)
file(GLOB PS2X_VU1_PROGRAMS ${PS2X_CONFIGURE_DEPENDS} ${CMAKE_CURRENT_SOURCE_DIR}/src/lib/vu/programs/vu1_*.cpp)

add_library(ps2_runtime STATIC
    src/lib/game_overrides.cpp
    src/lib/gs/ps2_gif_arbiter.cpp
    src/lib/ps2_audio.cpp
    src/lib/ps2_audio_vag.cpp
    src/lib/gs/ps2_gs_memory.cpp
    src/lib/gs/gs_frontend.cpp
    src/lib/gs/gs_skin.cpp
    src/lib/gs/gs_plain.cpp
    src/lib/gs/gs_cpu_backend.cpp
    src/lib/gs/gs_local_memory.cpp
    src/lib/gs/gs_stream.cpp
    src/lib/ps2_iop_host.cpp
    src/lib/ps2_memory.cpp
    src/lib/ps2_pad.cpp
    src/lib/ps2_rom_device.cpp
    src/lib/ps2_vfs.cpp
    src/lib/ps2_runtime.cpp
    src/lib/ps2_savestate.cpp
    src/lib/ps2_movie.cpp
    src/lib/ps2_guest_memory.cpp
    src/lib/ps2_vif1_interpreter.cpp
    src/lib/ps2_vu1_thread.cpp
    src/lib/vu/ps2_vu1_core.cpp
    src/lib/vu/ps2_vu1_upper.cpp
    src/lib/vu/ps2_vu1_lower.cpp
    src/lib/vu/ps2_vu1_log.cpp
    src/lib/vu/ps2_vu1_dispatch.cpp
    src/lib/vu/programs/sprite_triangles.cpp
    ${PS2X_VU1_PROGRAMS}
    src/lib/games_database.cpp
)

if(PS2X_HOST_BACKEND STREQUAL "sdl3")
    target_sources(ps2_runtime PRIVATE src/lib/host/host_sdl3.cpp src/lib/host/host_sdl3_touch.cpp src/lib/gs/gs_gpu_backend.cpp
                                       src/lib/host/ps2_gl_loader.cpp)
    # Private: keeps the recompiled-code target's flags (and its object cache) unchanged.
    target_compile_definitions(ps2_runtime PRIVATE PS2X_HAS_GLES3=1)
    if(PS2X_GL_LOADER)
        target_compile_definitions(ps2_runtime PRIVATE PS2X_GL_LOADER=1)
        if(WIN32)
            target_include_directories(ps2_runtime PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/khronos")
        endif()
    endif()
    target_include_directories(ps2_runtime PRIVATE "${PS2X_STB_SOURCE_DIR}")
else()
    target_sources(ps2_runtime PRIVATE src/lib/host/host_raylib.cpp)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" OR PS2X_IS_ANDROID) # Android: __linux__ too, where the runtime calls it
    target_sources(ps2_runtime PRIVATE src/lib/thread_profiler.cpp) # PS2X_PROFILE=1 sampling profiler
endif()

if(PS2X_ENABLE_RUNTIME_LOGS)
    target_compile_definitions(ps2_runtime PUBLIC
        PS2_RUNTIME_LOGS=1
    )
endif()

if(PS2X_ENABLE_AGRESSIVE_LOGS)
    target_compile_definitions(ps2_runtime PUBLIC
        AGRESSIVE_LOGS=1
        PS2_FUNCTION_LOG_TRACKER=1
    )
endif()

if(PS2X_ENABLE_IOP_RPC_TRACE)
    target_compile_definitions(ps2_runtime PUBLIC
        PS2X_ENABLE_IOP_RPC_TRACE=1
    )
else()
    target_compile_definitions(ps2_runtime PUBLIC
        PS2X_ENABLE_IOP_RPC_TRACE=0
    )
endif()

if(PS2X_STRICT_RETURN_DIAGNOSTICS)
    target_compile_definitions(ps2_runtime PUBLIC
        PS2X_STRICT_RETURN_DIAGNOSTICS=1
    )
endif()

target_compile_definitions(ps2_runtime PRIVATE
    PS2X_HAS_FFMPEG=$<BOOL:${PS2X_ENABLE_FFMPEG}>
)

file(GLOB_RECURSE KERNEL_SRC_FILES ${PS2X_CONFIGURE_DEPENDS}
    "${CMAKE_CURRENT_SOURCE_DIR}/src/lib/Kernel/*.cpp"
)

target_sources(ps2_runtime PRIVATE
    ${KERNEL_SRC_FILES}
)

file(GLOB RUNNER_SRC_FILES ${PS2X_CONFIGURE_DEPENDS}
    "${CMAKE_CURRENT_SOURCE_DIR}/src/runner/*.cpp"
)

set(RUNNER_MAIN_CPP "${CMAKE_CURRENT_SOURCE_DIR}/src/runner/main.cpp")
set(ROOT_MAIN_CPP "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp")

if(EXISTS "${RUNNER_MAIN_CPP}")
    list(APPEND RUNNER_SRC_FILES "${RUNNER_MAIN_CPP}")
elseif(EXISTS "${ROOT_MAIN_CPP}")
    list(APPEND RUNNER_SRC_FILES "${ROOT_MAIN_CPP}")
endif()

# The lifted native files are a target of their own: each is its own translation unit (32 of them in one unity
# file need ~13 GB of compiler memory), and a change of their number or options does not rebuild the recompiled code.
set(SFC_NATIVE_AUTO_FILES ${RUNNER_SRC_FILES})
list(FILTER SFC_NATIVE_AUTO_FILES INCLUDE REGEX "/sfc_native_auto_(support|clean_[a-z0-9_]+|(resume_)?[0-9]+)\\.cpp$")
if(SFC_NATIVE_AUTO_FILES)
    list(REMOVE_ITEM RUNNER_SRC_FILES ${SFC_NATIVE_AUTO_FILES})
    add_library(sfc_native_code OBJECT ${SFC_NATIVE_AUTO_FILES})
    set_target_properties(sfc_native_code PROPERTIES UNITY_BUILD OFF)
    if(NOT MSVC)
        target_compile_options(sfc_native_code PRIVATE -fwrapv) # the clean functions rely on 32-bit wrap-around, as the EE does
        # They test several conditions with '|' on purpose (no branches, as the game's code does): Clang's "did you mean
        # '||'" warning would fill the build log.
        target_compile_options(sfc_native_code PRIVATE $<$<CXX_COMPILER_ID:Clang>:-Wno-bitwise-instead-of-logical>)
    endif()
    # -O1 without line tables halves their compile time and makes them smaller; release builds keep their own options.
    if(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo" AND NOT MSVC)
        target_compile_options(sfc_native_code PRIVATE -O1 -g0)
    endif()
    if(PS2X_ENABLE_RUNNER_PCH)
        target_precompile_headers(sfc_native_code PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include/ps2_runtime_macros.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/ps2_runtime.h")
    endif()
    if(PS2X_ENABLE_DEBUG_UI AND PS2X_DEBUG_UI_PLATFORM)
        target_compile_definitions(sfc_native_code PRIVATE PS2X_ENABLE_DEBUG_UI=1)
    endif()
    target_link_libraries(sfc_native_code PRIVATE ps2_runtime)
    list(APPEND SFC_NATIVE_OBJECTS $<TARGET_OBJECTS:sfc_native_code>)
    # Recompiled functions with a native version stay out of the program (98% of the recompiled code).
    option(SFC_ORIGINALS "Also build the recompiled originals (for PS2X_NATIVE=0)" OFF)
    if(NOT SFC_ORIGINALS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/runner/sfc_lifted.txt")
        file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/src/runner/sfc_lifted.txt" SFC_LIFTED_FILES)
        list(TRANSFORM SFC_LIFTED_FILES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/src/runner/")
        list(REMOVE_ITEM RUNNER_SRC_FILES ${SFC_LIFTED_FILES} "${CMAKE_CURRENT_SOURCE_DIR}/src/runner/register_functions.cpp")
        target_compile_definitions(sfc_native_code PRIVATE SFC_NO_ORIGINALS=1)
        set(SFC_NO_ORIGINALS ON)
    endif()
endif()

if(PS2X_IS_ANDROID)
    add_library(ps2EntryRunner SHARED
        ${RUNNER_SRC_FILES}
        ${SFC_NATIVE_OBJECTS}
    )

    if(PS2X_ANDROID_SDL)
        # SDL's Java glue loads this library and calls SDL_main (src/main.cpp): libsfcgame.so in the game file.
        set_target_properties(ps2EntryRunner PROPERTIES OUTPUT_NAME "sfcgame")
        set_source_files_properties(src/main.cpp PROPERTIES SKIP_UNITY_BUILD_INCLUSION TRUE)
        target_link_options(ps2EntryRunner PRIVATE "-Wl,--no-undefined")
    else()
        target_link_options(ps2EntryRunner PRIVATE "-Wl,--undefined=ANativeActivity_onCreate")
    endif()
else()
    add_executable(ps2EntryRunner
        ${RUNNER_SRC_FILES}
        ${SFC_NATIVE_OBJECTS}
    )
endif()

if(SFC_NO_ORIGINALS)
    target_compile_definitions(ps2EntryRunner PRIVATE SFC_NO_ORIGINALS=1)
endif()

if(PS2X_ENABLE_RUNNER_UNITY_BUILD)
    set_target_properties(ps2EntryRunner PROPERTIES
        UNITY_BUILD ON
        UNITY_BUILD_BATCH_SIZE "${PS2X_RUNNER_UNITY_BUILD_BATCH_SIZE}"
    )
endif()

if(PS2X_ENABLE_RUNNER_PCH)
    set(PS2X_RUNNER_PCH_HEADERS
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ps2_runtime_macros.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ps2_runtime.h"
    )

    foreach(PS2X_RUNNER_GENERATED_HEADER IN ITEMS
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ps2_recompiled_functions.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ps2_recompiled_stubs.h")
        if(EXISTS "${PS2X_RUNNER_GENERATED_HEADER}")
            list(APPEND PS2X_RUNNER_PCH_HEADERS "${PS2X_RUNNER_GENERATED_HEADER}")
        endif()
    endforeach()

    list(APPEND PS2X_RUNNER_PCH_HEADERS
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ps2_syscalls.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/ps2_stubs.h"
    )

    target_precompile_headers(ps2EntryRunner PRIVATE ${PS2X_RUNNER_PCH_HEADERS})
endif()

if(PS2X_DEFAULT_BOOT_ELF_DEFINE)
    target_compile_definitions(ps2EntryRunner PRIVATE
        PS2X_DEFAULT_BOOT_ELF="${PS2X_DEFAULT_BOOT_ELF_DEFINE}"
    )
endif()

if(MSVC)
    target_compile_options(ps2EntryRunner PRIVATE /FS)
endif()

target_include_directories(ps2_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/lib/Kernel
)

target_link_libraries(ps2_runtime PUBLIC ps2_host_backend ps2_settings ffmpeg ps2_iop)

# Save states are compressed with zstd (src/lib/ps2_savestate.cpp). Its library is built from source here, the same on
# every platform and in the web build (Emscripten has no zstd); a release carries the source in deps/fetchcontent.
# PS2X_ENABLE_ZSTD=OFF stores states raw.
option(PS2X_ENABLE_ZSTD "Compress save states with zstd" ON)
if(PS2X_ENABLE_ZSTD)
    include(FetchContent)
    FetchContent_Declare(
        zstd
        URL "https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz"
        URL_HASH SHA256=eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SOURCE_SUBDIR "no-cmake" # only the sources: the library is defined below, not by zstd's own CMake files
    )
    FetchContent_MakeAvailable(zstd)
    file(GLOB PS2X_ZSTD_SOURCES CONFIGURE_DEPENDS
        "${zstd_SOURCE_DIR}/lib/common/*.c" "${zstd_SOURCE_DIR}/lib/compress/*.c" "${zstd_SOURCE_DIR}/lib/decompress/*.c")
    add_library(ps2x_zstd STATIC ${PS2X_ZSTD_SOURCES})
    target_include_directories(ps2x_zstd PUBLIC "${zstd_SOURCE_DIR}/lib")
    # No assembly (huf_decompress_amd64.S), no threads: one state at a time, on any compiler and in WebAssembly.
    target_compile_definitions(ps2x_zstd PRIVATE ZSTD_DISABLE_ASM=1 ZSTD_MULTITHREAD=0 XXH_NAMESPACE=ZSTD_)
    set_target_properties(ps2x_zstd PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
    target_link_libraries(ps2_runtime PRIVATE ps2x_zstd)
    target_compile_definitions(ps2_runtime PRIVATE PS2X_HAS_ZSTD=1)
endif()

if(PS2X_HOST_BACKEND STREQUAL "sdl3" AND NOT PS2X_IS_ANDROID)
    # Replays a GS stream recorded with PS2X_GS_RECORD (see include/runtime/gs/gs_stream.h).
    add_executable(ps2x_gs_replay EXCLUDE_FROM_ALL src/tools/gs_replay.cpp src/tools/gs_catalogue.cpp)
    target_link_libraries(ps2x_gs_replay PRIVATE ps2_runtime)
endif()
target_link_libraries(ps2EntryRunner
    PRIVATE
    ps2_runtime
)
target_compile_options(ps2EntryRunner PRIVATE $<$<CXX_COMPILER_ID:Clang>:-Wno-bitwise-instead-of-logical>) # as above

if(PS2X_ENABLE_DEBUG_UI AND PS2X_DEBUG_UI_PLATFORM)
    target_sources(ps2EntryRunner PRIVATE
        src/lib/ps2_debug_panel.cpp
    )
    target_link_libraries(ps2EntryRunner PRIVATE ps2_host_imgui imgui)
    target_compile_definitions(ps2EntryRunner PRIVATE PS2X_ENABLE_DEBUG_UI=1)
endif()

ps2x_stage_ffmpeg_runtime_dlls(ps2EntryRunner)

if(PS2X_IS_VITA)
    set(VITA_MKSFOEX_FLAGS "${VITA_MKSFOEX_FLAGS} -d PARENTAL_LEVEL=1") 
    set(VITA_MKSFOEX_FLAGS "${VITA_MKSFOEX_FLAGS} -d ATTRIBUTE2=12")

    if(PS2X_VITA_CREATE_PACKAGE)
        set(PS2X_VITA_VPK_FILES "")

        foreach(PS2X_VITA_MODULE IN ITEMS
            libgpu_es4_ext.suprx
            libIMGEGL.suprx
            libGLESv2.suprx
            libpvrPSP2_WSEGL.suprx
            libGL.suprx)
            set(PS2X_VITA_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/vita/module/${PS2X_VITA_MODULE}")

            if(EXISTS "${PS2X_VITA_MODULE_PATH}")
                list(APPEND PS2X_VITA_VPK_FILES FILE "${PS2X_VITA_MODULE_PATH}" "module/${PS2X_VITA_MODULE}")
            else()
                message(WARNING
                    "Missing ${PS2X_VITA_MODULE_PATH}; the vpk will rely on ur0:data/external/ for it")
            endif()
        endforeach()

        vita_create_self(eboot.bin ps2EntryRunner UNSAFE)
        vita_create_vpk(ps2EntryRunner.vpk ${PS2X_VITA_TITLEID} eboot.bin
            VERSION ${PS2X_VITA_VERSION}
            NAME ${PS2X_VITA_APP_NAME}
            ${PS2X_VITA_VPK_FILES}
        )
    endif()
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    EnableFastReleaseMode(ps2_runtime)
    EnableFastReleaseMode(ps2EntryRunner)
    if(TARGET sfc_native_code)
        EnableFastReleaseMode(sfc_native_code)
    endif()

    if(WIN32 AND NOT PS2X_SHOW_WINDOWS_CONSOLE)
        if(MSVC)
            target_link_options(ps2EntryRunner PRIVATE
                $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:/SUBSYSTEM:WINDOWS>
                $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:/ENTRY:mainCRTStartup>
            )
        elseif(MINGW)
            target_link_options(ps2EntryRunner PRIVATE
                $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-mwindows>
            )
        endif()
    endif()
endif()

# Work around WinAPI vs raylib symbol clash for CloseWindow on x64
if(MSVC)
    target_link_options(ps2EntryRunner PRIVATE "/FORCE:MULTIPLE")
endif()

# Vita: Work around for GCC 10's LTO plugin
if(PS2X_IS_VITA)
    target_link_options(ps2EntryRunner PRIVATE "-Wl,--allow-multiple-definition")
    target_sources(ps2EntryRunner PRIVATE src/lib/ps2_vita_runtime.cpp)
    set_source_files_properties(src/lib/ps2_vita_runtime.cpp PROPERTIES
        SKIP_UNITY_BUILD_INCLUSION TRUE
        COMPILE_OPTIONS "-fno-lto"
    )
endif()

if(PS2X_IS_ANDROID)
    target_sources(ps2EntryRunner PRIVATE src/lib/ps2_android_runtime.cpp)
endif()

install(TARGETS ps2_runtime ps2EntryRunner
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

if(WIN32 AND PS2X_ENABLE_FFMPEG)
    install(DIRECTORY "${FFMPEG_BIN_DIR}/"
        DESTINATION bin
        FILES_MATCHING
        PATTERN "*.dll"
    )
endif()

install(DIRECTORY include/
    DESTINATION include
)

# Web build (Emscripten). Experimental: see the game project's tools/web/build_web.sh and docs/web.md.
# PS2X_WEB_MAIN: a source with its own main() that prepares the browser side (file systems) and then calls
# ps2x_web_real_main, which is src/main.cpp's main() renamed. PS2X_WEB_LINK_FLAGS: the emcc link settings.
if(EMSCRIPTEN)
    set(PS2X_WEB_MAIN "" CACHE FILEPATH "Web entry point wrapping main() (calls ps2x_web_real_main)")
    set(PS2X_WEB_LINK_FLAGS "" CACHE STRING "Extra emcc link flags for ps2EntryRunner")
    set_target_properties(ps2EntryRunner PROPERTIES SUFFIX ".js")
    if(PS2X_WEB_MAIN)
        target_sources(ps2EntryRunner PRIVATE "${PS2X_WEB_MAIN}")
        set_source_files_properties("${PS2X_WEB_MAIN}" PROPERTIES SKIP_UNITY_BUILD_INCLUSION TRUE SKIP_PRECOMPILE_HEADERS TRUE)
        set_source_files_properties(src/main.cpp PROPERTIES COMPILE_DEFINITIONS "main=ps2x_web_real_main"
            SKIP_UNITY_BUILD_INCLUSION TRUE)
    endif()
    # clang's wasm backend needs ~25 min for the unity batch holding sfc_register.cpp (alone: 3 s).
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/runner/sfc_register.cpp")
        set_source_files_properties(src/runner/sfc_register.cpp PROPERTIES SKIP_UNITY_BUILD_INCLUSION TRUE)
    endif()
    separate_arguments(PS2X_WEB_LINK_LIST UNIX_COMMAND "${PS2X_WEB_LINK_FLAGS}")
    target_link_options(ps2EntryRunner PRIVATE ${PS2X_WEB_LINK_LIST})
    # An empty list: no canvas moves to the main() pthread, so #canvas stays on the page for the proxied GL context.
    # (Here rather than in PS2X_WEB_LINK_FLAGS: separate_arguments would drop the quotes.)
    target_link_options(ps2EntryRunner PRIVATE "-sOFFSCREENCANVASES_TO_PTHREAD=\"\"")
endif()
