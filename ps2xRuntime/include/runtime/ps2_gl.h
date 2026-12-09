// OpenGL ES 3.1 for the SDL3 host and the GPU renderer.
//
// Linux links libGLESv2 and calls it directly. Windows has no GLES library: its drivers create an OpenGL ES context
// through WGL (or ANGLE's libEGL/libGLESv2 when present), and the functions are looked up while the program runs.
// With PS2X_GL_LOADER defined, every gl* function the runtime calls is a pointer filled by ps2x::gl::load() after the
// context is created. Add a function here when new code calls one that is not in the list.
#pragma once

#if defined(PS2X_GL_LOADER)
#define GL_GLES_PROTOTYPES 0
#endif
#include <GLES3/gl31.h>

#if defined(PS2X_GL_LOADER)
#include <string>

#define PS2X_GL_FUNCTIONS(X) \
    X(glActiveTexture, PFNGLACTIVETEXTUREPROC) \
    X(glAttachShader, PFNGLATTACHSHADERPROC) \
    X(glBeginQuery, PFNGLBEGINQUERYPROC) \
    X(glBeginTransformFeedback, PFNGLBEGINTRANSFORMFEEDBACKPROC) \
    X(glBindBuffer, PFNGLBINDBUFFERPROC) \
    X(glBindBufferBase, PFNGLBINDBUFFERBASEPROC) \
    X(glBindFramebuffer, PFNGLBINDFRAMEBUFFERPROC) \
    X(glBindImageTexture, PFNGLBINDIMAGETEXTUREPROC) \
    X(glBindSampler, PFNGLBINDSAMPLERPROC) \
    X(glBindTexture, PFNGLBINDTEXTUREPROC) \
    X(glBindVertexArray, PFNGLBINDVERTEXARRAYPROC) \
    X(glBlendColor, PFNGLBLENDCOLORPROC) \
    X(glBlendEquationSeparate, PFNGLBLENDEQUATIONSEPARATEPROC) \
    X(glBlendFuncSeparate, PFNGLBLENDFUNCSEPARATEPROC) \
    X(glBlitFramebuffer, PFNGLBLITFRAMEBUFFERPROC) \
    X(glBufferData, PFNGLBUFFERDATAPROC) \
    X(glBufferSubData, PFNGLBUFFERSUBDATAPROC) \
    X(glCheckFramebufferStatus, PFNGLCHECKFRAMEBUFFERSTATUSPROC) \
    X(glClear, PFNGLCLEARPROC) \
    X(glClearBufferfv, PFNGLCLEARBUFFERFVPROC) \
    X(glClearColor, PFNGLCLEARCOLORPROC) \
    X(glColorMask, PFNGLCOLORMASKPROC) \
    X(glCompileShader, PFNGLCOMPILESHADERPROC) \
    X(glCopyTexSubImage2D, PFNGLCOPYTEXSUBIMAGE2DPROC) \
    X(glCreateProgram, PFNGLCREATEPROGRAMPROC) \
    X(glCreateShader, PFNGLCREATESHADERPROC) \
    X(glDeleteFramebuffers, PFNGLDELETEFRAMEBUFFERSPROC) \
    X(glDeleteProgram, PFNGLDELETEPROGRAMPROC) \
    X(glDeleteShader, PFNGLDELETESHADERPROC) \
    X(glDeleteSync, PFNGLDELETESYNCPROC) \
    X(glDeleteTextures, PFNGLDELETETEXTURESPROC) \
    X(glDeleteVertexArrays, PFNGLDELETEVERTEXARRAYSPROC) \
    X(glDepthFunc, PFNGLDEPTHFUNCPROC) \
    X(glDepthMask, PFNGLDEPTHMASKPROC) \
    X(glDisable, PFNGLDISABLEPROC) \
    X(glDispatchCompute, PFNGLDISPATCHCOMPUTEPROC) \
    X(glDrawArrays, PFNGLDRAWARRAYSPROC) \
    X(glEnable, PFNGLENABLEPROC) \
    X(glEnableVertexAttribArray, PFNGLENABLEVERTEXATTRIBARRAYPROC) \
    X(glEndQuery, PFNGLENDQUERYPROC) \
    X(glEndTransformFeedback, PFNGLENDTRANSFORMFEEDBACKPROC) \
    X(glFenceSync, PFNGLFENCESYNCPROC) \
    X(glFlush, PFNGLFLUSHPROC) \
    X(glFramebufferTexture2D, PFNGLFRAMEBUFFERTEXTURE2DPROC) \
    X(glGenBuffers, PFNGLGENBUFFERSPROC) \
    X(glGenFramebuffers, PFNGLGENFRAMEBUFFERSPROC) \
    X(glGenQueries, PFNGLGENQUERIESPROC) \
    X(glGenSamplers, PFNGLGENSAMPLERSPROC) \
    X(glGenTextures, PFNGLGENTEXTURESPROC) \
    X(glGenVertexArrays, PFNGLGENVERTEXARRAYSPROC) \
    X(glGetError, PFNGLGETERRORPROC) \
    X(glGetIntegerv, PFNGLGETINTEGERVPROC) \
    X(glGetProgramInfoLog, PFNGLGETPROGRAMINFOLOGPROC) \
    X(glGetProgramiv, PFNGLGETPROGRAMIVPROC) \
    X(glGetQueryObjectuiv, PFNGLGETQUERYOBJECTUIVPROC) \
    X(glGetShaderInfoLog, PFNGLGETSHADERINFOLOGPROC) \
    X(glGetShaderiv, PFNGLGETSHADERIVPROC) \
    X(glGetString, PFNGLGETSTRINGPROC) \
    X(glGetStringi, PFNGLGETSTRINGIPROC) \
    X(glGetUniformLocation, PFNGLGETUNIFORMLOCATIONPROC) \
    X(glLineWidth, PFNGLLINEWIDTHPROC) \
    X(glLinkProgram, PFNGLLINKPROGRAMPROC) \
    X(glMapBufferRange, PFNGLMAPBUFFERRANGEPROC) \
    X(glMemoryBarrier, PFNGLMEMORYBARRIERPROC) \
    X(glPixelStorei, PFNGLPIXELSTOREIPROC) \
    X(glReadPixels, PFNGLREADPIXELSPROC) \
    X(glSamplerParameteri, PFNGLSAMPLERPARAMETERIPROC) \
    X(glScissor, PFNGLSCISSORPROC) \
    X(glShaderSource, PFNGLSHADERSOURCEPROC) \
    X(glTexImage2D, PFNGLTEXIMAGE2DPROC) \
    X(glTexParameteri, PFNGLTEXPARAMETERIPROC) \
    X(glTexStorage2D, PFNGLTEXSTORAGE2DPROC) \
    X(glTexSubImage2D, PFNGLTEXSUBIMAGE2DPROC) \
    X(glTransformFeedbackVaryings, PFNGLTRANSFORMFEEDBACKVARYINGSPROC) \
    X(glUniform1f, PFNGLUNIFORM1FPROC) \
    X(glUniform1i, PFNGLUNIFORM1IPROC) \
    X(glUniform2f, PFNGLUNIFORM2FPROC) \
    X(glUniform2i, PFNGLUNIFORM2IPROC) \
    X(glUniform4f, PFNGLUNIFORM4FPROC) \
    X(glUniform4fv, PFNGLUNIFORM4FVPROC) \
    X(glUniform4i, PFNGLUNIFORM4IPROC) \
    X(glUniform4iv, PFNGLUNIFORM4IVPROC) \
    X(glUnmapBuffer, PFNGLUNMAPBUFFERPROC) \
    X(glUseProgram, PFNGLUSEPROGRAMPROC) \
    X(glVertexAttribPointer, PFNGLVERTEXATTRIBPOINTERPROC) \
    X(glViewport, PFNGLVIEWPORTPROC) \
    X(glWaitSync, PFNGLWAITSYNCPROC)

#define PS2X_GL_DECLARE(name, type) extern type ps2x_##name;
PS2X_GL_FUNCTIONS(PS2X_GL_DECLARE)
#undef PS2X_GL_DECLARE

#define glActiveTexture ps2x_glActiveTexture
#define glAttachShader ps2x_glAttachShader
#define glBeginQuery ps2x_glBeginQuery
#define glBeginTransformFeedback ps2x_glBeginTransformFeedback
#define glBindBuffer ps2x_glBindBuffer
#define glBindBufferBase ps2x_glBindBufferBase
#define glBindFramebuffer ps2x_glBindFramebuffer
#define glBindImageTexture ps2x_glBindImageTexture
#define glBindSampler ps2x_glBindSampler
#define glBindTexture ps2x_glBindTexture
#define glBindVertexArray ps2x_glBindVertexArray
#define glBlendColor ps2x_glBlendColor
#define glBlendEquationSeparate ps2x_glBlendEquationSeparate
#define glBlendFuncSeparate ps2x_glBlendFuncSeparate
#define glBlitFramebuffer ps2x_glBlitFramebuffer
#define glBufferData ps2x_glBufferData
#define glBufferSubData ps2x_glBufferSubData
#define glCheckFramebufferStatus ps2x_glCheckFramebufferStatus
#define glClear ps2x_glClear
#define glClearBufferfv ps2x_glClearBufferfv
#define glClearColor ps2x_glClearColor
#define glColorMask ps2x_glColorMask
#define glCompileShader ps2x_glCompileShader
#define glCopyTexSubImage2D ps2x_glCopyTexSubImage2D
#define glCreateProgram ps2x_glCreateProgram
#define glCreateShader ps2x_glCreateShader
#define glDeleteFramebuffers ps2x_glDeleteFramebuffers
#define glDeleteProgram ps2x_glDeleteProgram
#define glDeleteShader ps2x_glDeleteShader
#define glDeleteSync ps2x_glDeleteSync
#define glDeleteTextures ps2x_glDeleteTextures
#define glDeleteVertexArrays ps2x_glDeleteVertexArrays
#define glDepthFunc ps2x_glDepthFunc
#define glDepthMask ps2x_glDepthMask
#define glDisable ps2x_glDisable
#define glDispatchCompute ps2x_glDispatchCompute
#define glDrawArrays ps2x_glDrawArrays
#define glEnable ps2x_glEnable
#define glEnableVertexAttribArray ps2x_glEnableVertexAttribArray
#define glEndQuery ps2x_glEndQuery
#define glEndTransformFeedback ps2x_glEndTransformFeedback
#define glFenceSync ps2x_glFenceSync
#define glFlush ps2x_glFlush
#define glFramebufferTexture2D ps2x_glFramebufferTexture2D
#define glGenBuffers ps2x_glGenBuffers
#define glGenFramebuffers ps2x_glGenFramebuffers
#define glGenQueries ps2x_glGenQueries
#define glGenSamplers ps2x_glGenSamplers
#define glGenTextures ps2x_glGenTextures
#define glGenVertexArrays ps2x_glGenVertexArrays
#define glGetError ps2x_glGetError
#define glGetIntegerv ps2x_glGetIntegerv
#define glGetProgramInfoLog ps2x_glGetProgramInfoLog
#define glGetProgramiv ps2x_glGetProgramiv
#define glGetQueryObjectuiv ps2x_glGetQueryObjectuiv
#define glGetShaderInfoLog ps2x_glGetShaderInfoLog
#define glGetShaderiv ps2x_glGetShaderiv
#define glGetString ps2x_glGetString
#define glGetStringi ps2x_glGetStringi
#define glGetUniformLocation ps2x_glGetUniformLocation
#define glLineWidth ps2x_glLineWidth
#define glLinkProgram ps2x_glLinkProgram
#define glMapBufferRange ps2x_glMapBufferRange
#define glMemoryBarrier ps2x_glMemoryBarrier
#define glPixelStorei ps2x_glPixelStorei
#define glReadPixels ps2x_glReadPixels
#define glSamplerParameteri ps2x_glSamplerParameteri
#define glScissor ps2x_glScissor
#define glShaderSource ps2x_glShaderSource
#define glTexImage2D ps2x_glTexImage2D
#define glTexParameteri ps2x_glTexParameteri
#define glTexStorage2D ps2x_glTexStorage2D
#define glTexSubImage2D ps2x_glTexSubImage2D
#define glTransformFeedbackVaryings ps2x_glTransformFeedbackVaryings
#define glUniform1f ps2x_glUniform1f
#define glUniform1i ps2x_glUniform1i
#define glUniform2f ps2x_glUniform2f
#define glUniform2i ps2x_glUniform2i
#define glUniform4f ps2x_glUniform4f
#define glUniform4fv ps2x_glUniform4fv
#define glUniform4i ps2x_glUniform4i
#define glUniform4iv ps2x_glUniform4iv
#define glUnmapBuffer ps2x_glUnmapBuffer
#define glUseProgram ps2x_glUseProgram
#define glVertexAttribPointer ps2x_glVertexAttribPointer
#define glViewport ps2x_glViewport
#define glWaitSync ps2x_glWaitSync

namespace ps2x::gl
{
    // Looks up every function with SDL_GL_GetProcAddress for the current context. False when one is missing; its
    // name is then in *missing.
    bool load(std::string *missing = nullptr);
}
#endif

namespace ps2x::gl
{
    // glTextureBarrier (desktop OpenGL 4.5, ARB/NV_texture_barrier), or null. The caller checks that the current
    // context supports it: OpenGL ES has no such function, and the lookup may still return a pointer there.
    using TextureBarrierFn = void(GL_APIENTRYP)(void);
    TextureBarrierFn textureBarrier();
}
