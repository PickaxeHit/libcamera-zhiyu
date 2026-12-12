/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Zero-copy headless OpenGL ES 3.0 motion-adaptive temporal denoiser (TNR),
 * noise-gated sharpening, and direct NV12->YUYV shader packer for SM8750
 * IFE980 DMA-BUF frames on Adreno 830.
 */

#include "ife980_tnr.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include <libcamera/base/log.h>
#include <libcamera/framebuffer.h>

#ifdef HAVE_DEBAYER_EGL
#ifndef EGL_NO_X11
#define EGL_NO_X11
#endif
#define EGL_EGLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#define GL_GLEXT_PROTOTYPES
#include <GLES3/gl32.h>
#include <GLES2/gl2ext.h>
#include <linux/drm_fourcc.h>
#endif

namespace libcamera {

LOG_DEFINE_CATEGORY(Ife980Tnr)

#ifdef HAVE_DEBAYER_EGL

namespace {

const char *kVertSrc = R"(#version 300 es
out vec2 vUv;
void main() {
	vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0,
			(gl_VertexID == 2) ? 3.0 : -1.0);
	vUv = pos * 0.5 + 0.5;
	gl_Position = vec4(pos, 0.0, 1.0);
}
)";

const char *kFragYSrc = R"(#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uCurY;
uniform sampler2D uHistY;
uniform vec2 uTexel;
uniform float uSigma;
uniform float uMaxBlend;

void main() {
	float c0 = texture(uCurY, vUv).r;
	float h0 = texture(uHistY, vUv).r;

	float cL = texture(uCurY, vUv + vec2(-uTexel.x, 0.0)).r;
	float cR = texture(uCurY, vUv + vec2( uTexel.x, 0.0)).r;
	float cU = texture(uCurY, vUv + vec2(0.0, -uTexel.y)).r;
	float cD = texture(uCurY, vUv + vec2(0.0,  uTexel.y)).r;

	float hL = texture(uHistY, vUv + vec2(-uTexel.x, 0.0)).r;
	float hR = texture(uHistY, vUv + vec2( uTexel.x, 0.0)).r;
	float hU = texture(uHistY, vUv + vec2(0.0, -uTexel.y)).r;
	float hD = texture(uHistY, vUv + vec2(0.0,  uTexel.y)).r;

	float dCenter = abs(c0 - h0);
	float dPatch = abs((c0 + cL + cR + cU + cD) - (h0 + hL + hR + hU + hD)) * 0.2;

	float motionMetric = max(dPatch * 1.4, dCenter * 0.55);
	float motion = smoothstep(uSigma * 0.85, uSigma * 2.6, motionMetric);
	float alpha = mix(uMaxBlend, 0.0, motion);

	fragColor = vec4(mix(c0, h0, alpha), 0.0, 0.0, 1.0);
}
)";

const char *kFragUVSrc = R"(#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uCurUV;
uniform sampler2D uHistUV;
uniform sampler2D uCurY;
uniform sampler2D uHistY;
uniform float uSigmaUV;
uniform float uSigmaY;
uniform float uMaxBlend;

void main() {
	vec2 cUV = texture(uCurUV, vUv).rg;
	vec2 hUV = texture(uHistUV, vUv).rg;
	float cY = texture(uCurY, vUv).r;
	float hY = texture(uHistY, vUv).r;

	float dUV = length(cUV - hUV);
	float dY = abs(cY - hY);

	float mUV = smoothstep(uSigmaUV * 0.8, uSigmaUV * 2.5, dUV);
	float mY  = smoothstep(uSigmaY  * 1.0, uSigmaY  * 3.0, dY);
	float alpha = mix(uMaxBlend, 0.0, max(mUV, mY));

	fragColor = vec4(mix(cUV, hUV, alpha), 0.0, 1.0);
}
)";

const char *kFragSharpYSrc = R"(#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uSrcY;
uniform vec2 uTexel;
uniform float uSigma;
uniform float uSharpAmount;

void main() {
	float c = texture(uSrcY, vUv).r;
	float l = texture(uSrcY, vUv + vec2(-uTexel.x, 0.0)).r;
	float r = texture(uSrcY, vUv + vec2( uTexel.x, 0.0)).r;
	float u = texture(uSrcY, vUv + vec2(0.0, -uTexel.y)).r;
	float d = texture(uSrcY, vUv + vec2(0.0,  uTexel.y)).r;

	float blur = 0.25 * (l + r + u + d);
	float detail = c - blur;

	float gate = smoothstep(uSigma * 0.7, uSigma * 2.2, abs(detail));
	float boost = clamp(detail * uSharpAmount * gate, -0.08, 0.08);

	fragColor = vec4(clamp(c + boost, 0.0, 1.0), 0.0, 0.0, 1.0);
}
)";

/*
 * Single-pass noise-gated sharpening + NV12 -> YUYV packing.
 * Target FBO is DRM_FORMAT_ABGR8888 (GL_RGBA8) of size (width/2, height),
 * where little-endian bytes [R, G, B, A] map directly to [Y0, U, Y1, V].
 */
const char *kFragPackYuyvSrc = R"(#version 300 es
precision highp float;
out vec4 fragColor;

uniform sampler2D uSrcY;
uniform sampler2D uSrcUV;
uniform ivec2 uSize;
uniform float uSigma;
uniform float uSharpAmount;

float sampleY(ivec2 p) {
	ivec2 q = clamp(p, ivec2(0), uSize - ivec2(1));
	return texelFetch(uSrcY, q, 0).r;
}

float sharpY(ivec2 p) {
	float c = sampleY(p);
	if (uSharpAmount <= 0.001)
		return c;
	float blur = 0.25 * (sampleY(p + ivec2(-1, 0)) + sampleY(p + ivec2(1, 0)) +
			     sampleY(p + ivec2(0, -1)) + sampleY(p + ivec2(0, 1)));
	float detail = c - blur;
	float gate = smoothstep(uSigma * 0.7, uSigma * 2.2, abs(detail));
	float boost = clamp(detail * uSharpAmount * gate, -0.08, 0.08);
	return clamp(c + boost, 0.0, 1.0);
}

void main() {
	int hx = int(gl_FragCoord.x);
	int y  = int(gl_FragCoord.y);
	float y0 = sharpY(ivec2(hx * 2,     y));
	float y1 = sharpY(ivec2(hx * 2 + 1, y));
	ivec2 uvCoord = clamp(ivec2(hx, y >> 1), ivec2(0), (uSize >> 1) - ivec2(1));
	vec2 uv = texelFetch(uSrcUV, uvCoord, 0).rg;
	fragColor = vec4(y0, uv.x, y1, uv.y);
}
)";

GLuint compileShader(GLenum type, const char *src)
{
	GLuint sh = glCreateShader(type);
	glShaderSource(sh, 1, &src, nullptr);
	glCompileShader(sh);
	GLint ok = 0;
	glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
	if (!ok) {
		char log[512];
		glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
		LOG(Ife980Tnr, Error) << "Shader compile failed: " << log;
		glDeleteShader(sh);
		return 0;
	}
	return sh;
}

GLuint linkProgram(GLuint vs, GLuint fs)
{
	GLuint prog = glCreateProgram();
	glAttachShader(prog, vs);
	glAttachShader(prog, fs);
	glLinkProgram(prog);
	GLint ok = 0;
	glGetProgramiv(prog, GL_LINK_STATUS, &ok);
	if (!ok) {
		char log[512];
		glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
		LOG(Ife980Tnr, Error) << "Program link failed: " << log;
		glDeleteProgram(prog);
		return 0;
	}
	return prog;
}

} /* namespace */

struct Ife980GpuTnr::Impl {
	EGLDisplay dpy = EGL_NO_DISPLAY;
	EGLContext ctx = EGL_NO_CONTEXT;

	PFNEGLCREATEIMAGEKHRPROC createImage = nullptr;
	PFNEGLDESTROYIMAGEKHRPROC destroyImage = nullptr;
	PFNGLEGLIMAGETARGETTEXTURE2DOESPROC targetTex = nullptr;

	GLuint vao = 0;
	GLuint progY = 0;
	GLuint progUV = 0;
	GLuint progSharpY = 0;
	GLuint progPackYuyv = 0;

	GLint locYCur = -1, locYHist = -1, locYTexel = -1, locYSigma = -1, locYMaxBlend = -1;
	GLint locUVCur = -1, locUVHist = -1, locUVCurY = -1, locUVHistY = -1;
	GLint locUVSigmaUV = -1, locUVSigmaY = -1, locUVMaxBlend = -1;
	GLint locSharpSrc = -1, locSharpTexel = -1, locSharpSigma = -1, locSharpAmount = -1;
	GLint locPackSrcY = -1, locPackSrcUV = -1, locPackSize = -1, locPackSigma = -1, locPackSharp = -1;

	GLuint histYTex[2] = { 0, 0 };
	GLuint histYFbo[2] = { 0, 0 };
	GLuint histUVTex[2] = { 0, 0 };
	GLuint histUVFbo[2] = { 0, 0 };

	GLuint dmabufYTex = 0;
	GLuint dmabufYFbo = 0;
	GLuint dmabufUVTex = 0;
	GLuint dmabufUVFbo = 0;
	GLuint dmabufOutTex = 0;
	GLuint dmabufOutFbo = 0;
};

#else

struct Ife980GpuTnr::Impl {
	int dummy = 0;
};

#endif

Ife980GpuTnr::Ife980GpuTnr()
{
	const char *env = std::getenv("LIBCAMERA_IFE980_TNR");
	if (env && std::strcmp(env, "0") == 0)
		enabled_ = false;
}

Ife980GpuTnr::~Ife980GpuTnr()
{
	stop();
}

void Ife980GpuTnr::configure(uint32_t width, uint32_t height, uint32_t stride)
{
	if (width_ != width || height_ != height || stride_ != stride) {
		releaseGl();
		width_ = width;
		height_ = height;
		stride_ = stride;
		initAttempted_ = false;
		hasHistory_ = false;
	}
}

void Ife980GpuTnr::resetHistory()
{
	hasHistory_ = false;
}

void Ife980GpuTnr::stop()
{
	releaseGl();
	initAttempted_ = false;
	hasHistory_ = false;
}

bool Ife980GpuTnr::initGl(bool allowWhenDisabled)
{
#ifndef HAVE_DEBAYER_EGL
	(void)allowWhenDisabled;
	return false;
#else
	if (impl_)
		return true;
	if ((!enabled_ && !allowWhenDisabled) || width_ == 0 || height_ == 0 || stride_ == 0)
		return false;

	auto *g = new Impl();
	g->dpy = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
				       EGL_DEFAULT_DISPLAY, nullptr);
	if (g->dpy == EGL_NO_DISPLAY || !eglInitialize(g->dpy, nullptr, nullptr)) {
		LOG(Ife980Tnr, Warning) << "Surfaceless EGL unavailable, disabling GPU TNR";
		delete g;
		return false;
	}

	eglBindAPI(EGL_OPENGL_ES_API);
	EGLint cfgAttribs[] = {
		EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
		EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
		EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
		EGL_NONE
	};
	EGLConfig cfg = nullptr;
	EGLint ncfg = 0;
	eglChooseConfig(g->dpy, cfgAttribs, &cfg, 1, &ncfg);
	EGLint ctxAttribs[] = {
		EGL_CONTEXT_MAJOR_VERSION, 3,
		EGL_CONTEXT_MINOR_VERSION, 0,
		EGL_NONE
	};
	g->ctx = eglCreateContext(g->dpy, ncfg > 0 ? cfg : EGL_NO_CONFIG_KHR,
				  EGL_NO_CONTEXT, ctxAttribs);
	if (g->ctx == EGL_NO_CONTEXT ||
	    !eglMakeCurrent(g->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, g->ctx)) {
		LOG(Ife980Tnr, Warning) << "Failed to create headless GLES 3.0 context";
		if (g->ctx != EGL_NO_CONTEXT)
			eglDestroyContext(g->dpy, g->ctx);
		delete g;
		return false;
	}

	g->createImage = reinterpret_cast<PFNEGLCREATEIMAGEKHRPROC>(
		eglGetProcAddress("eglCreateImageKHR"));
	g->destroyImage = reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(
		eglGetProcAddress("eglDestroyImageKHR"));
	g->targetTex = reinterpret_cast<PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(
		eglGetProcAddress("glEGLImageTargetTexture2DOES"));
	if (!g->createImage || !g->destroyImage || !g->targetTex) {
		LOG(Ife980Tnr, Warning) << "Missing EGL DMA-BUF extensions";
		eglMakeCurrent(g->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
		eglDestroyContext(g->dpy, g->ctx);
		delete g;
		return false;
	}

	GLuint vs = compileShader(GL_VERTEX_SHADER, kVertSrc);
	GLuint fsY = compileShader(GL_FRAGMENT_SHADER, kFragYSrc);
	GLuint fsUV = compileShader(GL_FRAGMENT_SHADER, kFragUVSrc);
	GLuint fsSharp = compileShader(GL_FRAGMENT_SHADER, kFragSharpYSrc);
	GLuint fsPack = compileShader(GL_FRAGMENT_SHADER, kFragPackYuyvSrc);
	if (!vs || !fsY || !fsUV || !fsSharp || !fsPack) {
		if (vs) glDeleteShader(vs);
		if (fsY) glDeleteShader(fsY);
		if (fsUV) glDeleteShader(fsUV);
		if (fsSharp) glDeleteShader(fsSharp);
		if (fsPack) glDeleteShader(fsPack);
		eglMakeCurrent(g->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
		eglDestroyContext(g->dpy, g->ctx);
		delete g;
		return false;
	}

	g->progY = linkProgram(vs, fsY);
	g->progUV = linkProgram(vs, fsUV);
	g->progSharpY = linkProgram(vs, fsSharp);
	g->progPackYuyv = linkProgram(vs, fsPack);
	glDeleteShader(vs);
	glDeleteShader(fsY);
	glDeleteShader(fsUV);
	glDeleteShader(fsSharp);
	glDeleteShader(fsPack);
	if (!g->progY || !g->progUV || !g->progSharpY || !g->progPackYuyv) {
		if (g->progY) glDeleteProgram(g->progY);
		if (g->progUV) glDeleteProgram(g->progUV);
		if (g->progSharpY) glDeleteProgram(g->progSharpY);
		if (g->progPackYuyv) glDeleteProgram(g->progPackYuyv);
		eglMakeCurrent(g->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
		eglDestroyContext(g->dpy, g->ctx);
		delete g;
		return false;
	}

	g->locYCur = glGetUniformLocation(g->progY, "uCurY");
	g->locYHist = glGetUniformLocation(g->progY, "uHistY");
	g->locYTexel = glGetUniformLocation(g->progY, "uTexel");
	g->locYSigma = glGetUniformLocation(g->progY, "uSigma");
	g->locYMaxBlend = glGetUniformLocation(g->progY, "uMaxBlend");

	g->locUVCur = glGetUniformLocation(g->progUV, "uCurUV");
	g->locUVHist = glGetUniformLocation(g->progUV, "uHistUV");
	g->locUVCurY = glGetUniformLocation(g->progUV, "uCurY");
	g->locUVHistY = glGetUniformLocation(g->progUV, "uHistY");
	g->locUVSigmaUV = glGetUniformLocation(g->progUV, "uSigmaUV");
	g->locUVSigmaY = glGetUniformLocation(g->progUV, "uSigmaY");
	g->locUVMaxBlend = glGetUniformLocation(g->progUV, "uMaxBlend");

	g->locSharpSrc = glGetUniformLocation(g->progSharpY, "uSrcY");
	g->locSharpTexel = glGetUniformLocation(g->progSharpY, "uTexel");
	g->locSharpSigma = glGetUniformLocation(g->progSharpY, "uSigma");
	g->locSharpAmount = glGetUniformLocation(g->progSharpY, "uSharpAmount");

	g->locPackSrcY = glGetUniformLocation(g->progPackYuyv, "uSrcY");
	g->locPackSrcUV = glGetUniformLocation(g->progPackYuyv, "uSrcUV");
	g->locPackSize = glGetUniformLocation(g->progPackYuyv, "uSize");
	g->locPackSigma = glGetUniformLocation(g->progPackYuyv, "uSigma");
	g->locPackSharp = glGetUniformLocation(g->progPackYuyv, "uSharpAmount");

	glGenVertexArrays(1, &g->vao);
	glGenTextures(2, g->histYTex);
	glGenFramebuffers(2, g->histYFbo);
	glGenTextures(2, g->histUVTex);
	glGenFramebuffers(2, g->histUVFbo);

	for (int i = 0; i < 2; ++i) {
		glBindTexture(GL_TEXTURE_2D, g->histYTex[i]);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, width_, height_, 0,
			     GL_RED, GL_UNSIGNED_BYTE, nullptr);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glBindFramebuffer(GL_FRAMEBUFFER, g->histYFbo[i]);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				       GL_TEXTURE_2D, g->histYTex[i], 0);

		glBindTexture(GL_TEXTURE_2D, g->histUVTex[i]);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RG8, width_ / 2, height_ / 2, 0,
			     GL_RG, GL_UNSIGNED_BYTE, nullptr);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glBindFramebuffer(GL_FRAMEBUFFER, g->histUVFbo[i]);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				       GL_TEXTURE_2D, g->histUVTex[i], 0);
	}

	glGenTextures(1, &g->dmabufYTex);
	glGenFramebuffers(1, &g->dmabufYFbo);
	glGenTextures(1, &g->dmabufUVTex);
	glGenFramebuffers(1, &g->dmabufUVFbo);
	glGenTextures(1, &g->dmabufOutTex);
	glGenFramebuffers(1, &g->dmabufOutFbo);

	impl_ = g;
	curIdx_ = 0;
	hasHistory_ = false;
	LOG(Ife980Tnr, Info)
		<< "Initialized Adreno GPU TNR+Pack ("
		<< reinterpret_cast<const char *>(glGetString(GL_RENDERER))
		<< ") " << width_ << "x" << height_ << " stride=" << stride_;
	return true;
#endif
}

void Ife980GpuTnr::releaseGl()
{
#ifdef HAVE_DEBAYER_EGL
	if (!impl_)
		return;
	Impl *g = impl_;
	impl_ = nullptr;

	if (g->dpy != EGL_NO_DISPLAY && g->ctx != EGL_NO_CONTEXT) {
		eglMakeCurrent(g->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, g->ctx);
		if (g->dmabufOutFbo) glDeleteFramebuffers(1, &g->dmabufOutFbo);
		if (g->dmabufOutTex) glDeleteTextures(1, &g->dmabufOutTex);
		if (g->dmabufYFbo) glDeleteFramebuffers(1, &g->dmabufYFbo);
		if (g->dmabufYTex) glDeleteTextures(1, &g->dmabufYTex);
		if (g->dmabufUVFbo) glDeleteFramebuffers(1, &g->dmabufUVFbo);
		if (g->dmabufUVTex) glDeleteTextures(1, &g->dmabufUVTex);
		glDeleteFramebuffers(2, g->histYFbo);
		glDeleteTextures(2, g->histYTex);
		glDeleteFramebuffers(2, g->histUVFbo);
		glDeleteTextures(2, g->histUVTex);
		if (g->vao) glDeleteVertexArrays(1, &g->vao);
		if (g->progY) glDeleteProgram(g->progY);
		if (g->progUV) glDeleteProgram(g->progUV);
		if (g->progSharpY) glDeleteProgram(g->progSharpY);
		if (g->progPackYuyv) glDeleteProgram(g->progPackYuyv);
		eglMakeCurrent(g->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
		eglDestroyContext(g->dpy, g->ctx);
	}
	delete g;
#endif
}

bool Ife980GpuTnr::process([[maybe_unused]] FrameBuffer *buffer,
			   [[maybe_unused]] double gainX)
{
#ifndef HAVE_DEBAYER_EGL
	return false;
#else
	if (!enabled_ || !buffer || buffer->planes().empty())
		return false;

	if (!impl_) {
		if (initAttempted_)
			return false;
		initAttempted_ = true;
		if (!initGl(false))
			return false;
	}

	Impl *g = impl_;
	if (eglGetCurrentContext() != g->ctx) {
		if (!eglMakeCurrent(g->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, g->ctx))
			return false;
	}

	const int fd = buffer->planes()[0].fd.get();
	if (fd < 0)
		return false;

	auto t0 = std::chrono::steady_clock::now();

	EGLint attrY[] = {
		EGL_WIDTH, static_cast<EGLint>(width_),
		EGL_HEIGHT, static_cast<EGLint>(height_),
		EGL_LINUX_DRM_FOURCC_EXT, DRM_FORMAT_R8,
		EGL_DMA_BUF_PLANE0_FD_EXT, fd,
		EGL_DMA_BUF_PLANE0_OFFSET_EXT, 0,
		EGL_DMA_BUF_PLANE0_PITCH_EXT, static_cast<EGLint>(stride_),
		EGL_NONE
	};
	EGLImageKHR imgY = g->createImage(g->dpy, EGL_NO_CONTEXT,
					  EGL_LINUX_DMA_BUF_EXT, nullptr, attrY);
	if (imgY == EGL_NO_IMAGE_KHR)
		return false;

	EGLint attrUV[] = {
		EGL_WIDTH, static_cast<EGLint>(width_ / 2),
		EGL_HEIGHT, static_cast<EGLint>(height_ / 2),
		EGL_LINUX_DRM_FOURCC_EXT, DRM_FORMAT_GR88,
		EGL_DMA_BUF_PLANE0_FD_EXT, fd,
		EGL_DMA_BUF_PLANE0_OFFSET_EXT, static_cast<EGLint>(stride_ * height_),
		EGL_DMA_BUF_PLANE0_PITCH_EXT, static_cast<EGLint>(stride_),
		EGL_NONE
	};
	EGLImageKHR imgUV = g->createImage(g->dpy, EGL_NO_CONTEXT,
					   EGL_LINUX_DMA_BUF_EXT, nullptr, attrUV);
	if (imgUV == EGL_NO_IMAGE_KHR) {
		g->destroyImage(g->dpy, imgY);
		return false;
	}

	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, g->dmabufYTex);
	g->targetTex(GL_TEXTURE_2D, imgY);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glBindFramebuffer(GL_FRAMEBUFFER, g->dmabufYFbo);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			       GL_TEXTURE_2D, g->dmabufYTex, 0);

	glActiveTexture(GL_TEXTURE1);
	glBindTexture(GL_TEXTURE_2D, g->dmabufUVTex);
	g->targetTex(GL_TEXTURE_2D, imgUV);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glBindFramebuffer(GL_FRAMEBUFFER, g->dmabufUVFbo);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			       GL_TEXTURE_2D, g->dmabufUVTex, 0);

	if (!hasHistory_) {
		glBindFramebuffer(GL_READ_FRAMEBUFFER, g->dmabufYFbo);
		glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g->histYFbo[curIdx_]);
		glBlitFramebuffer(0, 0, width_, height_, 0, 0, width_, height_,
				  GL_COLOR_BUFFER_BIT, GL_NEAREST);

		glBindFramebuffer(GL_READ_FRAMEBUFFER, g->dmabufUVFbo);
		glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g->histUVFbo[curIdx_]);
		glBlitFramebuffer(0, 0, width_ / 2, height_ / 2,
				  0, 0, width_ / 2, height_ / 2,
				  GL_COLOR_BUFFER_BIT, GL_NEAREST);

		glFinish();
		hasHistory_ = true;
	} else {
		const int nextIdx = 1 - curIdx_;
		const float sigmaY = static_cast<float>(
			std::clamp(0.016 + 0.0045 * gainX, 0.018, 0.075));
		const float sigmaUV = sigmaY * 1.4f;
		const float maxBlend = static_cast<float>(
			std::clamp(0.55 + 0.025 * gainX, 0.55, 0.84));

		glBindVertexArray(g->vao);

		/* Pass 1: Motion-adaptive temporal IIR on Y plane */
		glBindFramebuffer(GL_FRAMEBUFFER, g->histYFbo[nextIdx]);
		glViewport(0, 0, width_, height_);
		glUseProgram(g->progY);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, g->dmabufYTex);
		glUniform1i(g->locYCur, 0);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, g->histYTex[curIdx_]);
		glUniform1i(g->locYHist, 1);
		glUniform2f(g->locYTexel, 1.0f / width_, 1.0f / height_);
		glUniform1f(g->locYSigma, sigmaY);
		glUniform1f(g->locYMaxBlend, maxBlend);
		glDrawArrays(GL_TRIANGLES, 0, 3);

		/* Pass 2: Motion-adaptive temporal IIR on UV plane */
		glBindFramebuffer(GL_FRAMEBUFFER, g->histUVFbo[nextIdx]);
		glViewport(0, 0, width_ / 2, height_ / 2);
		glUseProgram(g->progUV);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, g->dmabufUVTex);
		glUniform1i(g->locUVCur, 0);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, g->histUVTex[curIdx_]);
		glUniform1i(g->locUVHist, 1);
		glActiveTexture(GL_TEXTURE2);
		glBindTexture(GL_TEXTURE_2D, g->dmabufYTex);
		glUniform1i(g->locUVCurY, 2);
		glActiveTexture(GL_TEXTURE3);
		glBindTexture(GL_TEXTURE_2D, g->histYTex[curIdx_]);
		glUniform1i(g->locUVHistY, 3);
		glUniform1f(g->locUVSigmaUV, sigmaUV);
		glUniform1f(g->locUVSigmaY, sigmaY);
		glUniform1f(g->locUVMaxBlend, maxBlend);
		glDrawArrays(GL_TRIANGLES, 0, 3);

		/* Pass 3: Non-recursive noise-gated edge sharpening directly into Y DMA-BUF */
		const float sharpAmt = static_cast<float>(
			std::clamp(0.55 - 0.022 * gainX, 0.22, 0.55));
		glBindFramebuffer(GL_FRAMEBUFFER, g->dmabufYFbo);
		glViewport(0, 0, width_, height_);
		glUseProgram(g->progSharpY);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, g->histYTex[nextIdx]);
		glUniform1i(g->locSharpSrc, 0);
		glUniform2f(g->locSharpTexel, 1.0f / width_, 1.0f / height_);
		glUniform1f(g->locSharpSigma, sigmaY);
		glUniform1f(g->locSharpAmount, sharpAmt);
		glDrawArrays(GL_TRIANGLES, 0, 3);

		/* Zero-copy hardware blit UV back into NV12 DMA-BUF */
		glBindFramebuffer(GL_READ_FRAMEBUFFER, g->histUVFbo[nextIdx]);
		glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g->dmabufUVFbo);
		glBlitFramebuffer(0, 0, width_ / 2, height_ / 2,
				  0, 0, width_ / 2, height_ / 2,
				  GL_COLOR_BUFFER_BIT, GL_NEAREST);

		glFinish();
		curIdx_ = nextIdx;
	}

	g->destroyImage(g->dpy, imgUV);
	g->destroyImage(g->dpy, imgY);

	auto t1 = std::chrono::steady_clock::now();
	lastGpuMs_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
	return true;
#endif
}

bool Ife980GpuTnr::processToYuyv([[maybe_unused]] FrameBuffer *inputNv12,
				 [[maybe_unused]] FrameBuffer *outputYuyv,
				 [[maybe_unused]] uint32_t yuyvStride,
				 [[maybe_unused]] double gainX,
				 [[maybe_unused]] bool runTnr)
{
#ifndef HAVE_DEBAYER_EGL
	return false;
#else
	if (!inputNv12 || inputNv12->planes().empty() ||
	    !outputYuyv || outputYuyv->planes().empty())
		return false;

	if (!impl_) {
		if (initAttempted_)
			return false;
		initAttempted_ = true;
		if (!initGl(true))
			return false;
	}

	Impl *g = impl_;
	if (eglGetCurrentContext() != g->ctx) {
		if (!eglMakeCurrent(g->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, g->ctx))
			return false;
	}

	const int inFd = inputNv12->planes()[0].fd.get();
	const int outFd = outputYuyv->planes()[0].fd.get();
	if (inFd < 0 || outFd < 0)
		return false;

	auto t0 = std::chrono::steady_clock::now();

	EGLint attrY[] = {
		EGL_WIDTH, static_cast<EGLint>(width_),
		EGL_HEIGHT, static_cast<EGLint>(height_),
		EGL_LINUX_DRM_FOURCC_EXT, DRM_FORMAT_R8,
		EGL_DMA_BUF_PLANE0_FD_EXT, inFd,
		EGL_DMA_BUF_PLANE0_OFFSET_EXT, 0,
		EGL_DMA_BUF_PLANE0_PITCH_EXT, static_cast<EGLint>(stride_),
		EGL_NONE
	};
	EGLImageKHR imgY = g->createImage(g->dpy, EGL_NO_CONTEXT,
					  EGL_LINUX_DMA_BUF_EXT, nullptr, attrY);
	if (imgY == EGL_NO_IMAGE_KHR)
		return false;

	EGLint attrUV[] = {
		EGL_WIDTH, static_cast<EGLint>(width_ / 2),
		EGL_HEIGHT, static_cast<EGLint>(height_ / 2),
		EGL_LINUX_DRM_FOURCC_EXT, DRM_FORMAT_GR88,
		EGL_DMA_BUF_PLANE0_FD_EXT, inFd,
		EGL_DMA_BUF_PLANE0_OFFSET_EXT, static_cast<EGLint>(stride_ * height_),
		EGL_DMA_BUF_PLANE0_PITCH_EXT, static_cast<EGLint>(stride_),
		EGL_NONE
	};
	EGLImageKHR imgUV = g->createImage(g->dpy, EGL_NO_CONTEXT,
					   EGL_LINUX_DMA_BUF_EXT, nullptr, attrUV);
	if (imgUV == EGL_NO_IMAGE_KHR) {
		g->destroyImage(g->dpy, imgY);
		return false;
	}

	EGLint attrOut[] = {
		EGL_WIDTH, static_cast<EGLint>(width_ / 2),
		EGL_HEIGHT, static_cast<EGLint>(height_),
		EGL_LINUX_DRM_FOURCC_EXT, DRM_FORMAT_ABGR8888,
		EGL_DMA_BUF_PLANE0_FD_EXT, outFd,
		EGL_DMA_BUF_PLANE0_OFFSET_EXT, 0,
		EGL_DMA_BUF_PLANE0_PITCH_EXT, static_cast<EGLint>(yuyvStride),
		EGL_NONE
	};
	EGLImageKHR imgOut = g->createImage(g->dpy, EGL_NO_CONTEXT,
					    EGL_LINUX_DMA_BUF_EXT, nullptr, attrOut);
	if (imgOut == EGL_NO_IMAGE_KHR) {
		g->destroyImage(g->dpy, imgUV);
		g->destroyImage(g->dpy, imgY);
		return false;
	}

	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, g->dmabufYTex);
	g->targetTex(GL_TEXTURE_2D, imgY);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glBindFramebuffer(GL_FRAMEBUFFER, g->dmabufYFbo);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			       GL_TEXTURE_2D, g->dmabufYTex, 0);

	glActiveTexture(GL_TEXTURE1);
	glBindTexture(GL_TEXTURE_2D, g->dmabufUVTex);
	g->targetTex(GL_TEXTURE_2D, imgUV);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glBindFramebuffer(GL_FRAMEBUFFER, g->dmabufUVFbo);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			       GL_TEXTURE_2D, g->dmabufUVTex, 0);

	glActiveTexture(GL_TEXTURE2);
	glBindTexture(GL_TEXTURE_2D, g->dmabufOutTex);
	g->targetTex(GL_TEXTURE_2D, imgOut);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glBindFramebuffer(GL_FRAMEBUFFER, g->dmabufOutFbo);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
			       GL_TEXTURE_2D, g->dmabufOutTex, 0);

	const float sigmaY = static_cast<float>(
		std::clamp(0.016 + 0.0045 * gainX, 0.018, 0.075));
	GLuint packSrcY = g->dmabufYTex;
	GLuint packSrcUV = g->dmabufUVTex;
	float sharpAmt = 0.0f;

	glBindVertexArray(g->vao);

	if (runTnr && enabled_) {
		if (!hasHistory_) {
			glBindFramebuffer(GL_READ_FRAMEBUFFER, g->dmabufYFbo);
			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g->histYFbo[curIdx_]);
			glBlitFramebuffer(0, 0, width_, height_, 0, 0, width_, height_,
					  GL_COLOR_BUFFER_BIT, GL_NEAREST);

			glBindFramebuffer(GL_READ_FRAMEBUFFER, g->dmabufUVFbo);
			glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g->histUVFbo[curIdx_]);
			glBlitFramebuffer(0, 0, width_ / 2, height_ / 2,
					  0, 0, width_ / 2, height_ / 2,
					  GL_COLOR_BUFFER_BIT, GL_NEAREST);

			hasHistory_ = true;
			packSrcY = g->histYTex[curIdx_];
			packSrcUV = g->histUVTex[curIdx_];
		} else {
			const int nextIdx = 1 - curIdx_;
			const float sigmaUV = sigmaY * 1.4f;
			const float maxBlend = static_cast<float>(
				std::clamp(0.55 + 0.025 * gainX, 0.55, 0.84));

			glBindFramebuffer(GL_FRAMEBUFFER, g->histYFbo[nextIdx]);
			glViewport(0, 0, width_, height_);
			glUseProgram(g->progY);
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, g->dmabufYTex);
			glUniform1i(g->locYCur, 0);
			glActiveTexture(GL_TEXTURE1);
			glBindTexture(GL_TEXTURE_2D, g->histYTex[curIdx_]);
			glUniform1i(g->locYHist, 1);
			glUniform2f(g->locYTexel, 1.0f / width_, 1.0f / height_);
			glUniform1f(g->locYSigma, sigmaY);
			glUniform1f(g->locYMaxBlend, maxBlend);
			glDrawArrays(GL_TRIANGLES, 0, 3);

			glBindFramebuffer(GL_FRAMEBUFFER, g->histUVFbo[nextIdx]);
			glViewport(0, 0, width_ / 2, height_ / 2);
			glUseProgram(g->progUV);
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, g->dmabufUVTex);
			glUniform1i(g->locUVCur, 0);
			glActiveTexture(GL_TEXTURE1);
			glBindTexture(GL_TEXTURE_2D, g->histUVTex[curIdx_]);
			glUniform1i(g->locUVHist, 1);
			glActiveTexture(GL_TEXTURE2);
			glBindTexture(GL_TEXTURE_2D, g->dmabufYTex);
			glUniform1i(g->locUVCurY, 2);
			glActiveTexture(GL_TEXTURE3);
			glBindTexture(GL_TEXTURE_2D, g->histYTex[curIdx_]);
			glUniform1i(g->locUVHistY, 3);
			glUniform1f(g->locUVSigmaUV, sigmaUV);
			glUniform1f(g->locUVSigmaY, sigmaY);
			glUniform1f(g->locUVMaxBlend, maxBlend);
			glDrawArrays(GL_TRIANGLES, 0, 3);

			curIdx_ = nextIdx;
			packSrcY = g->histYTex[nextIdx];
			packSrcUV = g->histUVTex[nextIdx];
			sharpAmt = static_cast<float>(
				std::clamp(0.55 - 0.022 * gainX, 0.22, 0.55));
		}
	}

	/* Fused sharpening + NV12 -> YUYV packing pass directly into output DMA-BUF */
	glBindFramebuffer(GL_FRAMEBUFFER, g->dmabufOutFbo);
	glViewport(0, 0, width_ / 2, height_);
	glUseProgram(g->progPackYuyv);
	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, packSrcY);
	glUniform1i(g->locPackSrcY, 0);
	glActiveTexture(GL_TEXTURE1);
	glBindTexture(GL_TEXTURE_2D, packSrcUV);
	glUniform1i(g->locPackSrcUV, 1);
	glUniform2i(g->locPackSize, static_cast<GLint>(width_), static_cast<GLint>(height_));
	glUniform1f(g->locPackSigma, sigmaY);
	glUniform1f(g->locPackSharp, sharpAmt);
	glDrawArrays(GL_TRIANGLES, 0, 3);

	glFinish();

	g->destroyImage(g->dpy, imgOut);
	g->destroyImage(g->dpy, imgUV);
	g->destroyImage(g->dpy, imgY);

	auto t1 = std::chrono::steady_clock::now();
	lastGpuMs_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
	return true;
#endif
}

} /* namespace libcamera */
