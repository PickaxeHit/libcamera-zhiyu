/* SPDX-License-Identifier: LGPL-2.1-or-later */
/*
 * Zero-copy headless OpenGL ES 3.0 feedback-free FIR temporal denoiser (TNR),
 * edge-guided UV false-color suppression (FCS), noise-gated sharpening, and
 * direct NV12->YUYV shader packer for SM8750 IFE980 DMA-BUF frames on Adreno.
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
#include <linux/dma-buf.h>
#include <linux/drm_fourcc.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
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

/*
 * Feedback-free 3-frame FIR bilateral temporal denoiser on Y plane.
 * All inputs (uY0, uY1, uY2) are strictly raw ISP frames from the ring buffer,
 * never previous TNR outputs — eliminating infinite recursive ghosting trails.
 */
const char *kFragFirYSrc = R"(#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uY0;
uniform sampler2D uY1;
uniform sampler2D uY2;
uniform vec2 uTexel;
uniform float uSigma;
uniform float uStrength;
uniform float uHasY2;

float patchAvg(sampler2D tex, vec2 uv) {
	return (texture(tex, uv).r +
		texture(tex, uv + vec2(-uTexel.x, 0.0)).r +
		texture(tex, uv + vec2( uTexel.x, 0.0)).r +
		texture(tex, uv + vec2(0.0, -uTexel.y)).r +
		texture(tex, uv + vec2(0.0,  uTexel.y)).r) * 0.2;
}

void main() {
	float y0 = texture(uY0, vUv).r;
	float y1 = texture(uY1, vUv).r;
	float p0 = patchAvg(uY0, vUv);
	float p1 = patchAvg(uY1, vUv);

	float m1 = max(abs(p0 - p1) * 1.45, abs(y0 - y1) * 0.65);
	float w1 = uStrength * (1.0 - smoothstep(uSigma * 0.55, uSigma * 1.65, m1));

	float sum = y0 + y1 * w1;
	float wSum = 1.0 + w1;

	if (uHasY2 > 0.5) {
		float y2 = texture(uY2, vUv).r;
		float p2 = patchAvg(uY2, vUv);
		float m2 = max(abs(p0 - p2) * 1.45, abs(y0 - y2) * 0.65);
		float w2 = uStrength * 0.70 * (1.0 - smoothstep(uSigma * 0.55, uSigma * 1.65, m2));
		sum += y2 * w2;
		wSum += w2;
	}

	fragColor = vec4(sum / wSum, 0.0, 0.0, 1.0);
}
)";

/*
 * Feedback-free 3-frame FIR bilateral temporal denoiser on UV plane,
 * guided by both chroma difference and luma motion.
 */
const char *kFragFirUVSrc = R"(#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uUV0;
uniform sampler2D uUV1;
uniform sampler2D uUV2;
uniform sampler2D uY0;
uniform sampler2D uY1;
uniform sampler2D uY2;
uniform float uSigmaUV;
uniform float uSigmaY;
uniform float uStrength;
uniform float uHas2;

void main() {
	vec2 uv0 = texture(uUV0, vUv).rg;
	vec2 uv1 = texture(uUV1, vUv).rg;
	float y0 = texture(uY0, vUv).r;
	float y1 = texture(uY1, vUv).r;

	float m1 = max(smoothstep(uSigmaUV * 0.55, uSigmaUV * 1.65, length(uv0 - uv1)),
		       smoothstep(uSigmaY  * 0.65, uSigmaY  * 1.85, abs(y0 - y1)));
	float w1 = uStrength * (1.0 - m1);

	vec2 sum = uv0 + uv1 * w1;
	float wSum = 1.0 + w1;

	if (uHas2 > 0.5) {
		vec2 uv2 = texture(uUV2, vUv).rg;
		float y2 = texture(uY2, vUv).r;
		float m2 = max(smoothstep(uSigmaUV * 0.55, uSigmaUV * 1.65, length(uv0 - uv2)),
			       smoothstep(uSigmaY  * 0.65, uSigmaY  * 1.85, abs(y0 - y2)));
		float w2 = uStrength * 0.70 * (1.0 - m2);
		sum += uv2 * w2;
		wSum += w2;
	}

	fragColor = vec4(sum / wSum, 0.0, 1.0);
}
)";

/*
 * Edge-guided UV False-Color Suppression (FCS) for BDS2 demosaic zippering:
 *   uFcsMode == 1: exact 3x3 UV median (kills 1-2px magenta/green edge spikes
 *                  while preserving real colored object edges).
 *   uFcsMode == 2: 3x3 UV median + achromatic sharp-edge desaturation (gently
 *                  attenuates residual false color on high-contrast B&W edges
 *                  when the surrounding 5x5 region is neutral).
 */
const char *kFragFcsUVSrc = R"(#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uSrcUV;
uniform sampler2D uSrcY;
uniform vec2 uTexelUV;
uniform vec2 uTexelY;
uniform int uFcsMode;

#define SWAP2(a, b) { vec2 lo = min(a, b); vec2 hi = max(a, b); a = lo; b = hi; }

vec2 median9(vec2 v[9]) {
	SWAP2(v[1], v[2]); SWAP2(v[4], v[5]); SWAP2(v[7], v[8]);
	SWAP2(v[0], v[1]); SWAP2(v[3], v[4]); SWAP2(v[6], v[7]);
	SWAP2(v[1], v[2]); SWAP2(v[4], v[5]); SWAP2(v[7], v[8]);
	SWAP2(v[0], v[3]); SWAP2(v[5], v[8]); SWAP2(v[4], v[7]);
	SWAP2(v[3], v[6]); SWAP2(v[1], v[4]); SWAP2(v[2], v[5]);
	SWAP2(v[4], v[7]); SWAP2(v[4], v[2]); SWAP2(v[6], v[4]);
	SWAP2(v[4], v[2]);
	return v[4];
}

void main() {
	vec2 s[9];
	int k = 0;
	for (int dy = -1; dy <= 1; ++dy) {
		for (int dx = -1; dx <= 1; ++dx) {
			s[k++] = texture(uSrcUV, vUv + vec2(float(dx), float(dy)) * uTexelUV).rg;
		}
	}
	vec2 med = median9(s);

	if (uFcsMode >= 2) {
		float yL = texture(uSrcY, vUv + vec2(-2.0 * uTexelY.x, 0.0)).r;
		float yR = texture(uSrcY, vUv + vec2( 2.0 * uTexelY.x, 0.0)).r;
		float yU = texture(uSrcY, vUv + vec2(0.0, -2.0 * uTexelY.y)).r;
		float yD = texture(uSrcY, vUv + vec2(0.0,  2.0 * uTexelY.y)).r;
		float yGrad = max(abs(yR - yL), abs(yD - yU));

		vec2 o0 = texture(uSrcUV, vUv + vec2(-2.0 * uTexelUV.x, 0.0)).rg;
		vec2 o1 = texture(uSrcUV, vUv + vec2( 2.0 * uTexelUV.x, 0.0)).rg;
		vec2 o2 = texture(uSrcUV, vUv + vec2(0.0, -2.0 * uTexelUV.y)).rg;
		vec2 o3 = texture(uSrcUV, vUv + vec2(0.0,  2.0 * uTexelUV.y)).rg;
		vec2 bgUv = (o0 + o1 + o2 + o3) * 0.25;
		float bgChroma = length(bgUv - vec2(0.5));

		float edgeW = smoothstep(0.07, 0.22, yGrad);
		float achromW = 1.0 - smoothstep(0.032, 0.088, bgChroma);
		float fcs = edgeW * achromW * 0.72;
		med = mix(med, vec2(0.5), fcs);
	}

	fragColor = vec4(med, 0.0, 1.0);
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
	float boost = clamp(detail * uSharpAmount * gate, -0.06, 0.06);
	return clamp(c + boost, 0.0, 1.0);
}

void main() {
	int pairX = int(gl_FragCoord.x);
	int y = int(gl_FragCoord.y);
	int x0 = pairX * 2;
	int x1 = min(x0 + 1, uSize.x - 1);

	float y0 = sharpY(ivec2(x0, y));
	float y1 = sharpY(ivec2(x1, y));
	vec2 uv = texelFetch(uSrcUV, ivec2(pairX, y >> 1), 0).rg;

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

GLuint linkProgram(const char *vsSrc, const char *fsSrc)
{
	GLuint vs = compileShader(GL_VERTEX_SHADER, vsSrc);
	GLuint fs = compileShader(GL_FRAGMENT_SHADER, fsSrc);
	if (!vs || !fs) {
		if (vs) glDeleteShader(vs);
		if (fs) glDeleteShader(fs);
		return 0;
	}
	GLuint prog = glCreateProgram();
	glAttachShader(prog, vs);
	glAttachShader(prog, fs);
	glLinkProgram(prog);
	glDeleteShader(vs);
	glDeleteShader(fs);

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
	GLuint progFirY = 0;
	GLuint progFirUV = 0;
	GLuint progFcsUV = 0;
	GLuint progPackYuyv = 0;

	GLint locFirY0 = -1, locFirY1 = -1, locFirY2 = -1;
	GLint locFirYTexel = -1, locFirYSigma = -1, locFirYStrength = -1, locFirYHas2 = -1;

	GLint locFirUV0 = -1, locFirUV1 = -1, locFirUV2 = -1;
	GLint locFirUVY0 = -1, locFirUVY1 = -1, locFirUVY2 = -1;
	GLint locFirUVSigmaUV = -1, locFirUVSigmaY = -1, locFirUVStrength = -1, locFirUVHas2 = -1;

	GLint locFcsSrcUV = -1, locFcsSrcY = -1, locFcsTexelUV = -1, locFcsTexelY = -1, locFcsMode = -1;

	GLint locPackSrcY = -1, locPackSrcUV = -1, locPackSize = -1, locPackSigma = -1, locPackSharp = -1;

	/* Strictly raw ISP input ring buffer (never stores filtered outputs) */
	GLuint rawYTex[kRingSize] = {};
	GLuint rawYFbo[kRingSize] = {};
	GLuint rawUVTex[kRingSize] = {};
	GLuint rawUVFbo[kRingSize] = {};

	/* Intermediate targets for YUYV / FIR->FCS chaining */
	GLuint tmpYTex = 0, tmpYFbo = 0;
	GLuint tmpUVTex = 0, tmpUVFbo = 0;

	GLuint dmabufYTex = 0, dmabufYFbo = 0;
	GLuint dmabufUVTex = 0, dmabufUVFbo = 0;
	GLuint dmabufOutTex = 0, dmabufOutFbo = 0;
	GLuint tmpYuyvTex = 0, tmpYuyvFbo = 0;
};

#else

struct Ife980GpuTnr::Impl {
	int dummy = 0;
};

#endif

Ife980GpuTnr::Ife980GpuTnr()
{
	if (const char *env = std::getenv("LIBCAMERA_IFE980_TNR")) {
		if (std::strcmp(env, "0") == 0)
			enabled_ = false;
	}
	if (const char *env = std::getenv("LIBCAMERA_IFE980_TNR_GAIN")) {
		double v = std::atof(env);
		if (v >= 0.5 && v <= 32.0)
			tnrGainThreshold_ = v;
	}
	if (const char *env = std::getenv("LIBCAMERA_IFE980_FCS")) {
		int m = std::atoi(env);
		if (m >= 0 && m <= 2)
			fcsMode_ = m;
	}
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
		ringHead_ = 0;
		ringCount_ = 0;
	}
}

void Ife980GpuTnr::resetHistory()
{
	ringHead_ = 0;
	ringCount_ = 0;
}

void Ife980GpuTnr::stop()
{
	releaseGl();
	initAttempted_ = false;
	ringHead_ = 0;
	ringCount_ = 0;
}

bool Ife980GpuTnr::initGl(bool allowWhenDisabled)
{
#ifndef HAVE_DEBAYER_EGL
	(void)allowWhenDisabled;
	return false;
#else
	if ((!enabled_ && fcsMode_ == 0 && !allowWhenDisabled) || width_ < 64 || height_ < 64)
		return false;

	Impl *g = new Impl();

	PFNEGLGETPLATFORMDISPLAYEXTPROC getPlatformDisplay =
		reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
			eglGetProcAddress("eglGetPlatformDisplayEXT"));

	if (getPlatformDisplay)
		g->dpy = getPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
	if (g->dpy == EGL_NO_DISPLAY)
		g->dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
	if (g->dpy == EGL_NO_DISPLAY) {
		LOG(Ife980Tnr, Warning) << "Failed to get headless EGL display";
		delete g;
		return false;
	}

	EGLint major = 0, minor = 0;
	if (!eglInitialize(g->dpy, &major, &minor)) {
		LOG(Ife980Tnr, Warning) << "eglInitialize failed";
		delete g;
		return false;
	}

	eglBindAPI(EGL_OPENGL_ES_API);

	const EGLint cfgAttribs[] = {
		EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
		EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
		EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
		EGL_NONE
	};
	EGLConfig cfg = nullptr;
	EGLint numCfg = 0;
	eglChooseConfig(g->dpy, cfgAttribs, &cfg, 1, &numCfg);

	const EGLint ctxAttribs[] = {
		EGL_CONTEXT_MAJOR_VERSION, 3,
		EGL_CONTEXT_MINOR_VERSION, 0,
		EGL_NONE
	};
	g->ctx = eglCreateContext(g->dpy, numCfg > 0 ? cfg : EGL_NO_CONFIG_KHR,
				  EGL_NO_CONTEXT, ctxAttribs);
	if (g->ctx == EGL_NO_CONTEXT) {
		LOG(Ife980Tnr, Warning) << "eglCreateContext failed";
		delete g;
		return false;
	}

	if (!eglMakeCurrent(g->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, g->ctx)) {
		LOG(Ife980Tnr, Warning) << "eglMakeCurrent(surfaceless) failed";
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
		LOG(Ife980Tnr, Warning) << "Missing EGL DMA-BUF image extensions";
		eglMakeCurrent(g->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
		eglDestroyContext(g->dpy, g->ctx);
		delete g;
		return false;
	}

	g->progFirY = linkProgram(kVertSrc, kFragFirYSrc);
	g->progFirUV = linkProgram(kVertSrc, kFragFirUVSrc);
	g->progFcsUV = linkProgram(kVertSrc, kFragFcsUVSrc);
	g->progPackYuyv = linkProgram(kVertSrc, kFragPackYuyvSrc);
	if (!g->progFirY || !g->progFirUV || !g->progFcsUV || !g->progPackYuyv) {
		if (g->progFirY) glDeleteProgram(g->progFirY);
		if (g->progFirUV) glDeleteProgram(g->progFirUV);
		if (g->progFcsUV) glDeleteProgram(g->progFcsUV);
		if (g->progPackYuyv) glDeleteProgram(g->progPackYuyv);
		eglMakeCurrent(g->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
		eglDestroyContext(g->dpy, g->ctx);
		delete g;
		return false;
	}

	g->locFirY0 = glGetUniformLocation(g->progFirY, "uY0");
	g->locFirY1 = glGetUniformLocation(g->progFirY, "uY1");
	g->locFirY2 = glGetUniformLocation(g->progFirY, "uY2");
	g->locFirYTexel = glGetUniformLocation(g->progFirY, "uTexel");
	g->locFirYSigma = glGetUniformLocation(g->progFirY, "uSigma");
	g->locFirYStrength = glGetUniformLocation(g->progFirY, "uStrength");
	g->locFirYHas2 = glGetUniformLocation(g->progFirY, "uHasY2");

	g->locFirUV0 = glGetUniformLocation(g->progFirUV, "uUV0");
	g->locFirUV1 = glGetUniformLocation(g->progFirUV, "uUV1");
	g->locFirUV2 = glGetUniformLocation(g->progFirUV, "uUV2");
	g->locFirUVY0 = glGetUniformLocation(g->progFirUV, "uY0");
	g->locFirUVY1 = glGetUniformLocation(g->progFirUV, "uY1");
	g->locFirUVY2 = glGetUniformLocation(g->progFirUV, "uY2");
	g->locFirUVSigmaUV = glGetUniformLocation(g->progFirUV, "uSigmaUV");
	g->locFirUVSigmaY = glGetUniformLocation(g->progFirUV, "uSigmaY");
	g->locFirUVStrength = glGetUniformLocation(g->progFirUV, "uStrength");
	g->locFirUVHas2 = glGetUniformLocation(g->progFirUV, "uHas2");

	g->locFcsSrcUV = glGetUniformLocation(g->progFcsUV, "uSrcUV");
	g->locFcsSrcY = glGetUniformLocation(g->progFcsUV, "uSrcY");
	g->locFcsTexelUV = glGetUniformLocation(g->progFcsUV, "uTexelUV");
	g->locFcsTexelY = glGetUniformLocation(g->progFcsUV, "uTexelY");
	g->locFcsMode = glGetUniformLocation(g->progFcsUV, "uFcsMode");

	g->locPackSrcY = glGetUniformLocation(g->progPackYuyv, "uSrcY");
	g->locPackSrcUV = glGetUniformLocation(g->progPackYuyv, "uSrcUV");
	g->locPackSize = glGetUniformLocation(g->progPackYuyv, "uSize");
	g->locPackSigma = glGetUniformLocation(g->progPackYuyv, "uSigma");
	g->locPackSharp = glGetUniformLocation(g->progPackYuyv, "uSharpAmount");

	auto allocTexFbo = [](GLuint &tex, GLuint &fbo, GLint internalFmt, GLenum fmt,
			      uint32_t w, uint32_t h) {
		glGenTextures(1, &tex);
		glGenFramebuffers(1, &fbo);
		glBindTexture(GL_TEXTURE_2D, tex);
		glTexImage2D(GL_TEXTURE_2D, 0, internalFmt, w, h, 0,
			     fmt, GL_UNSIGNED_BYTE, nullptr);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glBindFramebuffer(GL_FRAMEBUFFER, fbo);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				       GL_TEXTURE_2D, tex, 0);
	};

	glGenVertexArrays(1, &g->vao);
	for (int i = 0; i < kRingSize; ++i) {
		allocTexFbo(g->rawYTex[i], g->rawYFbo[i], GL_R8, GL_RED, width_, height_);
		allocTexFbo(g->rawUVTex[i], g->rawUVFbo[i], GL_RG8, GL_RG, width_ / 2, height_ / 2);
	}
	allocTexFbo(g->tmpYTex, g->tmpYFbo, GL_R8, GL_RED, width_, height_);
	allocTexFbo(g->tmpUVTex, g->tmpUVFbo, GL_RG8, GL_RG, width_ / 2, height_ / 2);

	glGenTextures(1, &g->dmabufYTex);
	glGenFramebuffers(1, &g->dmabufYFbo);
	glGenTextures(1, &g->dmabufUVTex);
	glGenFramebuffers(1, &g->dmabufUVFbo);
	glGenTextures(1, &g->dmabufOutTex);
	glGenFramebuffers(1, &g->dmabufOutFbo);

	impl_ = g;
	ringHead_ = 0;
	ringCount_ = 0;
	LOG(Ife980Tnr, Info)
		<< "Initialized Adreno GPU FIR-TNR+FCS ("
		<< reinterpret_cast<const char *>(glGetString(GL_RENDERER))
		<< ") " << width_ << "x" << height_ << " stride=" << stride_
		<< " tnrGain>=" << tnrGainThreshold_ << " fcs=" << fcsMode_;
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
		if (g->tmpYuyvFbo) glDeleteFramebuffers(1, &g->tmpYuyvFbo);
		if (g->tmpYuyvTex) glDeleteTextures(1, &g->tmpYuyvTex);
		if (g->dmabufOutFbo) glDeleteFramebuffers(1, &g->dmabufOutFbo);
		if (g->dmabufOutTex) glDeleteTextures(1, &g->dmabufOutTex);
		if (g->dmabufYFbo) glDeleteFramebuffers(1, &g->dmabufYFbo);
		if (g->dmabufYTex) glDeleteTextures(1, &g->dmabufYTex);
		if (g->dmabufUVFbo) glDeleteFramebuffers(1, &g->dmabufUVFbo);
		if (g->dmabufUVTex) glDeleteTextures(1, &g->dmabufUVTex);
		if (g->tmpYFbo) glDeleteFramebuffers(1, &g->tmpYFbo);
		if (g->tmpYTex) glDeleteTextures(1, &g->tmpYTex);
		if (g->tmpUVFbo) glDeleteFramebuffers(1, &g->tmpUVFbo);
		if (g->tmpUVTex) glDeleteTextures(1, &g->tmpUVTex);
		glDeleteFramebuffers(kRingSize, g->rawYFbo);
		glDeleteTextures(kRingSize, g->rawYTex);
		glDeleteFramebuffers(kRingSize, g->rawUVFbo);
		glDeleteTextures(kRingSize, g->rawUVTex);
		if (g->vao) glDeleteVertexArrays(1, &g->vao);
		if (g->progFirY) glDeleteProgram(g->progFirY);
		if (g->progFirUV) glDeleteProgram(g->progFirUV);
		if (g->progFcsUV) glDeleteProgram(g->progFcsUV);
		if (g->progPackYuyv) glDeleteProgram(g->progPackYuyv);
		eglMakeCurrent(g->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
		eglDestroyContext(g->dpy, g->ctx);
	}
	delete g;
#endif
}

bool Ife980GpuTnr::process([[maybe_unused]] FrameBuffer *buffer,
			   [[maybe_unused]] double gainX,
			   [[maybe_unused]] bool allowTnr)
{
#ifndef HAVE_DEBAYER_EGL
	return false;
#else
	if (!buffer || buffer->planes().empty())
		return false;

	const bool doTnr = enabled_ && allowTnr && (gainX >= tnrGainThreshold_);
	if (!doTnr)
		ringCount_ = 0;

	if (!doTnr && fcsMode_ == 0) {
		lastGpuMs_ = 0.0;
		return true;
	}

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

	glBindVertexArray(g->vao);
	GLuint uvForFcs = g->tmpUVTex;

	if (doTnr) {
		/* Copy strictly raw ISP input into ring slot ringHead_ */
		const int idx0 = ringHead_;
		glBindFramebuffer(GL_READ_FRAMEBUFFER, g->dmabufYFbo);
		glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g->rawYFbo[idx0]);
		glBlitFramebuffer(0, 0, width_, height_, 0, 0, width_, height_,
				  GL_COLOR_BUFFER_BIT, GL_NEAREST);

		glBindFramebuffer(GL_READ_FRAMEBUFFER, g->dmabufUVFbo);
		glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g->rawUVFbo[idx0]);
		glBlitFramebuffer(0, 0, width_ / 2, height_ / 2,
				  0, 0, width_ / 2, height_ / 2,
				  GL_COLOR_BUFFER_BIT, GL_NEAREST);

		ringHead_ = (ringHead_ + 1) % kRingSize;
		if (ringCount_ < kRingSize)
			++ringCount_;

		if (ringCount_ >= 2) {
			const int idx1 = (idx0 + kRingSize - 1) % kRingSize;
			const int idx2 = (idx0 + kRingSize - 2) % kRingSize;
			const float has2 = (ringCount_ >= 3) ? 1.0f : 0.0f;

			const float t = static_cast<float>(
				std::clamp((gainX - tnrGainThreshold_) / 8.0, 0.0, 1.0));
			const float strength = 0.25f + 0.60f * t;
			const float sigmaY = static_cast<float>(
				std::clamp(0.014 + 0.0020 * (gainX - tnrGainThreshold_), 0.014, 0.038));
			const float sigmaUV = sigmaY * 1.5f;

			/* Pass 1: Feedback-free FIR TNR on Y directly into dmabufYFbo */
			glBindFramebuffer(GL_FRAMEBUFFER, g->dmabufYFbo);
			glViewport(0, 0, width_, height_);
			glUseProgram(g->progFirY);
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, g->rawYTex[idx0]);
			glUniform1i(g->locFirY0, 0);
			glActiveTexture(GL_TEXTURE1);
			glBindTexture(GL_TEXTURE_2D, g->rawYTex[idx1]);
			glUniform1i(g->locFirY1, 1);
			glActiveTexture(GL_TEXTURE2);
			glBindTexture(GL_TEXTURE_2D, g->rawYTex[idx2]);
			glUniform1i(g->locFirY2, 2);
			glUniform2f(g->locFirYTexel, 1.0f / width_, 1.0f / height_);
			glUniform1f(g->locFirYSigma, sigmaY);
			glUniform1f(g->locFirYStrength, strength);
			glUniform1f(g->locFirYHas2, has2);
			glDrawArrays(GL_TRIANGLES, 0, 3);

			/* Pass 2: Feedback-free FIR TNR on UV into tmpUVFbo (or dmabufUVFbo if FCS off) */
			glBindFramebuffer(GL_FRAMEBUFFER, fcsMode_ > 0 ? g->tmpUVFbo : g->dmabufUVFbo);
			glViewport(0, 0, width_ / 2, height_ / 2);
			glUseProgram(g->progFirUV);
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, g->rawUVTex[idx0]);
			glUniform1i(g->locFirUV0, 0);
			glActiveTexture(GL_TEXTURE1);
			glBindTexture(GL_TEXTURE_2D, g->rawUVTex[idx1]);
			glUniform1i(g->locFirUV1, 1);
			glActiveTexture(GL_TEXTURE2);
			glBindTexture(GL_TEXTURE_2D, g->rawUVTex[idx2]);
			glUniform1i(g->locFirUV2, 2);
			glActiveTexture(GL_TEXTURE3);
			glBindTexture(GL_TEXTURE_2D, g->rawYTex[idx0]);
			glUniform1i(g->locFirUVY0, 3);
			glActiveTexture(GL_TEXTURE4);
			glBindTexture(GL_TEXTURE_2D, g->rawYTex[idx1]);
			glUniform1i(g->locFirUVY1, 4);
			glActiveTexture(GL_TEXTURE5);
			glBindTexture(GL_TEXTURE_2D, g->rawYTex[idx2]);
			glUniform1i(g->locFirUVY2, 5);
			glUniform1f(g->locFirUVSigmaUV, sigmaUV);
			glUniform1f(g->locFirUVSigmaY, sigmaY);
			glUniform1f(g->locFirUVStrength, strength);
			glUniform1f(g->locFirUVHas2, has2);
			glDrawArrays(GL_TRIANGLES, 0, 3);
			uvForFcs = g->tmpUVTex;
		} else {
			uvForFcs = g->rawUVTex[idx0];
		}
	} else {
		/* TNR bypassed: only blit half-res UV into tmpUVFbo for FCS (zero Y work!) */
		glBindFramebuffer(GL_READ_FRAMEBUFFER, g->dmabufUVFbo);
		glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g->tmpUVFbo);
		glBlitFramebuffer(0, 0, width_ / 2, height_ / 2,
				  0, 0, width_ / 2, height_ / 2,
				  GL_COLOR_BUFFER_BIT, GL_NEAREST);
		uvForFcs = g->tmpUVTex;
	}

	if (fcsMode_ > 0) {
		glBindFramebuffer(GL_FRAMEBUFFER, g->dmabufUVFbo);
		glViewport(0, 0, width_ / 2, height_ / 2);
		glUseProgram(g->progFcsUV);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, uvForFcs);
		glUniform1i(g->locFcsSrcUV, 0);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, g->dmabufYTex);
		glUniform1i(g->locFcsSrcY, 1);
		glUniform2f(g->locFcsTexelUV, 2.0f / width_, 2.0f / height_);
		glUniform2f(g->locFcsTexelY, 1.0f / width_, 1.0f / height_);
		glUniform1i(g->locFcsMode, fcsMode_);
		glDrawArrays(GL_TRIANGLES, 0, 3);
	}

	glFinish();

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

	/*
	 * Adreno linear FBO DMA-BUF imports require 64-byte pitch alignment.
	 * Use the zero-copy EGLImage path whenever yuyvStride is 64-byte aligned,
	 * and fall back to an internal RGBA8 FBO + tightly-packed glReadPixels()
	 * for unaligned widths so consumers that ignore stride never smear.
	 */
	const bool directDmabuf = ((yuyvStride & 63U) == 0);
	EGLImageKHR imgOut = EGL_NO_IMAGE_KHR;
	if (directDmabuf) {
		EGLint attrOut[] = {
			EGL_WIDTH, static_cast<EGLint>(width_ / 2),
			EGL_HEIGHT, static_cast<EGLint>(height_),
			EGL_LINUX_DRM_FOURCC_EXT, DRM_FORMAT_ABGR8888,
			EGL_DMA_BUF_PLANE0_FD_EXT, outFd,
			EGL_DMA_BUF_PLANE0_OFFSET_EXT, 0,
			EGL_DMA_BUF_PLANE0_PITCH_EXT, static_cast<EGLint>(yuyvStride),
			EGL_NONE
		};
		imgOut = g->createImage(g->dpy, EGL_NO_CONTEXT,
					EGL_LINUX_DMA_BUF_EXT, nullptr, attrOut);
		if (imgOut == EGL_NO_IMAGE_KHR) {
			g->destroyImage(g->dpy, imgUV);
			g->destroyImage(g->dpy, imgY);
			return false;
		}
	} else if (!g->tmpYuyvFbo) {
		glGenTextures(1, &g->tmpYuyvTex);
		glGenFramebuffers(1, &g->tmpYuyvFbo);
		glBindTexture(GL_TEXTURE_2D, g->tmpYuyvTex);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width_ / 2, height_, 0,
			     GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		glBindFramebuffer(GL_FRAMEBUFFER, g->tmpYuyvFbo);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
				       GL_TEXTURE_2D, g->tmpYuyvTex, 0);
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

	if (directDmabuf) {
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
	}

	const bool doTnr = enabled_ && runTnr && (gainX >= tnrGainThreshold_);
	if (!doTnr)
		ringCount_ = 0;

	const float sigmaY = static_cast<float>(
		std::clamp(0.014 + 0.0020 * std::max(0.0, gainX - tnrGainThreshold_), 0.014, 0.038));
	GLuint packSrcY = g->dmabufYTex;
	GLuint packSrcUV = g->dmabufUVTex;
	float sharpAmt = 0.0f;

	glBindVertexArray(g->vao);

	if (doTnr) {
		const int idx0 = ringHead_;
		glBindFramebuffer(GL_READ_FRAMEBUFFER, g->dmabufYFbo);
		glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g->rawYFbo[idx0]);
		glBlitFramebuffer(0, 0, width_, height_, 0, 0, width_, height_,
				  GL_COLOR_BUFFER_BIT, GL_NEAREST);

		glBindFramebuffer(GL_READ_FRAMEBUFFER, g->dmabufUVFbo);
		glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g->rawUVFbo[idx0]);
		glBlitFramebuffer(0, 0, width_ / 2, height_ / 2,
				  0, 0, width_ / 2, height_ / 2,
				  GL_COLOR_BUFFER_BIT, GL_NEAREST);

		ringHead_ = (ringHead_ + 1) % kRingSize;
		if (ringCount_ < kRingSize)
			++ringCount_;

		if (ringCount_ >= 2) {
			const int idx1 = (idx0 + kRingSize - 1) % kRingSize;
			const int idx2 = (idx0 + kRingSize - 2) % kRingSize;
			const float has2 = (ringCount_ >= 3) ? 1.0f : 0.0f;
			const float t = static_cast<float>(
				std::clamp((gainX - tnrGainThreshold_) / 8.0, 0.0, 1.0));
			const float strength = 0.25f + 0.60f * t;
			const float sigmaUV = sigmaY * 1.5f;

			glBindFramebuffer(GL_FRAMEBUFFER, g->tmpYFbo);
			glViewport(0, 0, width_, height_);
			glUseProgram(g->progFirY);
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, g->rawYTex[idx0]);
			glUniform1i(g->locFirY0, 0);
			glActiveTexture(GL_TEXTURE1);
			glBindTexture(GL_TEXTURE_2D, g->rawYTex[idx1]);
			glUniform1i(g->locFirY1, 1);
			glActiveTexture(GL_TEXTURE2);
			glBindTexture(GL_TEXTURE_2D, g->rawYTex[idx2]);
			glUniform1i(g->locFirY2, 2);
			glUniform2f(g->locFirYTexel, 1.0f / width_, 1.0f / height_);
			glUniform1f(g->locFirYSigma, sigmaY);
			glUniform1f(g->locFirYStrength, strength);
			glUniform1f(g->locFirYHas2, has2);
			glDrawArrays(GL_TRIANGLES, 0, 3);
			packSrcY = g->tmpYTex;

			glBindFramebuffer(GL_FRAMEBUFFER, g->tmpUVFbo);
			glViewport(0, 0, width_ / 2, height_ / 2);
			glUseProgram(g->progFirUV);
			glActiveTexture(GL_TEXTURE0);
			glBindTexture(GL_TEXTURE_2D, g->rawUVTex[idx0]);
			glUniform1i(g->locFirUV0, 0);
			glActiveTexture(GL_TEXTURE1);
			glBindTexture(GL_TEXTURE_2D, g->rawUVTex[idx1]);
			glUniform1i(g->locFirUV1, 1);
			glActiveTexture(GL_TEXTURE2);
			glBindTexture(GL_TEXTURE_2D, g->rawUVTex[idx2]);
			glUniform1i(g->locFirUV2, 2);
			glActiveTexture(GL_TEXTURE3);
			glBindTexture(GL_TEXTURE_2D, g->rawYTex[idx0]);
			glUniform1i(g->locFirUVY0, 3);
			glActiveTexture(GL_TEXTURE4);
			glBindTexture(GL_TEXTURE_2D, g->rawYTex[idx1]);
			glUniform1i(g->locFirUVY1, 4);
			glActiveTexture(GL_TEXTURE5);
			glBindTexture(GL_TEXTURE_2D, g->rawYTex[idx2]);
			glUniform1i(g->locFirUVY2, 5);
			glUniform1f(g->locFirUVSigmaUV, sigmaUV);
			glUniform1f(g->locFirUVSigmaY, sigmaY);
			glUniform1f(g->locFirUVStrength, strength);
			glUniform1f(g->locFirUVHas2, has2);
			glDrawArrays(GL_TRIANGLES, 0, 3);
			packSrcUV = g->tmpUVTex;
		}
	}

	if (fcsMode_ > 0) {
		GLuint fcsDstFbo = (packSrcUV == g->tmpUVTex) ? g->dmabufUVFbo : g->tmpUVFbo;
		GLuint fcsDstTex = (packSrcUV == g->tmpUVTex) ? g->dmabufUVTex : g->tmpUVTex;
		glBindFramebuffer(GL_FRAMEBUFFER, fcsDstFbo);
		glViewport(0, 0, width_ / 2, height_ / 2);
		glUseProgram(g->progFcsUV);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, packSrcUV);
		glUniform1i(g->locFcsSrcUV, 0);
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, packSrcY);
		glUniform1i(g->locFcsSrcY, 1);
		glUniform2f(g->locFcsTexelUV, 2.0f / width_, 2.0f / height_);
		glUniform2f(g->locFcsTexelY, 1.0f / width_, 1.0f / height_);
		glUniform1i(g->locFcsMode, fcsMode_);
		glDrawArrays(GL_TRIANGLES, 0, 3);
		packSrcUV = fcsDstTex;
	}

	/* Fused NV12 -> YUYV packing pass (zero-copy DMA-BUF or fallback FBO) */
	glBindFramebuffer(GL_FRAMEBUFFER, directDmabuf ? g->dmabufOutFbo : g->tmpYuyvFbo);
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

	if (directDmabuf) {
		glFinish();
		g->destroyImage(g->dpy, imgOut);
	} else {
		const size_t mapSize = static_cast<size_t>(yuyvStride) * height_;
		void *dst = mmap(nullptr, mapSize, PROT_READ | PROT_WRITE, MAP_SHARED, outFd, 0);
		if (dst != MAP_FAILED) {
			dma_buf_sync sync{ DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE };
			ioctl(outFd, DMA_BUF_IOCTL_SYNC, &sync);
			glPixelStorei(GL_PACK_ALIGNMENT, 4);
			glPixelStorei(GL_PACK_ROW_LENGTH, static_cast<GLint>(yuyvStride / 4));
			glReadPixels(0, 0, static_cast<GLsizei>(width_ / 2),
				     static_cast<GLsizei>(height_),
				     GL_RGBA, GL_UNSIGNED_BYTE, dst);
			glPixelStorei(GL_PACK_ROW_LENGTH, 0);
			sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
			ioctl(outFd, DMA_BUF_IOCTL_SYNC, &sync);
			munmap(dst, mapSize);
		} else {
			glFinish();
		}
	}
	g->destroyImage(g->dpy, imgUV);
	g->destroyImage(g->dpy, imgY);

	auto t1 = std::chrono::steady_clock::now();
	lastGpuMs_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
	return true;
#endif
}

} /* namespace libcamera */
