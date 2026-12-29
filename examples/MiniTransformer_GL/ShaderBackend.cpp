#include "ShaderBackend.h"
#include "RefNet.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#ifndef EGL_PLATFORM_SURFACELESS_MESA
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#endif
#ifndef EGL_PLATFORM_DEVICE_EXT
#define EGL_PLATFORM_DEVICE_EXT 0x313D
#endif
#define GL_GLEXT_PROTOTYPES
#include <GL/gl.h>
#include <GL/glext.h>

#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>

// ---------------------------------------------------------------------------
// Error plumbing
// ---------------------------------------------------------------------------

// Format() has no hex conversions, so error codes go through snprintf
static String UHex(unsigned v)
{
	char b[32];
	snprintf(b, sizeof(b), "0x%x", v);
	return String(b);
}

static void GlCheck(const char* what)
{
	GLenum e = glGetError();
	if (e != GL_NO_ERROR)
		Panic("GL error " + UHex((unsigned)e) + " after " + what);
}

// Kept for diagnostics even though the acquisition ladder recovers instead
static void Egldie(const char* what) __attribute__((unused));
static void Egldie(const char* what)
{
	Panic("EGL failure " + UHex((unsigned)eglGetError()) + " in " + what);
}

// Storage convention: matrices are RGBA32F textures with width = rows and
// height = cols; element (row a, col b) lives at texel (a, b), which the GL
// uploader addresses as data[b * w + a]. Host-side reference data is plain
// row-major (src[a * h + b]), so every upload transposes through here. The
// .gba channels are zero-filled because only .r is ever read back.
static void PackParamRGBA(Vector<float>& packed, const float* src, int w, int h)
{
	packed.SetCount(w * h * 4);
	for (int a = 0; a < w; a++)
		for (int b = 0; b < h; b++) {
			long long o = ((long long)b * w + a) * 4;
			packed[o] = src[a * h + b];
			packed[o + 1] = packed[o + 2] = packed[o + 3] = 0.0f;
		}
}

// glTexImage2D with nullptr leaves contents undefined (and U++ Vector<float>(n)
// does not zero-fill either), so explicit zero uploads go through here — Adam
// reads its moments on the very first update and must never see poison values.
static void ZeroTex(GLuint tex, int w, int h)
{
	Vector<float> packed((long long)w * h * 4);
	for (long long i = packed.GetCount(); i--;)
		packed[i] = 0.0f;
	glBindTexture(GL_TEXTURE_2D, tex);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, w, h, 0, GL_RGBA, GL_FLOAT,
	             packed.Begin());
	GlCheck("ZeroTex");
}

// ---------------------------------------------------------------------------
// Runtime: headless context acquisition
// ---------------------------------------------------------------------------
// Platforms are walked in preference order; for each, configs are filtered to
// PBUFFER-capable desktop-renderable ones (pure-desktop first) and a ladder of
// context attributes is tried. The result is gated on the reported version
// string so an impl cannot slip an ES 1.x common-profile context past us —
// that trap silently yields shader-less "contexts" on some stacks.

static EGLDisplay TryPlatformDefault()
{
	EGLDisplay d = eglGetDisplay(EGL_DEFAULT_DISPLAY);
	if (d == EGL_NO_DISPLAY || d == nullptr)
		return EGL_NO_DISPLAY;
	EGLint maj = 0, min = 0;
	if (!eglInitialize(d, &maj, &min)) {
		eglGetError();
		return EGL_NO_DISPLAY;
	}
	return d;
}

static EGLDisplay TryPlatformDevice(GlRuntime& rt, const char* path)
{
	int fd = open(path, O_RDWR | O_CLOEXEC);
	if (fd < 0)
		return EGL_NO_DISPLAY;
	PFNEGLGETPLATFORMDISPLAYEXTPROC gpd =
	    (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
	if (!gpd) {
		close(fd);
		return EGL_NO_DISPLAY;
	}
	EGLDisplay d = gpd(EGL_PLATFORM_DEVICE_EXT, (void*)(intptr_t)fd, nullptr);
	if (d == EGL_NO_DISPLAY || d == nullptr) {
		eglGetError();
		close(fd);
		return EGL_NO_DISPLAY;
	}
	EGLint maj = 0, min = 0;
	if (!eglInitialize(d, &maj, &min)) {
		eglTerminate(d);
		eglGetError();
		close(fd);
		return EGL_NO_DISPLAY;
	}
	rt.fds.Add(fd);
	return d;
}

static EGLDisplay TryPlatformSurfaceless(GlRuntime& rt, bool with_fd)
{
	PFNEGLGETPLATFORMDISPLAYEXTPROC gpd =
	    (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
	if (!gpd)
		return EGL_NO_DISPLAY;
	const void* nat = nullptr;
	if (with_fd) {
		int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
		if (fd >= 0) {
			rt.fds.Add(fd);
			nat = (void*)(intptr_t)fd;
		}
	}
	EGLDisplay d = gpd(EGL_PLATFORM_SURFACELESS_MESA, (void*)nat, nullptr);
	if (d == EGL_NO_DISPLAY || d == nullptr) {
		eglGetError();
		return EGL_NO_DISPLAY;
	}
	EGLint maj = 0, min = 0;
	if (!eglInitialize(d, &maj, &min)) {
		eglTerminate(d);
		eglGetError();
		return EGL_NO_DISPLAY;
	}
	return d;
}

// Attempts a usable context on this display; returns true and fills rt when
// the version gate accepts it.
static bool TryContextOn(GlRuntime& rt, EGLDisplay dpy, const char* platform_name)
{
	EGLConfig cfgs[512], order[512];
	EGLint filt[] = { EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
	                  EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE };
	EGLint got = 0;
	if (!eglChooseConfig(dpy, filt, cfgs, 512, &got)) {
		eglGetError();
		return false;
	}
	// Pure-desktop configs first, ES-mixed afterwards
	int norder = 0;
	for (EGLint i = 0; i < got && norder < 512; i++) {
		EGLint st = 0, rt_bits = 0;
		eglGetConfigAttrib(dpy, cfgs[i], EGL_SURFACE_TYPE, &st);
		eglGetConfigAttrib(dpy, cfgs[i], EGL_RENDERABLE_TYPE, &rt_bits);
		if ((st & EGL_PBUFFER_BIT) && (rt_bits & EGL_OPENGL_BIT) &&
		    !(rt_bits & (EGL_OPENGL_ES_BIT | EGL_OPENGL_ES2_BIT | EGL_OPENGL_ES3_BIT)))
			order[norder++] = cfgs[i];
	}
	for (EGLint i = 0; i < got && norder < 512; i++) {
		EGLint st = 0, rt_bits = 0;
		eglGetConfigAttrib(dpy, cfgs[i], EGL_SURFACE_TYPE, &st);
		eglGetConfigAttrib(dpy, cfgs[i], EGL_RENDERABLE_TYPE, &rt_bits);
		if ((st & EGL_PBUFFER_BIT) && (rt_bits & EGL_OPENGL_BIT) &&
		    (rt_bits & (EGL_OPENGL_ES_BIT | EGL_OPENGL_ES2_BIT | EGL_OPENGL_ES3_BIT)))
			order[norder++] = cfgs[i];
	}

	EGLint pb[] = { EGL_WIDTH, 64, EGL_HEIGHT, 64, EGL_NONE };
	EGLint ladders[4][3] = {
		{ EGL_CONTEXT_CLIENT_TYPE, EGL_OPENGL_API, EGL_NONE },
		{ EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE },
		{ EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE },
		{ EGL_NONE, 0, 0 }
	};
	int ncfg = norder < 3 ? norder : 3;
	for (int ci = 0; ci < ncfg; ci++) {
		for (int li = 0; li < 4; li++) {
			EGLSurface s = eglCreatePbufferSurface(dpy, order[ci], pb);
			if (s == EGL_NO_SURFACE) {
				eglGetError();
				break;
			}
			EGLContext k = eglCreateContext(dpy, order[ci], EGL_NO_CONTEXT, ladders[li]);
			if (k == EGL_NO_CONTEXT) {
				eglGetError();
				continue;
			}
			if (!eglMakeCurrent(dpy, s, s, k)) {
				eglGetError();
				continue;
			}
			const char* ver = (const char*)glGetString(GL_VERSION);
			bool usable = ver && (strncmp(ver, "OpenGL ", 7) == 0 ||
			                      strncmp(ver, "OpenGL ES 2", 11) == 0 ||
			                      strncmp(ver, "OpenGL ES 3", 11) == 0);
			if (usable) {
				rt.dpy = dpy;
				rt.ctx = k;
				rt.surf = s;
				rt.platform = platform_name;
				rt.renderer = (const char*)glGetString(GL_RENDERER);
				rt.api_version = ver;
				rt.egl_vendor = eglQueryString(dpy, EGL_VENDOR);
				return true;
			}
			eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
		}
	}
	return false;
}

GlRuntime::~GlRuntime()
{
	if (dpy)
		eglTerminate((EGLDisplay)dpy);
	for (int fd : fds)
		close(fd);
}

void GlRuntime::Init()
{
	struct Cand { const char* what; int kind; const char* path; };
	Cand cands[] = {
		{ "default-display", 0, nullptr },
		{ "device:/dev/dri/renderD128", 1, "/dev/dri/renderD128" },
		{ "device:/dev/dri/card0", 1, "/dev/dri/card0" },
		{ "device:/dev/nvidia0", 1, "/dev/nvidia0" },
		{ "surfaceless", 2, nullptr },
	};
	for (auto& c : cands) {
		EGLDisplay dpy = EGL_NO_DISPLAY;
		if (c.kind == 0)
			dpy = TryPlatformDefault();
		else if (c.kind == 1)
			dpy = TryPlatformDevice(*this, c.path);
		else
			dpy = TryPlatformSurfaceless(*this, false);
		if (dpy == EGL_NO_DISPLAY)
			continue;
		if (TryContextOn(*this, dpy, c.what))
			return;
		eglTerminate(dpy);
	}
	Panic("GlRuntime: no usable EGL context (need desktop OpenGL or GLES 2+; "
	      "tried default display, device nodes and Mesa surfaceless)");
}

// ---------------------------------------------------------------------------
// Fragment program sources
// ---------------------------------------------------------------------------
// Conventions baked into every shader:
//   - one fragment = one output element; texture coords come from
//     gl_FragCoord (integer truncation) and addressing is texelFetch-only
//   - matrices live as width=rows, height=cols RGBA32F textures; element
//     (r, c) is PIX(tex, r, c) in the .r channel
//   - dims arrive as uniform ints (nR rows, nT window, nD embedding, nF
//     hidden, nV vocab, nM/nN gemm shapes, nB batch count)

static const char* VERT_SRC =
    "#version 300 es\n"
    "in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char* FRAG_BASE =
    "#version 300 es\n"
    "precision highp float;\n"
    "precision highp int;\n"
    "out vec4 o;\n"
    "#define PIX(tex, x, y) texelFetch(tex, ivec2(x, y), 0).r\n";

// Adam writes four targets in one draw (MRT); it declares its own outs.
static const char* FRAG_ADAM_PRE =
    "#version 300 es\n"
    "precision highp float;\n"
    "precision highp int;\n"
    "layout(location = 0) out vec4 oM1;\n"
    "layout(location = 1) out vec4 oM2;\n"
    "layout(location = 2) out vec4 oP;\n"
    "layout(location = 3) out vec4 oG;\n"
    "#define PIX(tex, x, y) texelFetch(tex, ivec2(x, y), 0).r\n";

static const char* FRAG_BODY[NPROGS] = {
	// K_EMBED: x0[r,e] = Wte[tok[r],e] + Wpos[r%T,e]
	[K_EMBED] =
	    "uniform sampler2D uWte, uWpos, uTok;\n"
	    "uniform int nT;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	int tok = int(PIX(uTok, x, 0) + 0.5);\n"
	    "	int pt = x - (x / nT) * nT;\n"
	    "	o = vec4(PIX(uWte, tok, y) + PIX(uWpos, pt, y), 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_GEMM: O[r,j] = sum_i A[r,i] * W[i,j]   (A: nR x nM, W: nM x nN)
	[K_GEMM] =
	    "uniform sampler2D uA, uW;\n"
	    "uniform int nM, nN;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	float s = 0.0;\n"
	    "	for (int i = 0; i < nM; i++)\n"
	    "		s += PIX(uA, x, i) * PIX(uW, i, y);\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_ATTN: causal masked softmax row, viewport (R,T); fragment (r,u)
	[K_ATTN] =
	    "uniform sampler2D uQ, uK;\n"
	    "uniform int nT, nD;\n"
	    "uniform float isd;\n"
	    "void main() {\n"
	    "	float sc[64];\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int u = int(gl_FragCoord.y);\n"
	    "	int b = x / nT;\n"
	    "	int qt = x - b * nT;\n"
	    "	if (u > qt) { o = vec4(0.0, 0.0, 0.0, 1.0); return; }\n"
	    "	float mx = -1e30;\n"
	    "	for (int i = 0; i <= qt; i++) {\n"
	    "		float s = 0.0;\n"
	    "		for (int a = 0; a < nD; a++)\n"
	    "			s += PIX(uQ, x, a) * PIX(uK, b * nT + i, a);\n"
	    "		s *= isd;\n"
	    "		sc[i] = s;\n"
	    "		if (s > mx) mx = s;\n"
	    "	}\n"
	    "	float sum = 0.0;\n"
	    "	for (int i = 0; i <= qt; i++)\n"
	    "		sum += exp(sc[i] - mx);\n"
	    "	o = vec4(exp(sc[u] - mx) / sum, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_CTX: ctx[r,e] = sum_{u<=t} att[r,u] * v[b*T+u,e]
	[K_CTX] =
	    "uniform sampler2D uAtt, uV;\n"
	    "uniform int nT, nD;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	int b = x / nT;\n"
	    "	int qt = x - b * nT;\n"
	    "	float s = 0.0;\n"
	    "	for (int u = 0; u <= qt; u++)\n"
	    "		s += PIX(uAtt, x, u) * PIX(uV, b * nT + u, y);\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_X1: residual merge, x1[r,e] = x0[r,e] + sum_j ctx[r,j]*Wo[j,e]
	[K_X1] =
	    "uniform sampler2D uX0, uCtx, uWo;\n"
	    "uniform int nD;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	float s = PIX(uX0, x, y);\n"
	    "	for (int j = 0; j < nD; j++)\n"
	    "		s += PIX(uCtx, x, j) * PIX(uWo, j, y);\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_FFN1: pre1/h1[r,f]; m selects raw pre-activation vs relu
	[K_FFN1] =
	    "uniform sampler2D uX1, uW1, uB1;\n"
	    "uniform int nD, nF, m;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	float s = PIX(uB1, 0, y);\n"
	    "	for (int e = 0; e < nD; e++)\n"
	    "		s += PIX(uX1, x, e) * PIX(uW1, e, y);\n"
	    "	if (m == 1) s = max(s, 0.0);\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_FFN2: residual merge, x2[r,e] = x1[r,e] + b2[e] + sum_f h1[r,f]*W2[f,e]
	[K_FFN2] =
	    "uniform sampler2D uX1, uH1, uW2, uB2;\n"
	    "uniform int nD, nF;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	float s = PIX(uX1, x, y) + PIX(uB2, 0, y);\n"
	    "	for (int f = 0; f < nF; f++)\n"
	    "		s += PIX(uH1, x, f) * PIX(uW2, f, y);\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_LOGITS: logits[r,j] = sum_e x2[r,e]*Wh[e,j]
	[K_LOGITS] =
	    "uniform sampler2D uX2, uWh;\n"
	    "uniform int nD, nV;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	float s = 0.0;\n"
	    "	for (int e = 0; e < nD; e++)\n"
	    "		s += PIX(uX2, x, e) * PIX(uWh, e, y);\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_DLOG: dlog[r,j] = (softmax(logits[r])[j] - onehot(target[r])) * isc
    // isc carries the normalization: TrainBatch passes 1/R (R = batch rows),
    // so GRADWT-style accumulation yields the batch-mean analytic gradient
    // (1/(B*T)) * sum_rows, matching RefNet's per-window d_logits /= T folded
    // over B windows.
	[K_DLOG] =
	    "uniform sampler2D uLogits, uTarg;\n"
	    "uniform int nV;\n"
	    "uniform float isc;\n"
	    "void main() {\n"
	    "	float ex[64];\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	float mx = -1e30;\n"
	    "	for (int j = 0; j < nV; j++) {\n"
	    "		float v = PIX(uLogits, x, j);\n"
	    "		ex[j] = v;\n"
	    "		if (v > mx) mx = v;\n"
	    "	}\n"
	    "	float sum = 0.0;\n"
	    "	for (int j = 0; j < nV; j++) {\n"
	    "		ex[j] = exp(ex[j] - mx);\n"
	    "		sum += ex[j];\n"
	    "	}\n"
	    "	int tgt = int(PIX(uTarg, x, 0) + 0.5);\n"
	    "	float p = ex[y] / sum;\n"
	    "	if (y == tgt) p -= 1.0;\n"
	    "	o = vec4(p * isc, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_LOSSROW: loss[r] = -log(max(softmax(logits[r])[target[r]], 1e-12))
	[K_LOSSROW] =
	    "uniform sampler2D uLogits, uTarg;\n"
	    "uniform int nV;\n"
	    "void main() {\n"
	    "	float ex[64];\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	float mx = -1e30;\n"
	    "	for (int j = 0; j < nV; j++) {\n"
	    "		float v = PIX(uLogits, x, j);\n"
	    "		ex[j] = v;\n"
	    "		if (v > mx) mx = v;\n"
	    "	}\n"
	    "	float sum = 0.0;\n"
	    "	for (int j = 0; j < nV; j++) {\n"
	    "		ex[j] = exp(ex[j] - mx);\n"
	    "		sum += ex[j];\n"
	    "	}\n"
	    "	int tgt = int(PIX(uTarg, x, 0) + 0.5);\n"
	    "	float p = ex[tgt] / sum;\n"
	    "	o = vec4(-log(max(p, 1e-12)), 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_GRADWT: gW[i,j] = sum_r X[r,i] * dY[r,j]   (assignment form)
	[K_GRADWT] =
	    "uniform sampler2D uX, uDY;\n"
	    "uniform int nR, nM, nN;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	float s = 0.0;\n"
	    "	for (int r = 0; r < nR; r++)\n"
	    "		s += PIX(uX, r, x) * PIX(uDY, r, y);\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_DX2: dx2[r,e] = sum_v dlog[r,v]*Wh[e,v]
	[K_DX2] =
	    "uniform sampler2D uDlog, uWh;\n"
	    "uniform int nD, nV;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	float s = 0.0;\n"
	    "	for (int v = 0; v < nV; v++)\n"
	    "		s += PIX(uDlog, x, v) * PIX(uWh, y, v);\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_COLSUM: dest[0,c] = sum_r src[r,c]   (viewport 1 x C: bias-shaped output)
	[K_COLSUM] =
	    "uniform sampler2D uSrc;\n"
	    "uniform int nR;\n"
	    "void main() {\n"
	    "	int c = int(gl_FragCoord.y);\n"
	    "	float s = 0.0;\n"
	    "	for (int r = 0; r < nR; r++)\n"
	    "		s += PIX(uSrc, r, c);\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_DH1: relu-masked upstream gradient, dh1[r,f] = (pre1>0) * sum_e dx2[r,e]*W2[f,e]
	[K_DH1] =
	    "uniform sampler2D uDx2, uW2, uPre1;\n"
	    "uniform int nD, nF;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	float s = 0.0;\n"
	    "	for (int e = 0; e < nD; e++)\n"
	    "		s += PIX(uDx2, x, e) * PIX(uW2, y, e);\n"
	    "	if (PIX(uPre1, x, y) <= 0.0) s = 0.0;\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_DX1: residual merge, dx1[r,e] = dx2[r,e] + sum_f dh1[r,f]*W1[e,f]
	[K_DX1] =
	    "uniform sampler2D uDx2, uDh1, uW1;\n"
	    "uniform int nD, nF;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	float s = PIX(uDx2, x, y);\n"
	    "	for (int f = 0; f < nF; f++)\n"
	    "		s += PIX(uDh1, x, f) * PIX(uW1, y, f);\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_DCTX: dctx[r,j] = sum_e dx1[r,e]*Wo[j,e]
	[K_DCTX] =
	    "uniform sampler2D uDx1, uWo;\n"
	    "uniform int nD;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	float s = 0.0;\n"
	    "	for (int e = 0; e < nD; e++)\n"
	    "		s += PIX(uDx1, x, e) * PIX(uWo, y, e);\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_DATT: datt[r,u] = sum_e dctx[r,e]*v[(r/T)*T+u, e]
	[K_DATT] =
	    "uniform sampler2D uDctx, uV;\n"
	    "uniform int nT, nD;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	int w = x / nT;\n"
	    "	float s = 0.0;\n"
	    "	for (int e = 0; e < nD; e++)\n"
	    "		s += PIX(uDctx, x, e) * PIX(uV, w * nT + y, e);\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_DV: dv[r,e] = sum_t att[(r/T)*T+t, r%T] * dctx[(r/T)*T+t, e]
	[K_DV] =
	    "uniform sampler2D uAtt, uDctx;\n"
	    "uniform int nT, nD;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	int w = x / nT;\n"
	    "	int u = x - w * nT;\n"
	    "	float s = 0.0;\n"
	    "	for (int t = 0; t < nT; t++) {\n"
	    "		int rr = w * nT + t;\n"
	    "		s += PIX(uAtt, rr, u) * PIX(uDctx, rr, y);\n"
	    "	}\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_DS: softmax-row Jacobian, ds[r,u] = att*(datt - dot) for u<=t else 0
	[K_DS] =
	    "uniform sampler2D uAtt, uDatt;\n"
	    "uniform int nT;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	int t = x - (x / nT) * nT;\n"
	    "	float dot = 0.0;\n"
	    "	for (int u = 0; u <= t; u++)\n"
	    "		dot += PIX(uAtt, x, u) * PIX(uDatt, x, u);\n"
	    "	float val = 0.0;\n"
	    "	if (y <= t)\n"
	    "		val = PIX(uAtt, x, y) * (PIX(uDatt, x, y) - dot);\n"
	    "	o = vec4(val, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_DQ: dq[r,e] = isd * sum_u ds[r,u]*k[(r/T)*T+u, e]
	[K_DQ] =
	    "uniform sampler2D uDs, uK;\n"
	    "uniform int nT, nD;\n"
	    "uniform float isd;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	int w = x / nT;\n"
	    "	float s = 0.0;\n"
	    "	for (int u = 0; u < nT; u++)\n"
	    "		s += PIX(uDs, x, u) * PIX(uK, w * nT + u, y);\n"
	    "	o = vec4(s * isd, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_DK: dk[r,e] = isd * sum_t ds[(r/T)*T+t, r%T] * q[(r/T)*T+t, e]
	[K_DK] =
	    "uniform sampler2D uDs, uQ;\n"
	    "uniform int nT, nD;\n"
	    "uniform float isd;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	int w = x / nT;\n"
	    "	int u = x - w * nT;\n"
	    "	float s = 0.0;\n"
	    "	for (int t = 0; t < nT; t++) {\n"
	    "		int rr = w * nT + t;\n"
	    "		s += PIX(uDs, rr, u) * PIX(uQ, rr, y);\n"
	    "	}\n"
	    "	o = vec4(s * isd, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_DX0: q/k/v projection gradients plus residual skip back to x0.
	// dq/dk/dv are R x nD tensors: reduction runs over the nD features and
	// the weight matrices are indexed [input_dim][output_dim] like forward.
	[K_DX0] =
	    "uniform sampler2D uDq, uDk, uDv, uWq, uWk, uWv, uDx1;\n"
	    "uniform int nD;\n"
	    "void main() {\n"
	    "	int x = int(gl_FragCoord.x);\n"
	    "	int y = int(gl_FragCoord.y);\n"
	    "	float s = PIX(uDx1, x, y);\n"
	    "	for (int j = 0; j < nD; j++) {\n"
	    "		s += PIX(uDq, x, j) * PIX(uWq, y, j)\n"
	    "		   + PIX(uDk, x, j) * PIX(uWk, y, j)\n"
	    "		   + PIX(uDv, x, j) * PIX(uWv, y, j);\n"
	    "	}\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_GWTE: token-embedding gradient by match-loop scatter (no atomics,
	// deterministic): gWte[v,e] = sum_r [tok[r]==v] * dx0[r,e]
	[K_GWTE] =
	    "uniform sampler2D uTok, uDx0;\n"
	    "uniform int nR;\n"
	    "void main() {\n"
	    "	int v = int(gl_FragCoord.x);\n"
	    "	int e = int(gl_FragCoord.y);\n"
	    "	float s = 0.0;\n"
	    "	for (int r = 0; r < nR; r++) {\n"
	    "		if (int(PIX(uTok, r, 0) + 0.5) == v)\n"
	    "			s += PIX(uDx0, r, e);\n"
	    "	}\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_GWPOS: positional-embedding gradient, gWpos[t,e] = sum_b dx0[b*T+t,e]
	[K_GWPOS] =
	    "uniform sampler2D uDx0;\n"
	    "uniform int nT, nB;\n"
	    "void main() {\n"
	    "	int t = int(gl_FragCoord.x);\n"
	    "	int e = int(gl_FragCoord.y);\n"
	    "	float s = 0.0;\n"
	    "	for (int b = 0; b < nB; b++)\n"
	    "		s += PIX(uDx0, b * nT + t, e);\n"
	    "	o = vec4(s, 0.0, 0.0, 1.0);\n"
	    "}\n",

	// K_ADAM: one draw, four render targets (new m1/m2/p, zeroed g)
	[K_ADAM] =
	    "uniform sampler2D uP, uG, uM1, uM2;\n"
	    "uniform float lr, bb1, bb2, ac1, ac2, eps;\n"
	    "void main() {\n"
	    "	ivec2 tc = ivec2(gl_FragCoord.xy);\n"
	    "	float gi = texelFetch(uG, tc, 0).r;\n"
	    "	float mi = texelFetch(uM1, tc, 0).r;\n"
	    "	float vi = texelFetch(uM2, tc, 0).r;\n"
	    "	float pi = texelFetch(uP, tc, 0).r;\n"
	    "	float nm = bb1 * mi + (1.0 - bb1) * gi;\n"
	    "	float nv = bb2 * vi + (1.0 - bb2) * gi * gi;\n"
	    "	oM1 = vec4(nm, 0.0, 0.0, 1.0);\n"
	    "	oM2 = vec4(nv, 0.0, 0.0, 1.0);\n"
	    "	oP = vec4(pi - lr * (nm / ac1) / (sqrt(nv / ac2) + eps), 0.0, 0.0, 1.0);\n"
	    "	oG = vec4(0.0, 0.0, 0.0, 1.0);\n"
	    "}\n",
};

// ---------------------------------------------------------------------------
// GlMiniTransformer
// ---------------------------------------------------------------------------

GlMiniTransformer::GlMiniTransformer(GlRuntime& rt) : gl(rt) {}

GlMiniTransformer::~GlMiniTransformer()
{
	if (!tex_owned.GetCount())
		return;
	glDeleteTextures(tex_owned.GetCount(), tex_owned.Begin());
	for (int s = 0; s < 2; s++)
		for (int i = 0; i < NPAMS; i++)
			glDeleteFramebuffers(1, &fbo_mrt[s][i]);
	if (fbo_shared)
		glDeleteFramebuffers(1, &fbo_shared);
	if (vbo_quad)
		glDeleteBuffers(1, &vbo_quad);
	for (int i = 0; i < NPROGS; i++)
		if (progs[i].id)
			glDeleteProgram(progs[i].id);
}

void GlMiniTransformer::ParamShape(int i, int& w, int& h) const
{
	switch (i) {
	case PM_WTE:  w = V;      h = DIM;  break;
	case PM_WPOS: w = WIN;    h = DIM;  break;
	case PM_WQ: case PM_WK: case PM_WV: case PM_WO:
		w = DIM; h = DIM; break;
	case PM_W1:   w = DIM;    h = FFN;  break;
	case PM_B1:   w = 1;      h = FFN;  break;   // biases are column vectors
	case PM_W2:   w = FFN;    h = DIM;  break;
	case PM_B2:   w = 1;      h = DIM;  break;
	case PM_WH:   w = DIM;    h = V;    break;
	default: Panic(Format("bad param slot %d", i));
	}
}

int GlMiniTransformer::ParamElems(int i) const
{
	int w, h;
	ParamShape(i, w, h);
	return w * h;
}

unsigned GlMiniTransformer::AllocTex(int w, int h, const float* init_data)
{
	GLuint tex = 0;
	glGenTextures(1, &tex);
	glBindTexture(GL_TEXTURE_2D, tex);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	if (init_data) {
		Vector<float> packed;
		PackParamRGBA(packed, init_data, w, h);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, w, h, 0, GL_RGBA, GL_FLOAT,
		             packed.Begin());
	} else {
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, w, h, 0, GL_RGBA, GL_FLOAT, nullptr);
	}
	GlCheck("AllocTex");
	tex_owned.Add(tex);
	return tex;
}

void GlMiniTransformer::UseProg(int pi)
{
	glUseProgram(progs[pi].id);
	cur_prog = pi;
	GlCheck("UseProg");
}

// The GLSL compiler strips uniforms whose value never reaches the output
// (e.g. shape bounds that only enter through the viewport), and what gets
// stripped is implementation-defined — so a missing location is silently
// ignored rather than treated as an error.
void GlMiniTransformer::Uniform1i(const char* name, int v)
{
	for (int i = 0; i < progs[cur_prog].unames.GetCount(); i++)
		if (progs[cur_prog].unames[i] == name) { glUniform1i(progs[cur_prog].ulocs[i], v); return; }
}

void GlMiniTransformer::Uniform1f(const char* name, float v)
{
	for (int i = 0; i < progs[cur_prog].unames.GetCount(); i++)
		if (progs[cur_prog].unames[i] == name) { glUniform1f(progs[cur_prog].ulocs[i], v); return; }
}

// Sampler uniforms get unspecified texture-unit assignments, so every bind
// goes through here: the uniform is set explicitly and the texture bound to
// the very same unit in one step.
void GlMiniTransformer::Tex(const char* name, int unit, unsigned tex)
{
	int loc = -1;
	for (int i = 0; i < progs[cur_prog].unames.GetCount(); i++)
		if (progs[cur_prog].unames[i] == name) { loc = progs[cur_prog].ulocs[i]; break; }
	if (loc < 0)
		Panic(Format("sampler '%s' missing from program %d", name, cur_prog));
	glUniform1i(loc, unit);
	glActiveTexture(GL_TEXTURE0 + unit);
	glBindTexture(GL_TEXTURE_2D, tex);
	GlCheck("Tex");
}

void GlMiniTransformer::AttachDraw(unsigned dest, int W, int H)
{
	glBindFramebuffer(GL_FRAMEBUFFER, fbo_shared);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dest, 0);
	glViewport(0, 0, W, H);
	glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
	GlCheck("AttachDraw");
}

void GlMiniTransformer::ReadTex(unsigned src, int W, int H, Vector<float>& out)
{
	out.SetCount(W * H);
	Vector<float> packed((long long)W * H * 4);
	glBindFramebuffer(GL_FRAMEBUFFER, fbo_shared);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, src, 0);
	glReadPixels(0, 0, W, H, GL_RGBA, GL_FLOAT, packed.Begin());
	GlCheck("ReadTex");
	// glReadPixels hands back data[t * W + s] for texel (s, t); our textures
	// store element (row, col) at texel (row, col), so undo the transpose to
	// produce plain row-major output.
	for (int a = 0; a < W; a++)
		for (int b = 0; b < H; b++)
			out[a * H + b] = packed[((long long)b * W + a) * 4];
}

void GlMiniTransformer::Build(const String& text, int batch_max_)
{
	corpus = text;
	vocab = Null;
	for (int i = 0; i < corpus.GetCount(); i++) {
		int ch = corpus[i];
		if (vocab.Find(ch) < 0)
			vocab += ch;
	}
	V = vocab.GetCount();
	if (V > 64)
		Panic(Format("vocabulary size %d exceeds shader local-array limit 64", V));
	corpus_idx.SetCount(corpus.GetCount());
	for (int i = 0; i < corpus.GetCount(); i++)
		corpus_idx[i] = vocab.Find(corpus[i]);

	batch_max = batch_max_;
	cur_set = 0;
	step_count = 0;
	last_rows = 0;
	curR = 0;

	const int W_ACT = batch_max * WIN;
	auto AllocZeros = [&](unsigned& t, int w, int h) { t = AllocTex(w, h); };

	// Parameter state (double-buffered), gradients and Adam moments
	for (int i = 0; i < NPAMS; i++) {
		int w, h;
		ParamShape(i, w, h);
		for (int s = 0; s < 2; s++) {
			AllocZeros(p_tex[s][i], w, h);
			AllocZeros(g_tex[s][i], w, h);
			AllocZeros(m1_tex[s][i], w, h);
			AllocZeros(m2_tex[s][i], w, h);
			ZeroTex(g_tex[s][i], w, h);
			ZeroTex(m1_tex[s][i], w, h);
			ZeroTex(m2_tex[s][i], w, h);
			// MRT destination FBO: attachments in output-location order
			// (loc0=new m1, loc1=new m2, loc2=new p, loc3=zeroed g)
			GLuint fb = 0;
			glGenFramebuffers(1, &fb);
			glBindFramebuffer(GL_FRAMEBUFFER, fb);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
			                       m1_tex[s][i], 0);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D,
			                       m2_tex[s][i], 0);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D,
			                       p_tex[s][i], 0);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT3, GL_TEXTURE_2D,
			                       g_tex[s][i], 0);
			GLenum bufs[4] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1,
			                   GL_COLOR_ATTACHMENT2, GL_COLOR_ATTACHMENT3 };
			glDrawBuffers(4, bufs);
			if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
				Panic("Adam MRT framebuffer incomplete");
			fbo_mrt[s][i] = fb;
		}
	}

	// Activation textures
	AllocZeros(t_x0, W_ACT, DIM);    AllocZeros(t_q, W_ACT, DIM);
	AllocZeros(t_k, W_ACT, DIM);     AllocZeros(t_v, W_ACT, DIM);
	AllocZeros(t_ctx, W_ACT, DIM);   AllocZeros(t_x1, W_ACT, DIM);
	AllocZeros(t_x2, W_ACT, DIM);    AllocZeros(t_dx0, W_ACT, DIM);
	AllocZeros(t_dx1, W_ACT, DIM);   AllocZeros(t_dx2, W_ACT, DIM);
	AllocZeros(t_dctx, W_ACT, DIM);  AllocZeros(t_dv, W_ACT, DIM);
	AllocZeros(t_dq, W_ACT, DIM);    AllocZeros(t_dk, W_ACT, DIM);
	AllocZeros(t_att, W_ACT, WIN);   AllocZeros(t_ds, W_ACT, WIN);
	AllocZeros(t_datt, W_ACT, WIN);
	AllocZeros(t_pre1, W_ACT, FFN);  AllocZeros(t_h1, W_ACT, FFN);
	AllocZeros(t_dh1, W_ACT, FFN);
	AllocZeros(t_logits, W_ACT, V);  AllocZeros(t_dlog, W_ACT, V);
	AllocZeros(t_tok, W_ACT, 1);     AllocZeros(t_targ, W_ACT, 1);
	AllocZeros(t_lossrow, W_ACT, 1);

	// Shared single-target FBO + static fullscreen quad
	glGenFramebuffers(1, &fbo_shared);
	glBindFramebuffer(GL_FRAMEBUFFER, fbo_shared);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t_x0, 0);
	if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
		Panic("shared draw framebuffer incomplete");
	glGenBuffers(1, &vbo_quad);
	glBindBuffer(GL_ARRAY_BUFFER, vbo_quad);
	static const float quad[] = { -1,-1,  1,-1,  -1,1,  1,1 };
	glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
	glEnableVertexAttribArray(0);
	glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, (void*)0);

	CompileProgs();
}

void GlMiniTransformer::CompileProgs()
{
	GLuint vs = glCreateShader(GL_VERTEX_SHADER);
	glShaderSource(vs, 1, &VERT_SRC, nullptr);
	glCompileShader(vs);
	GLint ok = 0;
	glGetShaderiv(vs, GL_COMPILE_STATUS, &ok);
	if (!ok) {
		char log[2048];
		glGetShaderInfoLog(vs, sizeof(log), nullptr, log);
		Panic(Format("vertex shader compile failed:\n%s", log));
	}

	for (int pi = 0; pi < NPROGS; pi++) {
		String fs_src;
		if (pi == K_ADAM)
			fs_src = String(FRAG_ADAM_PRE) + FRAG_BODY[pi];
		else
			fs_src = String(FRAG_BASE) + FRAG_BODY[pi];
		GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
		const char* fptr = fs_src.Begin();
		glShaderSource(fs, 1, &fptr, nullptr);
		glCompileShader(fs);
		glGetShaderiv(fs, GL_COMPILE_STATUS, &ok);
		if (!ok) {
			char log[2048];
			glGetShaderInfoLog(fs, sizeof(log), nullptr, log);
			Panic(Format("fragment program %d compile failed:\n%s", pi, log));
		}
		GLuint prog = glCreateProgram();
		glAttachShader(prog, vs);
		glAttachShader(prog, fs);
		glBindAttribLocation(prog, 0, "pos");
		glLinkProgram(prog);
		glGetProgramiv(prog, GL_LINK_STATUS, &ok);
		if (!ok) {
			char log[2048];
			glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
			Panic(Format("program %d link failed:\n%s", pi, log));
		}
		glDeleteShader(fs);
		progs[pi].id = prog;

		// Cache uniform locations
		progs[pi].unames.Clear();
		progs[pi].ulocs.Clear();
		GLint cnt = 0;
		glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &cnt);
		for (GLint ui = 0; ui < cnt; ui++) {
			char name[160];
			GLsizei len = 0;
			GLint size = 0;
			GLenum type = 0;
			glGetActiveUniform(prog, ui, sizeof(name), &len, &size, &type, name);
			name[len < (GLsizei)sizeof(name) ? len : (GLsizei)sizeof(name) - 1] = 0;
			GLint loc = glGetUniformLocation(prog, name);
			if (loc >= 0) {
				progs[pi].unames.Add(String(name));
				progs[pi].ulocs.Add(loc);
			}
		}
	}
	glDeleteShader(vs);
}

// ---------------------------------------------------------------------------
// Passes
// ---------------------------------------------------------------------------

void GlMiniTransformer::ForwardFwd(int R)
{
	curR = R;
	const float isd = (float)(1.0 / sqrt((double)DIM));

	UseProg(K_EMBED);
	Tex("uWte", 0, p_tex[cur_set][PM_WTE]);
	Tex("uWpos", 1, p_tex[cur_set][PM_WPOS]);
	Tex("uTok", 2, t_tok);
	Uniform1i("nT", WIN);
	AttachDraw(t_x0, R, DIM);

	UseProg(K_GEMM);
	Uniform1i("nM", DIM);
	Uniform1i("nN", DIM);
	Tex("uA", 0, t_x0); Tex("uW", 1, p_tex[cur_set][PM_WQ]);
	AttachDraw(t_q, R, DIM);
	Tex("uA", 0, t_x0); Tex("uW", 1, p_tex[cur_set][PM_WK]);
	AttachDraw(t_k, R, DIM);
	Tex("uA", 0, t_x0); Tex("uW", 1, p_tex[cur_set][PM_WV]);
	AttachDraw(t_v, R, DIM);

	UseProg(K_ATTN);
	Uniform1i("nT", WIN);
	Uniform1i("nD", DIM);
	Uniform1f("isd", isd);
	Tex("uQ", 0, t_q); Tex("uK", 1, t_k);
	AttachDraw(t_att, R, WIN);

	UseProg(K_CTX);
	Uniform1i("nT", WIN);
	Uniform1i("nD", DIM);
	Tex("uAtt", 0, t_att); Tex("uV", 1, t_v);
	AttachDraw(t_ctx, R, DIM);

	UseProg(K_X1);
	Uniform1i("nD", DIM);
	Tex("uX0", 0, t_x0); Tex("uCtx", 1, t_ctx); Tex("uWo", 2, p_tex[cur_set][PM_WO]);
	AttachDraw(t_x1, R, DIM);

	UseProg(K_FFN1);
	Uniform1i("nD", DIM);
	Uniform1i("nF", FFN);
	Tex("uX1", 0, t_x1); Tex("uW1", 1, p_tex[cur_set][PM_W1]); Tex("uB1", 2, p_tex[cur_set][PM_B1]);
	Uniform1i("m", 0);
	AttachDraw(t_pre1, R, FFN);
	Uniform1i("m", 1);
	AttachDraw(t_h1, R, FFN);

	UseProg(K_FFN2);
	Uniform1i("nD", DIM);
	Uniform1i("nF", FFN);
	Tex("uX1", 0, t_x1); Tex("uH1", 1, t_h1);
	Tex("uW2", 2, p_tex[cur_set][PM_W2]); Tex("uB2", 3, p_tex[cur_set][PM_B2]);
	AttachDraw(t_x2, R, DIM);

	UseProg(K_LOGITS);
	Uniform1i("nD", DIM);
	Uniform1i("nV", V);
	Tex("uX2", 0, t_x2); Tex("uWh", 1, p_tex[cur_set][PM_WH]);
	AttachDraw(t_logits, R, V);
}

void GlMiniTransformer::P_Dlog()
{
	UseProg(K_DLOG);
	Uniform1i("nV", V);
	Uniform1f("isc", (float)(1.0 / curR));
	Tex("uLogits", 0, t_logits); Tex("uTarg", 1, t_targ);
	AttachDraw(t_dlog, curR, V);
}

void GlMiniTransformer::P_LossRow()
{
	UseProg(K_LOSSROW);
	Uniform1i("nV", V);
	Tex("uLogits", 0, t_logits); Tex("uTarg", 1, t_targ);
	AttachDraw(t_lossrow, curR, 1);
}

void GlMiniTransformer::P_Backward()
{
	const float isd = (float)(1.0 / sqrt((double)DIM));
	const int R = curR;
	unsigned G_WTE = g_tex[cur_set][PM_WTE], G_WPOS = g_tex[cur_set][PM_WPOS];
	unsigned G_WQ = g_tex[cur_set][PM_WQ], G_WK = g_tex[cur_set][PM_WK];
	unsigned G_WV = g_tex[cur_set][PM_WV], G_WO = g_tex[cur_set][PM_WO];
	unsigned G_W1 = g_tex[cur_set][PM_W1], G_B1 = g_tex[cur_set][PM_B1];
	unsigned G_W2 = g_tex[cur_set][PM_W2], G_B2 = g_tex[cur_set][PM_B2];
	unsigned G_WH = g_tex[cur_set][PM_WH];
	unsigned P_WQ = p_tex[cur_set][PM_WQ], P_WK = p_tex[cur_set][PM_WK];
	unsigned P_WV = p_tex[cur_set][PM_WV], P_WO = p_tex[cur_set][PM_WO];
	unsigned P_W1 = p_tex[cur_set][PM_W1], P_W2 = p_tex[cur_set][PM_W2];
	unsigned P_WH = p_tex[cur_set][PM_WH];

	// gWh = x2^T * dlog
	UseProg(K_GRADWT);
	Uniform1i("nR", R); Uniform1i("nM", DIM); Uniform1i("nN", V);
	Tex("uX", 0, t_x2); Tex("uDY", 1, t_dlog);
	AttachDraw(G_WH, DIM, V);

	// dx2 = dlog * Wh^T ; gb2 = colsum(dx2)
	UseProg(K_DX2);
	Uniform1i("nD", DIM); Uniform1i("nV", V);
	Tex("uDlog", 0, t_dlog); Tex("uWh", 1, P_WH);
	AttachDraw(t_dx2, R, DIM);

	UseProg(K_COLSUM);
	Uniform1i("nR", R);
	Tex("uSrc", 0, t_dx2);
	AttachDraw(G_B2, 1, DIM);

	// gW2 = h1^T * dx2 ; dh1 (relu-masked) ; gW1 = x1^T * dh1 ; gb1
	UseProg(K_GRADWT);
	Uniform1i("nR", R); Uniform1i("nM", FFN); Uniform1i("nN", DIM);
	Tex("uX", 0, t_h1); Tex("uDY", 1, t_dx2);
	AttachDraw(G_W2, FFN, DIM);

	UseProg(K_DH1);
	Uniform1i("nD", DIM); Uniform1i("nF", FFN);
	Tex("uDx2", 0, t_dx2); Tex("uW2", 1, P_W2); Tex("uPre1", 2, t_pre1);
	AttachDraw(t_dh1, R, FFN);

	UseProg(K_GRADWT);
	Uniform1i("nR", R); Uniform1i("nM", DIM); Uniform1i("nN", FFN);
	Tex("uX", 0, t_x1); Tex("uDY", 1, t_dh1);
	AttachDraw(G_W1, DIM, FFN);

	UseProg(K_COLSUM);
	Uniform1i("nR", R);
	Tex("uSrc", 0, t_dh1);
	AttachDraw(G_B1, 1, FFN);

	// dx1 = dx2 + dh1 * W1^T ; gWo = ctx^T * dx1 ; dctx = dx1 * Wo^T
	UseProg(K_DX1);
	Uniform1i("nD", DIM); Uniform1i("nF", FFN);
	Tex("uDx2", 0, t_dx2); Tex("uDh1", 1, t_dh1); Tex("uW1", 2, P_W1);
	AttachDraw(t_dx1, R, DIM);

	UseProg(K_GRADWT);
	Uniform1i("nR", R); Uniform1i("nM", DIM); Uniform1i("nN", DIM);
	Tex("uX", 0, t_ctx); Tex("uDY", 1, t_dx1);
	AttachDraw(G_WO, DIM, DIM);

	UseProg(K_DCTX);
	Uniform1i("nD", DIM);
	Tex("uDx1", 0, t_dx1); Tex("uWo", 1, P_WO);
	AttachDraw(t_dctx, R, DIM);

	// attention block: datt, dv, ds, dq, dk
	UseProg(K_DATT);
	Uniform1i("nT", WIN); Uniform1i("nD", DIM);
	Tex("uDctx", 0, t_dctx); Tex("uV", 1, t_v);
	AttachDraw(t_datt, R, WIN);

	UseProg(K_DV);
	Uniform1i("nT", WIN); Uniform1i("nD", DIM);
	Tex("uAtt", 0, t_att); Tex("uDctx", 1, t_dctx);
	AttachDraw(t_dv, R, DIM);

	UseProg(K_DS);
	Uniform1i("nT", WIN);
	Tex("uAtt", 0, t_att); Tex("uDatt", 1, t_datt);
	AttachDraw(t_ds, R, WIN);

	UseProg(K_DQ);
	Uniform1i("nT", WIN); Uniform1i("nD", DIM); Uniform1f("isd", isd);
	Tex("uDs", 0, t_ds); Tex("uK", 1, t_k);
	AttachDraw(t_dq, R, DIM);

	UseProg(K_DK);
	Uniform1i("nT", WIN); Uniform1i("nD", DIM); Uniform1f("isd", isd);
	Tex("uDs", 0, t_ds); Tex("uQ", 1, t_q);
	AttachDraw(t_dk, R, DIM);

	// dx0 (quad fusion + residual) and the q/k/v weight gradients
	UseProg(K_DX0);
	Uniform1i("nD", DIM);
	Tex("uDq", 0, t_dq); Tex("uDk", 1, t_dk); Tex("uDv", 2, t_dv);
	Tex("uWq", 3, P_WQ); Tex("uWk", 4, P_WK); Tex("uWv", 5, P_WV); Tex("uDx1", 6, t_dx1);
	AttachDraw(t_dx0, R, DIM);

	UseProg(K_GRADWT);
	Uniform1i("nR", R); Uniform1i("nM", DIM); Uniform1i("nN", DIM);
	Tex("uX", 0, t_x0); Tex("uDY", 1, t_dq);
	AttachDraw(G_WQ, DIM, DIM);
	Tex("uX", 0, t_x0); Tex("uDY", 1, t_dk);
	AttachDraw(G_WK, DIM, DIM);
	Tex("uX", 0, t_x0); Tex("uDY", 1, t_dv);
	AttachDraw(G_WV, DIM, DIM);

	// embedding gradients: token scatter by match-loop, position by column sum
	UseProg(K_GWTE);
	Uniform1i("nR", R);
	Tex("uTok", 0, t_tok); Tex("uDx0", 1, t_dx0);
	AttachDraw(G_WTE, V, DIM);

	UseProg(K_GWPOS);
	Uniform1i("nT", WIN); Uniform1i("nB", R / WIN);
	Tex("uDx0", 0, t_dx0);
	AttachDraw(G_WPOS, WIN, DIM);
}

void GlMiniTransformer::P_Adams(double lr)
{
	const int next = 1 - cur_set;
	float c1 = (float)(1.0 - pow(0.9, step_count + 1));
	float c2 = (float)(1.0 - pow(0.999, step_count + 1));
	UseProg(K_ADAM);
	Uniform1f("lr", (float)lr);
	Uniform1f("bb1", 0.9f);
	Uniform1f("bb2", 0.999f);
	Uniform1f("ac1", c1);
	Uniform1f("ac2", c2);
	Uniform1f("eps", 1e-8f);
	for (int i = 0; i < NPAMS; i++) {
		int w, h;
		ParamShape(i, w, h);
		glBindFramebuffer(GL_FRAMEBUFFER, fbo_mrt[next][i]);
		Tex("uP", 0, p_tex[cur_set][i]);
		Tex("uG", 1, g_tex[cur_set][i]);
		Tex("uM1", 2, m1_tex[cur_set][i]);
		Tex("uM2", 3, m2_tex[cur_set][i]);
		glViewport(0, 0, w, h);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		GlCheck("Adam MRT draw");
	}
	cur_set = next;
	step_count++;
}

// ---------------------------------------------------------------------------
// Public orchestration
// ---------------------------------------------------------------------------

void GlMiniTransformer::UploadFrom(const MiniTransformerNet& ref)
{
	for (int i = 0; i < NPAMS; i++) {
		const MiniMat& src = ref.P(i);
		long long n = ParamElems(i);
		if (src.d.GetCount() != (size_t)n)
			Panic(Format("param %d has %d elements, expected %d", i,
			             src.d.GetCount(), (int)n));
		int w, h;
		ParamShape(i, w, h);
		Vector<float> flat(n);
		for (long long j = 0; j < n; j++)
			flat[j] = (float)src.d[j];
		Vector<float> packed;
		PackParamRGBA(packed, flat.Begin(), w, h);
		glBindTexture(GL_TEXTURE_2D, p_tex[0][i]);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, w, h, 0, GL_RGBA, GL_FLOAT,
		             packed.Begin());
		GlCheck("UploadFrom");
	}
	step_count = 0;
	cur_set = 0;
}

void GlMiniTransformer::SeedInit(unsigned seed)
{
	unsigned xs = seed ? seed : 161803398u;
	auto rnd = [&]() {
		xs ^= xs << 13; xs ^= xs >> 17; xs ^= xs << 5;
		return ((xs >> 8) * (1.0 / 16777216.0)) * 2.0 - 1.0;
	};
	auto xav = [](double fi, double fo) { return sqrt(6.0 / (fi + fo)); };
	for (int i = 0; i < NPAMS; i++) {
		double scale = 0.0;
		bool bias = false;
		switch (i) {
		case PM_WTE:  scale = xav(V, DIM); break;
		case PM_WPOS: scale = xav(WIN, DIM); break;
		case PM_WQ: case PM_WK: case PM_WV: case PM_WO:
			scale = xav(DIM, DIM); break;
		case PM_W1:   scale = xav(DIM, FFN); break;
		case PM_B1:   bias = true; break;
		case PM_W2:   scale = xav(FFN, DIM); break;
		case PM_B2:   bias = true; break;
		case PM_WH:   scale = xav(DIM, V) * 0.3; break;
		}
		int w, h;
		ParamShape(i, w, h);
		long long n = (long long)w * h;
		Vector<float> tmp(n);
		for (long long j = 0; j < n; j++)
			tmp[j] = bias ? 0.0f : (float)(rnd() * scale);
		// overwrite slot 0 in place (texture already allocated by Build)
		Vector<float> packed;
		PackParamRGBA(packed, tmp.Begin(), w, h);
		glBindTexture(GL_TEXTURE_2D, p_tex[0][i]);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, w, h, 0, GL_RGBA, GL_FLOAT,
		             packed.Begin());
		GlCheck("SeedInit upload");
	}
	// zero grads and moments in both slots
	for (int s = 0; s < 2; s++)
		for (int i = 0; i < NPAMS; i++) {
			int w, h;
			ParamShape(i, w, h);
			ZeroTex(g_tex[s][i], w, h);
			ZeroTex(m1_tex[s][i], w, h);
			ZeroTex(m2_tex[s][i], w, h);
		}
	step_count = 0;
	cur_set = 0;
}

double GlMiniTransformer::TrainBatch(const Vector<int>& starts, double lr)
{
	const int B = starts.GetCount();
	if (B > batch_max)
		Panic(Format("batch %d exceeds allocated batch_max %d", B, batch_max));
	const int R = B * WIN;

	Vector<float> tok(R), targ(R);
	for (int w = 0; w < B; w++) {
		int s = starts[w];
		if (s < 0 || s + WIN >= corpus_idx.GetCount())
			s = 0;
		for (int t = 0; t < WIN; t++) {
			tok[w * WIN + t] = (float)corpus_idx[s + t];
			targ[w * WIN + t] = (float)corpus_idx[s + t + 1];
		}
	}
	glBindTexture(GL_TEXTURE_2D, t_tok);
	{
		Vector<float> packed(R * 4);
		for (int i = 0; i < R; i++) {
			packed[i * 4] = tok[i];
			packed[i * 4 + 1] = packed[i * 4 + 2] = packed[i * 4 + 3] = 0.0f;
		}
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, R, 1, 0, GL_RGBA, GL_FLOAT,
		             packed.Begin());
		glBindTexture(GL_TEXTURE_2D, t_targ);
		for (int i = 0; i < R; i++) {
			packed[i * 4] = targ[i];
			packed[i * 4 + 1] = packed[i * 4 + 2] = packed[i * 4 + 3] = 0.0f;
		}
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, R, 1, 0, GL_RGBA, GL_FLOAT,
		             packed.Begin());
	}
	GlCheck("token upload");

	last_rows = R;
	ForwardFwd(R);
	P_Dlog();
	P_LossRow();

	// Mean CE: download per-row losses, sum on host in double precision
	Vector<float> losses;
	ReadTex(t_lossrow, R, 1, losses);
	double sum = 0.0;
	for (int i = 0; i < R; i++)
		sum += losses[i];
	double loss = sum / (double)R;

	P_Backward();
	if (lr > 0.0)
		P_Adams(lr);
	return loss;
}

void GlMiniTransformer::ForwardSingleWindow(const Vector<int>& win, Vector<float>& logits_out)
{
	const int R = WIN;
	if (win.GetCount() != R)
		Panic(Format("ForwardSingleWindow expects %d tokens", R));
	glBindTexture(GL_TEXTURE_2D, t_tok);
	Vector<float> packed(R * 4);
	for (int i = 0; i < R; i++) {
		packed[i * 4] = (float)win[i];
		packed[i * 4 + 1] = packed[i * 4 + 2] = packed[i * 4 + 3] = 0.0f;
	}
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, R, 1, 0, GL_RGBA, GL_FLOAT,
	             packed.Begin());
	GlCheck("window upload");
	last_rows = R;
	ForwardFwd(R);
	ReadTex(t_logits, R, V, logits_out);
}

void GlMiniTransformer::DownloadGrad(int i, Vector<float>& out)
{
	int w, h;
	ParamShape(i, w, h);
	ReadTex(g_tex[cur_set][i], w, h, out);
}

void GlMiniTransformer::DownloadLogits(Vector<float>& out)
{
	ReadTex(t_logits, last_rows, V, out);
}