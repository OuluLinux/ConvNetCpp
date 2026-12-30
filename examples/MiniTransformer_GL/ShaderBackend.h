#ifndef _SHADERBACKEND_h_
#define _SHADERBACKEND_h_

#include <Core/Core.h>

using namespace Upp;

// Classic shader-GPGPU backend for the MiniTransformer toy: every matrix is a
// float texture, every operation is a fragment program rendering into an FBO
// (one fragment = one output element), downloads go through glReadPixels.
//
// The context is acquired headlessly through EGL without needing an X
// session: the runtime walks candidate platforms (default display first, then
// EGL device nodes, then Mesa surfaceless) and an attribute ladder that
// explicitly asks for a desktop or ES2+ context — implementations otherwise
// happily hand out unusable ES 1.x common-profile contexts. On this dev box
// the NVIDIA driver answers with OpenGL ES 3.2 on the GTX 1060 itself; the
// Mesa/llvmpipe surfaceless path is the portable software fallback.
//
// All data textures are RGBA32F with one element per texel's .r channel;
// sampling uses texelFetch with integer coordinates so results are exact and
// backend-independent (no filtering/tie-break semantics anywhere).

struct GlRuntime {
	String renderer, api_version, egl_vendor, platform;
	void* dpy = nullptr;    // EGLDisplay
	void* ctx = nullptr;    // EGLContext
	void* surf = nullptr;   // EGLSurface (pbuffer)
	Vector<int> fds;        // kept-alive device fds for device-platform displays

	// Both EGL implementations tested here (NVIDIA driver and Mesa/llvmpipe)
	// keep internal caches allocated through the operator new that U++'s
	// debug build intercepts, and they outlive eglTerminate — the exit-time
	// leak checker would flag them and core-dump the process. They get the
	// same exemption OpenSSL/Qt receive in Core; the block lives as long as
	// the runtime so lazy driver allocations (shader compiles, texture
	// uploads) stay covered too.
	MemoryIgnoreLeaksBlock driver_heap_exempt;

	~GlRuntime();
	void Init();            // panics when no usable context could be created
};

// Parameter slot order shared with RefNet's params[] array
enum {
	PM_WTE = 0, PM_WPOS, PM_WQ, PM_WK, PM_WV, PM_WO,
	PM_W1, PM_B1, PM_W2, PM_B2, PM_WH, NPAMS
};

// Program slot order; also indexes the GLSL source table in ShaderBackend.cpp
enum {
	K_EMBED, K_GEMM, K_ATTN, K_CTX, K_X1, K_FFN1, K_FFN2, K_LOGITS,
	K_DLOG, K_LOSSROW, K_GRADWT, K_DX2, K_COLSUM, K_DH1, K_DX1, K_DCTX,
	K_DATT, K_DV, K_DS, K_DQ, K_DK, K_DX0, K_GWTE, K_GWPOS, K_ADAM, NPROGS
};

// Cached uniform locations from program linking (parallel arrays because
// Vector<T> here demands U++ guest types)
struct Prog {
	unsigned id = 0;
	Vector<String> unames;
	Vector<int> ulocs;
};

struct GlMiniTransformer {
	static const int DIM = 16;   // must match RefNet
	static const int FFN = 32;
	static const int WIN = 12;

	GlRuntime& gl;
	String corpus;
	Vector<String> vocab;       // token vocabulary (syllables, specials, space)
	Vector<int> corpus_idx;
	int V = 0;
	int batch_max = 0;
	int last_rows = 0;           // rows scored by the last TrainBatch
	int step_count = 0;          // Adam bias-correction counter (lr > 0 steps)

	GlMiniTransformer(GlRuntime& rt);
	~GlMiniTransformer();

	void Build(const String& text, int batch_max_);   // vocab + all textures/programs
	void UploadFrom(const struct MiniTransformerNet& ref);  // fp64 host weights -> fp32
	void SeedInit(unsigned seed);                     // own reproducible Xavier-style init

	// One batch of windows: forward + backward + mean CE loss; applies the
	// Adam update iff lr > 0. Returns the mean cross-entropy over all tokens.
	double TrainBatch(const Vector<int>& starts, double lr);

	// Inference helper: forward one window, download its T x V logits
	void ForwardSingleWindow(const Vector<int>& win, Vector<float>& logits_out);

	int ParamElems(int i) const;                      // element count of parameter slot i
	void DownloadGrad(int i, Vector<float>& out);     // gradient of parameter slot i
	void DownloadLogits(Vector<float>& out);          // logits of the last scored rows

private:
	Prog progs[NPROGS];
	int curR = 0;                       // rows scored by the in-flight batch
	Vector<unsigned> tex_owned;      // every texture, freed in dtor
	unsigned fbo_shared = 0;         // rebound per single-target draw / readback
	unsigned fbo_mrt[2][NPAMS];      // Adam MRT destinations (set 0 / set 1)
	unsigned vbo_quad = 0;

	// Parameter state, double-buffered for the Adam MRT draw: [slot][param]
	unsigned p_tex[2][NPAMS], g_tex[2][NPAMS];
	unsigned m1_tex[2][NPAMS], m2_tex[2][NPAMS];
	int cur_set = 0;                 // slot holding the CURRENT state

	// Activations (width = batch_max * WIN rows, height per family)
	unsigned t_x0, t_q, t_k, t_v, t_att, t_ctx, t_x1, t_pre1, t_h1, t_x2;
	unsigned t_logits, t_dlog, t_lossrow, t_tok, t_targ;
	unsigned t_ds, t_datt, t_dv, t_dq, t_dk;
	unsigned t_dx0, t_dx1, t_dx2, t_dctx, t_dh1;

	// --- low-level helpers (implementation in ShaderBackend.cpp) ---------
	unsigned AllocTex(int w, int h, const float* init_data = nullptr);
	void UseProg(int pi);
	void Uniform1i(const char* name, int v);   // looked up in the current program
	void Uniform1f(const char* name, float v);
	void Tex(const char* name, int unit, unsigned tex);   // set sampler + bind
	void AttachDraw(unsigned dest, int W, int H);   // FBO + viewport + quad draw
	void ReadTex(unsigned src, int W, int H, Vector<float>& out);
	void ParamShape(int i, int& w, int& h) const;

	int cur_prog = -1;                     // index of the program currently bound

	// --- passes -----------------------------------------------------------
	void P_Dlog();  void P_LossRow();
	void P_Backward();                       // the whole backward chain in order
	void P_Adams(double lr);                 // MRT update for all param slots
	void ForwardFwd(int R);                  // embed .. logits only
	void CompileProgs();
};

#endif