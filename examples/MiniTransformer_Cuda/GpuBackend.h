#ifndef _GPUBACKEND_h_
#define _GPUBACKEND_h_

#include <Core/Core.h>

using namespace Upp;

// Runtime-compiled CUDA backend for the MiniTransformer toy.
//
// The kernels live as a C source string and are JIT-compiled at startup with
// NVRTC for the detected GPU's compute capability, then loaded through the
// CUDA driver API (no nvcc, no .cu files, no runtime-API linkage). This keeps
// the package buildable by the stock Clang/MSVC builders of UppBuilder on any
// machine that has an NVIDIA driver + libnvrtc installed.

struct GpuRuntime {
	String device_name;
	int sm_major = 0, sm_minor = 0, sm_count = 0;
	double compile_ms = 0.0;

	void* ctx = nullptr;    // CUcontext
	void* mod = nullptr;    // CUmodule

	// Kernel function handles (CUfunction), filled by Init()
	void *f_embed, *f_gemm, *f_attn, *f_ctx, *f_x1, *f_ffn1, *f_ffn2, *f_logits;
	void *f_probs_loss, *f_gradwt, *f_dx2, *f_gb2, *f_dh1, *f_gb1, *f_dx1;
	void *f_dctx, *f_datt, *f_dv, *f_ds, *f_dq, *f_dk, *f_dx0, *f_gwte, *f_gwpos;
	void *f_adam;

	~GpuRuntime();
	void Init();                       // panics on any CUDA/NVRTC failure
};

// Parameter slot order shared with RefNet's params[] array
enum {
	PM_WTE = 0, PM_WPOS, PM_WQ, PM_WK, PM_WV, PM_WO,
	PM_W1, PM_B1, PM_W2, PM_B2, PM_WH, NPAMS
};

struct CudaMiniTransformer {
	static const int DIM = 16;   // must match RefNet
	static const int FFN = 32;
	static const int WIN = 12;

	GpuRuntime& gpu;
	String corpus;
	Vector<String> vocab;       // token vocabulary (syllables, specials, space)
	Vector<int> corpus_idx;
	int V = 0;
	int batch_max = 0;
	int step_count = 0;          // Adam bias-correction counter (lr > 0 steps only)

	CudaMiniTransformer(GpuRuntime& rt);
	~CudaMiniTransformer();

	void Build(const String& text, int batch_max_);   // vocab + all device buffers
	void UploadFrom(const struct MiniTransformerNet& ref);  // fp64 host weights -> fp32 device
	void SeedInit(unsigned seed);                     // own reproducible Xavier-style init

	// One batch of windows: forward + backward + mean CE loss; applies the
	// Adam update iff lr > 0. Returns the mean cross-entropy over all tokens.
	double TrainBatch(const Vector<int>& starts, double lr);

	// Inference helper: forward one window, download its T x V logits
	void ForwardSingleWindow(const Vector<int>& win, Vector<float>& logits_out);

	int ParamElems(int i) const;                      // element count of parameter slot i
	void DownloadGrad(int i, Vector<float>& out);     // gradient of parameter slot i
	void DownloadLogits(Vector<float>& out);          // logits of the last scored rows
	int last_rows = 0;                                // rows scored by the last call
private:
	// Device pointers (CUdeviceptr == unsigned long long in the driver API)
	Vector<unsigned long long> owned;                 // every allocation, freed in dtor
	unsigned long long p[NPAMS];      // parameters
	unsigned long long g[NPAMS];      // gradients
	unsigned long long m1[NPAMS], m2[NPAMS];          // Adam moments
	unsigned long long x0, q, k, v, att, ctx, x1, pre1, h1, x2;
	unsigned long long logits, probs, dlog, ds, datt, dv, dq, dk;
	unsigned long long dx0, dx1, dx2, dctx, dh1;
	unsigned long long tok_b, targ_b, loss_b;
};

#endif