#include "GpuBackend.h"
#include "RefNet.h"

#include <cuda.h>
#include <nvrtc.h>
#include <math.h>

// Host-side mirror of the kernel's VMAX (which lives inside the KERNEL_SRC
// string below); keeps the Build() vocabulary guard compiling on the host.
static const int KVOCAB_MAX = 512;

// ---------------------------------------------------------------------------
// CUDA kernel source — JIT-compiled by NVRTC for the detected architecture.
// Conventions mirror RefNet.cpp exactly: row-major matrices, causal attention
// with masked-zero scores, relu feed-forward, residual merges folded into the
// consuming kernels, fp32 storage with a double loss accumulator.
// ---------------------------------------------------------------------------

static const char* KERNEL_SRC = R"KERNEL(
extern "C" __global__ void k_embed(float* x0, const float* Wte, const float* Wpos,
                                   const int* tok, int R, int T, int D)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * D) return;
	int e = id % D;
	int r = id / D;
	int t = r % T;
	x0[id] = Wte[tok[r] * D + e] + Wpos[t * D + e];
}

// O[r, j] = sum_m A[r, m] * W[m, j]   (A: R x M, W: M x N, O: R x N)
extern "C" __global__ void k_gemm(const float* A, const float* W, float* O,
                                  int R, int M, int N)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * N) return;
	int j = id % N;
	int r = id / N;
	float s = 0.0f;
	for (int m = 0; m < M; m++)
		s += A[r * M + m] * W[m * N + j];
	O[id] = s;
}

extern "C" __global__ void k_attn(float* att, const float* q, const float* k,
                                  int R, int T, int D, float inv_sqrt_d)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R) return;
	int b = id / T;
	int t = id % T;
	const float* qr = q + id * D;
	float* ar = att + id * T;
	float mx = -1e30f;
	for (int u = 0; u <= t; u++) {
		const float* ku = k + (b * T + u) * D;
		float s = 0.0f;
		for (int a = 0; a < D; a++)
			s += qr[a] * ku[a];
		s *= inv_sqrt_d;
		ar[u] = s;
		if (s > mx) mx = s;
	}
	float sum = 0.0f;
	for (int u = 0; u <= t; u++) {
		float ev = exp(ar[u] - mx);
		ar[u] = ev;
		sum += ev;
	}
	float inv = 1.0f / sum;
	for (int u = 0; u <= t; u++)
		ar[u] *= inv;
	for (int u = t + 1; u < T; u++)
		ar[u] = 0.0f;
}

extern "C" __global__ void k_ctx(float* ctx, const float* att, const float* v,
                                 int R, int T, int D)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * D) return;
	int e = id % D;
	int r = id / D;
	int b = r / T;
	int t = r % T;
	const float* ar = att + r * T;
	const float* vb = v + b * T * D;
	float s = 0.0f;
	for (int u = 0; u <= t; u++)
		s += ar[u] * vb[u * D + e];
	ctx[id] = s;
}

// Residual merge folded in: x1 = x0 + ctx * Wo
extern "C" __global__ void k_x1(float* x1, const float* x0, const float* ctx,
                                const float* Wo, int R, int D)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * D) return;
	int e = id % D;
	int r = id / D;
	const float* cr = ctx + r * D;
	float s = x0[id];
	for (int j = 0; j < D; j++)
		s += cr[j] * Wo[j * D + e];
	x1[id] = s;
}

extern "C" __global__ void k_ffn1(float* pre1, float* h1, const float* x1,
                                  const float* W1, const float* b1,
                                  int R, int D, int F)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * F) return;
	int f = id % F;
	int r = id / F;
	const float* xr = x1 + r * D;
	float s = b1[f];
	for (int e = 0; e < D; e++)
		s += xr[e] * W1[e * F + f];
	pre1[id] = s;
	h1[id] = s > 0.0f ? s : 0.0f;
}

// Residual merge folded in: x2 = x1 + b2 + h1 * W2
extern "C" __global__ void k_ffn2(float* x2, const float* x1, const float* h1,
                                  const float* W2, const float* b2,
                                  int R, int D, int F)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * D) return;
	int e = id % D;
	int r = id / D;
	const float* hr = h1 + r * F;
	float s = x1[id] + b2[e];
	for (int f = 0; f < F; f++)
		s += hr[f] * W2[f * D + e];
	x2[id] = s;
}

extern "C" __global__ void k_logits(float* logits, const float* x2, const float* Wh,
                                    int R, int D, int V)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * V) return;
	int j = id % V;
	int r = id / V;
	const float* xr = x2 + r * D;
	float s = 0.0f;
	for (int e = 0; e < D; e++)
		s += xr[e] * Wh[e * V + j];
	logits[id] = s;
}

#define VMAX 512   // vocabulary cap; the host-side Build() guard must match
// inv_scale folds the batch-mean factor 1/(B*T) into dlog so the analytic
// gradients come out as the average over all scored tokens (mirrors the
// reference's per-window /T normalization)
extern "C" __global__ void k_probs_loss(float* probs, float* dlog, const float* logits,
                                        const int* targ, double* loss_out, int R, int V,
                                        float inv_scale)
{
	int r = blockIdx.x * blockDim.x + threadIdx.x;
	if (r >= R) return;
	float ex[VMAX];
	const float* lr = logits + r * V;
	float mx = -1e30f;
	for (int j = 0; j < V; j++)
		if (lr[j] > mx) mx = lr[j];
	float sum = 0.0f;
	for (int j = 0; j < V; j++) {
		float ev = exp(lr[j] - mx);
		ex[j] = ev;
		sum += ev;
	}
	float inv = 1.0f / sum;
	int tgt = targ[r];
	float tgt_lp = 0.0f;
	float* pr = probs + r * V;
	float* dl = dlog + r * V;
	for (int j = 0; j < V; j++) {
		float pv = ex[j] * inv;
		pr[j] = pv;
		float dv = pv;
		if (j == tgt) {
			dv -= 1.0f;
			tgt_lp = pv;
		}
		dl[j] = dv * inv_scale;
	}
	atomicAdd(loss_out, (double)(-log(fmax(tgt_lp, 1e-12f))));
}

// gW[i, j] = sum_r X[r, i] * dY[r, j]   (assignment form; grads are overwritten
// each batch except the token-embedding scatter, which accumulates atomically)
extern "C" __global__ void k_gradwt(float* gW, const float* X, const float* dY,
                                    int R, int M, int N)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= M * N) return;
	int j = id % N;
	int i = id / N;
	float s = 0.0f;
	for (int r = 0; r < R; r++)
		s += X[r * M + i] * dY[r * N + j];
	gW[id] = s;
}

extern "C" __global__ void k_dx2(float* dx2, const float* dlog, const float* Wh,
                                 int R, int D, int V)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * D) return;
	int e = id % D;
	int r = id / D;
	const float* dr = dlog + r * V;
	float s = 0.0f;
	for (int j = 0; j < V; j++)
		s += dr[j] * Wh[e * V + j];
	dx2[id] = s;
}

extern "C" __global__ void k_gb2(float* gb2, const float* dx2, int R, int D)
{
	int e = blockIdx.x * blockDim.x + threadIdx.x;
	if (e >= D) return;
	float s = 0.0f;
	for (int r = 0; r < R; r++)
		s += dx2[r * D + e];
	gb2[e] = s;
}

// relu mask folded in, matching RefNet's post-multiply masking of dh1
extern "C" __global__ void k_dh1(float* dh1, const float* dx2, const float* W2,
                                 const float* pre1, int R, int D, int F)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * F) return;
	int f = id % F;
	int r = id / F;
	const float* xr = dx2 + r * D;
	float s = 0.0f;
	for (int e = 0; e < D; e++)
		s += xr[e] * W2[f * D + e];
	dh1[id] = pre1[id] <= 0.0f ? 0.0f : s;
}

extern "C" __global__ void k_gb1(float* gb1, const float* dh1, int R, int F)
{
	int f = blockIdx.x * blockDim.x + threadIdx.x;
	if (f >= F) return;
	float s = 0.0f;
	for (int r = 0; r < R; r++)
		s += dh1[r * F + f];
	gb1[f] = s;
}

// Residual merge folded in: dx1 = dx2 + dh1 * W1^T   (W1 is D x F: element
// (e, f) lives at e * F + f, same layout the forward k_ffn1 reads)
extern "C" __global__ void k_dx1(float* dx1, const float* dx2, const float* dh1,
                                 const float* W1, int R, int D, int F)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * D) return;
	int e = id % D;
	int r = id / D;
	const float* hr = dh1 + r * F;
	float s = dx2[id];
	for (int f = 0; f < F; f++)
		s += hr[f] * W1[e * F + f];
	dx1[id] = s;
}

extern "C" __global__ void k_dctx(float* dctx, const float* dx1, const float* Wo,
                                  int R, int D)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * D) return;
	int j = id % D;
	int r = id / D;
	const float* xr = dx1 + r * D;
	float s = 0.0f;
	for (int e = 0; e < D; e++)
		s += xr[e] * Wo[j * D + e];
	dctx[id] = s;
}

extern "C" __global__ void k_datt(float* datt, const float* dctx, const float* v,
                                  int R, int T, int D)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * T) return;
	int r = id / T;   // query row
	int u = id % T;   // key row
	int w = r / T;    // window index
	float s = 0.0f;
	const float* dc = dctx + r * D;
	const float* vv = v + (w * T + u) * D;
	for (int e = 0; e < D; e++)
		s += dc[e] * vv[e];
	datt[id] = s;
}

extern "C" __global__ void k_dv(float* dv, const float* att, const float* dctx,
                                int R, int T, int D)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * D) return;
	int e = id % D;
	int r = id / D;   // key position (window w, position u)
	int w = r / T;
	int u = r % T;
	const float* qw = dctx + w * T * D;
	float s = 0.0f;
	for (int t = 0; t < T; t++)
		s += att[(w * T + t) * T + u] * qw[t * D + e];
	dv[id] = s;
}

// Softmax-row Jacobian at every query position
extern "C" __global__ void k_ds(float* ds, const float* att, const float* datt,
                                int R, int T)
{
	int r = blockIdx.x * blockDim.x + threadIdx.x;
	if (r >= R) return;
	int t = r % T;
	const float* ar = att + r * T;
	const float* dar = datt + r * T;
	float dot = 0.0f;
	for (int u = 0; u <= t; u++)
		dot += ar[u] * dar[u];
	for (int u = 0; u < T; u++)
		ds[r * T + u] = u <= t ? ar[u] * (dar[u] - dot) : 0.0f;
}

extern "C" __global__ void k_dq(float* dq, const float* ds, const float* k,
                                int R, int T, int D, float inv_sqrt_d)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * D) return;
	int e = id % D;
	int r = id / D;
	int w = r / T;
	const float* dr = ds + r * T;
	const float* kw = k + w * T * D;
	float s = 0.0f;
	for (int u = 0; u < T; u++)
		s += dr[u] * kw[u * D + e];
	dq[id] = s * inv_sqrt_d;
}

extern "C" __global__ void k_dk(float* dk, const float* ds, const float* q,
                                int R, int T, int D, float inv_sqrt_d)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * D) return;
	int e = id % D;
	int r = id / D;
	int w = r / T;
	int u = r % T;
	const float* qw = q + w * T * D;
	float s = 0.0f;
	for (int t = 0; t < T; t++)
		s += ds[(w * T + t) * T + u] * qw[t * D + e];
	dk[id] = s * inv_sqrt_d;
}

// Quad fusion: q/k/v projection gradients plus the residual skip back to x0.
// dq/dk/dv are R x D tensors: the inner reduction runs over the D features,
// and Wq/Wk/Wv are indexed [input_dim][output_dim] like their forward use.
extern "C" __global__ void k_dx0(float* dx0, const float* dq, const float* dk,
                                 const float* dv, const float* Wq, const float* Wk,
                                 const float* Wv, const float* dx1, int R, int D)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * D) return;
	int e = id % D;
	int r = id / D;
	const float* dqr = dq + r * D;
	const float* dkr = dk + r * D;
	const float* dvr = dv + r * D;
	float s = dx1[id];
	for (int j = 0; j < D; j++)
		s += dqr[j] * Wq[e * D + j] + dkr[j] * Wk[e * D + j] + dvr[j] * Wv[e * D + j];
	dx0[id] = s;
}

extern "C" __global__ void k_gwte(float* gWte, const float* dx0, const int* tok,
                                  int R, int D)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= R * D) return;
	int e = id % D;
	int r = id / D;
	atomicAdd(&gWte[tok[r] * D + e], dx0[id]);
}

extern "C" __global__ void k_gwpos(float* gWpos, const float* dx0, int R, int T, int D)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= T * D) return;
	int e = id % D;
	int t = id / D;
	float s = 0.0f;
	int B = R / T;
	for (int b = 0; b < B; b++)
		s += dx0[(b * T + t) * D + e];
	gWpos[id] = s;
}

extern "C" __global__ void k_adam(float* p, float* g, float* m, float* v, int n,
                                  float lr, float beta1, float beta2,
                                  float c1, float c2, float eps)
{
	int id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= n) return;
	float gi = g[id];
	float mi = beta1 * m[id] + (1.0f - beta1) * gi;
	float vi = beta2 * v[id] + (1.0f - beta2) * gi * gi;
	m[id] = mi;
	v[id] = vi;
	p[id] -= lr * (mi / c1) / (sqrt(vi / c2) + eps);
	g[id] = 0.0f;
}
)KERNEL";

// ---------------------------------------------------------------------------
// CUDA / NVRTC plumbing
// ---------------------------------------------------------------------------

#define CUDA_CHECK(call)                                                        \
	do {                                                                        \
		CUresult _r = (call);                                                   \
		if (_r != CUDA_SUCCESS) {                                               \
			const char* _s = nullptr;                                           \
			cuGetErrorString(_r, &_s);                                          \
			Panic(Format("CUDA error %d (%s) in %s", (int)_r,                   \
			             _s ? _s : "?", #call));                                \
		}                                                                       \
	} while (0)

#define NVRTC_CHECK(call)                                                       \
	do {                                                                        \
		nvrtcResult _r = (call);                                                \
		if (_r != NVRTC_SUCCESS)                                                 \
			Panic(Format("NVRTC error %d in %s", (int)_r, #call));              \
	} while (0)

// One-thread-per-element launcher: nthreads total work items, 256 per block.
template<typename... Ts>
static void LaunchK(void* f, long long nthreads, Ts&... args)
{
	void* ka[] = { (void*)&args... };
	const int BLOCK = 256;
	unsigned grid = (unsigned)((nthreads + BLOCK - 1) / BLOCK);
	CUresult r = cuLaunchKernel((CUfunction)f, grid, 1, 1, BLOCK, 1, 1, 0, 0, ka, nullptr);
	if (r != CUDA_SUCCESS) {
		const char* s = nullptr;
		cuGetErrorString(r, &s);
		Panic(Format("kernel launch failed (%d: %s) for %d threads",
		             (int)r, s ? s : "?", (int)nthreads));
	}
}

GpuRuntime::~GpuRuntime()
{
	if (mod)
		cuModuleUnload((CUmodule)mod);
	if (ctx)
		cuCtxDestroy((CUcontext)ctx);
}

void GpuRuntime::Init()
{
	CUDA_CHECK(cuInit(0));
	CUdevice dev;
	CUDA_CHECK(cuDeviceGet(&dev, 0));
	char name[128] = "?";
	cuDeviceGetName(name, sizeof(name), dev);
	device_name = name;
	int maj = 0, min = 0, nsm = 0;
	CUDA_CHECK(cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
	CUDA_CHECK(cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
	CUDA_CHECK(cuDeviceGetAttribute(&nsm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
	sm_major = maj;
	sm_minor = min;
	sm_count = nsm;
	CUDA_CHECK(cuCtxCreate((CUcontext*)&ctx, 0, dev));

	nvrtcProgram prog;
	NVRTC_CHECK(nvrtcCreateProgram(&prog, KERNEL_SRC, "minitransformer_kernels.cu",
	                               0, nullptr, nullptr));
	String arch_cstr = Format("--gpu-architecture=sm_%d%d", maj, min);
	const char* opts[] = { arch_cstr.Begin(), nullptr };
	TimeStop ts;
	ts.Reset();
	nvrtcResult cr = nvrtcCompileProgram(prog, 1, opts);
	compile_ms = ts.Elapsed() / 1000000.0;
	if (cr != NVRTC_SUCCESS) {
		size_t log_size = 0;
		nvrtcGetProgramLogSize(prog, &log_size);
		Vector<char> log(log_size + 1);
		nvrtcGetProgramLog(prog, log.Begin());
		Panic(Format("kernel compilation failed:\n%s", log.Begin()));
	}
	size_t ptx_size = 0;
	NVRTC_CHECK(nvrtcGetPTXSize(prog, &ptx_size));
	Vector<char> ptx(ptx_size);
	NVRTC_CHECK(nvrtcGetPTX(prog, ptx.Begin()));
	CUDA_CHECK(cuModuleLoadData((CUmodule*)&mod, ptx.Begin()));
	nvrtcDestroyProgram(&prog);

	struct { const char* name; void** slot; } funcs[] = {
		{ "k_embed",      &f_embed },     { "k_gemm",       &f_gemm },
		{ "k_attn",       &f_attn },      { "k_ctx",        &f_ctx },
		{ "k_x1",         &f_x1 },        { "k_ffn1",       &f_ffn1 },
		{ "k_ffn2",       &f_ffn2 },      { "k_logits",     &f_logits },
		{ "k_probs_loss", &f_probs_loss },{ "k_gradwt",     &f_gradwt },
		{ "k_dx2",        &f_dx2 },       { "k_gb2",        &f_gb2 },
		{ "k_dh1",        &f_dh1 },       { "k_gb1",        &f_gb1 },
		{ "k_dx1",        &f_dx1 },       { "k_dctx",       &f_dctx },
		{ "k_datt",       &f_datt },      { "k_dv",         &f_dv },
		{ "k_ds",         &f_ds },        { "k_dq",         &f_dq },
		{ "k_dk",         &f_dk },        { "k_dx0",        &f_dx0 },
		{ "k_gwte",       &f_gwte },      { "k_gwpos",      &f_gwpos },
		{ "k_adam",       &f_adam },
	};
	for (auto& fn : funcs) {
		CUfunction h = nullptr;
		CUDA_CHECK(cuModuleGetFunction(&h, (CUmodule)mod, fn.name));
		*fn.slot = h;
	}
}

// ---------------------------------------------------------------------------
// CudaMiniTransformer
// ---------------------------------------------------------------------------

CudaMiniTransformer::CudaMiniTransformer(GpuRuntime& rt) : gpu(rt)
{
}

CudaMiniTransformer::~CudaMiniTransformer()
{
	for (unsigned long long ptr : owned)
		cuMemFree((CUdeviceptr)ptr);
}

int CudaMiniTransformer::ParamElems(int i) const
{
	switch (i) {
	case PM_WTE:  return V * DIM;
	case PM_WPOS: return WIN * DIM;
	case PM_WQ: case PM_WK: case PM_WV: case PM_WO:
		return DIM * DIM;
	case PM_B1:   return FFN;
	case PM_B2:   return DIM;                  // 1 x D bias vector
	case PM_W1:   return DIM * FFN;
	case PM_W2:   return FFN * DIM;
	case PM_WH:   return DIM * V;
	}
	Panic(Format("bad param slot %d", i));
	return 0;
}

void CudaMiniTransformer::Build(const String& text, int batch_max_)
{
	corpus = text;
	TokenizeToyCorpus(corpus, vocab, corpus_idx);
	V = vocab.GetCount();
	if (V > KVOCAB_MAX)
		Panic(Format("vocabulary size %d exceeds kernel ex[] cap %d", V, KVOCAB_MAX));

	batch_max = batch_max_;
	long long R = (long long)batch_max * WIN;

	auto AllocF = [&](unsigned long long& ptr, long long elems) {
		CUDA_CHECK(cuMemAlloc((CUdeviceptr*)&ptr, (size_t)elems * 4));
		owned.Add(ptr);
	};
	for (int i = 0; i < NPAMS; i++) {
		long long n = ParamElems(i);
		AllocF(p[i], n);
		AllocF(g[i], n);
		AllocF(m1[i], n);
		AllocF(m2[i], n);
	}
	// Activation buffers, sized for the largest batch
	AllocF(x0, R * DIM);   AllocF(q, R * DIM);    AllocF(k, R * DIM);
	AllocF(v, R * DIM);    AllocF(att, R * WIN);  AllocF(ctx, R * DIM);
	AllocF(x1, R * DIM);   AllocF(pre1, R * FFN); AllocF(h1, R * FFN);
	AllocF(x2, R * DIM);   AllocF(logits, R * V); AllocF(probs, R * V);
	AllocF(dlog, R * V);   AllocF(ds, R * WIN);   AllocF(datt, R * WIN);
	AllocF(dv, R * DIM);   AllocF(dq, R * DIM);   AllocF(dk, R * DIM);
	AllocF(dx0, R * DIM);  AllocF(dx1, R * DIM);  AllocF(dx2, R * DIM);
	AllocF(dctx, R * DIM); AllocF(dh1, R * FFN);
	// Token/target index buffers and the double loss accumulator
	CUDA_CHECK(cuMemAlloc((CUdeviceptr*)&tok_b, (size_t)R * 4));   owned.Add(tok_b);
	CUDA_CHECK(cuMemAlloc((CUdeviceptr*)&targ_b, (size_t)R * 4)); owned.Add(targ_b);
	CUDA_CHECK(cuMemAlloc((CUdeviceptr*)&loss_b, 8));              owned.Add(loss_b);
}

void CudaMiniTransformer::UploadFrom(const MiniTransformerNet& ref)
{
	for (int i = 0; i < NPAMS; i++) {
		const MiniMat& src = ref.P(i);
		long long n = ParamElems(i);
		if (src.d.GetCount() != (int)n)
			Panic(Format("param %d shape mismatch vs reference", i));
		Vector<float> tmp(n);
		for (long long j = 0; j < n; j++)
			tmp[j] = (float)src.d[j];
		CUDA_CHECK(cuMemcpyHtoD((CUdeviceptr)p[i], tmp.Begin(), (size_t)n * 4));
		CUDA_CHECK(cuMemsetD8((CUdeviceptr)g[i], 0, (size_t)n * 4));
		CUDA_CHECK(cuMemsetD8((CUdeviceptr)m1[i], 0, (size_t)n * 4));
		CUDA_CHECK(cuMemsetD8((CUdeviceptr)m2[i], 0, (size_t)n * 4));
	}
	step_count = 0;
}

void CudaMiniTransformer::SeedInit(unsigned seed)
{
	// Reproducible stand-in for RefNet's Randomf-based Xavier init: the same
	// uniform(-scale, +scale) law, drawn from a fixed-seed xorshift stream so
	// convergence runs are comparable between executions.
	unsigned xs = seed ? seed : 161803398u;
	auto rnd = [&]() {
		xs ^= xs << 13; xs ^= xs >> 17; xs ^= xs << 5;
		return ((xs >> 8) * (1.0 / 16777216.0)) * 2.0 - 1.0;
	};
	auto xav = [](double fi, double fo) { return sqrt(6.0 / (fi + fo)); };
	for (int i = 0; i < NPAMS; i++) {
		long long n = ParamElems(i);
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
		Vector<float> tmp(n);
		for (long long j = 0; j < n; j++)
			tmp[j] = bias ? 0.0f : (float)(rnd() * scale);
		CUDA_CHECK(cuMemcpyHtoD((CUdeviceptr)p[i], tmp.Begin(), (size_t)n * 4));
		CUDA_CHECK(cuMemsetD8((CUdeviceptr)g[i], 0, (size_t)n * 4));
		CUDA_CHECK(cuMemsetD8((CUdeviceptr)m1[i], 0, (size_t)n * 4));
		CUDA_CHECK(cuMemsetD8((CUdeviceptr)m2[i], 0, (size_t)n * 4));
	}
	step_count = 0;
}

double CudaMiniTransformer::TrainBatch(const Vector<int>& starts, double lr)
{
	const int B = starts.GetCount();
	const int T = WIN, D = DIM, F = FFN;
	if (B > batch_max)
		Panic(Format("batch %d exceeds allocated batch_max %d", B, batch_max));
	const long long R = (long long)B * T;
	const int max_start = max(0, corpus_idx.GetCount() - T - 1);

	// NanoGPT-style shifted targets, assembled on host (cheap) and uploaded
	Vector<int> tok(R), targ(R);
	for (int w = 0; w < B; w++) {
		int s = starts[w];
		if (s < 0 || s + T >= corpus_idx.GetCount())
			s = 0;
		for (int t = 0; t < T; t++) {
			tok[w * T + t] = corpus_idx[s + t];
			targ[w * T + t] = corpus_idx[s + t + 1];
		}
	}
	CUDA_CHECK(cuMemcpyHtoD((CUdeviceptr)tok_b, tok.Begin(), (size_t)R * 4));
	CUDA_CHECK(cuMemcpyHtoD((CUdeviceptr)targ_b, targ.Begin(), (size_t)R * 4));
	CUDA_CHECK(cuMemsetD8((CUdeviceptr)loss_b, 0, 8));
	// k_gwte accumulates atomically into the token-embedding gradient
	CUDA_CHECK(cuMemsetD8((CUdeviceptr)g[PM_WTE], 0, (size_t)ParamElems(PM_WTE) * 4));

	last_rows = (int)R;
	float isd = (float)(1.0 / sqrt((double)D));
	float inv_scale = (float)(1.0 / (double)R);
	int Ri = (int)R, Ti = T, Di = D, Fi = F, Vi = V;

	// ---- forward ----
	LaunchK(gpu.f_embed,  Ri * Di, x0, p[PM_WTE], p[PM_WPOS], tok_b, Ri, Ti, Di);
	LaunchK(gpu.f_gemm,   Ri * Di, x0, p[PM_WQ], q,  Ri, Di, Di);
	LaunchK(gpu.f_gemm,   Ri * Di, x0, p[PM_WK], k,  Ri, Di, Di);
	LaunchK(gpu.f_gemm,   Ri * Di, x0, p[PM_WV], v,  Ri, Di, Di);
	LaunchK(gpu.f_attn,   Ri,      att, q, k, Ri, Ti, Di, isd);
	LaunchK(gpu.f_ctx,    Ri * Di, ctx, att, v, Ri, Ti, Di);
	LaunchK(gpu.f_x1,     Ri * Di, x1, x0, ctx, p[PM_WO], Ri, Di);
	LaunchK(gpu.f_ffn1,   Ri * Fi, pre1, h1, x1, p[PM_W1], p[PM_B1], Ri, Di, Fi);
	LaunchK(gpu.f_ffn2,   Ri * Di, x2, x1, h1, p[PM_W2], p[PM_B2], Ri, Di, Fi);
	LaunchK(gpu.f_logits, Ri * Vi, logits, x2, p[PM_WH], Ri, Di, Vi);
	LaunchK(gpu.f_probs_loss, Ri, probs, dlog, logits, targ_b, loss_b, Ri, Vi, inv_scale);

	// ---- backward (every gradient kernel assigns; only k_gwte accumulates) ----
	LaunchK(gpu.f_gradwt, Di * Vi, g[PM_WH], x2, dlog, Ri, Di, Vi);
	LaunchK(gpu.f_dx2,    Ri * Di, dx2, dlog, p[PM_WH], Ri, Di, Vi);
	LaunchK(gpu.f_gb2,    Di,      g[PM_B2], dx2, Ri, Di);
	LaunchK(gpu.f_gradwt, Fi * Di, g[PM_W2], h1, dx2, Ri, Fi, Di);
	LaunchK(gpu.f_dh1,    Ri * Fi, dh1, dx2, p[PM_W2], pre1, Ri, Di, Fi);
	LaunchK(gpu.f_gradwt, Di * Fi, g[PM_W1], x1, dh1, Ri, Di, Fi);
	LaunchK(gpu.f_gb1,    Fi,      g[PM_B1], dh1, Ri, Fi);
	LaunchK(gpu.f_dx1,    Ri * Di, dx1, dx2, dh1, p[PM_W1], Ri, Di, Fi);
	LaunchK(gpu.f_gradwt, Di * Di, g[PM_WO], ctx, dx1, Ri, Di, Di);
	LaunchK(gpu.f_dctx,   Ri * Di, dctx, dx1, p[PM_WO], Ri, Di);
	LaunchK(gpu.f_datt,   Ri * Ti, datt, dctx, v, Ri, Ti, Di);
	LaunchK(gpu.f_dv,     Ri * Di, dv, att, dctx, Ri, Ti, Di);
	LaunchK(gpu.f_ds,     Ri,      ds, att, datt, Ri, Ti);
	LaunchK(gpu.f_dq,     Ri * Di, dq, ds, k, Ri, Ti, Di, isd);
	LaunchK(gpu.f_dk,     Ri * Di, dk, ds, q, Ri, Ti, Di, isd);
	LaunchK(gpu.f_dx0,    Ri * Di, dx0, dq, dk, dv, p[PM_WQ], p[PM_WK], p[PM_WV], dx1, Ri, Di);
	LaunchK(gpu.f_gradwt, Di * Di, g[PM_WQ], x0, dq, Ri, Di, Di);
	LaunchK(gpu.f_gradwt, Di * Di, g[PM_WK], x0, dk, Ri, Di, Di);
	LaunchK(gpu.f_gradwt, Di * Di, g[PM_WV], x0, dv, Ri, Di, Di);
	LaunchK(gpu.f_gwte,   Ri * Di, g[PM_WTE], dx0, tok_b, Ri, Di);
	LaunchK(gpu.f_gwpos,  Ti * Di, g[PM_WPOS], dx0, Ri, Ti, Di);

	// Mean CE over every scored token, read back before Adam touches anything
	double loss_dev = 0.0;
	CUDA_CHECK(cuMemcpyDtoH(&loss_dev, (CUdeviceptr)loss_b, 8));
	double loss = loss_dev / (double)R;

	if (lr > 0.0) {
		step_count++;
		float c1 = (float)(1.0 - pow(0.9, step_count));
		float c2 = (float)(1.0 - pow(0.999, step_count));
		float lr32 = (float)lr, b1f = 0.9f, b2f = 0.999f, eps = 1e-8f;
		for (int i = 0; i < NPAMS; i++) {
			int n = ParamElems(i);
			LaunchK(gpu.f_adam, n, p[i], g[i], m1[i], m2[i], n, lr32, b1f, b2f, c1, c2, eps);
		}
	}
	return loss;
}

void CudaMiniTransformer::ForwardSingleWindow(const Vector<int>& win, Vector<float>& logits_out)
{
	const int T = WIN, D = DIM, F = FFN;
	if (win.GetCount() != T)
		Panic(Format("ForwardSingleWindow expects %d tokens", T));
	const long long R = T;
	float isd = (float)(1.0 / sqrt((double)D));
	int Ri = (int)R, Ti = T, Di = D, Fi = F, Vi = V;

	CUDA_CHECK(cuMemcpyHtoD((CUdeviceptr)tok_b, win.Begin(), (size_t)R * 4));
	last_rows = (int)R;
	LaunchK(gpu.f_embed,  Ri * Di, x0, p[PM_WTE], p[PM_WPOS], tok_b, Ri, Ti, Di);
	LaunchK(gpu.f_gemm,   Ri * Di, x0, p[PM_WQ], q,  Ri, Di, Di);
	LaunchK(gpu.f_gemm,   Ri * Di, x0, p[PM_WK], k,  Ri, Di, Di);
	LaunchK(gpu.f_gemm,   Ri * Di, x0, p[PM_WV], v,  Ri, Di, Di);
	LaunchK(gpu.f_attn,   Ri,      att, q, k, Ri, Ti, Di, isd);
	LaunchK(gpu.f_ctx,    Ri * Di, ctx, att, v, Ri, Ti, Di);
	LaunchK(gpu.f_x1,     Ri * Di, x1, x0, ctx, p[PM_WO], Ri, Di);
	LaunchK(gpu.f_ffn1,   Ri * Fi, pre1, h1, x1, p[PM_W1], p[PM_B1], Ri, Di, Fi);
	LaunchK(gpu.f_ffn2,   Ri * Di, x2, x1, h1, p[PM_W2], p[PM_B2], Ri, Di, Fi);
	LaunchK(gpu.f_logits, Ri * Vi, logits, x2, p[PM_WH], Ri, Di, Vi);

	logits_out.SetCount(T * V);
	CUDA_CHECK(cuMemcpyDtoH(logits_out.Begin(), (CUdeviceptr)logits, (size_t)T * V * 4));
}

void CudaMiniTransformer::DownloadGrad(int i, Vector<float>& out)
{
	long long n = ParamElems(i);
	out.SetCount((int)n);
	CUDA_CHECK(cuMemcpyDtoH(out.Begin(), (CUdeviceptr)g[i], (size_t)n * 4));
}

void CudaMiniTransformer::DownloadLogits(Vector<float>& out)
{
	long long n = (long long)last_rows * V;
	out.SetCount((int)n);
	CUDA_CHECK(cuMemcpyDtoH(out.Begin(), (CUdeviceptr)logits, (size_t)n * 4));
}