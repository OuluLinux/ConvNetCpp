// MiniTransformer_Cuda — the MiniTransformer toy on an NVIDIA GPU through
// runtime-compiled kernels (NVRTC + CUDA driver API, no nvcc/.cu toolchain).
//
// Three stages, all headless:
//   1. EQUIVALENCE  fp32 GPU batch training vs the fp64 scalar reference
//      (RefNet): per-parameter analytic gradients, logits and the mean loss
//      must agree within fp32 accumulation tolerance.
//   2. CONVERGENCE  the GPU net alone must train Alice-in-Wonderland text to
//      the same bar as the CPU self-test (loss collapse + vocabulary recall).
//   3. THROUGHPUT   windows/sec microbenchmarks on both paths, reported.
//
// Build (stock builders suffice; the CUDA libraries come from the toolkit):
//   uppbuilder examples/MiniTransformer_Cuda --bazaarcore <path> -v

#include "RefNet.h"
#include "GpuBackend.h"

#include <math.h>
#include <stdio.h>
#include <random>

// Upp's Format() has no float conversions; snprintf keeps exact control and
// the resulting String goes through Cout() so output order stays deterministic.
static String Fix(double v, int nd)
{
	char b[64];
	snprintf(b, sizeof(b), "%.*f", nd, v);
	return String(b);
}

static String Sci(double v)
{
	char b[64];
	snprintf(b, sizeof(b), "%.3e", v);
	return String(b);
}

// Renders the discovered vocabulary so the tokens found in the training
// dataset are directly viewable; the tokenizer only emits printable ASCII
// tokens (control characters and non-ASCII bytes never enter the vocab),
// so no sanitizing is needed here.
static String TokensView(const Vector<String>& vocab)
{
	String s;
	for (int i = 0; i < vocab.GetCount(); i++) {
		if (i)
			s += ' ';
		s += vocab[i];
	}
	return s;
}

static const char* PARAM_NAMES[NPAMS] = {
	"Wte", "Wpos", "Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2", "Wh"
};

// ---------------------------------------------------------------------------
// Stage 1: numerical equivalence against the scalar fp64 reference
// ---------------------------------------------------------------------------

// Symmetric relative error; robust for values near zero via the floor term
static double RelErr(double a, double b)
{
	double num = fabs(a - b);
	double den = fabs(a) + fabs(b) + 1e-9;
	return num / den;
}

static bool RunEquivalence(GpuRuntime& rt)
{
	Cout() << "\n== EQUIVALENCE: GPU fp32 batch vs CPU fp64 scalar ==\n";

	const int B = 32;
	const int T = MiniTransformerNet::WIN;
	MiniTransformerNet ref;
	ref.Build(GetMiniTransformerCorpus());

	// Fixed window sequence so failures reproduce exactly
	std::mt19937 rng(20261229);
	int max_start = ref.corpus_idx.GetCount() - T - 1;
	Vector<int> starts(B);
	for (int w = 0; w < B; w++)
		starts[w] = (int)(rng() % (max_start + 1));

	// CPU: per-window analytic gradients, accumulated then averaged. Grads
	// are zeroed after each read because RefNet zeroes them only in AdamStep.
	Vector<MiniMat> acc(NPAMS);
	for (int i = 0; i < NPAMS; i++)
		acc[i] = MiniMat(ref.P(i).r, ref.P(i).c);
	Vector<double> cpu_loss(B);
	Vector<Vector<double> > cpu_logits(B);
	for (int w = 0; w < B; w++) {
		ref.GradStep(starts[w]);
		cpu_loss[w] = ref.last_loss;
		cpu_logits[w].SetCount(ref.logits.d.GetCount());
		for (int j = 0; j < ref.logits.d.GetCount(); j++)
			cpu_logits[w][j] = ref.logits.d[j];
		for (int i = 0; i < NPAMS; i++) {
			MiniMat& g = ref.G(i);   // non-const: zeroed after accumulation below
			for (int j = 0; j < g.d.GetCount(); j++) {
				acc[i].d[j] += g.d[j];
				g.d[j] = 0.0;
			}
		}
	}

	// GPU: upload the very same weights, score the very same windows, skip
	// Adam (lr = 0) so the analytic gradients survive for inspection
	CudaMiniTransformer gnet(rt);
	gnet.Build(GetMiniTransformerCorpus(), B);
	gnet.UploadFrom(ref);
	double gpu_loss = gnet.TrainBatch(starts, 0.0);

	bool ok = true;

	// Mean loss
	double cpu_mean = 0;
	for (int w = 0; w < B; w++)
		cpu_mean += cpu_loss[w];
	cpu_mean /= B;
	double lerr = RelErr(cpu_mean, gpu_loss);
	Cout() << "mean loss    cpu " << Fix(cpu_mean, 8) << "  gpu " << Fix(gpu_loss, 8)
	       << "  rel " << Sci(lerr) << (lerr < 1e-4 ? "  ok\n" : "  MISMATCH\n");
	if (lerr >= 1e-4)
		ok = false;

	// Logits, window row by row. The symmetric-relative metric amplifies
	// fp32 rounding (~1e-6 absolute) on near-zero logit entries past 1e-3,
	// while genuine kernel mismatches land at rel ~1 — 5e-3 sits safely
	// between the two regimes. Same tolerance as the MiniTransformer_GL
	// variant.
	Vector<float> glogits;
	gnet.DownloadLogits(glogits);
	double worst_logit = 0.0;
	for (int w = 0; w < B; w++)
		for (int j = 0; j < cpu_logits[w].GetCount(); j++) {
			double e = RelErr(cpu_logits[w][j], glogits[w * T * ref.V + j]);
			if (e > worst_logit)
				worst_logit = e;
		}
	Cout() << "logits       worst rel " << Sci(worst_logit)
	       << (worst_logit < 5e-3 ? "  ok\n" : "  MISMATCH\n");
	if (worst_logit >= 5e-3)
		ok = false;

	// Analytic gradients: CPU window-mean vs GPU batch gradient. Entries
	// whose absolute difference falls under the 1e-6 floor are skipped:
	// cancellation-near-zero elements (observed: cpu 4.2e-8 vs gpu 4.2e-8,
	// a 3e-10 absolute gap) otherwise inflate the symmetric-relative metric
	// past any workable threshold, while the floor stays far below the
	// O(1e-2) gradient scale where real kernel bugs live.
	double worst_grad = 0.0;
	for (int i = 0; i < NPAMS; i++) {
		Vector<float> gg;
		gnet.DownloadGrad(i, gg);
		double wi = 0.0;
		int wj = -1;
		for (int j = 0; j < gg.GetCount(); j++) {
			double cpu_v = acc[i].d[j] / B;
			if (fabs(cpu_v - gg[j]) < 1e-6)
				continue;
			double e = RelErr(cpu_v, gg[j]);
			if (e > wi) {
				wi = e;
				wj = j;
			}
		}
		if (wi > worst_grad)
			worst_grad = wi;
		Cout() << "grad " << String(PARAM_NAMES[i]) << "\t worst rel " << Sci(wi)
		       << (wi < 2e-3 ? "  ok\n" : "  MISMATCH\n");
		if (wi >= 2e-3 && wj >= 0) {
			ok = false;
			Cout() << "         worst at j=" << wj << "  cpu " << Sci(acc[i].d[wj] / B)
			       << "  gpu " << Sci(gg[wj]) << "\n";
		}
	}
	Cout() << "EQUIVALENCE " << (ok ? "PASS" : "FAIL") << " (worst grad rel "
	       << Sci(worst_grad) << ")\n";
	return ok;
}

// ---------------------------------------------------------------------------
// Stage 2: GPU-only convergence run + sampler vocabulary check
// ---------------------------------------------------------------------------

static bool RunConvergence(GpuRuntime& rt)
{
	Cout() << "\n== CONVERGENCE: GPU batch training on the toy corpus ==\n";

	const int B = 128;
	const int STEPS = 5000;
	const double LR0 = 0.01;
	const int T = CudaMiniTransformer::WIN;

	CudaMiniTransformer net(rt);
	net.Build(GetMiniTransformerCorpus(), B);
	net.SeedInit(42);
	Cout() << "tokens (" << net.V << "): " << TokensView(net.vocab) << "\n";

	std::mt19937 rng(1234);
	int max_start = net.corpus_idx.GetCount() - T - 1;
	Vector<int> starts(B);
	double first50 = 0, last50 = 0;
	TimeStop ts;
	ts.Reset();
	for (int i = 0; i < STEPS; i++) {
		for (int w = 0; w < B; w++)
			starts[w] = (int)(rng() % (max_start + 1));
		// Same linear-decay schedule that stabilized the CPU self-test
		double loss = net.TrainBatch(starts, LR0 * (1.0 - (double)i / STEPS));
		if (i < 50)
			first50 += loss;
		if (i >= STEPS - 50)
			last50 += loss;
		if (i % 250 == 249)
			Cout() << "step " << (i + 1) << "  loss " << Fix(loss, 4) << "\n";
	}
	double wall = ts.Elapsed() / 1000000.0;
	first50 /= 50;
	last50 /= 50;
	Cout() << "avg(first50)=" << Fix(first50, 4) << "  avg(last50)=" << Fix(last50, 4)
	       << "  wall=" << Fix(wall, 2) << "s  (" << Fix((double)STEPS * B / wall, 0)
	       << " windows/s)\n";

	bool ok_loss = last50 < 1.0 && last50 * 3.0 < first50;
	Cout() << (ok_loss ? "PASS" : "FAIL") << ": training loss collapses ("
	       << Fix(first50, 4) << " -> " << Fix(last50, 4) << ")\n";

	// Temperature sampling with the GPU forward pass, mirroring the CPU
	// Generate(): right-align history, pad leading slots with the oldest token
	std::uniform_real_distribution<double> uni(0.0, 1.0);
	String gen;
	Vector<int> hist;
	String prompt = "alice";
	{
		// Prompt goes through the same tokenizer as the corpus so multi-char
		// syllable tokens map correctly; unknown tokens are dropped.
		Vector<String> ptok;
		Vector<int> pidx;
		TokenizeToyCorpus(prompt, ptok, pidx);
		for (int i = 0; i < ptok.GetCount(); i++) {
			int idx = FindToken(net.vocab, ptok[i]);
			if (idx >= 0)
				hist.Add(idx);
		}
	}
	if (hist.GetCount() == 0) {
		int sp = FindToken(net.vocab, " ");
		hist.Add(sp >= 0 ? sp : 0);
	}
	Vector<int> win(T);
	Vector<float> logits;
	for (int n = 0; n < 120; n++) {
		int h = min(hist.GetCount(), T);
		int base = hist.GetCount() - h;
		for (int t = 0; t < T; t++) {
			int pos = t - (T - h);
			win[t] = pos < 0 ? hist[base] : hist[base + pos];
		}
		net.ForwardSingleWindow(win, logits);
		// Row T-1 is the next-token distribution used for sampling
		const float* row = logits.Begin() + (T - 1) * net.V;
		double mx = -1e300, sum = 0.0;
		for (int j = 0; j < net.V; j++)
			mx = max(mx, (double)row[j]);
		Vector<double> cand(net.V);
		for (int j = 0; j < net.V; j++) {
			cand[j] = exp(((double)row[j] - mx) / 0.7);
			sum += cand[j];
		}
		double r = uni(rng) * sum;
		int pick = net.V - 1;
		for (int j = 0; j < net.V; j++) {
			r -= cand[j];
			if (r <= 0.0) {
				pick = j;
				break;
			}
		}
		hist.Add(pick);
		gen += net.vocab[pick];
	}
	Cout() << "generated: " << gen << "\n";

	// At least one corpus word (alphabetic run of length >= 4, so trailing
	// punctuation never blocks a match) must reappear in the sample
	bool ok_words = false;
	int run_start = -1;
	for (int i = 0; i <= net.corpus.GetCount(); i++) {
		int ch = i < net.corpus.GetCount() ? net.corpus[i] : ' ';
		bool alpha = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
		if (alpha && run_start < 0)
			run_start = i;
		if (!alpha && run_start >= 0) {
			if (i - run_start >= 4 && gen.Find(net.corpus.Mid(run_start, i - run_start)) >= 0) {
				ok_words = true;
				break;
			}
			run_start = -1;
		}
	}
	Cout() << (ok_words ? "PASS" : "FAIL")
	       << ": generation reproduces corpus vocabulary\n";

	bool ok = ok_loss && ok_words;
	Cout() << "CONVERGENCE " << (ok ? "PASSED" : "FAILED") << "\n";
	return ok;
}

// ---------------------------------------------------------------------------
// Stage 3: throughput microbenchmark (informational)
// ---------------------------------------------------------------------------

static void RunThroughput(GpuRuntime& rt)
{
	Cout() << "\n== THROUGHPUT microbenchmark ==\n";
	const int T = MiniTransformerNet::WIN;

	// CPU path: steady-state single-window training steps
	MiniTransformerNet cpu;
	cpu.Build(GetMiniTransformerCorpus());
	std::mt19937 rng(99);
	int max_start = cpu.corpus_idx.GetCount() - T - 1;
	const int CPU_STEPS = 300;
	TimeStop ts;
	ts.Reset();
	for (int i = 0; i < CPU_STEPS; i++)
		cpu.TrainStep((int)(rng() % (max_start + 1)));
	double cpu_wall = ts.Elapsed() / 1000000.0;
	double cpu_wps = CPU_STEPS / cpu_wall;

	// GPU path: same total window count in batches (the TrainBatch loss
	// readback drains the stream, so the timing is honest end-to-end)
	const int B = 128;
	const int GPU_STEPS = 200;
	CudaMiniTransformer gnet(rt);
	gnet.Build(GetMiniTransformerCorpus(), B);
	gnet.SeedInit(7);
	Vector<int> starts(B);
	ts.Reset();
	for (int i = 0; i < GPU_STEPS; i++) {
		for (int w = 0; w < B; w++)
			starts[w] = (int)(rng() % (max_start + 1));
		gnet.TrainBatch(starts, 0.01);
	}
	double gpu_wall = ts.Elapsed() / 1000000.0;
	double gpu_wps = (double)GPU_STEPS * B / gpu_wall;

	Cout() << "cpu  " << Fix(cpu_wall, 2) << "s for " << CPU_STEPS << " windows  ("
	       << Fix(cpu_wps, 0) << " windows/s)\n";
	Cout() << "gpu  " << Fix(gpu_wall, 2) << "s for " << (GPU_STEPS * B)
	       << " windows  (" << Fix(gpu_wps, 0) << " windows/s)  -> "
	       << Fix(gpu_wps / cpu_wps, 0) << "x\n";
}

// ---------------------------------------------------------------------------

CONSOLE_APP_MAIN
{
	// RefNet initializes its weights through U++'s global RNG (time-seeded by
	// default); pinning the seed makes the equivalence margins reproducible
	// run-to-run instead of a lottery over random weight draws. Same seed as
	// the MiniTransformer_GL variant so both compare against identical
	// reference weights.
	SeedRandom(20261230);

	GpuRuntime rt;
	rt.Init();
	Cout() << "GPU: " << rt.device_name << "  sm_" << rt.sm_major << rt.sm_minor
	       << "  SMs=" << rt.sm_count << "  NVRTC compile " << Fix(rt.compile_ms, 3)
	       << "s\n";
	Cout() << "corpus: " << GetMiniTransformerCorpusSource() << "\n";

	bool ok_eq = RunEquivalence(rt);
	bool ok_conv = RunConvergence(rt);
	RunThroughput(rt);

	bool ok = ok_eq && ok_conv;
	Cout() << "\n" << (ok ? "ALL STAGES PASSED\n" : "FAILURES PRESENT\n");
	if (!ok)
		SetExitCode(1);
}