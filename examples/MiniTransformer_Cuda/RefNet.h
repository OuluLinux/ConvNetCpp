#ifndef _REFNET_h_
#define _REFNET_h_

#include <Core/Core.h>

using namespace Upp;

// Verbatim copy of examples/MiniTransformer/MiniNet.{h,cpp} — the scalar fp64
// ground truth for the GPU variant's equivalence check — plus the additions
// marked "equivalence-harness" below: ComputeLossAndCache/GradStep expose the
// fused first half of TrainStep so analytic gradients can be read before Adam
// consumes them, and the MiniTransformerSelfTest entry point is dropped (the
// GPU driver has its own convergence run). Everything else is unchanged.

// Training dataset: $MINITRANSFORMER_CORPUS override, else the relative
// ./corpus.txt (repo-root convention via the bin/run-*.sh runners), else the
// embedded public-domain default
String GetMiniTransformerCorpus();
String GetMiniTransformerCorpusSource();   // which source was actually used

// Toy subword tokenizer: alphabetic runs split into syllable tokens by a
// naive vowel-group heuristic; whitespace runs become single " " tokens;
// digits and other special characters become single-char tokens; letters
// fold to lowercase. Shared by the GUI, the GPU backends and the samplers.
void TokenizeToyCorpus(const String& text, Vector<String>& vocab, Vector<int>& idx);
int FindToken(const Vector<String>& vocab, const String& token);

struct MiniMat {
	int r = 0, c = 0;
	Vector<double> d;

	MiniMat() {}
	// U++ Vector<double>(n) does not zero-fill in this toolchain, so poison
	// values would leak into Adam's squared moments; always clear explicitly.
	MiniMat(int r_, int c_) : r(r_), c(c_), d(r_ * c_) { Zero(); }

	double& operator()(int i, int j) { return d[i * c + j]; }
	double operator()(int i, int j) const { return d[i * c + j]; }

	void Zero() { for (int i = d.GetCount(); i--;) d[i] = 0.0; }
};

struct MiniTransformerNet {
	static const int DIM = 16;  // embedding / attention width
	static const int FFN = 32;  // feed-forward hidden width
	static const int WIN = 12;  // context window length

	String corpus;
	Vector<String> vocab;       // token vocabulary (syllables, specials, space)
	Vector<int> corpus_idx;     // corpus tokens as vocabulary indices
	int V = 0;                  // vocabulary size

	double learning_rate = 0.01;
	int step_count = 0;
	double last_loss = 0.0;

	// Parameters
	MiniMat Wte, Wpos;          // token / positional embeddings, VxD and WINxD
	MiniMat Wq, Wk, Wv, Wo;     // attention projections, DxD
	MiniMat W1, b1, W2, b2;     // feed-forward, DxFFN / D / FFDxD / D
	MiniMat Wh;                 // output head, DxV

	// Gradients (same shapes as the parameters above)
	MiniMat gWte, gWpos, gWq, gWk, gWv, gWo, gW1, gb1, gW2, gb2, gWh;

	// Per-window forward cache
	MiniMat x0, q, k, v, att, ctx, x1, pre1, h1, x2, logits, probs;
	Vector<int> win_tok;        // WIN token indices of the current window

	void Build(const String& text);
	double TrainStep(int start);                       // one window, returns its loss
	// Temperature sampling autoregression. If hist_out is given it receives
	// the full token-id history (prompt ids followed by every sampled id),
	// letting a host reconstruct the exact context behind the generated text.
	String Generate(const String& prompt, int count, double temperature, Vector<int>* hist_out = nullptr);

	// ---- equivalence-harness additions (GPU variants only) ------------------
	// Expose the fused first half of TrainStep: fills win_tok, runs the
	// forward pass and the shifted-target cross-entropy into d_logits_buf so
	// a host can read caches/gradients before Adam consumes them.
	double ComputeLossAndCache(int start);   // returns mean CE of the window
	void GradStep(int start);                // loss + analytic backward, no Adam
	int NParamCount() const { return param_n; }
	MiniMat& P(int i) const { return *params[i]; }         // parameter matrices, 0..10
	MiniMat& G(int i) const { return *grad_params[i]; }    // gradient matrices, same order

	// Inspection hooks for the GUI's live panels: a forward/backward on an
	// explicit window without any parameter update. The caller is responsible
	// for quiescing gradients around it (Adam zeroes them after every step).
	void ForwardWindow(const Vector<int>& tok, MiniMat& out_logits);
	void BackwardWindow(const Vector<int>& tok, const MiniMat& d_logits);

private:
	enum { NPARAMS = 11 };
	MiniMat* params[NPARAMS];
	MiniMat* grad_params[NPARAMS];
	MiniMat mom1[NPARAMS], mom2[NPARAMS];              // Adam moments, parallel to params
	int param_n = 0;
	MiniMat d_logits_buf;                              // harness: normalized dL/dlogits
	void InitParams();
	void AdamStep();
};

#endif