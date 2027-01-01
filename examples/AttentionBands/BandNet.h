#ifndef _BANDNET_h_
#define _BANDNET_h_

#include <Core/Core.h>

using namespace Upp;

// BandNet: a copy of the MiniTransformer toy core (MiniNet.{h,cpp}) with ONE
// deliberate divergence — sliding-window attention. Every query may attend
// only to the most recent `swa_band` keys on top of the causal mask: the
// Mistral-7B-era trick (Sep 2023) that later became the default in Gemma 3
// and gpt-oss. The context window is raised to WIN=48 (vs 12 in the original)
// so the local-vs-global trade-off is actually visible on screen. Everything
// else (syllable tokenizer, corpus resolution, Adam family, self-test shape)
// is inherited; port upstream MiniNet fixes by hand (RefNet precedent).
// GUI-independent by design; the console self-test and the GUI shell share
// this exact code.

// Training dataset: $ATTENTIONBANDS_CORPUS override, else the relative
// ./corpus.txt (repo-root convention via the bin/run-*.sh runners), else the
// embedded zero-config default
String GetBandNetCorpus();
String GetBandNetCorpusSource();   // which source was actually used

// Toy subword tokenizer: alphabetic runs split into syllable tokens by a
// naive vowel-group heuristic; whitespace runs become single " " tokens;
// digits and other special characters become single-char tokens; letters
// fold to lowercase. Shared by the GUI and the samplers.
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

struct BandNet {
	// constexpr (not plain const): the self-test streams these into Cout(),
	// whose operator<< takes by reference — an ODR-use that a static const
	// int without an out-of-class definition fails at link time.
	static constexpr int DIM = 16;  // embedding / attention width
	static constexpr int FFN = 32;  // feed-forward hidden width
	static constexpr int WIN = 48;  // context window length (raised from the 12
	                                // of MiniNet so a sliding band is visible)

	String corpus;
	Vector<String> vocab;       // token vocabulary (syllables, specials, space)
	Vector<int> corpus_idx;     // corpus tokens as vocabulary indices
	int V = 0;                  // vocabulary size

	enum { UP_ADAM, UP_RMSPROP, UP_SGD_MOM, UP_ADAGRAD };
	int updater = UP_ADAM;        // weight-update algorithm
	double learning_rate = 0.01;
	double adam_beta1 = 0.9, adam_beta2 = 0.999;   // Adam knobs
	int step_count = 0;
	double last_loss = 0.0;

	// THIS example's divergence: sliding-window attention width. 0 = full
	// causal window (bit-identical to the 2017 baseline); N > 0 confines every
	// query to the N most recent keys. Out-of-band attention entries stay
	// exactly zero, so BackwardWindow needs no band-specific code — the
	// ds = att * (...) factor vanishes there automatically (same argument as
	// the causal-mask ablation in MiniNet).
	int swa_band = 0;

	// Inherited ablation/improvement flags — kept at their MiniNet defaults
	// (baseline math intact); the AttentionBands GUI does not expose them.
	bool abl_causal_mask = true;   // off = queries may attend to future tokens (train-time leak)
	bool abl_residual    = true;   // off = both residual skips removed (x0->x1 and x1->x2)
	bool abl_pos_enc     = true;   // off = no positional embedding (orderless bag of syllables)
	bool abl_relu        = true;   // off = FFN activation replaced by identity (linear collapse)
	bool imp_gelu         = false; // GELU instead of ReLU in the FFN
	bool imp_rope         = false; // RoFormer rotary positions replace learned Wpos
	bool imp_label_smooth = false; // mix uniform mass into the CE targets
	bool imp_lr_schedule  = false; // warmup + cosine decay applied on the base lr
	double label_epsilon  = 0.1;   // label-smoothing mixing coefficient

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
	// Trainable-parameter count (weights + biases; gradients and optimizer
	// moments excluded) — the GUI's "model size" nameplate reads this.
	int ParamCount() const;
	double TrainStep(int start);                       // one window, returns its loss
	// Temperature sampling autoregression. If hist_out is given it receives
	// the full token-id history (prompt ids followed by every sampled id),
	// letting a host reconstruct the exact context behind the generated text;
	// if pout is given it receives the post-temperature sampling probability
	// of every picked token (same length as the appended sample), so a host
	// can tint each token by model confidence.
	String Generate(const String& prompt, int count, double temperature,
	                Vector<int>* hist_out = nullptr, Vector<double>* pout = nullptr);
	// Tokenized prompt ids (space-token fallback when nothing maps) — the
	// streaming sampler starts from here instead of repeating the preamble.
	Vector<int> PrepareHistory(const String& prompt);
	// One temperature-sampling step: right-aligns hist in the window, runs a
	// forward, picks a token, appends it to hist, optionally reporting the
	// pick probability. Leaves the full forward cache describing the sampled
	// window, so hosts can snapshot live mid-generation. Generate() is a loop
	// over this — identical RNG consumption order, bit-identical trajectories.
	int SampleStep(Vector<int>& hist, double temperature, double* p_pick = nullptr);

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
	void InitParams();
	void AdamStep();
};

// Headless verification: trains briefly WITH a sliding band active, requires
// the loss to collapse and the sampler to reproduce recognizable corpus
// fragments, and guards the band's degenerate/bit-zero properties. Returns 0
// on pass.
int BandNetSelfTest();

#endif