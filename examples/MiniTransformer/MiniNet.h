#ifndef _MININET_h_
#define _MININET_h_

#include <Core/Core.h>

using namespace Upp;

// A deliberately tiny, hand-rolled transformer: one causal self-attention
// block + one feed-forward block, manual backpropagation and a small Adam
// updater — no Session/layer machinery, in the spirit of the classic
// single-file ConvNetJS toys. Input is discretized by the toy syllable
// tokenizer below. GUI-independent by design; the console self-test and the
// GUI shell share this exact code.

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

	enum { UP_ADAM, UP_RMSPROP, UP_SGD_MOM, UP_ADAGRAD };
	int updater = UP_ADAM;        // weight-update algorithm (GUI droplist)
	double learning_rate = 0.01;
	double adam_beta1 = 0.9, adam_beta2 = 0.999;   // live-adjustable optimizer knobs
	int step_count = 0;
	double last_loss = 0.0;

	// Intentional degradations for comparative experiments — each disables an
	// essential component in BOTH forward and backward, so the loss curve (and
	// generated text) shows what removing it costs. Defaults keep the original
	// math bit-identical; the GUI's option column flips them at runtime.
	bool abl_causal_mask = true;   // off = queries may attend to future tokens (train-time leak)
	bool abl_residual    = true;   // off = both residual skips removed (x0->x1 and x1->x2)
	bool abl_pos_enc     = true;   // off = no positional embedding (orderless bag of syllables)
	bool abl_relu        = true;   // off = FFN activation replaced by identity (linear collapse)

	// Post-transformer improvements — every one arrived years after the 2017
	// paper, and each guards forward AND backward like the ablations above.
	// All default off so the baseline math stays bit-identical.
	bool imp_gelu         = false; // GELU instead of ReLU in the FFN (BERT/GPT era)
	bool imp_rope         = false; // RoFormer rotary positions replace learned Wpos (2021)
	bool imp_label_smooth = false; // mix uniform mass into the CE targets (regularizer)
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

// Headless verification: trains briefly, requires the loss to collapse and
// the sampler to reproduce recognizable corpus fragments. Returns 0 on pass.
int MiniTransformerSelfTest();

#endif