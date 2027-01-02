#ifndef _MOENET_h_
#define _MOENET_h_

#include <Core/Core.h>

using namespace Upp;

// A deliberately tiny, hand-rolled transformer whose feed-forward blocks are
// MIXTURE-OF-EXPERTS layers (Mixtral 8x7B era, Dec 2023 onward): a softmax
// router picks the TOPK experts per token, their outputs combine with the
// renormalized gate probabilities, and a Switch-style load-balancing aux loss
// fights expert collapse. Everything else (causal single-head attention,
// learned positions, Adam family, toy syllable tokenizer) is MiniNet copied
// per the era-demo convention — this file's ONE deliberate divergence from
// MiniTransformer's math is the routed FFN. MiniMat / TokenizeToyCorpus
// carry over unchanged.
//
// Toy simplification vs real MoE systems: every expert is computed densely
// for every token and only the COMBINATION is sparse (Mixtral dispatches to
// a subset at runtime). At 16-dim widths the dense evaluation costs nothing
// measurable and keeps the hand-written backward trivially correct.

// Training dataset: $ROUTERMOE_CORPUS override, else the relative ./corpus.txt
// (repo-root convention via the bin/run-*.sh runners), else the embedded
// public-domain default
String GetRouterMoECorpus();
String GetRouterMoECorpusSource();   // which source was actually used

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

struct MoENet {
	// constexpr, NOT plain static const: the self-test streams these into
	// Cout(), whose operator<< takes by reference — an ODR-use that a
	// definition-less static const fails at link time
	static constexpr int DIM   = 16;  // embedding / attention width
	static constexpr int WIN   = 12;  // context window length
	static constexpr int NEXP  = 8;   // number of FFN experts (Mixtral has 8)
	static constexpr int EFFN  = 32;  // per-expert hidden width
	static constexpr int TOPK  = 2;   // experts combined per token (Mixtral: top-2)

	String corpus;
	Vector<String> vocab;       // token vocabulary (syllables, specials, space)
	Vector<int> corpus_idx;     // corpus tokens as vocabulary indices
	int V = 0;                  // vocabulary size

	enum { UP_ADAM, UP_RMSPROP, UP_SGD_MOM, UP_ADAGRAD };
	int updater = UP_ADAM;        // weight-update algorithm (GUI droplist)
	double learning_rate = 0.01;
	double adam_beta1 = 0.9, adam_beta2 = 0.999;   // live-adjustable optimizer knobs
	int step_count = 0;
	double last_loss = 0.0;      // CE term only (what TrainStep returns)
	double last_aux  = 0.0;      // load-balancing aux term of the last step
	double aux_coeff = 0.01;     // Switch-aux mixing coefficient (live slider)

	// Load-balance telemetry: EMA of per-token routing frequencies over all
	// windows seen (the GUI gauge reads it live; imbalance = max/min share).
	Vector<double> ema_freq;      // NEXP entries, updated each TrainStep
	Vector<int>    last_picks;    // WIN*TOPK picked expert ids, row-major (t*TOPK+slot)
	Vector<double> last_gate;     // WIN*NEXP renormalized gate weights (0 = unused slot)
	Vector<double> last_rprob;    // WIN*NEXP raw router probabilities

	// Parameters. Expert matrices are fixed-length C arrays, NOT Vector<MiniMat>:
	// Upp containers demand relocatable guest types and MiniMat is not one.
	MiniMat Wte, Wpos;          // token / positional embeddings, VxD and WINxD
	MiniMat Wq, Wk, Wv, Wo;     // attention projections, DxD
	MiniMat Wr;                 // router, DxNEXP
	MiniMat Ew1[NEXP], Eb1[NEXP], Ew2[NEXP], Eb2[NEXP];   // expert FFNs, DxEFFN / EFFN / D
	MiniMat Wh;                 // output head, DxV

	// Gradients (same shapes as the parameters above)
	MiniMat gWte, gWpos, gWq, gWk, gWv, gWo, gWr, gWh;
	MiniMat gEw1[NEXP], gEb1[NEXP], gEw2[NEXP], gEb2[NEXP];

	// Per-window forward cache
	MiniMat x0, q, k, v, att, ctx, x1, x2, logits, probs;
	MiniMat Epre1[NEXP], Eh1[NEXP];   // per-expert WINxEFFN pre/relu activations (the
	                                // backward inputs; every expert runs densely)
	MiniMat pre1, h1;           // gate-weighted blend of the picked experts' LAST row
	                            // activations (inspector convenience only)
	Vector<int> win_tok;        // WIN token indices of the current window

	void Build(const String& text);
	// Trainable-parameter count (weights + biases; gradients and optimizer
	// moments excluded) — the GUI's "model size" nameplate reads this. The
	// ACTIVE-per-token count covers only what one token's forward touches
	// (shared params + TOPK experts + router); the badge shows both, the
	// whole MoE story in two numbers.
	int ParamCount() const;
	int ActiveParamCount() const;
	double TrainStep(int start);                       // one window, returns its CE loss
	// Temperature sampling autoregression (identical contract to MiniNet's).
	String Generate(const String& prompt, int count, double temperature,
	                Vector<int>* hist_out = nullptr, Vector<double>* pout = nullptr);
	Vector<int> PrepareHistory(const String& prompt);
	int SampleStep(Vector<int>& hist, double temperature, double* p_pick = nullptr);

	// Inspection hooks for the GUI's live panels.
	void ForwardWindow(const Vector<int>& tok, MiniMat& out_logits);
	void BackwardWindow(const Vector<int>& tok, const MiniMat& d_logits);

private:
	enum { NPARAMS = 8 + NEXP * 4 };   // Wte Wpos Wq Wk Wv Wo Wr Wh + 4 matrices per expert
	MiniMat* params[NPARAMS];
	MiniMat* grad_params[NPARAMS];
	MiniMat mom1[NPARAMS], mom2[NPARAMS];              // Adam moments, parallel to params
	int param_n = 0;
	void InitParams();
	void AdamStep();
};

// Headless verification: trains briefly, requires the loss to collapse, the
// sampler to reproduce recognizable corpus fragments, and the router math to
// hold its invariants (probability sums, distinct top-k, gate normalization).
int RouterMoESelfTest();

#endif