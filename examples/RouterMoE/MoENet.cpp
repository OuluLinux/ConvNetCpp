#include "MoENet.h"

#include <math.h>
#include <stdlib.h>

// RouterMoE core = MiniTransformer's MiniNet copied per the era-demo
// convention, with ONE deliberate divergence: the feed-forward blocks are
// mixture-of-experts layers (routed top-2 combination + Switch-style
// load-balancing aux loss). The inherited ablation/improvement flags were
// deliberately REMOVED here — this demo's single concept is routing, and a
// clean baseline keeps the router telemetry honest.

// OpenMP is opportunistic here: MT_PAR_FOR expands to nothing unless the
// package is compiled with -fopenmp (_OPENMP defined), so default builds stay
// single-threaded and fully portable across MSVC/clang/gcc.
#if defined(_OPENMP)
	#define MT_PAR_FOR _Pragma("omp parallel for schedule(static)")
#else
	#define MT_PAR_FOR
#endif

// ---------------------------------------------------------------------------
// Corpus + tiny linear-algebra helpers
// ---------------------------------------------------------------------------

// Training dataset: the repo-root corpus.txt committed next to this code is
// found by relative path (the bin/run-*.sh runners always execute from the
// repo root); $ROUTERMOE_CORPUS overrides for experiments; the embedded
// zero-config default applies when nothing else exists.
// GetRouterMoECorpusSource() reports which one was actually used, so
// every run is self-describing.
static String g_corpus_source = "embedded default";

static String EmbeddedCorpus() {
	// Opening of Alice in Wonderland (public domain), lowercased; commas, a
	// colon and periods exercise the special-character token path. Must stay
	// byte-identical to corpus.txt.
	return "alice was beginning to get very tired of sitting by her sister on "
	       "the bank, and of having nothing to do: once or twice she had peeped "
	       "into the book her sister was reading, but it had no pictures or "
	       "conversations in it, and what is the use of a book thought alice, "
	       "without pictures or conversations. so she was considering in her "
	       "own mind, as well as she could, for the hot day made her feel very "
	       "sleepy and stupid, whether the pleasure of making a daisy chain "
	       "would be worth the trouble of getting up and picking the daisies, "
	       "when suddenly a white rabbit with pink eyes ran close by her.";
}

String GetRouterMoECorpus() {
	static String cache;
	static bool resolved = false;
	if (resolved)
		return cache;
	resolved = true;

	const char* env = getenv("ROUTERMOE_CORPUS");
	if (env && env[0] && FileExists(env)) {
		g_corpus_source = env;
		cache = LoadFile(env);
		return cache;
	}
	if (FileExists("corpus.txt")) {
		g_corpus_source = "corpus.txt";
		cache = LoadFile("corpus.txt");
		return cache;
	}
	cache = EmbeddedCorpus();
	return cache;
}

String GetRouterMoECorpusSource() {
	GetRouterMoECorpus();   // resolve first so the source matches the corpus
	return g_corpus_source;
}

// ---------------------------------------------------------------------------
// Toy subword tokenizer (shared by the GUI and both GPU backends)
// ---------------------------------------------------------------------------
// Letters form words that split into syllable tokens by a naive vowel-group
// heuristic — a single bridging consonant attaches to the previous syllable,
// 2+ consonants are split down the middle ("rabbit" -> rab+bit). Whitespace
// runs become one " " token so generated fragments render as readable spaced
// text; digits and other printable specials become single-char tokens (the
// default corpus carries none yet, but extended corpora can use them without
// code changes). Uppercase folds to lowercase so prompts match the corpus
// case-insensitively. Non-ASCII and stray control characters are skipped.
// The scheme deliberately has no lookup tables: rough edges for irregular
// English syllabification are an accepted toy trade-off.

static bool IsVowelTok(int ch) {
	return ch == 'a' || ch == 'e' || ch == 'i' || ch == 'o' || ch == 'u' || ch == 'y';
}

int FindToken(const Vector<String>& vocab, const String& token) {
	for (int i = 0; i < vocab.GetCount(); i++)
		if (vocab[i] == token)
			return i;
	return -1;
}

// Split one lowercase alphabetic word into syllable slices.
static void SplitSyllables(const String& w, Vector<String>& out) {
	int n = w.GetCount();
	Vector<int> gs, ge;   // start/end index of each vowel group
	int s = -1;
	for (int i = 0; i < n; i++) {
		if (IsVowelTok(w[i])) {
			if (s < 0) s = i;
		} else if (s >= 0) {
			gs.Add(s); ge.Add(i); s = -1;
		}
	}
	if (s >= 0) { gs.Add(s); ge.Add(n); }
	if (gs.GetCount() == 0) {          // no vowels/y at all: keep whole word
		out.Add(w);
		return;
	}
	int prev_end = 0;                  // leading consonants join the first slice
	for (int g = 1; g < gs.GetCount(); g++) {
		int pe = ge[g - 1], st = gs[g];
		int k = st - pe;               // consonants between the two groups
		int boundary = (k <= 1) ? st : pe + k / 2;
		out.Add(w.Mid(prev_end, boundary - prev_end));
		prev_end = boundary;
	}
	out.Add(w.Mid(prev_end, n - prev_end));
}

void TokenizeToyCorpus(const String& text, Vector<String>& vocab, Vector<int>& idx) {
	vocab.Clear();
	idx.Clear();
	String word;
	int n = text.GetCount();
	for (int i = 0; i < n; i++) {
		int ch = (byte)text[i];
		if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) {
			if (ch >= 'A' && ch <= 'Z') ch += 32;
			word += (char)ch;
			continue;
		}
		if (!word.IsEmpty()) {
			Vector<String> syls;
			SplitSyllables(word, syls);
			for (int j = 0; j < syls.GetCount(); j++) {
				int id = FindToken(vocab, syls[j]);
				if (id < 0) {
					id = vocab.GetCount();
					vocab.Add(syls[j]);
				}
				idx.Add(id);
			}
			word = Null;
		}
		if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
			while (i + 1 < n) {        // collapse whitespace runs to one token
				int c2 = (byte)text[i + 1];
				if (c2 != ' ' && c2 != '\t' && c2 != '\n' && c2 != '\r')
					break;
				i++;
			}
			int id = FindToken(vocab, " ");
			if (id < 0) {
				id = vocab.GetCount();
				vocab.Add(" ");
			}
			idx.Add(id);
		} else if (ch >= 33 && ch <= 126) {
			String t;
			t += (char)ch;             // digit / punctuation token
			int id = FindToken(vocab, t);
			if (id < 0) {
				id = vocab.GetCount();
				vocab.Add(t);
			}
			idx.Add(id);
		}
		// everything else (control chars, non-ASCII bytes): skipped
	}
	if (!word.IsEmpty()) {             // trailing word after last delimiter
		Vector<String> syls;
		SplitSyllables(word, syls);
		for (int j = 0; j < syls.GetCount(); j++) {
			int id = FindToken(vocab, syls[j]);
			if (id < 0) {
				id = vocab.GetCount();
				vocab.Add(syls[j]);
			}
			idx.Add(id);
		}
	}
}

static MiniMat Trans(const MiniMat& m) {
	MiniMat o(m.c, m.r);
	for (int i = 0; i < m.r; i++)
		for (int j = 0; j < m.c; j++)
			o(j, i) = m(i, j);
	return o;
}

// O = A * B   (A: r x c) * (B: c x n) -> O: r x n
static void MM(const MiniMat& A, const MiniMat& B, MiniMat& O) {
	O.Zero();
	MT_PAR_FOR
	for (int i = 0; i < A.r; i++)
		for (int k = 0; k < A.c; k++) {
			double a = A(i, k);
			if (a == 0.0) continue;
			for (int j = 0; j < B.c; j++)
				O(i, j) += a * B(k, j);
		}
}

// gW += X^T * dY   (X: t x m, dY: t x n) -> gW: m x n ; weight-gradient form
static void GradWT(const MiniMat& X, const MiniMat& dY, MiniMat& gW) {
	MT_PAR_FOR
	for (int i = 0; i < X.c; i++)
		for (int j = 0; j < dY.c; j++) {
			double s = 0.0;
			for (int t = 0; t < X.r; t++)
				s += X(t, i) * dY(t, j);
			gW(i, j) += s;
		}
}

// dX = dY * W^T   (dY: t x n, W: m x n) -> dX: t x m
static void MulWT(const MiniMat& dY, const MiniMat& W, MiniMat& dX) {
	dX.Zero();
	MT_PAR_FOR
	for (int i = 0; i < dY.r; i++)
		for (int j = 0; j < W.r; j++) {
			double s = 0.0;
			for (int n = 0; n < dY.c; n++)
				s += dY(i, n) * W(j, n);
			dX(i, j) += s;
		}
}

static void RowSoftmax(const MiniMat& src, int row, MiniMat& dst) {
	double mx = -1e300;
	for (int j = 0; j < src.c; j++)
		mx = max(mx, src(row, j));
	double sum = 0.0;
	for (int j = 0; j < src.c; j++) {
		dst(row, j) = exp(src(row, j) - mx);
		sum += dst(row, j);
	}
	for (int j = 0; j < src.c; j++)
		dst(row, j) /= sum;
}

static double Xavier(double fan_in, double fan_out) {
	return sqrt(6.0 / (fan_in + fan_out));
}

static void RandInit(MiniMat& m, double scale) {
	for (int i = 0; i < m.r; i++)
		for (int j = 0; j < m.c; j++)
			m(i, j) = (Randomf() * 2.0 - 1.0) * scale;
}

// ---------------------------------------------------------------------------
// MoENet
// ---------------------------------------------------------------------------

void MoENet::Build(const String& text) {
	corpus = text;
	TokenizeToyCorpus(text, vocab, corpus_idx);
	V = vocab.GetCount();
	InitParams();
}

void MoENet::InitParams() {
	const int T = WIN;
	Wte  = MiniMat(V, DIM);    RandInit(Wte,  Xavier(V, DIM));
	Wpos = MiniMat(T, DIM);    RandInit(Wpos, Xavier(T, DIM));
	Wq   = MiniMat(DIM, DIM);  RandInit(Wq,   Xavier(DIM, DIM));
	Wk   = MiniMat(DIM, DIM);  RandInit(Wk,   Xavier(DIM, DIM));
	Wv   = MiniMat(DIM, DIM);  RandInit(Wv,   Xavier(DIM, DIM));
	Wo   = MiniMat(DIM, DIM);  RandInit(Wo,   Xavier(DIM, DIM));
	Wr   = MiniMat(DIM, NEXP); RandInit(Wr,   Xavier(DIM, NEXP));
	for (int e = 0; e < NEXP; e++) {
		Ew1[e] = MiniMat(DIM, EFFN);  RandInit(Ew1[e], Xavier(DIM, EFFN));
		Eb1[e] = MiniMat(1, EFFN);    Eb1[e].Zero();
		Ew2[e] = MiniMat(EFFN, DIM);  RandInit(Ew2[e], Xavier(EFFN, DIM));
		Eb2[e] = MiniMat(1, DIM);     Eb2[e].Zero();
		gEw1[e] = MiniMat(DIM, EFFN); gEb1[e] = MiniMat(1, EFFN);
		gEw2[e] = MiniMat(EFFN, DIM); gEb2[e] = MiniMat(1, DIM);
	}
	Wh   = MiniMat(DIM, V);    RandInit(Wh,   Xavier(DIM, V) * 0.3);

	gWte = MiniMat(V, DIM);   gWpos = MiniMat(T, DIM);
	gWq  = MiniMat(DIM, DIM); gWk   = MiniMat(DIM, DIM);
	gWv  = MiniMat(DIM, DIM); gWo   = MiniMat(DIM, DIM);
	gWr  = MiniMat(DIM, NEXP);
	gWh  = MiniMat(DIM, V);

	x0 = MiniMat(T, DIM);   q = MiniMat(T, DIM);    k = MiniMat(T, DIM);
	v = MiniMat(T, DIM);   att = MiniMat(T, T);     ctx = MiniMat(T, DIM);
	x1 = MiniMat(T, DIM);   x2 = MiniMat(T, DIM);   logits = MiniMat(T, V); probs = MiniMat(T, V);
	for (int e = 0; e < NEXP; e++) {
		Epre1[e] = MiniMat(T, EFFN);
		Eh1[e]   = MiniMat(T, EFFN);
	}
	pre1 = MiniMat(1, EFFN); h1 = MiniMat(1, EFFN);   // inspector view of the last row
	win_tok.SetCount(T);
	last_picks.SetCount(T * TOPK);
	last_gate.SetCount(T * NEXP);
	last_rprob.SetCount(T * NEXP);
	ema_freq.SetCount(NEXP);
	for (int e = 0; e < NEXP; e++)
		ema_freq[e] = 1.0 / NEXP;

	param_n = 0;
	params[param_n++] = &Wte;  params[param_n++] = &Wpos; params[param_n++] = &Wq;
	params[param_n++] = &Wk;   params[param_n++] = &Wv;   params[param_n++] = &Wo;
	params[param_n++] = &Wr;
	for (int e = 0; e < NEXP; e++) {
		params[param_n++] = &Ew1[e]; params[param_n++] = &Eb1[e];
		params[param_n++] = &Ew2[e]; params[param_n++] = &Eb2[e];
	}
	params[param_n++] = &Wh;
	ASSERT(param_n == NPARAMS);
	grad_params[0] = &gWte;  grad_params[1] = &gWpos; grad_params[2] = &gWq;
	grad_params[3] = &gWk;   grad_params[4] = &gWv;   grad_params[5] = &gWo;
	grad_params[6] = &gWr;
	int gi = 7;
	for (int e = 0; e < NEXP; e++) {
		grad_params[gi++] = &gEw1[e]; grad_params[gi++] = &gEb1[e];
		grad_params[gi++] = &gEw2[e]; grad_params[gi++] = &gEb2[e];
	}
	grad_params[gi++] = &gWh;
	for (int i = 0; i < param_n; i++) {
		mom1[i] = MiniMat(params[i]->r, params[i]->c);
		mom2[i] = MiniMat(params[i]->r, params[i]->c);
	}
	step_count = 0;
}

void MoENet::ForwardWindow(const Vector<int>& tok, MiniMat& out_logits) {
	const int T = WIN;
	const double inv_sqrt_d = 1.0 / sqrt((double)DIM);

	// Record the processed context: every consumer of the forward caches
	// (stage stats, GUI inspectors) assumes win_tok describes the SAME window.
	// TrainStep used to be the only writer, so an untrained instance showed
	// unset poison ids ("?" labels) in the pipeline inspector.
	for (int t = 0; t < T && t < tok.GetCount(); t++)
		win_tok[t] = tok[t];

	// Token + positional embeddings (learned table — the 2017 baseline's)
	for (int t = 0; t < T; t++)
		for (int e = 0; e < DIM; e++)
			x0(t, e) = Wte(tok[t], e) + Wpos(t, e);

	MM(x0, Wq, q);
	MM(x0, Wk, k);
	MM(x0, Wv, v);

	// Causal scaled dot-product attention (scores stored in att, then softmaxed)
	att.Zero();
	MT_PAR_FOR
	for (int t = 0; t < T; t++) {
		int umax = t;
		double mx = -1e300;
		for (int u = 0; u <= umax; u++) {
			double s = 0.0;
			for (int a = 0; a < DIM; a++)
				s += q(t, a) * k(u, a);
			att(t, u) = s * inv_sqrt_d;
			mx = max(mx, att(t, u));
		}
		double sum = 0.0;
		for (int u = 0; u <= umax; u++) {
			att(t, u) = exp(att(t, u) - mx);
			sum += att(t, u);
		}
		for (int u = 0; u <= umax; u++)
			att(t, u) /= sum;
	}

	MM(att, v, ctx);

	// Residual: x1 = x0 + ctx * Wo
	{
		MiniMat proj(T, DIM);
		MM(ctx, Wo, proj);
		for (int t = 0; t < T; t++)
			for (int e = 0; e < DIM; e++)
				x1(t, e) = x0(t, e) + proj(t, e);
	}

	// --- Mixture-of-experts feed-forward -------------------------------------
	// Softmax router -> TOPK distinct experts per token -> the picked experts'
	// outputs combine with renormalized gate probabilities. Toy simplification:
	// EVERY expert is evaluated densely on every token and only the combination
	// is sparse, so no dispatch machinery is needed at these widths.

	// Router probabilities over all NEXP experts
	MT_PAR_FOR
	for (int t = 0; t < T; t++) {
		double mx = -1e300;
		for (int e = 0; e < NEXP; e++) {
			double s = 0.0;
			for (int a = 0; a < DIM; a++)
				s += x1(t, a) * Wr(a, e);
			last_rprob[t * NEXP + e] = s;
			mx = max(mx, s);
		}
		double sum = 0.0;
		for (int e = 0; e < NEXP; e++) {
			last_rprob[t * NEXP + e] = exp(last_rprob[t * NEXP + e] - mx);
			sum += last_rprob[t * NEXP + e];
		}
		for (int e = 0; e < NEXP; e++)
			last_rprob[t * NEXP + e] /= sum;
	}

	// Top-K selection + gate renormalization + load statistics for the aux loss
	Vector<double> freq(NEXP), pmean(NEXP);   // no zero-fill in this toolchain
	for (int e = 0; e < NEXP; e++) {
		freq[e] = 0.0;
		pmean[e] = 0.0;
	}
	int picks[TOPK];
	for (int t = 0; t < T; t++) {
		for (int slot = 0; slot < TOPK; slot++) {
			int best = -1;
			double bv = -1.0;
			for (int e = 0; e < NEXP; e++) {           // argmax among already-unpicked
				bool used = false;
				for (int s2 = 0; s2 < slot; s2++)
					if (picks[s2] == e)
						used = true;
				double p = last_rprob[t * NEXP + e];
				if (!used && p > bv) {
					bv = p;
					best = e;
				}
			}
			picks[slot] = best;
		}
		double zsum = 0.0;
		for (int s2 = 0; s2 < TOPK; s2++)
			zsum += last_rprob[t * NEXP + picks[s2]];
		for (int e = 0; e < NEXP; e++) {
			last_gate[t * NEXP + e] = 0.0;
			pmean[e] += last_rprob[t * NEXP + e];
		}
		for (int s2 = 0; s2 < TOPK; s2++) {
			int e = picks[s2];
			last_picks[t * TOPK + s2] = e;
			last_gate[t * NEXP + e] = last_rprob[t * NEXP + e] / zsum;
			freq[e] += 1.0;
		}
	}
	// Switch-style balance term: NEXP * sum_e (dispatch fraction * mean probability).
	// Perfectly uniform routing minimizes it at exactly 1.0; an expert that captures
	// every pick and one that never gets routed push it far above that.
	double aux = 0.0;
	for (int e = 0; e < NEXP; e++) {
		freq[e]  /= (double)(T * TOPK);
		pmean[e] /= (double)T;
		aux += freq[e] * pmean[e];
	}
	last_aux = aux * NEXP;

	// Dense expert evaluation: hidden = relu(x1 * Ew1[e] + Eb1[e])
	MT_PAR_FOR
	for (int e = 0; e < NEXP; e++)
		for (int t = 0; t < T; t++)
			for (int f = 0; f < EFFN; f++) {
				double s = Eb1[e](0, f);
				for (int a = 0; a < DIM; a++)
					s += x1(t, a) * Ew1[e](a, f);
				Epre1[e](t, f) = s;
				Eh1[e](t, f) = max(0.0, s);
			}

	// Blended output: x2 = x1 + sum_slots gate_s * out_pick(t)
	for (int t = 0; t < T; t++)
		for (int a = 0; a < DIM; a++)
			x2(t, a) = x1(t, a);
	MT_PAR_FOR
	for (int t = 0; t < T; t++)
		for (int s2 = 0; s2 < TOPK; s2++) {
			int e = last_picks[t * TOPK + s2];
			double g = last_gate[t * NEXP + e];
			for (int a = 0; a < DIM; a++) {
				double o = Eb2[e](0, a);
				for (int f = 0; f < EFFN; f++)
					o += Eh1[e](t, f) * Ew2[e](f, a);
				x2(t, a) += g * o;
			}
		}

	// Inspector convenience: gate-weighted blend of the LAST row's hidden states
	pre1.Zero();
	h1.Zero();
	for (int s2 = 0; s2 < TOPK; s2++) {
		int e = last_picks[(T - 1) * TOPK + s2];
		double g = last_gate[(T - 1) * NEXP + e];
		for (int f = 0; f < EFFN; f++)
			h1(0, f) += g * Eh1[e](T - 1, f);
	}

	MM(x2, Wh, out_logits);
}

void MoENet::BackwardWindow(const Vector<int>& tok, const MiniMat& d_logits) {
	const int T = WIN;
	const int D = DIM;
	const double inv_sqrt_d = 1.0 / sqrt((double)D);

	// Output head: logits = x2 * Wh
	GradWT(x2, d_logits, gWh);
	MiniMat dx2(T, D);
	MulWT(d_logits, Wh, dx2);

	// --- MoE branch backward --------------------------------------------------
	// The residual path passes dx2 straight through: dx1 starts as a copy of dx2.
	MiniMat dx1(T, D);
	for (int t = 0; t < T; t++)
		for (int a = 0; a < D; a++)
			dx1(t, a) = dx2(t, a);

	// Per-expert parameter gradients. Expert e receives gate-weighted incoming
	// gradient w(t,e)*dx2(t,:) at every token that picked it (w = 0 elsewhere),
	// then runs the ordinary ReLU-FFN backward against the dense cache.
	MT_PAR_FOR
	for (int e = 0; e < NEXP; e++) {
		MiniMat dout(T, D);
		for (int t = 0; t < T; t++) {
			double w = last_gate[t * NEXP + e];
			if (w == 0.0) continue;
			for (int a = 0; a < D; a++)
				dout(t, a) = w * dx2(t, a);
		}
		for (int a = 0; a < D; a++) {
			double s = 0.0;
			for (int t = 0; t < T; t++)
				s += dout(t, a);
			gEb2[e](0, a) += s;
		}
		GradWT(Eh1[e], dout, gEw2[e]);
		MiniMat dh1e(T, EFFN);
		MulWT(dout, Ew2[e], dh1e);
		for (int t = 0; t < T; t++)
			for (int f = 0; f < EFFN; f++)
				if (Epre1[e](t, f) <= 0.0)
					dh1e(t, f) = 0.0;
		for (int f = 0; f < EFFN; f++) {
			double s = 0.0;
			for (int t = 0; t < T; t++)
				s += dh1e(t, f);
			gEb1[e](0, f) += s;
		}
		GradWT(x1, dh1e, gEw1[e]);
	}

	// Router gradients. Two contributors flow into the gate probabilities:
	//  1. expert quality: dL/dg_s = w_s * <dx2(t), out_e(t)> for each slot
	//     (recomputed here from the dense caches);
	//  2. the load-balance aux loss, whose dispatch-frequency factor is treated
	//     as constant (Switch convention) so its gradient is the closed-form
	//     NEXP * coeff * freq_j / T per raw probability.
	// Through the top-K renormalization g_s = p_s/Z: dL/dp_j = c_j/Z - S/Z^2
	// with S = sum_s c_s p_s; non-selected experts get zero. Softmax then maps
	// dL/dp back onto the router logits.
	Vector<double> freq_now(NEXP);
	for (int e = 0; e < NEXP; e++)
		freq_now[e] = 0.0;
	for (int t = 0; t < T; t++)
		for (int s2 = 0; s2 < TOPK; s2++)
			freq_now[last_picks[t * TOPK + s2]] += 1.0;
	for (int e = 0; e < NEXP; e++)
		freq_now[e] /= (double)(T * TOPK);

	MiniMat drout(T, NEXP);   // dL/d(router logits)
	MiniMat dp(T, NEXP);      // dL/d(raw router probability)
	dp.Zero();
	for (int t = 0; t < T; t++) {
		double zsum = 0.0;
		for (int s2 = 0; s2 < TOPK; s2++)
			zsum += last_rprob[t * NEXP + last_picks[t * TOPK + s2]];
		double cvals[TOPK];
		double S = 0.0;
		for (int s2 = 0; s2 < TOPK; s2++) {
			int e = last_picks[t * TOPK + s2];
			double u = 0.0;    // <dx2(t), out_e(t)>
			for (int a = 0; a < D; a++) {
				double o = Eb2[e](0, a);
				for (int f = 0; f < EFFN; f++)
					o += Eh1[e](t, f) * Ew2[e](f, a);
				u += dx2(t, a) * o;
			}
			cvals[s2] = last_gate[t * NEXP + e] * u;
			S += cvals[s2] * last_rprob[t * NEXP + e];
		}
		for (int s2 = 0; s2 < TOPK; s2++) {
			int e = last_picks[t * TOPK + s2];
			dp(t, e) += cvals[s2] / zsum - S / (zsum * zsum);
		}
		// aux-loss contribution (freq detached; coeff is live-adjustable)
		for (int e = 0; e < NEXP; e++)
			dp(t, e) += aux_coeff * NEXP * freq_now[e] / (double)T;
	}
	for (int t = 0; t < T; t++) {
		double dot = 0.0;
		for (int e = 0; e < NEXP; e++)
			dot += last_rprob[t * NEXP + e] * dp(t, e);
		for (int e = 0; e < NEXP; e++)
			drout(t, e) = last_rprob[t * NEXP + e] * (dp(t, e) - dot);
	}
	GradWT(x1, drout, gWr);

	// Attention output projection: x1 += ctx * Wo
	GradWT(ctx, dx1, gWo);
	MiniMat dctx(T, D);
	MulWT(dx1, Wo, dctx);

	// Context: ctx = att * v
	MiniMat datt(T, T);
	MM(dctx, Trans(v), datt);          // datt = dctx * v^T
	MiniMat dv(T, D);
	MM(Trans(att), dctx, dv);          // dv   = att^T * dctx

	// Softmax-row gradient at every query position
	MiniMat ds(T, T);
	ds.Zero();
	for (int t = 0; t < T; t++) {
		double dot = 0.0;
		for (int u = 0; u <= t; u++)
			dot += att(t, u) * datt(t, u);
		for (int u = 0; u <= t; u++)
			ds(t, u) = att(t, u) * (datt(t, u) - dot);
	}

	// Scores: s = q * k^T / sqrt(D)
	MiniMat dq(T, D), dk(T, D);
	MM(ds, k, dq);
	MM(Trans(ds), q, dk);
	for (int t = 0; t < T; t++)
		for (int a = 0; a < D; a++) {
			dq(t, a) *= inv_sqrt_d;
			dk(t, a) *= inv_sqrt_d;
		}

	// Projection gradients flowing back into the embeddings
	MiniMat dx0(T, D);
	MulWT(dq, Wq, dx0);
	MiniMat tmp(T, D);
	MulWT(dk, Wk, tmp);
	for (int t = 0; t < T; t++)
		for (int a = 0; a < D; a++)
			dx0(t, a) += tmp(t, a);
	MulWT(dv, Wv, tmp);
	for (int t = 0; t < T; t++)
		for (int a = 0; a < D; a++)
			dx0(t, a) += tmp(t, a);
	// Residual skip: x1 = x0 + proj, so dx1 also flows straight into x0
	for (int t = 0; t < T; t++)
		for (int a = 0; a < D; a++)
			dx0(t, a) += dx1(t, a);

	// q/k/v projections take x0 as their input, so the weight gradients are
	// x0^T * dq/dk/dv (not q^T/k^T/v^T times the output gradients)
	GradWT(x0, dq, gWq);
	GradWT(x0, dk, gWk);
	GradWT(x0, dv, gWv);
	// Left sequential on purpose: a repeated token inside one window would
	// make two iterations race for the same gWte row.
	for (int t = 0; t < T; t++)
		for (int e = 0; e < D; e++) {
			gWte(tok[t], e) += dx0(t, e);
			gWpos(t, e) += dx0(t, e);
		}
}

// Weight update for the selected algorithm. All four consume the same
// gradient buffer and zero it afterwards; adam_beta1 doubles as RMSProp's
// decay and SGD's momentum, adam_beta2 is Adam-only, so the GUI droplist
// plus the two sliders cover every branch without per-algorithm widgets.
void MoENet::AdamStep() {
	step_count++;
	const double lr_eff = learning_rate;
	const double beta1 = adam_beta1, beta2 = adam_beta2, eps = 1e-8;
	const bool bias_corr = updater == UP_ADAM;
	double c1 = bias_corr ? 1.0 - pow(beta1, step_count) : 1.0;
	double c2 = bias_corr ? 1.0 - pow(beta2, step_count) : 1.0;
	for (int i = 0; i < param_n; i++) {
		MiniMat& p  = *params[i];
		MiniMat& g  = *grad_params[i];
		MiniMat& m  = mom1[i];
		MiniMat& vv = mom2[i];
		for (int j = 0; j < p.d.GetCount(); j++) {
			switch (updater) {
			case UP_RMSPROP:
				vv.d[j] = beta1 * vv.d[j] + (1.0 - beta1) * g.d[j] * g.d[j];
				p.d[j] -= lr_eff * g.d[j] / (sqrt(vv.d[j]) + eps);
				break;
			case UP_SGD_MOM:
				m.d[j] = beta1 * m.d[j] + g.d[j];
				p.d[j] -= lr_eff * m.d[j];
				break;
			case UP_ADAGRAD:
				vv.d[j] += g.d[j] * g.d[j];
				p.d[j] -= lr_eff * g.d[j] / (sqrt(vv.d[j]) + eps);
				break;
			default:   // UP_ADAM
				m.d[j]  = beta1 * m.d[j]  + (1.0 - beta1) * g.d[j];
				vv.d[j] = beta2 * vv.d[j] + (1.0 - beta2) * g.d[j] * g.d[j];
				p.d[j] -= lr_eff * (m.d[j] / c1) / (sqrt(vv.d[j] / c2) + eps);
				break;
			}
			g.d[j] = 0.0;
		}
	}
}

int MoENet::ParamCount() const {
	int n = 0;
	for (int i = 0; i < param_n; i++)
		n += params[i]->r * params[i]->c;
	return n;
}

// What one token's forward actually touches: everything except the experts it
// did not pick. The badge shows this beside ParamCount — the total-vs-active
// ratio is the whole MoE pitch in two numbers ("47B total / 13B active").
int MoENet::ActiveParamCount() const {
	int expert = DIM * EFFN + EFFN + EFFN * DIM + DIM;   // Ew1 + Eb1 + Ew2 + Eb2
	return ParamCount() - (NEXP - TOPK) * expert;
}

double MoENet::TrainStep(int start) {
	const int T = WIN;
	// Every window row must predict a next token, so the window plus its
	// trailing target slot has to fit inside the corpus
	if (start < 0 || start + T >= corpus_idx.GetCount())
		start = 0;
	for (int t = 0; t < T; t++)
		win_tok[t] = corpus_idx[start + t];

	ForwardWindow(win_tok, logits);

	// Cross-entropy of the next token at every position (nanoGPT-style
	// shifted targets), so the last row is trained for sampling too
	double loss = 0.0;
	MiniMat d_logits(T, V);
#ifdef _OPENMP
	// loss is accumulated across rows, so it needs an explicit reduction
	#pragma omp parallel for schedule(static) reduction(+:loss)
#endif
	for (int t = 0; t < T; t++) {
		int target = corpus_idx[start + t + 1];
		RowSoftmax(logits, t, probs);
		for (int j = 0; j < V; j++)
			d_logits(t, j) = probs(t, j);
		d_logits(t, target) -= 1.0;
		loss += -log(max(probs(t, target), 1e-12));
	}
	for (int t = 0; t < T; t++)
		for (int j = 0; j < V; j++)
			d_logits(t, j) /= T;

	last_loss = loss / T;
	BackwardWindow(win_tok, d_logits);

	// Load-balance telemetry: EMA of this window's dispatch shares. The GUI's
	// balance gauge reads ema_freq live; imbalance = max share / min share.
	Vector<double> wfreq(NEXP);
	for (int e = 0; e < NEXP; e++)
		wfreq[e] = 0.0;
	for (int t = 0; t < T; t++)
		for (int s2 = 0; s2 < TOPK; s2++)
			wfreq[last_picks[t * TOPK + s2]] += 1.0 / ((double)(T * TOPK));
	for (int e = 0; e < NEXP; e++)
		ema_freq[e] = 0.99 * ema_freq[e] + 0.01 * wfreq[e];

	AdamStep();
	return last_loss;
}

Vector<int> MoENet::PrepareHistory(const String& prompt) {
	Vector<int> hist;
	// The prompt goes through the same tokenizer as the corpus so
	// multi-char syllable tokens map correctly; unknown tokens are
	// dropped, and an empty history falls back to the space token.
	Vector<String> ptok;
	Vector<int> pidx;
	TokenizeToyCorpus(prompt, ptok, pidx);
	for (int i = 0; i < ptok.GetCount(); i++) {
		int id = FindToken(vocab, ptok[i]);
		if (id >= 0)
			hist.Add(id);
	}
	if (hist.GetCount() == 0) {
		int sp = FindToken(vocab, " ");
		hist.Add(sp >= 0 ? sp : 0);
	}
	return hist;
}

int MoENet::SampleStep(Vector<int>& hist, double temperature, double* p_pick) {
	const int T = WIN;
	int h = min(hist.GetCount(), T);
	Vector<int> win(T);
	// Right-align the recent history in the window; leading padded slots
	// repeat the oldest available token so positional rows stay in range.
	int base = hist.GetCount() - h;
	for (int t = 0; t < T; t++) {
		int pos = t - (T - h);
		win[t] = pos < 0 ? hist[base] : hist[base + pos];
	}

	ForwardWindow(win, logits);
	RowSoftmax(logits, T - 1, probs);

	// Temperature sampling over the vocabulary
	double mx = -1e300;
	for (int j = 0; j < V; j++)
		mx = max(mx, logits(T - 1, j));
	double sum = 0.0;
	Vector<double> cand(V);
	for (int j = 0; j < V; j++) {
		cand[j] = exp((logits(T - 1, j) - mx) / max(temperature, 1e-6));
		sum += cand[j];
	}
	double r = Randomf() * sum;
	int pick = V - 1;
	for (int j = 0; j < V; j++) {
		r -= cand[j];
		if (r <= 0.0) { pick = j; break; }
	}
	hist.Add(pick);
	if (p_pick)
		*p_pick = sum > 0.0 ? cand[pick] / sum : 0.0;
	return pick;
}

String MoENet::Generate(const String& prompt, int count, double temperature, Vector<int>* hist_out, Vector<double>* pout) {
	Vector<int> hist = PrepareHistory(prompt);
	String out;
	for (int n = 0; n < count; n++) {
		double pp;
		int pick = SampleStep(hist, temperature, &pp);
		out += vocab[pick];
		if (pout)
			pout->Add(pp);
	}
	if (hist_out) {
		// Vector is move-only in this toolchain (copy assignment deleted)
		hist_out->SetCount(hist.GetCount());
		for (int i = 0; i < hist.GetCount(); i++)
			(*hist_out)[i] = hist[i];
	}
	return out;
}

// ---------------------------------------------------------------------------
// Headless self-test (shared by the console checker and the GUI binary's
// ROUTERMOE_SELFTEST mode)
// ---------------------------------------------------------------------------

int RouterMoESelfTest() {
	MoENet net;
	net.Build(GetRouterMoECorpus());
	Cout() << "vocab=" << net.V << " tokens"
	       << "  corpus=" << net.corpus_idx.GetCount() << " tokens\n";

	// ForwardWindow must record the window it processed into win_tok — every
	// cache consumer (stage stats, GUI inspectors) assumes they describe the
	// same context. Regression guard for the unset-poison "?"-label bug.
	{
		Vector<int> w(MoENet::WIN);
		for (int t = 0; t < w.GetCount(); t++)
			w[t] = t % net.V;
		MiniMat lg(MoENet::WIN, net.V);
		net.ForwardWindow(w, lg);
		for (int t = 0; t < w.GetCount(); t++)
			if (net.win_tok[t] != w[t]) {
				Cout() << "SELFTEST FAIL: win_tok[" << t << "]=" << net.win_tok[t]
				       << " expected " << w[t] << "\n";
				return 1;
			}
	}

	// Router math must hold its invariants on any window: per-row probabilities
	// sum to 1, top-k picks are distinct valid expert ids, and the renormalized
	// gate weights of the picked experts sum to exactly 1.
	{
		Vector<int> w(MoENet::WIN);
		for (int t = 0; t < w.GetCount(); t++)
			w[t] = Random(net.V);
		MiniMat lg(MoENet::WIN, net.V);
		net.ForwardWindow(w, lg);
		for (int t = 0; t < MoENet::WIN; t++) {
			double psum = 0.0;
			for (int e = 0; e < MoENet::NEXP; e++)
				psum += net.last_rprob[t * MoENet::NEXP + e];
			if (fabs(psum - 1.0) > 1e-9) {
				Cout() << "SELFTEST FAIL: row " << t << " router probs sum "
				       << psum << "\n";
				return 1;
			}
			bool seen[MoENet::NEXP] = {};
			double gsum = 0.0;
			for (int s2 = 0; s2 < MoENet::TOPK; s2++) {
				int e = net.last_picks[t * MoENet::TOPK + s2];
				if (e < 0 || e >= MoENet::NEXP || seen[e]) {
					Cout() << "SELFTEST FAIL: row " << t << " slot " << s2
					       << " pick invalid or duplicated (" << e << ")\n";
					return 1;
				}
				seen[e] = true;
				gsum += net.last_gate[t * MoENet::NEXP + e];
			}
			if (fabs(gsum - 1.0) > 1e-9) {
				Cout() << "SELFTEST FAIL: row " << t << " gate weights sum "
				       << gsum << "\n";
				return 1;
			}
		}
		Cout() << "PASS: router invariants (probs sum 1, distinct top-"
		       << MoENet::TOPK << ", gates sum 1) on probe window\n";
	}

	const int STEPS = 20000;
	const double LR0 = 0.01;
	double first50 = 0, last50 = 0;
	TimeStop ts;
	for (int i = 0; i < STEPS; i++) {
		// Linear decay keeps the late-training loss stable instead of
		// oscillating around a too-high constant step size
		net.learning_rate = LR0 * (1.0 - (double)i / STEPS);
		int max_start = max(0, net.corpus_idx.GetCount() - MoENet::WIN - 1);
		double l = net.TrainStep((int)Random(max_start + 1));
		if (i < 50)
			first50 += l;
		if (i >= STEPS - 50)
			last50 += l;
		if (i % 2000 == 999)
			Cout() << "step " << (i + 1) << "  loss " << l << "\n";
	}
	first50 /= 50;
	last50 /= 50;
	Cout() << "avg(first50)=" << first50 << "  avg(last50)=" << last50
	       << "  wall=" << ts.Elapsed() / 1000000.0 << "s\n";

	bool ok_loss = last50 < 1.0 && last50 * 3.0 < first50;
	Cout() << (ok_loss ? "PASS" : "FAIL") << ": training loss collapses ("
	       << first50 << " -> " << last50 << ")\n";

	// Load-balance report: the aux term keeps every expert dispatched, so the
	// EMA shares should stay in a healthy band well short of collapse.
	double fmax = 0.0, fmin = 1e300;
	for (int e = 0; e < MoENet::NEXP; e++) {
		fmax = max(fmax, net.ema_freq[e]);
		fmin = min(fmin, net.ema_freq[e]);
	}
	Cout() << "router load balance: max share " << fmax << "  min share " << fmin
	       << "  imbalance " << fmax / max(fmin, 1e-12) << "\n";
	bool ok_balance = fmin > 0.0 && fmax / fmin < 8.0;
	Cout() << (ok_balance ? "PASS" : "FAIL") << ": no expert collapse\n";

	String gen = net.Generate("alice", 120, 0.7);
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
	Cout() << (ok_words ? "PASS" : "FAIL") << ": generation reproduces corpus vocabulary\n";

	if (ok_loss && ok_words && ok_balance) {
		Cout() << "SELFTEST PASSED\n";
		return 0;
	}
	Cout() << "SELFTEST FAILED\n";
	return 1;
}