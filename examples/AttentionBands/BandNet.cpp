#include "BandNet.h"

#include <math.h>
#include <stdlib.h>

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
// repo root); $ATTENTIONBANDS_CORPUS overrides for experiments; the embedded
// zero-config default applies when nothing else exists.
// GetBandNetCorpusSource() reports which one was actually used, so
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

String GetBandNetCorpus() {
	static String cache;
	static bool resolved = false;
	if (resolved)
		return cache;
	resolved = true;

	const char* env = getenv("ATTENTIONBANDS_CORPUS");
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

String GetBandNetCorpusSource() {
	GetBandNetCorpus();   // resolve first so the source matches the corpus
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

// Exact GELU and its derivative (BERT/GPT-era smooth activation)
static double GELU(double x) {
	return 0.5 * x * (1.0 + erf(x * 0.70710678118654752));
}
static double DGELU(double x) {
	double phi = 0.5 * (1.0 + erf(x * 0.70710678118654752));
	return phi + x * exp(-0.5 * x * x) * 0.39894228040143268;
}

// RoFormer rotary positions: rotate every 2-dim subspace of each row by an
// angle proportional to its position, so dot-product scores gain explicit
// relative-offset structure. inverse=true undoes the rotation (backward).
static void RopeRotate(MiniMat& m, int T_, int D, bool inverse) {
	for (int t = 0; t < T_; t++) {
		for (int i = 0; i + 1 < D; i += 2) {
			double theta = t * pow(1.0 / 10000.0, (double)i / D);
			double c = cos(theta), s = inverse ? -sin(theta) : sin(theta);
			double x = m(t, i), y = m(t, i + 1);
			m(t, i)     = x * c - y * s;
			m(t, i + 1) = x * s + y * c;
		}
	}
}

static void RandInit(MiniMat& m, double scale) {
	for (int i = 0; i < m.r; i++)
		for (int j = 0; j < m.c; j++)
			m(i, j) = (Randomf() * 2.0 - 1.0) * scale;
}

// ---------------------------------------------------------------------------
// BandNet
// ---------------------------------------------------------------------------

void BandNet::Build(const String& text) {
	corpus = text;
	TokenizeToyCorpus(text, vocab, corpus_idx);
	V = vocab.GetCount();
	InitParams();
}

void BandNet::InitParams() {
	const int T = WIN;
	Wte  = MiniMat(V, DIM);    RandInit(Wte,  Xavier(V, DIM));
	Wpos = MiniMat(T, DIM);    RandInit(Wpos, Xavier(T, DIM));
	Wq   = MiniMat(DIM, DIM);  RandInit(Wq,   Xavier(DIM, DIM));
	Wk   = MiniMat(DIM, DIM);  RandInit(Wk,   Xavier(DIM, DIM));
	Wv   = MiniMat(DIM, DIM);  RandInit(Wv,   Xavier(DIM, DIM));
	Wo   = MiniMat(DIM, DIM);  RandInit(Wo,   Xavier(DIM, DIM));
	W1   = MiniMat(DIM, FFN);  RandInit(W1,   Xavier(DIM, FFN));
	b1   = MiniMat(1, FFN);    b1.Zero();
	W2   = MiniMat(FFN, DIM);  RandInit(W2,   Xavier(FFN, DIM));
	b2   = MiniMat(1, DIM);    b2.Zero();
	Wh   = MiniMat(DIM, V);    RandInit(Wh,   Xavier(DIM, V) * 0.3);

	gWte = MiniMat(V, DIM);   gWpos = MiniMat(T, DIM);
	gWq  = MiniMat(DIM, DIM); gWk   = MiniMat(DIM, DIM);
	gWv  = MiniMat(DIM, DIM); gWo   = MiniMat(DIM, DIM);
	gW1  = MiniMat(DIM, FFN); gb1   = MiniMat(1, FFN);
	gW2  = MiniMat(FFN, DIM); gb2   = MiniMat(1, DIM);
	gWh  = MiniMat(DIM, V);

	x0 = MiniMat(T, DIM);   q = MiniMat(T, DIM);    k = MiniMat(T, DIM);
	v = MiniMat(T, DIM);   att = MiniMat(T, T);     ctx = MiniMat(T, DIM);
	x1 = MiniMat(T, DIM);   pre1 = MiniMat(T, FFN); h1 = MiniMat(T, FFN);
	x2 = MiniMat(T, DIM);   logits = MiniMat(T, V); probs = MiniMat(T, V);
	win_tok.SetCount(T);

	param_n = 0;
	params[param_n++] = &Wte;  params[param_n++] = &Wpos; params[param_n++] = &Wq;
	params[param_n++] = &Wk;   params[param_n++] = &Wv;   params[param_n++] = &Wo;
	params[param_n++] = &W1;   params[param_n++] = &b1;   params[param_n++] = &W2;
	params[param_n++] = &b2;   params[param_n++] = &Wh;
	grad_params[0] = &gWte;  grad_params[1] = &gWpos; grad_params[2] = &gWq;
	grad_params[3] = &gWk;   grad_params[4] = &gWv;   grad_params[5] = &gWo;
	grad_params[6] = &gW1;   grad_params[7] = &gb1;   grad_params[8] = &gW2;
	grad_params[9] = &gb2;   grad_params[10] = &gWh;
	for (int i = 0; i < param_n; i++) {
		mom1[i] = MiniMat(params[i]->r, params[i]->c);
		mom2[i] = MiniMat(params[i]->r, params[i]->c);
	}
	step_count = 0;
}

void BandNet::ForwardWindow(const Vector<int>& tok, MiniMat& out_logits) {
	const int T = WIN;
	const double inv_sqrt_d = 1.0 / sqrt((double)DIM);

	// Record the processed context: every consumer of the forward caches
	// (stage stats, GUI inspectors) assumes win_tok describes the SAME window.
	// TrainStep used to be the only writer, so an untrained instance showed
	// unset poison ids ("?" labels) in the pipeline inspector.
	for (int t = 0; t < T && t < tok.GetCount(); t++)
		win_tok[t] = tok[t];

	// Token + positional embeddings (RoPE replaces the learned table)
	bool use_wpos = abl_pos_enc && !imp_rope;
	for (int t = 0; t < T; t++)
		for (int e = 0; e < DIM; e++)
			x0(t, e) = Wte(tok[t], e) + (use_wpos ? Wpos(t, e) : 0.0);

	MM(x0, Wq, q);
	MM(x0, Wk, k);
	MM(x0, Wv, v);
	if (imp_rope) {
		RopeRotate(q, T, DIM, false);
		RopeRotate(k, T, DIM, false);
	}

	// Causal scaled dot-product attention (scores stored in att, then
	// softmaxed). The causal ablation widens every row to the full window,
	// leaking future tokens into training. This example's divergence adds the
	// sliding-window band on top: with swa_band > 0 a query attends only to
	// the swa_band most recent keys. Out-of-band cells keep their exact-zero
	// att values, so BackwardWindow's ds = att * (...) vanishes there
	// automatically — the backward pass needs no band-specific code.
	att.Zero();
	MT_PAR_FOR
	for (int t = 0; t < T; t++) {
		int umax = abl_causal_mask ? t : T - 1;
		int umin = (abl_causal_mask && swa_band > 0 && t >= swa_band) ? t - swa_band + 1 : 0;
		double mx = -1e300;
		for (int u = umin; u <= umax; u++) {
			double s = 0.0;
			for (int a = 0; a < DIM; a++)
				s += q(t, a) * k(u, a);
			att(t, u) = s * inv_sqrt_d;
			mx = max(mx, att(t, u));
		}
		double sum = 0.0;
		for (int u = umin; u <= umax; u++) {
			att(t, u) = exp(att(t, u) - mx);
			sum += att(t, u);
		}
		for (int u = umin; u <= umax; u++)
			att(t, u) /= sum;
	}

	MM(att, v, ctx);

	// Residual: x1 = x0 + ctx * Wo
	{
		MiniMat proj(T, DIM);
		MM(ctx, Wo, proj);
		for (int t = 0; t < T; t++)
			for (int e = 0; e < DIM; e++)
				x1(t, e) = (abl_residual ? x0(t, e) : 0.0) + proj(t, e);
	}

	// Feed-forward block: h1 = relu(x1*W1 + b1); x2 = x1 + h1*W2 + b2
	MT_PAR_FOR
	for (int t = 0; t < T; t++)
		for (int f = 0; f < FFN; f++) {
			double s = b1(0, f);
			for (int e = 0; e < DIM; e++)
				s += x1(t, e) * W1(e, f);
			pre1(t, f) = s;
			h1(t, f) = imp_gelu ? GELU(s) : (abl_relu ? max(0.0, s) : s);
		}
	MT_PAR_FOR
	for (int t = 0; t < T; t++)
		for (int e = 0; e < DIM; e++) {
			double s = (abl_residual ? x1(t, e) : 0.0) + b2(0, e);
			for (int f = 0; f < FFN; f++)
				s += h1(t, f) * W2(f, e);
			x2(t, e) = s;
		}

	MM(x2, Wh, out_logits);
}

void BandNet::BackwardWindow(const Vector<int>& tok, const MiniMat& d_logits) {
	const int T = WIN;
	const int D = DIM;
	const double inv_sqrt_d = 1.0 / sqrt((double)D);

	// Output head: logits = x2 * Wh
	GradWT(x2, d_logits, gWh);
	MiniMat dx2(T, D);
	MulWT(d_logits, Wh, dx2);

	// Feed-forward residual branch: x2 = x1 + h1*W2 + b2
	for (int e = 0; e < D; e++) {
		double s = 0.0;
		for (int t = 0; t < T; t++)
			s += dx2(t, e);
		gb2(0, e) += s;
	}
	GradWT(h1, dx2, gW2);

	MiniMat dh1(T, FFN);
	MulWT(dx2, W2, dh1);
	if (imp_gelu) {   // scale by the smooth activation's derivative everywhere
		for (int t = 0; t < T; t++)
			for (int f = 0; f < FFN; f++)
				dh1(t, f) *= DGELU(pre1(t, f));
	}
	else if (abl_relu)   // identity-activation ablation: derivative never zero
		for (int t = 0; t < T; t++)
			for (int f = 0; f < FFN; f++)
				if (pre1(t, f) <= 0.0)
					dh1(t, f) = 0.0;
	GradWT(x1, dh1, gW1);
	for (int f = 0; f < FFN; f++) {
		double s = 0.0;
		for (int t = 0; t < T; t++)
			s += dh1(t, f);
		gb1(0, f) += s;
	}

	// Residual merge: dx1 = dx2 + dh1 * W1^T (skip term only when residuals on)
	MiniMat dx1(T, D);
	MulWT(dh1, W1, dx1);
	if (abl_residual)
		for (int t = 0; t < T; t++)
			for (int e = 0; e < D; e++)
				dx1(t, e) += dx2(t, e);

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

	// Scores: s = q * k^T / sqrt(D); masked entries carry ds = 0 already
	MiniMat dq(T, D), dk(T, D);
	MM(ds, k, dq);
	MM(Trans(ds), q, dk);
	for (int t = 0; t < T; t++)
		for (int a = 0; a < D; a++) {
			dq(t, a) *= inv_sqrt_d;
			dk(t, a) *= inv_sqrt_d;
		}
	if (imp_rope) {   // undo the rotary mixing before flowing into Wq/Wk grads
		RopeRotate(dq, T, D, true);
		RopeRotate(dk, T, D, true);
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
	if (abl_residual)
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
			// Wpos leaves the graph under either positional ablation or RoPE
			if (abl_pos_enc && !imp_rope)
				gWpos(t, e) += dx0(t, e);
		}
}

// Weight update for the selected algorithm. All four consume the same
// gradient buffer and zero it afterwards; adam_beta1 doubles as RMSProp's
// decay and SGD's momentum, adam_beta2 is Adam-only, so the GUI droplist
// plus the two sliders cover every branch without per-algorithm widgets.
void BandNet::AdamStep() {
	step_count++;
	double lr_eff = learning_rate;
	if (imp_lr_schedule) {
		// Warmup for the first 200 steps, then cosine decay toward 10% of the
		// slider's base rate over the next 1800 (the standard transformer recipe)
		const int warm = 200, horizon = 2000;
		if (step_count <= warm)
			lr_eff *= (double)step_count / warm;
		else {
			double u = min(1.0, (double)(step_count - warm) / (horizon - warm));
			lr_eff *= 0.1 + 0.45 * (1.0 + cos(3.14159265358979323846 * u));
		}
	}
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

int BandNet::ParamCount() const {
	int n = 0;
	for (int i = 0; i < param_n; i++)
		n += params[i]->r * params[i]->c;
	return n;
}

double BandNet::TrainStep(int start) {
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
	const double ls = imp_label_smooth ? label_epsilon : 0.0;
	const double lv = ls / V;   // uniform mass per vocab entry
	for (int t = 0; t < T; t++) {
		int target = corpus_idx[start + t + 1];
		RowSoftmax(logits, t, probs);
		double lsum = 0.0;
		for (int j = 0; j < V; j++) {
			d_logits(t, j) = probs(t, j) - lv;
			lsum += log(max(probs(t, j), 1e-12));
		}
		d_logits(t, target) -= 1.0 - ls;
		// smoothed CE: (1-e)*NLL + e*uniform-NLL (both terms vanish at e=0)
		loss += (1.0 - ls) * (-log(max(probs(t, target), 1e-12))) - lv * lsum;
	}
	for (int t = 0; t < T; t++)
		for (int j = 0; j < V; j++)
			d_logits(t, j) /= T;

	last_loss = loss / T;
	BackwardWindow(win_tok, d_logits);
	AdamStep();
	return last_loss;
}

Vector<int> BandNet::PrepareHistory(const String& prompt) {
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

int BandNet::SampleStep(Vector<int>& hist, double temperature, double* p_pick) {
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

String BandNet::Generate(const String& prompt, int count, double temperature, Vector<int>* hist_out, Vector<double>* pout) {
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
// ATTENTIONBANDS_SELFTEST mode)
// ---------------------------------------------------------------------------

int BandNetSelfTest() {
	BandNet net;
	net.Build(GetBandNetCorpus());
	Cout() << "vocab=" << net.V << " tokens"
	       << "  corpus=" << net.corpus_idx.GetCount() << " tokens\n";

	// ForwardWindow must record the window it processed into win_tok — every
	// cache consumer (stage stats, GUI inspectors) assumes they describe the
	// same context. Regression guard for the unset-poison "?"-label bug.
	{
		Vector<int> w(BandNet::WIN);
		for (int t = 0; t < w.GetCount(); t++)
			w[t] = t % net.V;
		MiniMat lg(BandNet::WIN, net.V);
		net.ForwardWindow(w, lg);
		for (int t = 0; t < w.GetCount(); t++)
			if (net.win_tok[t] != w[t]) {
				Cout() << "SELFTEST FAIL: win_tok[" << t << "]=" << net.win_tok[t]
				       << " expected " << w[t] << "\n";
				return 1;
			}
	}

	// Sliding-window guards: (1) a band covering the whole window must give
	// bit-identical attention to the unbounded causal path (the band logic
	// degenerates to the 2017 baseline); (2) with a narrow band every
	// out-of-band cell must be exactly zero — the property that lets
	// BackwardWindow stay band-agnostic.
	{
		Vector<int> w(BandNet::WIN);
		for (int t = 0; t < w.GetCount(); t++)
			w[t] = t % net.V;
		MiniMat lg(BandNet::WIN, net.V);
		net.swa_band = 0;
		net.ForwardWindow(w, lg);
		MiniMat att_base(BandNet::WIN, BandNet::WIN);
		for (int i = 0; i < net.att.d.GetCount(); i++)
			att_base.d[i] = net.att.d[i];
		net.swa_band = BandNet::WIN;   // band >= window == full causal
		net.ForwardWindow(w, lg);
		bool same = att_base.d.GetCount() == net.att.d.GetCount();
		for (int i = 0; same && i < att_base.d.GetCount(); i++)
			same = att_base.d[i] == net.att.d[i];
		if (!same) {
			Cout() << "SELFTEST FAIL: full-window band not bit-identical to unbounded causal\n";
			return 1;
		}
		net.swa_band = 8;
		net.ForwardWindow(w, lg);
		for (int t = 0; t < BandNet::WIN; t++)
			for (int u = 0; u + 8 <= t; u++)   // cells strictly older than the band
				if (net.att(t, u) != 0.0) {
					Cout() << "SELFTEST FAIL: out-of-band att(" << t << "," << u
					       << ")=" << net.att(t, u) << " expected exact 0\n";
					return 1;
				}
	}
	Cout() << "PASS: sliding-window band guards (full-window identity + out-of-band zeros)\n";

	// The run below trains WITH a band active: this example's subject is
	// local attention, so convergence must happen on the banded path.
	net.swa_band = 16;
	Cout() << "training with swa_band=" << net.swa_band << " (window "
	       << BandNet::WIN << ")\n";

	const int STEPS = 20000;
	const double LR0 = 0.01;
	double first50 = 0, last50 = 0;
	TimeStop ts;
	for (int i = 0; i < STEPS; i++) {
		// Linear decay keeps the late-training loss stable instead of
		// oscillating around a too-high constant step size
		net.learning_rate = LR0 * (1.0 - (double)i / STEPS);
		int max_start = max(0, net.corpus_idx.GetCount() - BandNet::WIN - 1);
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

	if (ok_loss && ok_words) {
		Cout() << "SELFTEST PASSED\n";
		return 0;
	}
	Cout() << "SELFTEST FAILED\n";
	return 1;
}