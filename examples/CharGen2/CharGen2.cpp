#include "CharGen2.h"

#include <math.h>

// ---------------------------------------------------------------------------
// Small helpers (same conventions as the AttentionBands / MiniTransformer GUIs)
// ---------------------------------------------------------------------------

// U++ Format() has no float conversions, so numbers go through snprintf —
// BUT NOT %f: the running app calls setlocale(fi_FI), which turns the
// decimal separator into a comma ("0,01000"). That silently corrupted
// CharGen2's JSON preset string (ParseJSON -> empty map -> default mode +
// empty hidden_sizes -> assert crash at startup). Manual integer-only
// formatting keeps every FN() call locale-proof, display and machine alike.
static String FN(double v, int nd) {
	if (nd < 0) nd = 0;
	if (nd > 9) nd = 9;
	if (!isfinite(v))
		return v != v ? "nan" : (v < 0 ? "-inf" : "inf");
	bool neg = v < 0;
	double a = neg ? -v : v;
	if (!(a < 1e15)) {          // out of safe integer range: fall back
		char b[64];
		snprintf(b, sizeof(b), "%.*f", nd, v);
		return b;
	}
	long long scale = 1;
	for (int i = 0; i < nd; i++)
		scale *= 10;
	unsigned long long r = (unsigned long long)(a * (double)scale + 0.5);
	unsigned long long whole = r / (unsigned long long)scale;
	unsigned long long frac  = r % (unsigned long long)scale;
	String s;
	if (neg) s += '-';
	if (whole == 0) s += '0';
	else {
		char tmp[24];
		int n = 0;
		while (whole) { tmp[n++] = (char)('0' + (int)(whole % 10)); whole /= 10; }
		for (int i = n - 1; i >= 0; i--) s += tmp[i];
	}
	if (nd > 0) {
		s += '.';
		char fb[12];
		for (int i = 0; i < nd; i++) { fb[i] = (char)('0' + (int)(frac % 10)); frac /= 10; }
		for (int i = nd - 1; i >= 0; i--) s += fb[i];
	}
	return s;
}

static double DClamp(double v, double lo, double hi) {
	return v < lo ? lo : (v > hi ? hi : v);
}

// 1px panel border without depending on Ink-based DrawRect overloads.
static void FrameBox(Draw& d, const Size& sz) {
	d.DrawRect(0, 0, sz.cx, 1, Color(150, 150, 158));
	d.DrawRect(0, sz.cy - 1, sz.cx, 1, Color(150, 150, 158));
	d.DrawRect(0, 0, 1, sz.cy, Color(150, 150, 158));
	d.DrawRect(sz.cx - 1, 0, 1, sz.cy, Color(150, 150, 158));
}

// 1px border rect at an arbitrary position (the four-int Rect constructor
// takes CORNER coordinates, not x/y/w/h — always use plain-int DrawRect).
static void BoxAt(Draw& d, int x, int y, int cx, int cy, Color c) {
	d.DrawRect(x, y, cx, 1, c);
	d.DrawRect(x, y + cy - 1, cx, 1, c);
	d.DrawRect(x, y, 1, cy, c);
	d.DrawRect(x + cx - 1, y, 1, cy, c);
}

// The toolchain's Vector is move-only: snapshot copies go through here.
template<class T> static void VCopy(Vector<T>& dst, const Vector<T>& src) {
	dst.SetCount(src.GetCount());
	for (int i = 0; i < src.GetCount(); i++)
		dst[i] = src[i];
}

// Token label for every panel caption / chip: multi-char syllable labels
// print whole, spaces render as "_" so word boundaries never look like a
// missing glyph bug.
static String PrettyTok(const Vector<String>& vocab, int id) {
	if (id < 0 || id >= vocab.GetCount())
		return "?";
	const String& t = vocab[id];
	if (t.GetLength() == 1 && t[0] == ' ')
		return "_";
	if (t.IsEmpty())
		return "*";
	return t;
}

// Parameter-count nameplate formatting: comma-grouped exact count, human
// scale, adaptive percent strings for tiny ratios.
static String CommaInt(int n) {
	String rev;
	long long v = n;
	if (v == 0)
		rev = "0";
	while (v > 0) {
		rev += (char)('0' + (int)(v % 10));
		v /= 10;
	}
	String out;
	for (int i = rev.GetLength(), c = 0; i-- > 0; ) {
		out += rev[i];
		if (i > 0 && (++c % 3) == 0)
			out += ',';
	}
	return out;
}

static String HumanScale(int n) {
	if (n >= 1000000000) return FN((double)n / 1e9, 1) + "B";
	if (n >= 1000000)    return FN((double)n / 1e6, 1) + "M";
	if (n >= 1000)       return FN((double)n / 1e3, 1) + "K";
	return IntStr(n);
}

static String PctStr(double p) {
	if (p >= 0.01) return FN(p, 3) + "%";
	if (p >= 1e-4) return FN(p, 5) + "%";
	return FN(p, 7) + "%";
}

// Compact perplexity display. Plain decimals in the sane range; outside it
// (an early ReLU-cell transient on a wide syllable vocab can spike log-loss
// past 1e+40 before the net adapts) switch to scientific form instead of
// flooding status lines and curve captions with hundreds of raw digits.
// Locale-proof: plain-double scaling plus the integer-arithmetic FN().
static String PplStr(double v) {
	if (!(v >= 0.0))                 // NaN or negative
		return "?";
	if (v < 1e-3)
		return "0.000";
	if (v < 1e5)
		return FN(v, 3);
	double e = 0.0;                  // scale down to a single-digit mantissa
	while (v >= 10.0) { v /= 10.0; e += 1.0; }
	return FN(v, 3) + "e" + IntStr((int)e);
}

// ---------------------------------------------------------------------------
// Toy-family corpus loader (identical lookup order to MiniTransformer et al.)
// ---------------------------------------------------------------------------

static String g_corpus_source = "embedded default";

static String EmbeddedCorpus() {
	// Opening of Alice in Wonderland (public domain), lowercased. Must stay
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

String GetCharGen2Corpus() {
	static String cache;
	static bool resolved = false;
	if (resolved)
		return cache;
	resolved = true;

	const char* env = getenv("CHARGEN2_CORPUS");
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

String GetCharGen2CorpusSource() {
	GetCharGen2Corpus();   // resolve first so the source matches the corpus
	return g_corpus_source;
}

// Split into sentence examples: one line each, blank lines dropped, tabs and
// control bytes stripped (character-level vocabulary only covers printable).
static void SplitLines(const String& text, Vector<String>& out) {
	int i = 0;
	while (i <= text.GetLength()) {
		int j = text.Find('\n', i);   // NOTE: Find(chr, from) — not (from, chr)
		if (j < 0)
			j = text.GetLength();
		String line = text.Mid(i, j - i);
		String clean;
		for (int k = 0; k < line.GetCount(); k++) {
			char c = line[k];
			if (c >= 32 && c != '\r')
				clean += c;
		}
		if (!clean.IsEmpty())
			out.Add(clean);
		i = j + 1;
		if (j >= text.GetLength())
			break;
	}
}

// Character-level vocabulary: distinct printable chars get ids from 1 up;
// id 0 stays reserved as START input / END target (RecurrentSession rule).
static void BuildCharVocab(const Vector<String>& lines, Vector<String>& vocab, Vector<int>& char_id) {
	char_id.SetCount(256);
	for (int i = 0; i < 256; i++)
		char_id[i] = -1;
	vocab.Clear();
	vocab.Add("*");                      // id 0 = START input / END target sentinel
	for (int li = 0; li < lines.GetCount(); li++) {
		const String& s = lines[li];
		for (int k = 0; k < s.GetCount(); k++) {
			unsigned char c = (unsigned char)s[k];
			if (char_id[c] >= 0)
				continue;
			char_id[c] = vocab.GetCount();
			String t;
			t += (char)c;
			vocab.Add(t);
		}
	}
}

// ---------------------------------------------------------------------------
// Syllable-subword tokenization — a port of MiniNet.cpp's TokenizeToyCorpus
// rules: alphabetic runs split by a vowel-group heuristic (a single bridging
// consonant joins the previous syllable, 2+ consonants split down the
// middle; "rabbit" -> rab+bit), whitespace runs become one " " token,
// printable specials/digits become single-char tokens, uppercase folds to
// lowercase, control/non-ASCII bytes are skipped. This is the DEFAULT mode
// here (user's deliberate toy trade-off) even though pure character modelling
// is the historically canonical char-RNN setup.
// ---------------------------------------------------------------------------

static bool IsVowelSyl(int ch) {
	return ch == 'a' || ch == 'e' || ch == 'i' || ch == 'o' || ch == 'u' || ch == 'y';
}

static void CGSplitSyllables(const String& w, Vector<String>& out) {
	int n = w.GetCount();
	Vector<int> gs, ge;   // start/end index of each vowel group
	int s = -1;
	for (int i = 0; i < n; i++) {
		if (IsVowelSyl(w[i])) {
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

// Append-find-or-add one token string, recording its id in idx. Expects the
// caller to have reserved id 0 (the START/END sentinel) already.
static void AddTok(Vector<String>& vocab, Vector<int>& idx, const String& t) {
	for (int i = 0; i < vocab.GetCount(); i++)
		if (vocab[i] == t) {
			idx.Add(i);
			return;
		}
	idx.Add(vocab.GetCount());
	vocab.Add(t);
}

static void TokenizeSyllText(const String& text, Vector<String>& vocab, Vector<int>& idx) {
	String word;
	int n = text.GetCount();
	for (int i = 0; i < n; i++) {
		int ch = (unsigned char)text[i];
		if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) {
			if (ch >= 'A' && ch <= 'Z')
				ch += 32;
			word += (char)ch;
			continue;
		}
		if (!word.IsEmpty()) {
			Vector<String> syls;
			CGSplitSyllables(word, syls);
			for (int j = 0; j < syls.GetCount(); j++)
				AddTok(vocab, idx, syls[j]);
			word = Null;
		}
		if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
			while (i + 1 < n) {        // collapse whitespace runs to one token
				int c2 = (unsigned char)text[i + 1];
				if (c2 != ' ' && c2 != '\t' && c2 != '\n' && c2 != '\r')
					break;
				i++;
			}
			AddTok(vocab, idx, " ");
		} else if (ch >= 33 && ch <= 126) {
			String t;
			t += (char)ch;             // digit / punctuation token
			AddTok(vocab, idx, t);
		}
		// everything else (control chars, non-ASCII bytes): skipped
	}
	if (!word.IsEmpty()) {             // trailing word after last delimiter
		Vector<String> syls;
		CGSplitSyllables(word, syls);
		for (int j = 0; j < syls.GetCount(); j++)
			AddTok(vocab, idx, syls[j]);
	}
}

// Lookup-only variant of TokenizeSyllText for prompt/preview priming against
// a FIXED vocabulary: tokens outside it are skipped (like unknown chars in
// char mode), never appended — the session's input layer must stay sized.
static void TokenizeSyllLook(const String& text, const Vector<String>& vocab, Vector<int>& idx) {
	String word;
	int n = text.GetCount();
	for (int i = 0; i < n; i++) {
		int ch = (unsigned char)text[i];
		if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) {
			if (ch >= 'A' && ch <= 'Z')
				ch += 32;
			word += (char)ch;
			continue;
		}
		if (!word.IsEmpty()) {
			Vector<String> syls;
			CGSplitSyllables(word, syls);
			for (int j = 0; j < syls.GetCount(); j++)
				for (int v = 0; v < vocab.GetCount(); v++)
					if (vocab[v] == syls[j]) {
						idx.Add(v);
						break;
					}
			word = Null;
		}
		if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
			while (i + 1 < n) {
				int c2 = (unsigned char)text[i + 1];
				if (c2 != ' ' && c2 != '\t' && c2 != '\n' && c2 != '\r')
					break;
				i++;
			}
			for (int v = 0; v < vocab.GetCount(); v++)
				if (vocab[v] == " ") {
					idx.Add(v);
					break;
				}
		}
		else if (ch >= 33 && ch <= 126) {
			String t;
			t += (char)ch;
			for (int v = 0; v < vocab.GetCount(); v++)
				if (vocab[v] == t) {
					idx.Add(v);
					break;
				}
		}
	}
	if (!word.IsEmpty()) {
		Vector<String> syls;
		CGSplitSyllables(word, syls);
		for (int j = 0; j < syls.GetCount(); j++)
			for (int v = 0; v < vocab.GetCount(); v++)
				if (vocab[v] == syls[j]) {
					idx.Add(v);
					break;
				}
	}
}

static void BuildSyllVocab(const Vector<String>& lines, Vector<String>& vocab) {
	vocab.Clear();
	vocab.Add("*");                      // id 0 = START input / END target sentinel
	for (int li = 0; li < lines.GetCount(); li++) {
		Vector<int> idx;
		TokenizeSyllText(lines[li], vocab, idx);
	}
}

static void BuildVocabForMode(int mode, const Vector<String>& lines, Vector<String>& vocab, Vector<int>& char_id) {
	if (mode == 0)
		BuildCharVocab(lines, vocab, char_id);
	else {
		BuildSyllVocab(lines, vocab);
		char_id.Clear();                 // no byte->id table under syllable mode
	}
}

// ---------------------------------------------------------------------------
// ParamBadge
// ---------------------------------------------------------------------------

void ParamBadge::Paint(Draw& w) {
	Size sz = GetSize();
	w.DrawRect(Rect(0, 0, sz.cx, sz.cy), White());
	Font cap_f = SansSerif(10);
	Font big_f = SansSerif(22).Bold();
	Font rat_f = SansSerif(10);
	w.DrawText(4, 3, head, cap_f, Gray());
	w.DrawText(3, 15, big, big_f, Black());
	for (int i = 0; i < ratios.GetCount(); i++)
		w.DrawText(4, 44 + i * 11, ratios[i], rat_f, Color(60, 60, 70));
}

// ---------------------------------------------------------------------------
// SchematicPane
// ---------------------------------------------------------------------------

void SchematicPane::Set(int model_, const Vector<int>& sizes_, int ls_, int vocab_) {
	model = model_;
	layer_sizes.Clear();
	for (int i = 0; i < sizes_.GetCount(); i++)
		layer_sizes.Add(sizes_[i]);
	letter_size = ls_;
	vocab = vocab_;
	Refresh();
}

// One rounded-ish block: title line + optional detail line, light fill.
static void SchBox(Draw& d, int x, int y, int w, int h, const String& t1, const String& t2, Color fill, Color edge) {
	d.DrawRect(Rect(x, y, x + w, y + h), fill);
	BoxAt(d, x, y, w, h, edge);
	Font f = SansSerifZ(9);
	int ty = y + (t2.IsEmpty() ? (h - 10) / 2 : 6);
	Size ts = GetTextSize(t1, f);
	d.DrawText(x + (w - ts.cx) / 2, ty, t1, f, Color(30, 30, 40));
	if (!t2.IsEmpty()) {
		Size ts2 = GetTextSize(t2, f);
		d.DrawText(x + (w - ts2.cx) / 2, ty + 11, t2, f, Color(90, 90, 100));
	}
}

// Horizontal arrow between two x positions.
static void SchArrow(Draw& d, int x0, int x1, int y) {
	d.DrawLine(x0, y, x1 - 4, y, 1, Color(90, 95, 105));
	d.DrawRect(x1 - 5, y - 3, 5, 6, Color(90, 95, 105));
}

// Self-recurrence loop drawn over a block, labelled h_t -> h_{t+1}.
static void SchLoop(Draw& d, int x, int w, int ytop, const String& lab) {
	int cx = x + w / 2;
	int ly = ytop - 14;
	d.DrawLine(x + 6, ytop - 1, x + 6, ly, 1, Color(150, 90, 40));
	d.DrawLine(cx + 2, ly, x + 6, ly, 1, Color(150, 90, 40));
	d.DrawLine(cx + 2, ly, cx + 2, ytop - 1, 1, Color(150, 90, 40));
	d.DrawRect(cx - 1, ytop - 4, 6, 4, Color(150, 90, 40));
	Font f = SansSerifZ(8);
	Size ts = GetTextSize(lab, f);
	d.DrawText(cx - ts.cx / 2, ly - 11, lab, f, Color(150, 90, 40));
}

void SchematicPane::Paint(Draw& w) {
	Size sz = GetSize();
	w.DrawRect(sz, White());
	if (!title.IsEmpty())
		w.DrawText(4, 3, title, SansSerifZ(11), Black());
	if (layer_sizes.IsEmpty()) {
		w.DrawText(6, sz.cy / 2, "(no session yet)", SansSerifZ(9), Gray());
		FrameBox(w, sz);
		return;
	}

	const int BH = 52;                      // block height
	const int GAP = 26;                     // arrow gap
	int layers = layer_sizes.GetCount();
	int nboxes = 3 + layers + 2;            // input, embed, layers, decoder, softmax... plus out char
	int bw = min(86, (sz.cx - 24 - GAP * (nboxes - 1)) / nboxes);
	int total = bw * nboxes + GAP * (nboxes - 1);
	int x = max(8, (sz.cx - total) / 2);
	int y = sz.cy / 2 - BH / 2 + 10;
	int midy = y + BH / 2;

	Color blk(238, 240, 248), edge(110, 120, 160);
	SchBox(w, x, y, bw, BH, "chars", "ids 1.." + IntStr(vocab), blk, edge);
	x += bw + GAP;
	SchArrow(w, x - GAP, x, midy);
	SchBox(w, x, y, bw, BH, "embedding",
	       model == 3 ? "input Vxh1" : ("Wil Vx" + IntStr(letter_size)), blk, edge);
	x += bw + GAP;
	SchArrow(w, x - GAP, x, midy);

	for (int d = 0; d < layers; d++) {
		String sub;
		switch (model) {
			case 0:  sub = "tanh, "   + IntStr(layer_sizes[d]); break;  // 1986 cell
			case 1:  sub = "f i o c, " + IntStr(layer_sizes[d]); break; // LSTM gates
			case 2:  sub = "z r n, "  + IntStr(layer_sizes[d]); break;  // GRU gates
			case 3:  sub = "t-gate carry"; break;                       // RHN
			default: sub = "relu, "   + IntStr(layer_sizes[d]); break;  // Karpathy-style
		}
		SchBox(w, x, y, bw, BH, "h" + IntStr(d + 1), sub, blk, edge);
		SchLoop(w, x, bw, y, "h_t -> h_t+1");
		if (d + 1 < layers) {
			x += bw + GAP;
			SchArrow(w, x - GAP, x, midy);
		}
	}

	x += bw + GAP;
	SchArrow(w, x - GAP, x, midy);
	SchBox(w, x, y, bw, BH, "decoder", "Whd + bd", blk, edge);
	x += bw + GAP;
	SchArrow(w, x - GAP, x, midy);
	SchBox(w, x, y, bw, BH, "softmax", "next-char probs", blk, edge);
	FrameBox(w, sz);
}

// ---------------------------------------------------------------------------
// HiddenGrid
// ---------------------------------------------------------------------------

void HiddenGrid::Set(const Vector<double>& m_, int rows_, int cols_, const Vector<int>& lc_, const Vector<String>& rl_, const String& cap_) {
	VCopy(mat, m_);
	rows = rows_;
	cols = cols_;
	VCopy(layer_cols, lc_);
	VCopy(row_lab, rl_);
	caption = cap_;
	Refresh();
}

void HiddenGrid::Paint(Draw& w) {
	Size sz = GetSize();
	w.DrawRect(sz, White());
	Font fnt = SansSerifZ(9);
	if (!title.IsEmpty())
		w.DrawText(4, 3, title, SansSerifZ(11), Black());
	int y = title.IsEmpty() ? 4 : 20;
	if (!caption.IsEmpty()) {
		w.DrawText(4, y, caption, fnt, DkBlue());
		y += 13;
	}
	if (rows <= 0 || cols <= 0 || mat.GetCount() < rows * cols) {
		if (rows > 0)
			w.DrawText(6, y + 10, "(train to fill the grid)", fnt, Gray());
		FrameBox(w, sz);
		return;
	}

	int gut_l = 30;                          // left gutter for row labels
	int gw = sz.cx - gut_l - 8;
	int gh = sz.cy - y - 8;
	if (gw < cols * 3 || gh < 20)
		return;

	// Keep the MOST RECENT rows when they cannot all fit at >= 4px each.
	int r0 = 0;
	if ((rows) * 4 > gh)
		r0 = rows - gh / 4;
	int shown = rows - r0;

	double hmax = 1e-9;
	for (int t = r0; t < rows; t++)
		for (int c = 0; c < cols; c++) {
			double v = fabs(mat[t * cols + c]);
			if (v > hmax)
				hmax = v;
		}

	// Quantized diverging palette (Color has no component accessors in this
	// toolchain): cool blue -> white -> warm orange in 5 steps per side.
	static const Color NEG[6] = {
		Color(244, 248, 252), Color(205, 222, 244), Color(158, 190, 230), Color(110, 155, 212), Color(70, 118, 188), Color(40, 84, 150)
	};
	static const Color POS[6] = {
		Color(244, 248, 252), Color(250, 226, 196), Color(246, 196, 140), Color(238, 160, 88), Color(222, 122, 44), Color(190, 84, 18)
	};

	int cw = max(3, gw / cols);
	int ch = max(4, gh / shown);
	// Column geometry: layer blocks separated by their unit counts.
	for (int t = r0; t < rows; t++) {
		int ry = y + (t - r0) * ch;
		if (ry + ch > sz.cy - 4)
			break;
		String rl = t < row_lab.GetCount() ? row_lab[t] : "";
		w.DrawText(4, ry + (ch - 10) / 2, rl, fnt, Color(80, 80, 88));
		int cx = gut_l;
		for (int c = 0; c < cols; c++) {
			double v = mat[t * cols + c] / hmax;         // [-1, 1]
			int idx = int(DClamp((v + 1.0) * 2.5, 0.0, 4.999));
			Color col = v < 0.0 ? NEG[5 - idx] : POS[idx];
			w.DrawRect(cx + c * cw, ry, cw, ch - 1, col);
		}
		// Heavier rules at layer-block boundaries.
		int acc = 0;
		for (int d = 0; d < layer_cols.GetCount(); d++) {
			acc += layer_cols[d];
			int bx = gut_l + acc * cw;
			if (bx < gut_l + cols * cw)
				w.DrawRect(bx - 1, ry, 1, ch - 1, Color(90, 90, 100));
		}
	}
	if (r0 > 0) {
		String more = "... earlier " + IntStr(r0) + " timesteps scrolled off (showing latest)";
		w.DrawText(gut_l + 4, sz.cy - 13, more, fnt, Gray());
	}
	FrameBox(w, sz);
}

// ---------------------------------------------------------------------------
// BarList
// ---------------------------------------------------------------------------

void BarList::Set(const Vector<String>& names_, const Vector<double>& vals_, int hi_, const String& caption_, double vmax_) {
	VCopy(names, names_);
	VCopy(vals, vals_);
	hi = hi_;
	caption = caption_;
	vmax = vmax_ <= 0.0 ? 1.0 : vmax_;
	Refresh();
}

void BarList::Paint(Draw& d) {
	Size sz = GetSize();
	d.DrawRect(sz, White());
	Font fnt = SansSerifZ(9);
	if (!title.IsEmpty())
		d.DrawText(4, 3, title, SansSerifZ(11), Black());
	int y = title.IsEmpty() ? 4 : 20;
	int cnt = names.GetCount();
	if (cnt == 0) {
		FrameBox(d, sz);
		return;
	}
	// Wrap the caption into as many lines as it needs at this pane width.
	Vector<String> cap_lines;
	if (!caption.IsEmpty()) {
		String line;
		int i = 0;
		while (i <= caption.GetCount()) {
			int j = caption.Find(' ', i);   // Find(chr, from), not (from, chr)
			if (j < 0)
				j = caption.GetCount();
			String word = caption.Mid(i, j - i);
			String cand = line;
			cand += word;
			if (!line.IsEmpty() && GetTextSize(cand, fnt).cx > sz.cx - 12) {
				cap_lines.Add(line);
				line = String();
				continue;
			}
			line = cand;
			if (j >= caption.GetCount())
				break;
			i = j + 1;
		}
		if (!line.IsEmpty())
			cap_lines.Add(line);
	}
	int name_w = 40, val_w = 56;
	int bar_x = name_w + 4;
	int bar_w = sz.cx - bar_x - val_w - 10;
	int rows_y = cap_lines.IsEmpty() ? y : y + cap_lines.GetCount() * 12 + 3;
	int row_h = (sz.cy - rows_y - 4) / cnt;
	if (row_h > 16)
		row_h = 16;
	for (int i = 0; i < cnt; i++) {
		int ry = rows_y + i * row_h;
		if (ry + row_h > sz.cy)
			break;
		bool hot = i == hi;
		if (hot)
			d.DrawRect(0, ry - 1, sz.cx, row_h + 1, Color(222, 240, 218));
		d.DrawText(4, ry + (row_h - 10) / 2, names[i], fnt, hot ? DkGreen() : Black());
		double v = vals[i];
		int bw = (int)(DClamp(v / vmax, 0.0, 1.0) * bar_w);
		d.DrawRect(bar_x, ry + 2, bw, row_h - 4, hot ? Color(60, 150, 70) : Color(70, 100, 190));
		d.DrawText(bar_x + bar_w + 6, ry + (row_h - 10) / 2, FN(v * 100.0, 1) + "%", fnt, Gray());
	}
	for (int i = 0; i < cap_lines.GetCount(); i++)
		d.DrawText(6, y + i * 12, cap_lines[i], fnt, DkBlue());
	FrameBox(d, sz);
}

// ---------------------------------------------------------------------------
// LossCurve
// ---------------------------------------------------------------------------

void LossCurve::Add(double v) {
	pts.Add(v);
	Refresh();
}

void LossCurve::Paint(Draw& d) {
	Size sz = GetSize();
	d.DrawRect(sz, White());
	Font fnt = SansSerifZ(9);
	if (!title.IsEmpty())
		d.DrawText(4, 3, title, SansSerifZ(11), Black());
	if (pts.GetCount() < 2) {
		if (!title.IsEmpty())
			d.DrawText(6, 24, "(train to draw the curve)", fnt, Gray());
		return;
	}
	int l = 40, r = 8, t = title.IsEmpty() ? 6 : 20, b = 16;
	int pw = sz.cx - l - r, ph = sz.cy - t - b;
	if (pw < 20 || ph < 20)
		return;
	// Bucket-mean decimation: raw per-example perplexities are too spiky, and
	// autoscaling on the smoothed series keeps early spikes from squashing
	// the whole descent.
	int stride = max(1, pts.GetCount() / max(32, pw / 4));
	Vector<double> smooth;
	for (int bstart = 0; bstart < pts.GetCount(); bstart += stride) {
		double s = 0.0;
		int bend = min(pts.GetCount(), bstart + stride);
		for (int i = bstart; i < bend; i++)
			s += pts[i];
		smooth.Add(s / (bend - bstart));
	}
	double ymin = 1e300, ymax = -1e300;
	for (int i = 0; i < smooth.GetCount(); i++) {
		ymin = min(ymin, smooth[i]);
		ymax = max(ymax, smooth[i]);
	}
	if (ymax - ymin < 1e-9) { ymax += 0.5; ymin -= 0.5; }
	double pad = (ymax - ymin) * 0.08;
	ymin -= pad; ymax += pad;
	if (ymin < 0.0)
		ymin = 0.0;
	for (int g = 0; g <= 4; g++) {
		double v = ymin + (ymax - ymin) * g / 4.0;
		int gy = t + ph - (int)((v - ymin) / (ymax - ymin) * ph);
		d.DrawLine(l, gy, l + pw, gy, 1, Color(228, 228, 232));
		// Compact axis labels: a raw ReLU transient can put the scale at
		// 1e+290, where plain decimals overflow the whole gutter.
		d.DrawText(2, gy - 5, PplStr(v), fnt, Gray());
	}
	// NOTE: DrawLine's 5th parameter is the WIDTH, color is the 6th.
	Point last(-1, -1);
	for (int i = 0; i < smooth.GetCount(); i++) {
		double sv = smooth[i];
		if (!isfinite(sv))
			continue;
		int x = l + i * pw / max(1, smooth.GetCount() - 1);
		int y = t + ph - (int)((sv - ymin) / (ymax - ymin) * ph);
		y = max(t, min(t + ph, y));
		x = max(l, min(l + pw, x));
		if (last.x >= 0)
			d.DrawLine(last.x, last.y, x, y, 1, DkBlue());
		last = Point(x, y);
	}
	if (last.x >= 0)
		d.DrawLine(last.x, last.y, l + pw, last.y, 1, DkBlue());
	String cur = "ppl " + PplStr(pts.GetCount() ? pts[pts.GetCount() - 1] : 0.0)
	           + "  (" + IntStr(pts.GetCount()) + " examples)";
	d.DrawText(l + 4, t + 2, cur, fnt, Red());
	FrameBox(d, sz);
}

// ---------------------------------------------------------------------------
// TokenPane (character chips tinted by sampling probability)
// ---------------------------------------------------------------------------

void TokenPane::Set(const Vector<String>& notes_, const Vector<String>& toks_, const Vector<double>& tp_) {
	VCopy(notes, notes_);
	VCopy(toks, toks_);
	VCopy(tp, tp_);
	scroll_y = 0;
	Refresh();
}

void TokenPane::MouseWheel(Point p, int zdelta, dword keyflags) {
	scroll_y = max(0, scroll_y - zdelta * 48);
	Refresh();
}

void TokenPane::Paint(Draw& d) {
	Size sz = GetSize();
	int W = sz.cx, H = sz.cy;
	Font note_f = SansSerif(12);
	Font chip_f = SansSerifZ(11);
	Color ink(30, 30, 40);
	const int m = 8, sep_w = 1;
	int ch_h = chip_f.GetHeight() + 6;
	auto tokw = [&](int k) {
		int w = GetTextSize(toks[k], chip_f).cx + 10;
		if (toks[k] == "_")
			w = max(w, 24);              // wide chip so spaces are unmistakable
		return w;
	};
	int pitch = ch_h + 4;

	// Wrapped prose notes above the stream.
	Vector<String> lines;
	for (int i = 0; i < notes.GetCount(); i++) {
		String line;
		int ws = 0;
		while (ws <= notes[i].GetLength()) {
			int we = ws;
			while (we < notes[i].GetLength() && notes[i][we] != ' ' && notes[i][we] != '\t')
				we++;
			if (we > ws) {
				String wd = notes[i].Mid(ws, we - ws);
				String cand = line.IsEmpty() ? wd : line + " " + wd;
				if (!line.IsEmpty() && GetTextSize(cand, note_f).cx > W - 2 * m) {
					lines.Add(line);
					line = wd;
				}
				else
					line = cand;
			}
			ws = we + 1;
		}
		lines.Add(line);
	}
	int nlh = note_f.GetHeight() + 3;
	int stream_top = m + lines.GetCount() * nlh + 6;

	double pmax = 1e-9;
	for (int k = 0; k < tp.GetCount(); k++)
		if (tp[k] > pmax)
			pmax = tp[k];
	Vector<int> lstart, lend;
	int xw = 0;
	for (int k = 0; k < toks.GetCount(); k++) {
		int tw = tokw(k);
		if (lstart.IsEmpty() || xw + tw + sep_w > W - 2 * m) {
			lstart.Add(k);
			lend.Add(k);
			xw = tw;
		}
		else {
			lend[lend.GetCount() - 1] = k;
			xw += tw + sep_w;
		}
	}
	int nrows = lstart.GetCount();
	int total_h = stream_top + nrows * pitch + m;
	if (scroll_y > total_h - H)
		scroll_y = max(0, total_h - H);

	for (int i = 0; i < lines.GetCount(); i++) {
		int y = m + i * nlh - scroll_y;
		if (y > H || y + nlh < 0)
			continue;
		d.DrawText(m, y, lines[i], note_f, ink);
	}
	static const Color PTINT[5] = {
		Color(235, 244, 236), Color(211, 231, 214), Color(176, 215, 182), Color(129, 193, 139), Color(63, 152, 74)
	};
	for (int r = 0; r < nrows; r++) {
		int y = stream_top + r * pitch - scroll_y;
		if (y > H || y + ch_h < 0)
			continue;
		int x = m;
		for (int k = lstart[r]; k <= lend[r]; k++) {
			int tw = tokw(k);
			if (k > lstart[r])
				d.DrawLine(x - sep_w, y + 1, x - sep_w, y + ch_h - 2, 1, Color(120, 122, 130));
			Color fill = Color(240, 240, 243);
			bool space_chip = toks[k] == "_";
			if (space_chip)
				fill = Color(213, 214, 226);
			else if (k < tp.GetCount() && tp[k] >= 0)
				fill = PTINT[int(DClamp(tp[k] / pmax, 0, 0.999) * 5)];
			d.DrawRect(x, y, tw, ch_h, fill);
			BoxAt(d, x, y, tw, ch_h, Color(155, 160, 158));
			d.DrawText(x + 5, y + 3, toks[k], chip_f, fill == PTINT[4] ? White() : ink);
			x += tw + sep_w;
		}
	}
	if (toks.IsEmpty())
		d.DrawText(m, stream_top - scroll_y, "(nothing generated yet)", note_f, Gray());
	FrameBox(d, sz);
}

// ---------------------------------------------------------------------------
// CharGen2Window
// ---------------------------------------------------------------------------

CharGen2Window::CharGen2Window() {
	Sizeable().Zoomable();
	SetTitle("CharGen2 example — recurrent character models");
	SetRect(0, 0, CTRL_W, CTRL_H);
	running = false;
	stopped = true;

	schematic.title = "architecture (recomputed on model switch)";
	hidden_grid.title = "hidden states per timestep (rows=t, warm/cool=activation sign)";
	next_dist.title = "next-character prediction";
	loss_curve.title = "perplexity (bucket mean)";

	// Layout: left column = schematic over hidden grid; right side splits
	// vertically: perplexity curve on top, then prediction bars beside the
	// output token pane (AttentionBands' bottom-row grammar). The pane was
	// previously never Added to any splitter — Set() kept filling an orphaned
	// control, so generation output rendered nowhere.
	vleft_col.Vert(schematic, hidden_grid);
	hsplit_grid.Horz(vleft_col, vsplit_bot);
	hsplit_out.Horz(next_dist, output_pane);
	vsplit_bot.Vert(loss_curve, hsplit_out);
	hsplit_out.SetPos(6000);                // prediction 60% | output 40%
	hsplit_out.SetMinPixels(200, 180);
	vsplit_bot.SetPos(3500);
	hsplit_grid.SetPos(5200);               // 52% left-column width
	hsplit_grid.SetMinPixels(0, 360);
	vleft_col.SetPos(1800);                 // schematic strip ~18% of the column
	vleft_col.SetMinPixels(90, 0);
	output_pane.Tip("Token stream: every sampled token as its own chip, background-tinted by its sampling probability (darkest = most confident pick); '_' marks spaces. Wheel-scrolls; prose notes wrap above the stream.");
	next_dist.Tip("Top candidates for the character that follows the highlighted context, with the ground-truth character marked in green when known.");
	hidden_grid.Tip("One row per timestep of the most recent pass: the recurrent state after each consumed character, concatenated across depth layers (block boundary = heavier rule). Warm = positive activation, cool = negative. Rows older than the pane scroll off.");
	schematic.Tip("Dataflow of one step: characters pluck embedding rows, each recurrent block mixes input with its own previous state (the loop arrow), the decoder projects to vocabulary logits, softmax turns them into next-character probabilities. Switch models in the control column to redraw the internals.");

	// Control column
	knob_head.SetLabel("model & knobs");
	ctrl_col.Add(knob_head.LeftPos(6).TopPos(6));
	model_label.SetLabel("architecture:");
	ctrl_col.Add(model_label.LeftPos(6).TopPos(24));
	ctrl_col.Add(model_list.HSizePosZ(6, 6).TopPos(40, 24));
	lr_label.SetLabel("learning rate");
	ctrl_col.Add(lr_label.LeftPos(6).TopPos(70));
	ctrl_col.Add(lr_slide.HSizePosZ(6, 6).TopPos(86, 22));
	temp_label.SetLabel("sample temperature");
	ctrl_col.Add(temp_label.LeftPos(6).TopPos(116));
	ctrl_col.Add(temp_slide.HSizePosZ(6, 6).TopPos(132, 22));
	speed_label.SetLabel("speed");
	ctrl_col.Add(speed_label.LeftPos(6).TopPos(162));
	ctrl_col.Add(speed_slide.HSizePosZ(6, 6).TopPos(178, 22));
	reset_button.SetLabel("Reset weights");
	ctrl_col.Add(reset_button.HSizePosZ(6, 6).TopPos(208, 26));
	tok_label.SetLabel("tokens:");
	ctrl_col.Add(tok_label.LeftPos(6).TopPos(244));
	ctrl_col.Add(token_list.HSizePosZ(6, 6).TopPos(260, 24));
	reset_tokens_button.SetLabel("Reset tokens");
	ctrl_col.Add(reset_tokens_button.HSizePosZ(6, 6).TopPos(292, 26));

	// Era order (paper years in the labels): tanh-RNN -> LSTM -> GRU -> Highway(RHN).
	// The Karpathy-style ReLU char-RNN entry is deliberately NOT offered (user
	// decision 2027-01-02): ungated recurrence × the wide syllable softmax makes
	// it diverge early and park sampling on the END sentinel — it reads broken.
	// MODE_RNN still exists in the engine and keeps its self-test smoke.
	model_list.Add("RNN·tanh (1986)").Add("LSTM (1997)").Add("GRU (2014)").Add("Highway (2016)");
	model_list.SetIndex(1);                 // LSTM default (CharGen v1's startup preset)
	model_list.GoBegin();
	model_list <<= THISBACK(ModelChange);
	model_list.Tip("Recurrent architecture family in paper-year order. RNN·tanh (1986): the backprop-era cell — plain recurrence through tanh (Rumelhart, Hinton & Williams 1986; Elman's context form 1990); its bounded derivative is why it tolerates gradient clipping where a ReLU variant would saturate. LSTM (1997): forget/input/output/write gates plus a separate cell state (Hochreiter & Schmidhuber). GRU (2014): update/reset gates sharing one carrier (Cho et al., EMNLP 2014). Highway (2016): t-gated carry, Recurrent Highway Networks (Zilly, Srivastava, Koutnik & Schmidhuber). The modern unconstrained ReLU char-RNN (Karpathy-style, 2015 era) is deliberately absent: on this toy it saturates into winner-take-all softmax and ends samples instantly. Switching rebuilds the engine session from scratch — weights do not carry across families. The transformer/gpt modes of the v1 engine are deliberately absent here: they are unimplemented stubs.");

	lr_slide.MinMax(0, 500);      lr_slide.SetData(100);   lr_slide <<= THISBACK(LrSlide);
	lr_slide.Tip("Learning rate for the engine's built-in RMSProp (decay 0.999, clip 5.0, weight decay 1e-6). Too high diverges, too low crawls.");
	temp_slide.MinMax(10, 300);   temp_slide.SetData(75);  temp_slide <<= THISBACK(TempSlide);
	temp_slide.Tip("Sampling temperature divides the pre-softmax logits: low = greedy-ish repetitive text, high = diffuse creativity. Read live — dragging mid-stream affects the very next character.");
	speed_slide.MinMax(1, 60);    speed_slide.SetData(12); speed_slide <<= THISBACK(SpeedSlide);
	speed_slide.Tip("Streaming generation speed in characters per second. Low = watch the hidden grid and prediction bars morph character by character; high = near-instant flood. Read live.");
	reset_button << THISBACK(ResetClick);
	reset_button.Tip("Stop everything, re-initialize all weights and RMSProp moments from scratch, clear the perplexity history. Architecture and hyperparameters survive — they are experiment setup, not damage.");

	// Tokenization mode droplist + reset-tokens button. Syllables is the
	// DEFAULT (user's toy trade-off) even though character-level modelling
	// is the historically canonical char-RNN setup; switching either one
	// rebuilds the vocabulary AND resets the weights (the embedding/output
	// matrices are shaped by vocab size, so the session cannot survive).
	token_list.Add("syllables").Add("char");
	token_list.SetIndex(0);                 // syllables default (index 0)
	{
		const char* tenv = getenv("CHARGEN2_TOKENS");
		if (tenv) {
			String ts(tenv);
			if      (ts == "char") token_list.SetIndex(1);
			else if (ts == "syllables") token_list.SetIndex(0);
		}
	}
	tok_mode = token_list.GetIndex() == 0 ? 1 : 0;
	token_list <<= THISBACK(TokenModeChange);
	token_list.Tip("Input tokenization of the corpus. syllables (default): vowel-group heuristic splits words into subwords (\"rabbit\" -> rab+bit), whitespace runs become one \"_\" token — readable generated text and a small vocabulary, a deliberate toy trade-off that predates modern subword schemes. char: every distinct printable character its own id — the historically canonical char-RNN setup (Karpathy 2015 lineage), bigger vocabulary, slower learning but noisier, more natural-looking output. Switching or Reset tokens rebuilds the vocabulary and RESETS the weights — the engine's input/embedding layers are sized by vocab.");
	reset_tokens_button << THISBACK(ResetTokensClick);
	reset_tokens_button.Tip("Rebuild the vocabulary under the selected token mode and reset all weights (same path as switching modes — the model cannot keep old weights against a new vocabulary). Hyperparameters and architecture survive.");

	LrSlide();
	TempSlide();
	SpeedSlide();

	side_split.Horz(ctrl_col, hsplit_grid);
	side_split.SetPos(1500);
	side_split.SetMinPixels(0, 180);
	// TabCtrl BEFORE the full-area pages underneath it (its Paint fills the
	// body below the strip opaquely — the documented MiniTransformer trap).
	pages.Add("Panels");
	pages.Add("Tokens");
	pages.WhenSet = THISBACK(PageChanged);
	tok_board.title = "input tokenization — the character-level vocabulary of the corpus";
	Add(pages.HSizePos().VSizePos(4, 96));
	const int tab_strip = 30;
	Add(side_split.HSizePos().VSizePos(tab_strip, 96));
	Add(tok_board.HSizePos().VSizePos(tab_strip, 96));
	tok_board.Hide();
	// CHARGEN2_TAB=<n> picks the startup tab (deterministic screenshots,
	// same role as MINITRANSFORMER_TAB).
	{
		const char* ts = getenv("CHARGEN2_TAB");
		if (ts && ts[0]) {
			int t = atoi(ts);
			pages.Set(t < 0 ? 0 : (t > 1 ? 1 : t));
		}
	}
	PageChanged();

	// Bottom control strip
	Add(status_label.LeftPos(6).BottomPos(52, 22));
	Add(prompt_edit.LeftPos(6, 240).BottomPos(20, 26));
	Add(train_button.LeftPos(256, 70).BottomPos(20, 26));
	Add(stop_button.LeftPos(332, 70).BottomPos(20, 26));
	Add(generate_button.LeftPos(408, 96).BottomPos(20, 26));
	Add(pause_button.LeftPos(510, 66).BottomPos(20, 26));
	Add(step_button.LeftPos(582, 66).BottomPos(20, 26));

	train_button.SetLabel("Train");
	stop_button.SetLabel("Stop");
	generate_button.SetLabel("Generate");
	pause_button.SetLabel("Pause");
	step_button.SetLabel("Step");
	prompt_edit.Set(String("alice"));
	prompt_edit.Tip("Seed text for Generate: it is tokenized with the selected token mode and primes the model's hidden state before sampling starts (tokens the corpus never showed are skipped). Empty = start from the BEGIN sentinel.");
	stop_button.Enable(false);
	pause_button.Enable(false);
	pause_button.Tip("Pause/resume the streaming sample without losing it: the worker holds between characters, every panel stays live, Resume continues at the slider rate.");
	step_button.Tip("Advance exactly one character (pauses the stream first, or queues one step while paused). Each step republishes every panel. Works from idle too: starts a fresh paused session.");

	train_button << THISBACK(TrainClick);
	stop_button << THISBACK(StopClick);
	generate_button << THISBACK(GenerateClick);
	pause_button << THISBACK(PauseClick);
	step_button << THISBACK(StepClick);

	gen_stream_opt.SetLabel("streaming");
	gen_stream_opt.SetData(1);
	gen_stream_opt.Tip("ON (default): Generate streams character by character — panels morph live and Pause/Step walk the sample manually. OFF: the classic generate-all — one blocking autoregression pass (engine Predict), then the finished text at once (no per-pick tints in that mode).");
	Add(gen_stream_opt.LeftPos(654).BottomPos(24, 18));   // right next to Step, on the button row

	Add(param_badge.LeftPos(748, 280).BottomPos(4, 76));
	param_badge.Tip("This network's trainable-parameter count — the \"7B\"-style number — with ratios against reference models of the character-RNN era and beyond.");
}

// Same worker-lifetime guard as MiniTransformer/AttentionBands: cancel and
// wait for the worker loop before the members are destroyed.
CharGen2Window::~CharGen2Window() {
	DrainWorkers();
}

void CharGen2Window::FillTokBoard() {
	String src = GetCharGen2CorpusSource();
	// Shared tokenization tab: this demo's own vocab + the corpus as one id
	// sequence under the LIVE token mode (counts derived there); words group
	// at the space token.
	tok_board.title = tok_mode == 1
		? "input tokenization — syllable-subword vocabulary of the corpus"
		: "input tokenization — character-level vocabulary of the corpus";
	Vector<int> idx;
	for (int li = 0; li < lines.GetCount(); li++) {
		Vector<int> li_idx = TokenizeText(lines[li]);
		for (int j = 0; j < li_idx.GetCount(); j++)
			idx.Add(li_idx[j]);
	}
	tok_board.SetTokens(src, vocab, idx);
	Vector<Vector<int>> words;
	GroupWords(idx, vocab, " ", words);
	tok_board.SetWords(words);
}

void CharGen2Window::Init() {
	String corpus = GetCharGen2Corpus();
	String src = GetCharGen2CorpusSource();
	SplitLines(corpus, lines);
	BuildVocabForMode(tok_mode, lines, vocab, char_id);
	if (lines.IsEmpty() || vocab.GetCount() < 3) {
		Panic("CharGen2: corpus produced an empty vocabulary");
	}

	FillTokBoard();

	// Startup architecture: dropdown default (LSTM), overridable via
	// CHARGEN2_MODEL=tanh_rnn|lstm|gru|highway for deterministic
	// runs/screenshots (same spirit as MINITRANSFORMER_DEMO_STEPS/_TAB).
	// The retired "rnn" key (ReLU char-RNN) is no longer mapped — it falls
	// back to the default.
	int start_idx = 1;
	const char* menv = getenv("CHARGEN2_MODEL");
	if (menv) {
		String ms(menv);
		if      (ms == "tanh_rnn") start_idx = 0;
		else if (ms == "lstm")     start_idx = 1;
		else if (ms == "gru")      start_idx = 2;
		else if (ms == "highway")  start_idx = 3;
	}
	model_list.SetIndex(start_idx);   // ensure ModelChange sees a real transition later
	ui_model = -1;
	ModelChange();                    // builds the initial session + badge + preview

	status_label.SetText(String("corpus ") + src + ", " + IntStr(lines.GetCount())
	                     + " examples, " + IntStr(vocab.GetCount() - 1) + (tok_mode == 1 ? " tokens" : " chars") + " — press Train");

	FillOutputVocab();                   // dataset notes + neutral-chip vocab listing

	loss_hist.Clear();
	loss_pub = 0;

	// Auto-training hooks: --train / --train=N CLI args, or CHARGEN2_DEMO_STEPS=<n>.
	// Bare --train trains until Stop; --train=N stops after N examples (same as
	// the env var, which the CLI overrides when both are present).
	int demo_steps = 0;
	bool start_train = false;
	const char* ds = getenv("CHARGEN2_DEMO_STEPS");
	if (ds && ds[0]) {
		demo_steps = atoi(ds);
		start_train = true;
	}
	const Vector<String>& cl = CommandLine();
	for (int i = 0; i < cl.GetCount(); i++) {
		if (cl[i] == "--train") {
			demo_steps = 0;              // free-run until Stop
			start_train = true;
		}
		else if (cl[i].Find("--train=") == 0) {
			String ds = cl[i].Mid(8);
			demo_steps = 0;
			for (int k = 0; k < ds.GetCount(); k++) {
				char c = ds[k];
				if (c < '0' || c > '9') break;
				demo_steps = demo_steps * 10 + (c - '0');
			}
			start_train = true;
		}
	}
	demo_step_limit = demo_steps;
	// CHARGEN2_AUTOGEN=1: after a capped training run (--train=N / env), stream
	// one generation automatically — deterministic end-to-end runs/screenshots.
	const char* ag = getenv("CHARGEN2_AUTOGEN");
	auto_gen = ag && ag[0] && ag[0] == '1';
	if (start_train)
		TrainClick();
}

void CharGen2Window::AutoGen() {
	GenerateClick();
}

// Dropdown order is era-chronological; the single source of truth for
// display name / engine generator key / clipval per index.
static const char* kModelNames[]  = { "RNN·tanh", "LSTM", "GRU", "Highway", "RNN·relu" };
static const char* kModelGens[]   = { "tanh_rnn", "lstm",   "gru", "highway", "rnn"     };

String CharGen2Window::ModelName() const {
	int idx = model_list.GetIndex();
	if (idx < 0 || idx >= 5)
		return "?";
	return kModelNames[idx];
}

// (Re)build the engine session for the currently selected architecture:
// JSON preset -> ParseJSON -> ses.Load -> sizes -> Init. Hand-building the
// ValueMap is fragile in this toolchain (hidden_sizes arrives as a ValueArray
// that Load casts back), so the string round-trip is the supported route.
void CharGen2Window::BuildSession() {
	int idx = model_list.GetIndex();
	if (idx < 0 || idx >= 5)
		return;
	String gen = kModelGens[idx];
	// All four exposed families carry bounded/gated recurrence and are stable
	// at clipval 5.0. (The retired ReLU entry needed 1.0 — plain ReLU
	// self-recursion saturates into winner-take-all softmax under +-5
	// per-element clipping; it is gone from the UI, user decision
	// 2027-01-02.)
	String clip = "5.0";
	String js_str = String("{\n")
	              + "\t\"generator\":\"" + gen + "\",\n"
	              + "\t\"hidden_sizes\":[20,20],\n"
	              + "\t\"letter_size\":5,\n"
	              + "\t\"use_tokenization\":false,\n"
	              + "\t\"regc\":0.000001,\n"
	              + "\t\"learning_rate\":" + FN((double)lr_slide.GetData() * 0.0001, 5) + ",\n"
	              + "\t\"clipval\":" + clip + "\n"
	              + "}";
	ValueMap js = ParseJSON(js_str);
	ses.Load(js);
	ses.SetInputSize(vocab.GetCount());    // ids 0..V, V+1 rows total
	ses.SetOutputSize(vocab.GetCount());
	ses.Init();

	// Per-step distribution hook (fires inside Learn only; null elsewhere).
	ses.SetProbsHook([this](const double* p, int n) {
		for (int j = 0; j < n; j++)
			hook_step_probs.Add(p[j]);
	});

	Vector<int> ls;
	int layers = ses.GetHiddenLayerCount();
	for (int d = 0; d < layers; d++)
		ls.Add(ses.GetHiddenLayerSize(d));
	schematic.Set(idx, ls, ses.GetLetterSize(), vocab.GetCount());
}

void CharGen2Window::ReloadBadge() {
	int np = ses.ParamCount();
	struct { const char* name; double n; } refs[] = {
		{ "1M char-RNN baseline", 1e6 },
		{ "GPT-2 (124M)",         124e6 },
		{ "7B-class model",       7e9 },
	};
	Vector<String> ratios;
	for (int i = 0; i < 3; i++)
		ratios.Add(String("= ") + PctStr(100.0 * np / refs[i].n) + " of " + refs[i].name);
	param_badge.Set(ModelName() + " — parameters " + CommaInt(np) + " exact", HumanScale(np), ratios);
}

// Corpus continuation snippet for a generated tail: longest-rightmost match of
// the tail's last few characters in the flattened corpus, then what follows.
String CharGen2Window::CorpusNext(const Vector<int>& tail) const {
	if (tail.IsEmpty())
		return "";
	static String flat;
	static int flat_len = -1;
	if (flat_len != lines.GetCount()) {
		flat.Clear();
		for (int i = 0; i < lines.GetCount(); i++) {
			if (i)
				flat += ' ';
			flat += lines[i];
		}
		flat_len = lines.GetCount();
	}
	String ctx;
	int take = min(24, tail.GetCount());
	for (int i = tail.GetCount() - take; i < tail.GetCount(); i++) {
		String t = PrettyTok(vocab, tail[i]);
		if (t == "_")          // the space token: restore the literal separator
			t = " ";
		ctx += t;
	}
	int pos = flat.ReverseFind(ctx);
	if (pos < 0)
		return "";
	String rest = flat.Mid(pos + ctx.GetLength(), min(48, flat.GetLength() - pos - ctx.GetLength()));
	// Manual trim (no Both() enumerator in this String revision).
	int a = 0, b = rest.GetLength();
	while (a < b && (rest[a] == ' ' || rest[a] == '\t' || rest[a] == '\n'))
		a++;
	while (b > a && (rest[b - 1] == ' ' || rest[b - 1] == '\t' || rest[b - 1] == '\n'))
		b--;
	return rest.Mid(a, b - a);
}

// Copy hidden-state rows [r0, r_end] of the CURRENT engine caches into the
// snapshot layout (must hold lock). `consumed[t]` is the token id that
// timestep t fed the network (index_sequence[t]), used for the row labels;
// t == 0 is always the START sentinel and renders as "*".
void CharGen2Window::FCopyHiddenRows(int r0, int r_end, const Vector<int>& consumed) {
	int layers = ses.GetHiddenLayerCount();
	snap_layer_cols.SetCount(layers);
	int cols = 0;
	for (int d = 0; d < layers; d++) {
		snap_layer_cols[d] = ses.GetHiddenLayerSize(d);
		cols += snap_layer_cols[d];
	}
	int rows = r_end - r0 + 1;
	if (rows <= 0 || cols <= 0) {
		snap_hrows = 0;
		return;
	}
	Vector<double> rowbuf;
	snap_hidden.SetCount(rows * cols);
	snap_row_lab.SetCount(rows);
	for (int t = r0; t <= r_end; t++) {
		int acc = 0;
		for (int d = 0; d < layers; d++) {
			rowbuf.Clear();
			if (!ses.CopyHidden(t, d, rowbuf))
				rowbuf.SetCount(snap_layer_cols[d]);   // zeros fallback
			for (int u = 0; u < rowbuf.GetCount() && u < snap_layer_cols[d]; u++)
				snap_hidden[(t - r0) * cols + acc + u] = rowbuf[u];
			acc += snap_layer_cols[d];
		}
		snap_row_lab[t - r0] = t == 0 || t >= consumed.GetCount()
		                      ? "*" : PrettyTok(vocab, consumed[t]);
	}
	snap_hrows = rows;
	snap_hcols = cols;
}

// Streaming generation dies instantly when the sampled character hits the
// END sentinel (engine breaks on id 0). Under a skewed/untrained distribution
// P(id 0) per step is large, so whole samples collapse to ~5 chars — which
// reads as "the model is dead" and starves the hidden-grid panel of rows.
// Tolerate early END picks for the first few characters of a stream instead
// of ending the sample there.
static const int GEN_END_TOLERANCE = 6;    // max ignored END picks mid-stream
// ...but a stream that has emitted NOTHING yet gets a much larger budget:
// while a saturated cell parks its mass on the END sentinel, the small
// tolerance kills the sample at zero chips and the output pane stays blank
// (the "no token visualizer" look), even though the engine is merely
// wandering. Any real pick resets the counter to GEN_END_TOLERANCE again.
static const int GEN_EMPTY_BUDGET = 96;    // ignored END picks before the first chip

// Untrained-preview fill: a short free-run over the fresh engine gives
// every panel honest pre-training content without touching any weights.
// Uses the LIVE temperature slider (a Reset-weights preview must reflect the
// knob the user just set) and the same early-END tolerance as streaming.
void CharGen2Window::FillPreviewSnap() {
	lock.Enter();
	double pv_t = gen_temp;
	ses.PrepareGeneration(nullptr);
	Vector<String> chips;
	Vector<double> picks;
	Vector<double> dist;
	snap_gen_tail.Clear();
	int end_holds = 0;
	for (int k = 0; k < 24 + GEN_END_TOLERANCE; k++) {
		dist.Clear();
		int id = ses.GenerationStep(pv_t, true, &dist);
		if (id <= 0) {
			if (end_holds++ >= GEN_END_TOLERANCE || snap_gen_tail.GetCount() == 0 && end_holds > GEN_END_TOLERANCE)
				break;
			continue;                       // state advanced past the sentinel; keep going
		}
		chips.Add(PrettyTok(vocab, id));
		picks.Add(id < dist.GetCount() ? dist[id] : 0.0);
		snap_gen_tail.Add(id);
	}
	int L = snap_gen_tail.GetCount();
	if (L > 0) {
		Vector<int> consumed(L + 1);
		consumed[0] = 0;                                // START sentinel
		for (int i = 0; i < L; i++)
			consumed[i + 1] = snap_gen_tail[i];
		FCopyHiddenRows(max(0, L - 47), L, consumed);
		ses.CopyProbabilities(snap_gen_probs);          // distribution behind last pick
	}
	else {
		snap_hrows = 0;
		snap_gen_probs.Clear();
	}
	snap_corpus_next = CorpusNext(snap_gen_tail);
	snap_source = 1;
	snap_show = -1;
	VCopy(gen_chips, chips);
	VCopy(gen_probs, picks);
	gen_done = L;
	lock.Leave();
	PublishSnap();
}

void CharGen2Window::ModelChange() {
	int idx = model_list.GetIndex();
	if (idx < 0 || idx == ui_model)
		return;
	ui_model = idx;
	DrainWorkers();
	BuildSession();
	ReloadBadge();
	loss_hist.Clear();
	loss_pub = 0;
	FillPreviewSnap();
	PostCallback(THISBACK(RefreshStatus));
}

// Prompt/preview text -> token ids under the LIVE tokenization mode. Char
// mode uses the byte table; syllable mode splits and looks up (tokens the
// corpus never showed are skipped). Neither path ever grows the vocabulary —
// the engine's input layer is fixed until the next rebuild.
Vector<int> CharGen2Window::TokenizeText(const String& s) const {
	Vector<int> out;
	if (tok_mode == 0) {
		for (int k = 0; k < s.GetCount(); k++) {
			int id = char_id[(unsigned char)s[k]];
			if (id >= 0)
				out.Add(id);
		}
	}
	else {
		TokenizeSyllLook(s, vocab, out);
	}
	return out;
}

void CharGen2Window::FillOutputVocab() {
	String src = GetCharGen2CorpusSource();
	bool syl = tok_mode == 1;
	Vector<String> onotes;
	onotes.Add(String("output — training corpus (") + src + "), found " + IntStr(vocab.GetCount() - 1)
	           + (syl ? " syllable tokens (" : " characters (") + (syl ? "token mode: syllables)" : "token mode: char)") + ":");
	onotes.Add("Era demo #2 (docs/era-demos-roadmap.md): recurrent character models — pick the architecture by era: tanh-RNN (1986), LSTM (1997), GRU (2014), Recurrent Highway (2016), Karpathy-style ReLU char-RNN (2015).");
	onotes.Add("Press Train to start; panels follow the most recent trained example. Generate samples text into this pane (tint = pick probability, '_' = space).");
	Vector<String> otoks;
	Vector<double> otp;
	for (int i = 1; i < vocab.GetCount(); i++) {
		otoks.Add(PrettyTok(vocab, i));
		otp.Add(-1.0);
	}
	output_pane.Set(onotes, otoks, otp);
}

void CharGen2Window::TokenModeChange() {
	int m = token_list.GetIndex() == 0 ? 1 : 0;
	if (m == tok_mode)
		return;
	tok_mode = m;
	RebuildTokens();
}

void CharGen2Window::ResetTokensClick() {
	RebuildTokens();
}

// The only safe way to swap tokenizations: the embedding and decoder/output
// layers are sized by vocab count, so weights CANNOT carry across modes.
// Drain both workers first (they read vocab for chips/labels), rebuild
// everything downstream of the vocabulary, reset the session like Reset
// weights does. Hyperparameters and architecture survive.
void CharGen2Window::RebuildTokens() {
	DrainWorkers();
	BuildVocabForMode(tok_mode, lines, vocab, char_id);
	FillTokBoard();
	FillOutputVocab();
	loss_hist.Clear();
	loss_pub = 0;
	gen_seed.Clear();
	gen_chips.Clear();
	gen_probs.Clear();
	snap_gen_tail.Clear();
	snap_corpus_next = "";
	BuildSession();                    // fresh weights against the new shapes
	ReloadBadge();
	FillPreviewSnap();
	PostCallback(THISBACK(RefreshStatus));
}

// Ask both workers to exit and wait until they have (UI thread only).
void CharGen2Window::DrainWorkers() {
	lock.Enter();
	running = false;
	generating = false;
	gen_paused = false;
	gen_step_q = 0;
	while (!stopped) {           // poll until the worker loops have exited
		lock.Leave();
		Thread::Sleep(5);
		lock.Enter();
	}
	lock.Leave();
}

void CharGen2Window::TrainClick() {
	if (running)
		return;
	// Claim atomically under the lock (see AttentionBands for the same
	// guard): stops two workers ever sharing the engine caches.
	lock.Enter();
	bool busy = running || generating || gen_busy;
	if (!busy) {
		running = true;
		stopped = false;
	}
	lock.Leave();
	if (busy)
		return;
	Thread::Start(THISBACK(Training));
}

void CharGen2Window::StopClick() {
	lock.Enter();
	running = false;
	generating = false;
	lock.Leave();
}

// Worker: one random corpus example per iteration through RecurrentSession::Learn.
// Snapshots (per-step distributions via the engine hook, hidden states from the
// graph caches) are filled under the same lock; publishing is throttled to 250ms.
void CharGen2Window::Training() {
	lock.Enter();
	running = true;
	stopped = false;
	gen_mode = false;
	lock.Leave();
	PostCallback(THISBACK(GuiEnable));
	TimeStop ts;
	int iter = 0;
	bool hit_limit = false;
	int demo_steps = demo_step_limit;   // Init resolved env/CLI once; worker just reads it

	while (true) {
		lock.Enter();
		bool go = running;
		bool peeked = false;
		if (go && !lines.IsEmpty()) {
			int sentix = (int)Random(lines.GetCount());
			const String& sent = lines[sentix];
			Vector<int> toks;
			if (tok_mode == 0) {
				for (int i = 0; i < sent.GetCount(); i++) {
					int id = char_id[(unsigned char)sent[i]];
					toks.Add(id >= 0 ? id : 0);      // unknown byte -> sentinel (defensive)
				}
			}
			else {
				TokenizeSyllLook(sent, vocab, toks);
			}
			int n = min(toks.GetCount(), 98);        // engine hard cap: n < graph count
			ASSERT(n >= 1);
			Vector<int> seq(n);
			for (int i = 0; i < n; i++)
				seq[i] = toks[i];
			hook_step_probs.Clear();
			ses.Learn(seq);
			snap_ticks++;
			if (loss_hist.GetCount() < 8000)
				loss_hist.Add(ses.GetPerplexity());
			snap_ppl = ses.GetPerplexity();
			snap_clip = ses.GetRatioClipped();

			// Fold the captured hook stream into the snapshot layout:
			// n+1 steps (0..n), target(i) = i<n ? seq[i] : 0 (END sentinel).
			int Vout = vocab.GetCount();
			int nsteps = hook_step_probs.GetCount() / max(1, Vout);
			snap_step_probs.SetCount(hook_step_probs.GetCount());
			for (int i = 0; i < hook_step_probs.GetCount(); i++)
				snap_step_probs[i] = hook_step_probs[i];
			snap_nsteps = nsteps;
			snap_targets.SetCount(nsteps);
			for (int i = 0; i < nsteps; i++)
				snap_targets[i] = i < n ? seq[i] : 0;
			snap_tokseq.SetCount(n + 1);
			snap_tokseq[0] = 0;                     // START
			for (int i = 0; i < n; i++)
				snap_tokseq[i + 1] = seq[i];
			// Panel points at the last step whose target is a real character.
			snap_show = -1;
			for (int i = nsteps - 1; i >= 0; i--)
				if (snap_targets[i] != 0) { snap_show = i; break; }

			// Hidden-state rows for t = 0..n (the caches this Learn just filled).
			FCopyHiddenRows(0, n, snap_tokseq);

			snap_source = 0;
			if (ts.Elapsed() >= 250) {
				ts.Reset();
				peeked = true;
			}
		}
		lock.Leave();
		if (!go)
			break;
		if (peeked)
			PostCallback(THISBACK(PublishSnap));
		if (demo_steps > 0 && iter >= demo_steps) {
			running = false;
			hit_limit = true;
			continue;
		}
		iter++;
		Thread::Sleep(1);
	}

	lock.Enter();
	stopped = true;
	lock.Leave();
	PostCallback(THISBACK(GuiReenable));
	PostCallback(THISBACK(PublishSnap));
	PostCallback(THISBACK(RefreshStatus));
	if (hit_limit && auto_gen)
		PostCallback(THISBACK(AutoGen));   // last: GUI fully re-enabled first
}

// Streaming sampler worker: one engine GenerationStep per iteration with the
// same transport protocol as the Transformer demos (pause holds between
// characters, Step queues manual advances, speed read live).
void CharGen2Window::Generation() {
	Vector<int> seed;
	int count;
	lock.Enter();
	generating = true;
	stopped = false;
	gen_busy = true;
	gen_mode = true;
	VCopy(seed, gen_seed);
	count = gen_count_req;
	lock.Leave();
	PostCallback(THISBACK(GuiEnable));

	const Vector<int>* sp = nullptr;      // stepped: a nullptr/pointer ternary
	if (!seed.IsEmpty())                  // would be ambiguous in this toolchain
		sp = &seed;
	lock.Enter();
	ses.PrepareGeneration(sp);
	snap_gen_tail.Clear();
	gen_chips.Clear();
	gen_probs.Clear();
	gen_done = 0;
	lock.Leave();

	TimeStop pace;
	int end_holds = 0;                          // tolerated early-END picks (see GEN_END_TOLERANCE)
	while (true) {
		lock.Enter();
		bool run_now = generating && gen_done < count && (!gen_paused || gen_step_q > 0);
		int spd = gen_speed;
		double temp2 = gen_temp;
		if (run_now) {
			Vector<double> dist;
			int pick = ses.GenerationStep(temp2, true, &dist);
			if (pick <= 0) {
				// END sentinel or the 100-step engine cap. A lone END in a
				// still-young stream is usually sampling luck on a skewed
				// distribution, not a real terminus: ignore it — generously
				// while nothing real has been emitted yet, see GEN_EMPTY_BUDGET.
				int tol = gen_chips.IsEmpty() ? GEN_EMPTY_BUDGET : GEN_END_TOLERANCE;
				if (end_holds++ < tol)
					;                           // hold: loop continues, no chip added
				else
					generating = false;
			}
			else {
				end_holds = 0;
				gen_done++;
				if (gen_paused && gen_step_q > 0)
					gen_step_q--;
				gen_chips.Add(PrettyTok(vocab, pick));
				gen_probs.Add(pick < dist.GetCount() ? dist[pick] : 0.0);

				// Panels straight from the fresh cache state.
				VCopy(snap_gen_probs, dist);
				VCopy(snap_gen_tail, ses.GetGeneratedSequence());
				int L = snap_gen_tail.GetCount();
				Vector<int> consumed(L + 1);
				consumed[0] = 0;                        // START sentinel
				for (int i = 0; i < L; i++)
					consumed[i + 1] = snap_gen_tail[i];
				FCopyHiddenRows(max(0, L - 47), L, consumed);
				snap_corpus_next = CorpusNext(snap_gen_tail);
				snap_source = 1;
				snap_show = -1;
			}
		}
		lock.Leave();
		if (!generating)
			break;                        // cancelled (Stop/Reset) or naturally done
		if (!run_now) {
			Thread::Sleep(20);            // idle-hold while paused; cancel stays responsive
			continue;
		}
		PostCallback(THISBACK(PublishSnap));

		if (!gen_paused) {
			int iv = 1000000 / max(1, spd);
			pace.Reset();
			while (pace.Elapsed() < iv && generating)
				Thread::Sleep(1);
		}
	}

	lock.Enter();
	generating = false;
	gen_busy = false;           // only the worker itself may declare it done
	stopped = true;
	lock.Leave();
	PostCallback(THISBACK(GuiReenable));
	PostCallback(THISBACK(PublishSnap));
	PostCallback(THISBACK(RefreshStatus));
}

// Classic generate-all (toggle OFF): one monolithic engine Predict under the
// lock — the v1 behaviour — then a single publish. Predict exposes no
// per-pick probabilities, so chips render untinted in this mode.
void CharGen2Window::BatchGeneration() {
	int count;
	double temp;
	lock.Enter();
	generating = true;
	stopped = false;
	gen_busy = true;
	gen_mode = true;
	count = gen_count_req;
	temp = gen_temp;
	Vector<int> out;
	ses.Predict(out, true, temp, false, count);

	gen_chips.Clear();
	gen_probs.Clear();
	for (int i = 0; i < out.GetCount(); i++)
		gen_chips.Add(PrettyTok(vocab, out[i]));
	gen_done = out.GetCount();
	VCopy(snap_gen_tail, out);
	int L = out.GetCount();
	if (L > 0) {
		Vector<int> consumed(L + 1);
		consumed[0] = 0;                                // START sentinel
		for (int i = 0; i < L; i++)
			consumed[i + 1] = out[i];
		FCopyHiddenRows(max(0, L - 47), L, consumed);
		ses.CopyProbabilities(snap_gen_probs);
	}
	snap_corpus_next = CorpusNext(out);
	snap_source = 1;
	snap_show = -1;

	generating = false;
	gen_busy = false;
	stopped = true;
	lock.Leave();
	PostCallback(THISBACK(GuiReenable));
	PostCallback(THISBACK(PublishSnap));
	PostCallback(THISBACK(RefreshStatus));
}

// UI-thread publisher: copies the locked snapshots into the widgets.
void CharGen2Window::PublishSnap() {
	Vector<double> probs, hidden;
	Vector<int> targets, layer_cols, tokseq, gtail;
	Vector<String> rowlab, gchips, vocabnames;
	Vector<double> gprobs, hist_tail;
	int show = -1, source = 0, hrows = 0, hcols = 0, nsteps = 0;
	int gd = 0, gt = 0, ticks = 0;
	bool gpaused = false;
	double ppl = 0.0, clip = 0.0;
	String corpus_next;
	lock.Enter();
	VCopy(probs, snap_step_probs);
	VCopy(targets, snap_targets);
	VCopy(tokseq, snap_tokseq);
	VCopy(hidden, snap_hidden);
	VCopy(layer_cols, snap_layer_cols);
	VCopy(rowlab, snap_row_lab);
	show = snap_show;
	source = snap_source;
	hrows = snap_hrows;
	hcols = snap_hcols;
	nsteps = snap_nsteps;
	ppl = snap_ppl;
	clip = snap_clip;
	ticks = snap_ticks;
	corpus_next = snap_corpus_next;
	VCopy(gchips, gen_chips);
	VCopy(gprobs, gen_probs);
	VCopy(gtail, snap_gen_tail);
	// The generation distribution REUSES the same local — but only in the
	// generation view. Copying it unconditionally clobbered the step-prob
	// stream during training, failing the training branch's count guard and
	// freezing the prediction panel on stale preview bars.
	if (source == 1)
		VCopy(probs, snap_gen_probs);
	gd = gen_done;
	gt = gen_count_req;
	gpaused = gen_paused;
	for (int i = loss_pub; i < loss_hist.GetCount(); i++)
		hist_tail.Add(loss_hist[i]);
	loss_pub = loss_hist.GetCount();
	lock.Leave();

	if (source == 1) {
		// ---- generation view ----
		// Hidden grid describes the sampled context.
		if (hrows > 0) {
			hidden_grid.Set(hidden, hrows, hcols, layer_cols, rowlab,
			        "sampling — rows are the generated prefix's timesteps; warm/cool = activation sign");
		}
		// Prediction bars: full distribution behind the newest context.
		if (probs.GetCount() >= vocab.GetCount()) {
			Vector<int> ord;
			for (int j = 0; j < vocab.GetCount(); j++)
				ord.Add(j);
			Sort(ord, [&](int a, int b) { return probs[a] > probs[b]; });
			int keep = min(22, ord.GetCount());
			Vector<String> names;
			Vector<double> vals;
			int hi = -1;
			for (int i = 0; i < keep; i++) {
				if (i >= 6 && probs[ord[i]] < 0.01)
					break;
				names.Add(PrettyTok(vocab, ord[i]));
				vals.Add(probs[ord[i]]);
				if (!gtail.IsEmpty() && ord[i] == gtail[gtail.GetCount() - 1])
					hi = i;
			}
			String cap = "context ends \"" + (gtail.IsEmpty() ? "*" : PrettyTok(vocab, gtail[gtail.GetCount() - 1]))
			         + "\"  |  model predicts \"" + (keep ? names[0] : "?") + "\""
			         + (corpus_next.IsEmpty() ? "" : "  |  corpus continues \"" + corpus_next.Mid(0, 24) + "\"");
			next_dist.Set(names, vals, hi, cap, keep ? vals[0] : 1.0);
		}
		// Output pane: the streamed characters.
		if (!gchips.IsEmpty()) {
			Vector<String> onotes;
			onotes.Add(String("generation — ") + IntStr(gd) + "/" + IntStr(gt)
			         + (gpaused ? " characters, PAUSED (Step walks one at a time)" : " characters")
			         + " (tint = pick probability; '_' = space; wheel scrolls)");
			output_pane.Set(onotes, gchips, gprobs);
		}
	}
	else {
		// ---- training view ----
		if (hrows > 0) {
			hidden_grid.Set(hidden, hrows, hcols, layer_cols, rowlab,
			        String("example #") + IntStr(ticks) + " — rows are timesteps of the trained sentence; warm/cool = activation sign");
		}
		if (nsteps > 0 && show >= 0 && probs.GetCount() >= nsteps * vocab.GetCount()) {
			const double* row = &probs[show * vocab.GetCount()];
			Vector<double> vals;
			vals.SetCount(vocab.GetCount());
			for (int j = 0; j < vocab.GetCount(); j++)
				vals[j] = row[j];
			Vector<int> ord;
			for (int j = 0; j < vocab.GetCount(); j++)
				ord.Add(j);
			Sort(ord, [&](int a, int b) { return vals[a] > vals[b]; });
			int keep = min(22, ord.GetCount());
			Vector<String> names;
			Vector<double> bvals;
			int hi = -1;
			bool tgt_shown = false;
			for (int i = 0; i < keep; i++) {
				if (i >= 6 && vals[ord[i]] < 0.01)
					break;
				names.Add(PrettyTok(vocab, ord[i]));
				bvals.Add(vals[ord[i]]);
				if (ord[i] == targets[show]) {
					hi = i;
					tgt_shown = true;
				}
			}
			if (!tgt_shown && targets[show] > 0) {
				names.Add(PrettyTok(vocab, targets[show]));
				bvals.Add(vals[targets[show]]);
				hi = names.GetCount() - 1;
			}
			int prev = show > 0 ? tokseq[show] : -1;   // tokseq[0] = START
			String cap = "after \"" + (prev >= 0 ? PrettyTok(vocab, prev) : "*") + "\""
			         + "  |  model predicts \"" + (keep ? names[0] : "?") + "\""
			         + "  |  truth \"" + PrettyTok(vocab, targets[show]) + "\"";
			next_dist.Set(names, bvals, hi, cap, keep ? bvals[0] : 1.0);
		}
	}

	for (int i = 0; i < hist_tail.GetCount(); i++)
		loss_curve.Add(hist_tail[i]);

	RefreshStatus();
}

// Tab strip -> which page shows (the MiniTransformer pattern, minus hosts).
void CharGen2Window::PageChanged() {
	bool tok = pages.Get() == 1;
	tok_board.Show(tok);
	side_split.Show(!tok);
}

void CharGen2Window::RefreshStatus() {
	double ppl;
	bool stp, gen, gpause;
	int gd, gt, ticks;
	String mdl;
	lock.Enter();
	ppl = snap_ppl;
	stp = stopped;
	gen = generating;
	gpause = gen_paused;
	gd = gen_done;
	gt = gen_count_req;
	ticks = snap_ticks;
	mdl = ModelName();
	lock.Leave();
	// Stepped tag building: nested String/const-char* ternaries are ambiguous.
	String tag;
	if (gen)
		tag = "   [sampling " + IntStr(gd) + "/" + IntStr(gt) + (gpause ? " — paused]" : "]");
	else if (stp)
		tag = "   [idle]";
	String msg = "ppl " + PplStr(ppl) + "   examples " + IntStr(ticks) + "   [" + mdl + "]" + tag;
	status_label.SetText(msg);
}

void CharGen2Window::GuiEnable() {
	train_button.Enable(false);
	stop_button.Enable(true);
	generate_button.Enable(false);
	pause_button.Enable(gen_mode);
	step_button.Enable(gen_mode);
}

void CharGen2Window::GuiReenable() {
	train_button.Enable(true);
	stop_button.Enable(false);
	generate_button.Enable(true);
	pause_button.Enable(false);
	pause_button.SetLabel("Pause");
	step_button.Enable(true);
}

void CharGen2Window::GenerateClick() {
	if (running || generating || gen_busy)
		return;
	bool instant = !gen_stream_opt.GetData();
	// Map the prompt to seed ids on the UI thread (widgets are UI-only),
	// under the live tokenization mode.
	String pr = prompt_edit.Get();
	gen_seed = TokenizeText(pr);
	lock.Enter();
	gen_count_req = instant ? 200 : 200;
	gen_done = 0;
	gen_paused = false;
	gen_step_q = 0;
	generating = true;              // claim before the worker starts
	gen_busy = true;
	stopped = false;
	gen_mode = true;
	lock.Leave();
	if (instant)
		Thread::Start(THISBACK(BatchGeneration));
	else
		Thread::Start(THISBACK(Generation));
}

void CharGen2Window::PauseClick() {
	lock.Enter();
	if (!generating) {
		lock.Leave();
		return;
	}
	gen_paused = !gen_paused;
	bool p = gen_paused;
	lock.Leave();
	pause_button.SetLabel(p ? "Resume" : "Pause");
	PostCallback(THISBACK(RefreshStatus));
}

void CharGen2Window::StepClick() {
	lock.Enter();
	if (!generating) {
		// Idle Step starts a fresh session held in manual mode.
		if (running || gen_busy) {
			lock.Leave();
			return;
		}
		String pr = prompt_edit.Get();
		gen_seed = TokenizeText(pr);
		gen_count_req = 200;
		gen_done = 0;
		gen_paused = true;
		gen_step_q = 0;
		generating = true;
		gen_busy = true;
		stopped = false;
		gen_mode = true;
		lock.Leave();
		pause_button.SetLabel("Resume");
		Thread::Start(THISBACK(Generation));
		return;
	}
	gen_paused = true;
	gen_step_q++;
	lock.Leave();
	pause_button.SetLabel("Resume");
	PostCallback(THISBACK(RefreshStatus));
}

void CharGen2Window::LrSlide() {
	double lr = (double)lr_slide.GetData() * 0.0001;
	lock.Enter();
	ses.SetLearningRate(lr);
	lock.Leave();
	lr_label.SetLabel("learning rate " + FN(lr, 4));
}

void CharGen2Window::TempSlide() {
	double t = (double)temp_slide.GetData() / 100.0;
	lock.Enter();
	gen_temp = t;
	lock.Leave();
	temp_label.SetLabel("sample temperature " + FN(t, 2));
}

void CharGen2Window::SpeedSlide() {
	int s = (int)(double)speed_slide.GetData();
	lock.Enter();
	gen_speed = s;
	lock.Leave();
	speed_label.SetLabel("speed: " + IntStr(s) + " chars/s");
}

void CharGen2Window::ResetClick() {
	DrainWorkers();
	BuildSession();
	ReloadBadge();
	loss_hist.Clear();
	loss_pub = 0;
	FillPreviewSnap();
	PostCallback(THISBACK(RefreshStatus));
}

// ---------------------------------------------------------------------------
// Headless self-test (CHARGEN2_SELFTEST=1 ./bin/CharGen2)
// ---------------------------------------------------------------------------
// Three guards: (1) the engine trains — bucket-mean perplexity must collapse
// on the toy corpus; (2) the streaming path is bit-identical — PrepareGeneration
// + GenerationStep must reproduce Predict(sample=true)'s trajectory exactly
// under an identical seed; (3) every model family initializes and survives a
// short training burst with a sane parameter count.
int CharGen2SelfTest() {
	Cout() << "CharGen2 self-test\n";
	String corpus = GetCharGen2Corpus();
	Cout() << "corpus source: " << GetCharGen2CorpusSource() << "\n";
	Vector<String> lines;
	SplitLines(corpus, lines);
	Vector<String> vocab;
	Vector<int> char_id;
	BuildCharVocab(lines, vocab, char_id);
	Cout() << "examples " << lines.GetCount() << ", vocab " << (vocab.GetCount() - 1) << " chars\n";
	if (lines.IsEmpty()) {
		Cout() << "FAIL: empty corpus\n";
		return 1;
	}

	auto make_seq = [&](int sentix) {
		const String& s = lines[sentix];
		int n = min(s.GetLength(), 98);
		Vector<int> seq(n);
		for (int i = 0; i < n; i++) {
			int id = char_id[(unsigned char)s[i]];
			seq[i] = id >= 0 ? id : 0;
		}
		return seq;
	};

	int fail = 0;

	// (1) convergence + (2) trajectory identity on LSTM
	{
		SeedRandom(20270101);
		RecurrentSession ses;
		String js_str = "{\n\t\"generator\":\"lstm\",\n\t\"hidden_sizes\":[20,20],"
		                "\n\t\"letter_size\":5,\n\t\"use_tokenization\":false,"
		                "\n\t\"regc\":0.000001,\n\t\"learning_rate\":0.01,\n\t\"clipval\":5.0\n}";
		ValueMap js = ParseJSON(js_str);
		ses.Load(js);
		ses.SetInputSize(vocab.GetCount());
		ses.SetOutputSize(vocab.GetCount());
		ses.Init();
		Cout() << "LSTM params: " << CommaInt(ses.ParamCount()) << "\n";

		double first_sum = 0.0, last_sum = 0.0;
		int fc = 0, lc = 0;
		const int TICKS = 1200;
		for (int t = 0; t < TICKS; t++) {
			ses.Learn(make_seq((int)Random(lines.GetCount())));
			double p = ses.GetPerplexity();
			if (!isfinite(p))
				continue;
			if (t < 150) { first_sum += p; fc++; }
			if (t >= TICKS - 150) { last_sum += p; lc++; }
			if (t % 300 == 0)
				Cout() << "  tick " << t << " ppl " << FN(p, 3) << "\n";
		}
		double fm = fc ? first_sum / fc : 1e9;
		double lm = lc ? last_sum / lc : 1e9;
		Cout() << "mean ppl first150=" << FN(fm, 3) << " last150=" << FN(lm, 3) << "\n";
		if (!(lm < fm * 0.5)) {
			Cout() << "FAIL: perplexity did not collapse (first " << FN(fm, 3)
			     << " -> last " << FN(lm, 3) << ")\n";
			fail = 1;
		}

		// Bit-identity: same seed -> Predict and the streaming path agree.
		const double TEMP = 0.8;
		Vector<int> A;
		SeedRandom(42);
		ses.Predict(A, true, TEMP, false, 40);
		SeedRandom(42);
		ses.PrepareGeneration(nullptr);
		Vector<int> B;
		for (int k = 0; k < 40; k++) {
			int id = ses.GenerationStep(TEMP, true);
			if (id <= 0)
				break;
			B.Add(id);
		}
		bool same = A.GetCount() == B.GetCount();
		for (int i = 0; same && i < A.GetCount(); i++)
			same = A[i] == B[i];
		Cout() << "trajectory identity: Predict=" << A.GetCount() << " steps, streamed="
		     << B.GetCount() << " steps -> " << (same ? "IDENTICAL" : "DIVERGED") << "\n";
		if (!same) {
			Cout() << "FAIL: streaming generation is not bit-identical to Predict\n";
			fail = 1;
		}
	}

	// (3) Family smokes: init, train briefly, param sanity — every
	// generator CharGen2 can build, in era order.
	{
		// RNN·relu smoke uses clipval 1.0 for the same reason BuildSession
		// does: plain ReLU recurrence saturates into a winner-take-all
		// softmax (p -> exactly 0 on some targets => log2(0) = inf lockup)
		// under +-5 per-element gradient clipping. Bounded-derivative tanh
		// and the gated families are fine at 5.0.
		struct SmokeCfg { const char* gen; const char* clip; };
		SmokeCfg cfgs[5] = {
			{ "tanh_rnn", "5.0" },   // 1986 cell
			{ "lstm",     "5.0" },   // 1997
			{ "gru",      "5.0" },   // 2014
			{ "highway",  "5.0" },   // 2016
			{ "rnn",      "1.0" },   // Karpathy-style ReLU
		};
		for (int g = 0; g < 5; g++) {
			SeedRandom(7);
			RecurrentSession ses;
			String js_str = String("{\n\t\"generator\":\"") + cfgs[g].gen + "\",\n\t\"hidden_sizes\":[20,20],"
			                  + "\n\t\"letter_size\":5,\n\t\"use_tokenization\":false,"
			                  + "\n\t\"regc\":0.000001,\n\t\"learning_rate\":0.01,\n\t\"clipval\":" + String(cfgs[g].clip) + "\n}";
			ValueMap js = ParseJSON(js_str);
			ses.Load(js);
			ses.SetInputSize(vocab.GetCount());
			ses.SetOutputSize(vocab.GetCount());
			ses.Init();
			int pc = ses.ParamCount();
			// 600 ticks, EVERY tick's perplexity checked finite: a confident
			// softmax can underflow the target probability to exactly 0 deep
			// into training (the pre-clamp engine pinned ppl at inf there and
			// it never recovered — the GUI showed "ppl inf" with fine weights).
			// The engine now clamps the reported log term; this guard proves
			// the metric stays honest for the whole run, not just the first 40.
			int bad = -1;
			for (int t = 0; t < 600 && bad < 0; t++) {
				ses.Learn(make_seq((int)Random(lines.GetCount())));
				if (!isfinite(ses.GetPerplexity()))
					bad = t;
			}
			double p = ses.GetPerplexity();
			Cout() << String(cfgs[g].gen) << "(clip=" << cfgs[g].clip
			     << ") params " << pc << ", ppl after 600 ticks " << FN(p, 3)
			     << (bad >= 0 ? ", FIRST NON-FINITE @" + IntStr(bad) : ", all finite") << "\n";
			if (pc <= 0 || !isfinite(p) || bad >= 0) {
				Cout() << "FAIL: " << cfgs[g].gen << " session unhealthy\n";
				fail = 1;
			}
		}
	}

	// (4) Syllable-token-mode smoke: the ported vowel-group tokenizer yields
	// a compact vocabulary under the reserved-sentinel convention, and an
	// LSTM trained on it collapses like the char-level path does.
	{
		Vector<String> svocab;
		BuildSyllVocab(lines, svocab);
		Cout() << "syllable vocab " << (svocab.GetCount() - 1) << " tokens\n";
		bool has_space = false;
		for (int i = 1; i < svocab.GetCount(); i++)
			if (svocab[i] == " ")
				has_space = true;
		bool vok = svocab.GetCount() >= 5 && svocab[0] == "*" && has_space;
		if (!vok) {
			Cout() << "FAIL: syllable vocabulary malformed (count=" << svocab.GetCount()
			     << ", first=" << svocab[0] << ", space token present=" << (has_space ? "y" : "n") << ")\n";
			fail = 1;
		}
		auto syl_seq = [&](int sentix) {
			const String& s = lines[sentix];
			Vector<int> toks;
			TokenizeSyllLook(s, svocab, toks);
			int n = min(toks.GetCount(), 98);
			ASSERT(n >= 1);
			Vector<int> seq(n);
			for (int i = 0; i < n; i++)
				seq[i] = toks[i];
			return seq;
		};
		SeedRandom(20270102);
		RecurrentSession ses;
		String js_str = "{\n\t\"generator\":\"lstm\",\n\t\"hidden_sizes\":[20,20],"
		                "\n\t\"letter_size\":5,\n\t\"use_tokenization\":false,"
		                "\n\t\"regc\":0.000001,\n\t\"learning_rate\":0.01,\n\t\"clipval\":5.0\n}";
		ValueMap js = ParseJSON(js_str);
		ses.Load(js);
		ses.SetInputSize(svocab.GetCount());
		ses.SetOutputSize(svocab.GetCount());
		ses.Init();
		double first_sum = 0.0, last_sum = 0.0;
		int fc = 0, lc = 0, bad = -1;
		const int STICKS = 600;
		for (int t = 0; t < STICKS; t++) {
			ses.Learn(syl_seq((int)Random(lines.GetCount())));
			double p = ses.GetPerplexity();
			if (!isfinite(p)) {
				bad = t;
				continue;
			}
			if (t < 100) { first_sum += p; fc++; }
			if (t >= STICKS - 100) { last_sum += p; lc++; }
		}
		double fm = fc ? first_sum / fc : 1e9;
		double lm = lc ? last_sum / lc : 1e9;
		Cout() << "syllable-LSTM params " << ses.ParamCount() << ", ppl first100=" << FN(fm, 3)
		     << " last100=" << FN(lm, 3) << (bad >= 0 ? ", FIRST NON-FINITE @" + IntStr(bad) : ", all finite") << "\n";
		if (!(lm < fm * 0.5) || bad >= 0) {
			Cout() << "FAIL: syllable-mode LSTM unhealthy or not converging\n";
			fail = 1;
		}
	}

	Cout() << (fail ? "SELFTEST FAILED\n" : "ALL CHECKS PASSED\n");
	return fail;
}