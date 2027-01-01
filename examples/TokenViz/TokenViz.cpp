#include "TokenViz.h"

namespace {

// Quantized tint steps for the frequency bars and chips — Color has no
// component accessors in this toolchain, so interpolated tints go through a
// small palette instead of lerp math (same trick the output panes use).
const Color CTINT[5] = {
	Color(238, 240, 246), Color(214, 222, 238), Color(178, 194, 224), Color(134, 160, 205), Color(84, 118, 176)
};

int TintStep(double ratio) {
	if (ratio <= 0.0) return 0;
	int s = (int)(ratio * 5.0);
	if (s < 1) s = 1;
	if (s > 4) s = 4;
	return s;
}

String TokLabel(const Vector<String>& vocab, int id) {
	// Space tokens render as an unmistakable wide '_' chip everywhere (an
	// empty-looking label reads as a rendering bug — same rule as the output
	// panes). Both the raw " " vocab entry and a pre-mapped "_" hit this.
	if (id < 0 || id >= vocab.GetCount())
		return "?";
	String s = vocab[id];
	return (s == " " || s == "_") ? "_" : s;
}

// Cell value encoding: comma-separated token ids ("12,3,5"). The Display
// objects resolve labels/tints through the shared ctx, so the cell stays a
// plain sortable Value. Manual digit loop — Atoi/Mid do not exist here.
Vector<int> DecodeIds(const String& v) {
	Vector<int> ids;
	int cur = 0;
	bool any = false;
	for (int i = 0; i <= v.GetLength(); i++) {
		char c = i < v.GetLength() ? v[i] : ',';
		if (c >= '0' && c <= '9') {
			cur = cur * 10 + (c - '0');
			any = true;
		}
		else if (c == ',' || i == v.GetLength()) {
			if (any)
				ids.Add(cur);
			cur = 0;
			any = false;
		}
	}
	return ids;
}

// Shared by Paint and GetStdSize; text measuring goes through
// ExtGetSmartTextSize (what the framework's own StdDisplay uses), so no
// Draw reference is needed on the size path.
void ChipLayout(const Vector<int>& ids, const TokenVizCtx& ctx,
                Font& fnt, Vector<int>& xs, Vector<int>& ws) {
	const int sep_w = 1;                 // thin rule between adjacent chips
	xs.Clear();
	ws.Clear();
	int x = 4;
	for (int k = 0; k < ids.GetCount(); k++) {
		String lab = TokLabel(*ctx.vocab, ids[k]);
		int tw = GetSmartTextSize(lab, fnt, INT_MAX).cx + 10;
		if (lab == "_" && tw < 24)
			tw = 24;
		xs.Add(x);
		ws.Add(tw);
		x += tw + sep_w;
	}
}

// One-or-more token chips with occurrence-proportional tints, drawn as a
// real ArrayCtrl cell display (GetStdSize drives the column autosize).
class ChipDisplay : public Display {
	const TokenVizCtx* ctx;
public:
	ChipDisplay(const TokenVizCtx& c) : ctx(&c) {}

	virtual void PaintBackground(Draw& w, const Rect& r, const Value& q,
	                             Color ink, Color paper, dword style) const {
		w.DrawRect(r, paper);
	}
	virtual void Paint(Draw& w, const Rect& r, const Value& q,
	                   Color ink, Color paper, dword style) const {
		Font fnt = SansSerifZ(11);
		int ch_h = fnt.GetHeight() + 6;
		Vector<int> ids = DecodeIds(AsString(q));
		Vector<int> xs, ws;
		ChipLayout(ids, *ctx, fnt, xs, ws);
		int cy = r.top + (r.Height() - ch_h) / 2;
		for (int k = 0; k < ids.GetCount(); k++) {
			double ratio = ids[k] < ctx->counts->GetCount() ?
				(double)(*ctx->counts)[ids[k]] / ctx->cmax : 0;
			w.DrawRect(xs[k] + r.left, cy, ws[k], ch_h, CTINT[TintStep(ratio)]);
			w.DrawText(xs[k] + r.left + 5, cy + 2, TokLabel(*ctx->vocab, ids[k]), fnt, ink);
			if (k + 1 < ids.GetCount())
				w.DrawLine(xs[k] + r.left + ws[k], cy + 1,
				           xs[k] + r.left + ws[k], cy + ch_h - 2, 1,
				           Color(150, 152, 160));
		}
	}
	virtual Size GetStdSize(const Value& q) const {
		Font fnt = SansSerifZ(11);
		int ch_h = fnt.GetHeight() + 6;
		Vector<int> ids = DecodeIds(AsString(q));
		Vector<int> xs, ws;
		ChipLayout(ids, *ctx, fnt, xs, ws);
		int total = 8;
		for (int k = 0; k < ws.GetCount(); k++)
			total += ws[k] + 1;
		return Size(max(total, 40), ch_h + 6);
	}
};

// Frequency bar cell: value is the normalized count (double 0..1).
class BarDisplay : public Display {
public:
	virtual void Paint(Draw& w, const Rect& r, const Value& q,
	                   Color ink, Color paper, dword style) const {
		double frac = Clamp((double)q, 0.0, 1.0);   // StatusBar's cast idiom
		int bw = (int)(frac * (r.Width() - 8));
		if (bw > 0)
			w.DrawRect(r.left + 4, r.top + (r.Height() - 8) / 2, max(bw, 2), 8, Color(120, 150, 200));
	}
};

}

TokenBoard::TokenBoard() {
	ctx.vocab = &vocab;
	ctx.counts = &counts;

	static ChipDisplay chip_disp(ctx);
	static BarDisplay  bar_disp;

	vocab_list.AddColumn("id");
	vocab_list.AddColumn("token").SetDisplay(chip_disp);
	vocab_list.AddColumn("count");
	vocab_list.AddColumn("frequency").SetDisplay(bar_disp);

	words_list.AddColumn("word");
	words_list.AddColumn("tokens").SetDisplay(chip_disp);
	words_list.ColumnWidths("4 5");   // full-word column narrower than the chips column

	split.Horz(vocab_list, words_list);
	split.SetPos(4200);            // ~42% vocabulary / 58% words initially

	Add(split);                    // without this the lists hang off nothing
}

// Captions: custom-painted because framework text widgets render blank in
// this shell (see header note). The split strip is positioned under them.
void TokenBoard::Paint(Draw& w) {
	Font tf = SansSerif(13);
	tf.Bold();
	w.DrawText(8, 4, title.IsEmpty() ? String("input tokenization") : title,
	           tf, Color(30, 30, 40));
	if (!source_line.IsEmpty()) {
		int h1 = SansSerif(13).GetHeight() + 6;
		w.DrawText(8, 4 + h1, source_line, SansSerif(12), Color(110, 112, 120));
	}
}

void TokenBoard::Layout() {
	Ctrl::Layout();
	Size sz = GetSize();
	int h1 = SansSerif(13).GetHeight() + 6;
	int h2 = SansSerif(12).GetHeight() + 4;
	int top = 6 + h1 + h2;
	split.SetRect(0, top, sz.cx, max(sz.cy - top, 10));
}

void TokenBoard::SetTokens(const String& src_, const Vector<String>& vocab_, const Vector<int>& idx_) {
	source_line = src_;
	// Vector is move-only in this toolchain — copy element by element.
	vocab.Clear();
	for (int i = 0; i < vocab_.GetCount(); i++)
		vocab.Add(vocab_[i]);
	counts.SetCount(vocab.GetCount());
	for (int i = 0; i < counts.GetCount(); i++)
		counts[i] = 0;
	for (int i = 0; i < idx_.GetCount(); i++) {
		int id = idx_[i];
		if (id >= 0 && id < counts.GetCount())
			counts[id]++;
	}
	double cmax = 1;
	int total_occ = 0;
	for (int i = 0; i < counts.GetCount(); i++) {
		total_occ += counts[i];
		if (counts[i] > cmax)
			cmax = counts[i];
	}
	ctx.cmax = cmax;
	source_line = String(src_) + " — " + IntStr(vocab.GetCount())
	            + " distinct tokens, " + IntStr(total_occ) + " occurrences";

	// Fill the vocabulary list (its own scroll area now).
	vocab_list.Clear();
	for (int i = 0; i < vocab.GetCount(); i++) {
		vocab_list.Add();
		int row = vocab_list.GetCount() - 1;
		vocab_list.Set(row, 0, i);
		vocab_list.Set(row, 1, IntStr(i));                  // encoded id(s)
		vocab_list.Set(row, 2, counts[i]);
		vocab_list.Set(row, 3, (double)counts[i] / cmax);  // bar fraction
	}
	RefreshLayout();
}

void TokenBoard::SetWords(const Vector<Vector<int>>& words_) {
	words_list.Clear();
	for (int i = 0; i < words_.GetCount(); i++) {
		const Vector<int>& w = words_[i];
		if (w.IsEmpty())
			continue;
		words_list.Add();
		int row = words_list.GetCount() - 1;
		String whole;
		String enc;
		for (int k = 0; k < w.GetCount(); k++) {
			whole += vocab[w[k]];          // syllables concatenate back to the word
			if (k)
				enc += ",";
			enc += IntStr(w[k]);
		}
		words_list.Set(row, 0, whole);
		words_list.Set(row, 1, enc);
	}
	RefreshLayout();
}

// A token label counts as punctuation when it is a single non-alphanumeric
// byte-run (ASCII check leaves multibyte specials like £ ¤ ‚ ¸ in the set,
// which is what we want). Punctuation closes the current word and becomes
// its own single-token group — it is already its own TOKEN by tokenizer
// design; the old grouping only glued it onto the preceding word because
// breaks happened at spaces alone.
static bool IsPunctLabel(const String& s) {
	if (s.GetLength() != 1)
		return false;
	char c = s[0];
	if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'))
		return false;
	return c >= 33;                  // skip control bytes; printable specials qualify
}

void GroupWords(const Vector<int>& idx, const Vector<String>& vocab,
                const String& space_label, Vector<Vector<int>>& out) {
	out.Clear();
	int space_id = -1;
	for (int i = 0; i < vocab.GetCount(); i++) {
		if (vocab[i] == space_label) {
			space_id = i;
			break;
		}
	}
	bool in_word = false;
	for (int i = 0; i < idx.GetCount(); i++) {
		int id = idx[i];
		if (id < 0 || id >= vocab.GetCount())
			continue;
		if (id == space_id) {
			in_word = false;          // closes the current word; empty groups never appear
			continue;
		}
		if (IsPunctLabel(vocab[id])) {
			in_word = false;          // a comma is not part of the word before it
			out.Add();                // its own one-token group — visible, never dropped
			out.Top().Add(id);
			continue;
		}
		if (!in_word) {
			out.Add();               // default-constructed slot, filled below
			in_word = true;
		}
		out.Top().Add(id);           // Top() is always the word being built
	}
}