#include "TokenViz.h"

namespace {

// Quantized tint steps for the frequency bars — Color has no component
// accessors in this toolchain, so interpolated tints go through a small
// palette instead of lerp math (same trick the output panes use).
static const Color CTINT[5] = {
	Color(238, 240, 246), Color(214, 222, 238), Color(178, 194, 224), Color(134, 160, 205), Color(84, 118, 176)
};

static int TintStep(double ratio) {
	if (ratio <= 0.0) return 0;
	int s = (int)(ratio * 5.0);
	if (s < 1) s = 1;
	if (s > 4) s = 4;
	return s;
}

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
	scroll_y = 0;
}

void TokenBoard::SetWords(const Vector<Vector<int>>& words_) {
	words.Clear();
	// Vector is move-only AND copy-deleted in this toolchain, and Move() does
	// not exist here either — append default slots and fill them in place.
	for (int i = 0; i < words_.GetCount(); i++) {
		words.Add();
		const Vector<int>& s = words_[i];
		Vector<int>& w = words.Top();
		for (int k = 0; k < s.GetCount(); k++)
			w.Add(s[k]);
	}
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
		if (!in_word) {
			out.Add();               // default-constructed slot, filled below
			in_word = true;
		}
		out.Top().Add(id);           // Top() is always the word being built
	}
}

// Real-Ctrl-signature wheel handler (see header note). Rows are tokens: the
// step is a fixed multiple of the Paint-recorded token-row pitch — at least
// 3 rows per notch so one flick reads as a page-ish move, not a crawl (X11
// zdelta arrives as ±120 per notch; raw-value-as-pixels would teleport).
void TokenBoard::MouseWheel(Point p, int zdelta, dword keyflags) {
	if (!Scrollable())
		return;
	int notch = (zdelta > 0) ? 1 : (zdelta < 0) ? -1 : 0;
	int step = max(lay_row, 1) * 3;    // >= 3 token rows per notch
	scroll_y -= notch * step;
	int range = lay_total - lay_view;
	if (scroll_y < 0)
		scroll_y = 0;
	if (scroll_y > range)
		scroll_y = range;
	Refresh();
}

// Visible-scrollbar interaction: press anywhere in the right gutter jumps the
// view there (click position treated as the wanted viewport centre); the drag
// keeps following until release. No capture API needed — this Ctrl delivers
// LeftDrag to the control that took the LeftDown.
// Note: this toolchain's Point<int> exposes .x/.y (no .cx/.cy aliases).
void TokenBoard::LeftDown(Point p, dword keyflags) {
	if (!Scrollable() || p.x < GetSize().cx - SB_W)
		return;
	sb_drag = true;
	ScrollTo((double)p.y / (double)lay_view);
}

void TokenBoard::LeftDrag(Point p, dword keyflags) {
	if (sb_drag)
		ScrollTo((double)p.y / (double)lay_view);
}

void TokenBoard::LeftUp(Point p, dword keyflags) {
	sb_drag = false;
}

void TokenBoard::ScrollTo(double frac) {
	if (!Scrollable()) {
		scroll_y = 0;
		return;
	}
	int range = lay_total - lay_view;
	int sy = (int)(frac * (double)range);
	if (sy < 0)
		sy = 0;
	if (sy > range)
		sy = range;
	if (sy != scroll_y) {
		scroll_y = sy;
		Refresh();
	}
}

void TokenBoard::Paint(Draw& d) {
	Size sz = GetSize();
	int W = sz.cx, H = sz.cy;
	int Wc = W - SB_W;   // content width; the right gutter hosts the scrollbar
	Font head_f = SansSerif(13);
	Font note_f = SansSerif(12);
	Font chip_f = SansSerifZ(11);
	Color ink(30, 30, 40);
	Color dim(110, 112, 120);
	const int m = 8;
	int ch_h = chip_f.GetHeight() + 6;
	int row_pitch = ch_h + 4;

	if (vocab.IsEmpty()) {
		d.DrawText(m, m, "no corpus loaded", note_f, ink);
		return;
	}

	// ---- layout (two-pass like the output TokenPane: wrap decisions made
	// once so off-screen rows stay consistent and the wheel clamp is exact) ----
	int title_h   = head_f.GetHeight() + 4;
	int src_h     = source_line.IsEmpty() ? 0 : note_f.GetHeight() + 4;
	int sec_h     = note_f.GetHeight() + 8;
	int vocab_hdr = m + title_h + src_h;
	int vocab_top = vocab_hdr + sec_h;
	int vocab_rows = vocab.GetCount();
	int after_vocab = vocab_top + vocab_rows * row_pitch;
	int words_top = after_vocab + sec_h;

	const int sep_w = 1, word_gap = 8;
	// Space tokens render as an unmistakable wide '_' chip everywhere (an
	// empty-looking label reads as a rendering bug — same rule as the output
	// panes). Both the raw " " vocab entry and a pre-mapped "_" hit this.
	auto disp = [&](int id) -> String {
		return (vocab[id] == " " || vocab[id] == "_") ? "_" : vocab[id];
	};
	auto tokw = [&](int id) {
		int w = GetTextSize(disp(id), chip_f).cx + 10;
		if (disp(id) == "_")
			w = max(w, 24);
		return w;
	};
	// Flatten the word groups into chip events with word-start markers.
	Vector<int> ev_id;
	Vector<bool> ev_ws;
	for (int i = 0; i < words.GetCount(); i++) {
		for (int k = 0; k < words[i].GetCount(); k++) {
			ev_id.Add(words[i][k]);
			ev_ws.Add(k == 0);
		}
	}
	Vector<int> lw_s, lw_e;         // event ranges per wrapped line
	int xw = 0;
	for (int k = 0; k < ev_id.GetCount(); k++) {
		int tw = tokw(ev_id[k]);
		int need = tw + (lw_s.IsEmpty() ? 0 : (ev_ws[k] ? word_gap : sep_w));
		if (!lw_s.IsEmpty() && xw + need > Wc - 2 * m) {
			lw_s.Add(k);
			lw_e.Add(k);
			xw = tw;
		}
		else {
			if (lw_s.IsEmpty()) {
				lw_s.Add(k);
				lw_e.Add(k);
				xw = tw;
			}
			else {
				lw_e[lw_e.GetCount() - 1] = k;
				xw += need;
			}
		}
	}
	int word_lines = lw_s.GetCount();
	int total_h    = words_top + word_lines * row_pitch + m;
	lay_total = total_h;   // content extent
	lay_view  = H;         // page size = visible-area height
	lay_row   = row_pitch; // one token row in pixels (wheel stepping unit)
	if (scroll_y > total_h - H)
		scroll_y = max(0, total_h - H);

	// ---- paint ----
	int total_occ = 0;
	double cmax = 1;
	for (int i = 0; i < counts.GetCount(); i++) {
		total_occ += counts[i];
		if (counts[i] > cmax)
			cmax = counts[i];
	}

	// Headers scroll with their content and cull off-screen (they used to stay
	// pinned while rows slid underneath them — the collision read as garbled
	// overlapping text at the top of a scrolled view).
	int y = m - scroll_y;
	auto vis = [&](int yy, int hh) { return yy > -hh && yy < H; };
	if (vis(y, title_h))
		d.DrawText(m, y, title.IsEmpty() ? "input tokens" : title, head_f, ink);
	y += title_h;
	if (!source_line.IsEmpty()) {
		if (vis(y, src_h))
			d.DrawText(m, y, source_line, note_f, dim);
		y += src_h;
	}

	// Vocabulary section: id | chip | count + proportional bar.
	int vy = vocab_hdr - scroll_y;
	if (vis(vy, sec_h))
		d.DrawText(m, vy, String("vocabulary — ") + IntStr(vocab.GetCount())
		          + " distinct tokens, " + IntStr(total_occ) + " occurrences", note_f, ink);
	int id_w = 34;
	int cnt_x = m + id_w + 100;
	int bar_x = cnt_x + 44;
	int bar_max_w = max(10, Wc - m - bar_x);
	for (int i = 0; i < vocab_rows; i++) {
		int ry = vocab_top + i * row_pitch - scroll_y;
		if (ry > H || ry + ch_h < 0)
			continue;
		d.DrawText(m, ry + 2, IntStr(i), note_f, dim);
		int tw = tokw(i);
		// Plain-int overload: the Rect(x,y,a,b) ctor takes CORNER coords in
		// this U++ build — passing width/height there paints giant bands
		// (the documented MiniTransformer pipeline-map trap).
		d.DrawRect(m + id_w, ry, tw, ch_h, CTINT[TintStep((double)counts[i] / cmax)]);
		d.DrawText(m + id_w + 5, ry + 2, disp(i), chip_f, ink);
		d.DrawText(cnt_x, ry + 2, IntStr(counts[i]), note_f, ink);
		int bw = (int)((double)counts[i] / cmax * bar_max_w);
		if (bw > 0)
			d.DrawRect(bar_x, ry + 3, max(bw, 2), ch_h - 6, Color(120, 150, 200));
	}

	// Words section: chip runs with wider boundaries between words.
	int wy = after_vocab - scroll_y;
	if (vis(wy, sec_h))
		d.DrawText(m, wy, String("words — ") + IntStr(words.GetCount())
		          + " groups split at space tokens", note_f, ink);
	for (int r = 0; r < word_lines; r++) {
		int ry = words_top + r * row_pitch - scroll_y;
		if (ry > H || ry + ch_h < 0)
			continue;
		int x = m;
		for (int k = lw_s[r]; k <= lw_e[r]; k++) {
			bool ws = ev_ws[k];
			int gap = (k > lw_s[r]) ? (ws ? word_gap : sep_w) : 0;
			if (gap > 0) {
				int dx = x - gap / 2 - 1;
				d.DrawLine(dx, ry + 1, dx, ry + ch_h - 2, 1,
				           ws ? Color(60, 62, 70) : Color(150, 152, 160));
			}
			int tw = tokw(ev_id[k]);
			d.DrawRect(x, ry, tw, ch_h, CTINT[TintStep((double)counts[ev_id[k]] / cmax)]);
			d.DrawText(x + 5, ry + 2, disp(ev_id[k]), chip_f, ink);
			x += tw + gap;
		}
	}

	// Visible vertical scrollbar in the reserved right gutter — wheel alone
	// gave no affordance ("cannot scroll" was the report), so the thumb is
	// drawn and draggable (LeftDown/LeftDrag above).
	if (Scrollable()) {
		d.DrawRect(W - SB_W, 0, SB_W, H, Color(243, 244, 248));
		int th = (int)((double)H * (double)H / (double)total_h);
		if (th < 24) th = 24;
		if (th > H) th = H;
		int range = total_h - H;
		int ty = range > 0 ? scroll_y * (H - th) / range : 0;
		d.DrawRect(W - SB_W + 2, ty + 1, SB_W - 5, th - 2,
		           sb_drag ? Color(110, 125, 165) : Color(158, 164, 182));
	}
}