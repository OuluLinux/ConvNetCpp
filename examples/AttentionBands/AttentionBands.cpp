#include "AttentionBands.h"

#include <math.h>

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

// U++ Format() has no float conversions; snprintf keeps numeric output exact.
static String FN(double v, int nd) {
	char b[64];
	snprintf(b, sizeof(b), "%.*f", nd, v);
	return b;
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

// 1px border rect at an arbitrary position (same DrawRect-overload hazard:
// the four-int Rect constructor takes CORNER coordinates, not x/y/w/h).
static void BoxAt(Draw& d, int x, int y, int cx, int cy, Color c) {
	d.DrawRect(x, y, cx, 1, c);
	d.DrawRect(x, y + cy - 1, cx, 1, c);
	d.DrawRect(x, y, 1, cy, c);
	d.DrawRect(x + cx - 1, y, 1, cy, c);
}

// This toolchain's U++ Vector is move-only (copy assignment deleted), so
// snapshot copies go through here instead of operator=.
template<class T> static void VCopy(Vector<T>& dst, const Vector<T>& src) {
	dst.SetCount(src.GetCount());
	for (int i = 0; i < src.GetCount(); i++)
		dst[i] = src[i];
}

// The corpus tokenizes whitespace runs into a literal " " entry; on screen an
// empty string looks like a bug, so display it as "_" instead.
static String PrettyTok(const String& tok) {
	for (int i = 0; i < tok.GetCount(); i++)
		if (tok[i] != ' ' && tok[i] != '\t')
			return tok;
	return "_";
}

// Parameter-count nameplate formatting: comma-grouped exact count, the
// "7B"-culture human scale, and adaptive percent strings for tiny ratios.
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

// Attention heatmap colormap: navy -> orange -> pale gold over gamma-spread
// probability values (masked cells are drawn as flat dark grey).
static Color AttnColor(double p) {
	double t = pow(DClamp(p, 0.0, 1.0), 0.38);
	const int A[3] = { 18,  24,  68 };
	const int B[3] = { 196, 88,  34 };
	const int C[3] = { 255, 214, 110 };
	const int* lo; const int* hi; double u;
	if (t < 0.5) { lo = A; hi = B; u = t * 2.0; }
	else         { lo = B; hi = C; u = (t - 0.5) * 2.0; }
	return Color(lo[0] + (int)((hi[0] - lo[0]) * u),
	             lo[1] + (int)((hi[1] - lo[1]) * u),
	             lo[2] + (int)((hi[2] - lo[2]) * u));
}

static const char* GRAD_NAMES[11] = {
	"Wte", "Wpos", "Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2", "Wh"
};

// ---------------------------------------------------------------------------
// AttentionGrid
// ---------------------------------------------------------------------------

void AttentionGrid::Set(const Vector<double>& m, int n_, const Vector<String>& labels) {
	VCopy(mat, m);
	n = n_;
	VCopy(lab, labels);
	Refresh();
}

void AttentionGrid::Paint(Draw& d) {
	Size sz = GetSize();
	d.DrawRect(sz, White());
	Font fnt = SansSerifZ(9);
	if (!title.IsEmpty())
		d.DrawText(4, 3, title, SansSerifZ(11), Black());
	if (n <= 0 || mat.GetCount() < n * n) {
		if (n > 0)
			d.DrawText(6, sz.cy / 2, "(no window yet)", fnt, Gray());
		return;
	}
	// Label gutters: column tokens along the top edge, row tokens on the left
	int title_h = title.IsEmpty() ? 4 : 18;
	int gut_l = 46, gut_t = title_h + 16;
	int gw = sz.cx - gut_l - 6;
	int gh = sz.cy - gut_t - 6;
	// Per-cell floor: WIN grew to 48 versus MiniTransformer's 12, so the
	// inherited 8px floor would demand a 384px-wide grid and blank the panel
	// outright at the default window size; 6px still reads as distinct
	// coloured cells (the percent text self-disables below 30x14 anyway).
	if (gw < n * 6 || gh < n * 6)
		return;
	int cw = gw / n, ch = gh / n;
	bool banded = band > 0 && band < n;
	for (int r = 0; r < n; r++) {
		String rl = r < lab.GetCount() ? lab[r] : "";
		d.DrawText(2, gut_t + r * ch + (ch - 10) / 2, rl, fnt, Color(80, 80, 88));
		String cl = r < lab.GetCount() ? lab[r] : "";
		d.DrawText(gut_l + r * cw + 1, title_h + 2, cl, fnt, Color(80, 80, 88));
		for (int c = 0; c < n; c++) {
			int x = gut_l + c * cw, y = gut_t + r * ch;
			Color col;
			if (c > r || (banded && c < r - band + 1))
				col = Color(46, 46, 52);          // causally masked or outside the band
			else {
				double p = mat[r * n + c];
				col = AttnColor(p);
				if (cw >= 30 && ch >= 14 && p >= 0.05) {
					String s = FN(p * 100.0, p >= 0.995 ? 0 : 1) + "%";
					Size tsz = GetTextSize(s, fnt);
					d.DrawText(x + (cw - tsz.cx) / 2, y + (ch - tsz.cy) / 2, s, fnt,
					           p > 0.55 ? Color(30, 20, 10) : Color(225, 225, 230));
				}
			}
			d.DrawRect(x, y, cw, ch, col);
			// Sliding-band edge: light outline on the FIRST in-band key of each
			// row so the boundary travels down the matrix as the band slides.
			if (banded && cw >= 5 && ch >= 5 && c == r - band + 1 && c >= 0)
				BoxAt(d, x, y, cw, ch, Color(250, 250, 250));
		}
	}
	FrameBox(d, sz);
}

// ---------------------------------------------------------------------------
// BarList
// ---------------------------------------------------------------------------

void BarList::Set(const Vector<String>& names_, const Vector<double>& vals_, int hi_, const String& caption_, double vmax_, bool pct) {
	VCopy(names, names_);
	VCopy(vals, vals_);
	hi = hi_;
	caption = caption_;
	vmax = vmax_ <= 0.0 ? 1.0 : vmax_;
	pct_mode = pct;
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
	// Wrap the caption into as many lines as it needs at this pane width so
	// narrow splitter positions never clip it; the rows start below the block.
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
	int name_w = 64, val_w = 56;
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
			// Plain-int overload: (x, y, cx, cy). NOT Rect(x, y, cx, cy) —
			// the four-int Rect constructor takes corner coordinates
			// (left, top, right, bottom), which silently draws an inverted
			// band from just under the title down to the hot row.
			d.DrawRect(0, ry - 1, sz.cx, row_h + 1, Color(222, 240, 218));
		d.DrawText(4, ry + (row_h - 10) / 2, names[i], fnt, hot ? DkGreen() : Black());
		double v = vals[i];
		int bw = (int)(v / vmax * bar_w);
		d.DrawRect(bar_x, ry + 2, bw, row_h - 4, hot ? Color(60, 150, 70) : Color(70, 100, 190));
		String vs;
		if (pct_mode)
			vs = FN(v * 100.0, 1) + "%";
		else {
			char b[32];
			snprintf(b, sizeof(b), "%g", v);
			vs = b;
		}
		d.DrawText(bar_x + bar_w + 6, ry + (row_h - 10) / 2, vs, fnt, Gray());
	}
	// Caption lines (drawn after the rows so highlights never cover text)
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
	// Decimate to roughly one point per few pixel columns, averaging each
	// bucket: raw per-step losses are too spiky to read as a trend line, and
	// autoscaling on the smoothed series keeps an early training spike from
	// squashing the whole descent into the bottom of the panel.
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
	double rmin = ymin;               // smoothed minimum before padding
	double pad = (ymax - ymin) * 0.08;
	ymin -= pad; ymax += pad;
	if (rmin >= 0.0 && ymin < 0.0)    // losses are never negative
		ymin = 0.0;
	// Horizontal gridlines with axis labels
	for (int g = 0; g <= 4; g++) {
		double v = ymin + (ymax - ymin) * g / 4.0;
		int gy = t + ph - (int)((v - ymin) / (ymax - ymin) * ph);
		d.DrawLine(l, gy, l + pw, gy, 1, Color(228, 228, 232));
		d.DrawText(2, gy - 5, FN(v, 2), fnt, Gray());
	}
	// Polyline over the smoothed series. NOTE: DrawLine's 5th parameter is
	// the line WIDTH and the color is the 6th — a Color in the width slot
	// converts implicitly and paints a giant default-ink band. Always pass
	// an explicit width here. Coordinates are finite-checked and clamped.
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
	String cur = "loss " + FN(pts.GetCount() ? pts[pts.GetCount() - 1] : 0.0, 4)
	           + "  (" + IntStr(pts.GetCount()) + " steps)";
	d.DrawText(l + 4, t + 2, cur, fnt, Red());
	FrameBox(d, sz);
}

// ---------------------------------------------------------------------------
// CoverageStrip
// ---------------------------------------------------------------------------

void CoverageStrip::Set(const Vector<double>& m, int n_, const String& cap_) {
	VCopy(mat, m);
	n = n_;
	caption = cap_;
	Refresh();
}

void CoverageStrip::Paint(Draw& d) {
	Size sz = GetSize();
	d.DrawRect(sz, White());
	Font fnt = SansSerifZ(9);
	if (!title.IsEmpty())
		d.DrawText(4, 3, title, SansSerifZ(11), Black());
	int y = title.IsEmpty() ? 4 : 20;
	if (!caption.IsEmpty()) {
		d.DrawText(4, y, caption, fnt, DkBlue());
		y += 13;
	}
	if (n <= 0 || mat.GetCount() < n * n) {
		FrameBox(d, sz);
		return;
	}
	int cnt_w = 34;                        // right margin for the count readout
	int bar_x = 8, bar_w = sz.cx - bar_x - cnt_w - 6;
	int rh = (sz.cy - y - 6) / n;
	rh = max(2, min(rh, 14));
	for (int r = 0; r < n; r++) {
		int ry = y + r * rh;
		if (ry + rh > sz.cy - 4)
			break;
		int cnt = 0;
		double ent = 0.0;
		for (int u = 0; u < n; u++) {
			double p = mat[r * n + u];
			if (p > 0.0) {
				cnt++;
				ent -= p * log(p);          // Shannon entropy of the visible set
			}
		}
		int bw = bar_w * cnt / n;
		// Bar LENGTH is structural (which keys are visible — depends only on
		// the band); bar COLOUR carries the live dynamics: normalized in-band
		// attention entropy, dark = sharpened, pale = still-flat distribution.
		// Quantized palette — Color has no component accessors in this
		// toolchain, so tints come from fixed steps, never lerp math.
		static const Color ENTINT[5] = {
			Color(203, 216, 240), Color(168, 190, 228), Color(128, 155, 210), Color(88, 120, 190), Color(48, 84, 158)
		};
		int ei = cnt > 1 ? int(DClamp(1.0 - ent / log((double)cnt), 0.0, 0.999) * 5) : 4;
		d.DrawRect(bar_x, ry, bar_w, rh - 1, Color(240, 240, 244));   // track
		d.DrawRect(bar_x, ry, bw, rh - 1, ENTINT[ei]);                // visible keys
		if (rh >= 10)
			d.DrawText(bar_x + bar_w + 6, ry, IntStr(cnt), fnt, Gray());
	}
	FrameBox(d, sz);
}

// ---------------------------------------------------------------------------
// TokenPane
// ---------------------------------------------------------------------------

void TokenPane::Set(const Vector<String>& notes_, const Vector<String>& toks_, const Vector<double>& tp_) {
	VCopy(notes, notes_);
	VCopy(toks, toks_);
	VCopy(tp, tp_);
	scroll_y = 0;
	Refresh();
}

void TokenPane::MouseWheel(int zdelta, int cx, int cy, dword flags) {
	scroll_y = max(0, scroll_y - zdelta * 48);
	Refresh();
}

void TokenPane::Paint(Draw& d) {
	Size sz = GetSize();
	int W = sz.cx, H = sz.cy;
	Font note_f = SansSerif(12);
	Font chip_f = SansSerifZ(11);
	Color ink(30, 30, 40);
	const int m = 8, sep_w = 1;              // single-pixel divider between chips
	int ch_h = chip_f.GetHeight() + 6;
	// Space tokens render as an unmistakably wide '_' chip so word boundaries
	// are always visible in the stream.
	auto tokw = [&](int k) {
		int w = GetTextSize(toks[k], chip_f).cx + 10;
		if (toks[k] == "_")
			w = max(w, 24);
		return w;
	};
	int pitch = ch_h + 4;

	// Wrap the prose notes first; the token stream starts below them.
	Vector<String> lines;                    // wrapped note lines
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

	// Greedy-wrap the token chips into rows (two passes so off-screen rows
	// still keep the wrap consistent and the wheel clamp is exact).
	double pmax = 1e-9;
	for (int k = 0; k < tp.GetCount(); k++)
		if (tp[k] > pmax)
			pmax = tp[k];
	// Rows are contiguous token ranges: pass 1 finds the line breaks, so no
	// per-row containers are needed (Vector is move-only in this toolchain).
	Vector<int> lstart, lend;
	int xw = 0;
	for (int k = 0; k < toks.GetCount(); k++) {
		int tw = tokw(k);
		if (lstart.IsEmpty() || xw + tw + sep_w > W - 2 * m) {
			lstart.Add(k);                // fresh row starting at k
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
			if (toks[k] == "_")
				fill = Color(213, 214, 226);   // space token: distinct cool-grey chip
			else if (k < tp.GetCount() && tp[k] >= 0)
				fill = PTINT[int(DClamp(tp[k] / pmax, 0, 0.999) * 5)];
			d.DrawRect(x, y, tw, ch_h, fill);
			BoxAt(d, x, y, tw, ch_h, Color(155, 160, 158));
			d.DrawText(x + 5, y + 3, toks[k], chip_f, fill == PTINT[4] ? White() : ink);
			x += tw + sep_w;
		}
	}
	if (toks.IsEmpty())
		d.DrawText(m, stream_top - scroll_y, "(no tokens)", note_f, Gray());
	FrameBox(d, sz);
}

// ---------------------------------------------------------------------------
// AttentionBandsWindow
// ---------------------------------------------------------------------------

AttentionBandsWindow::AttentionBandsWindow() {
	Sizeable().Zoomable();
	SetTitle("AttentionBands example");
	SetRect(0, 0, CTRL_W, CTRL_H);
	running = false;
	stopped = true;

	attn_grid.title = "sliding-window attention (rows=query, cols=key, dark=masked or outside band)";
	coverage.title = "receptive field (visible keys per query row)";
	next_dist.title = "next-token prediction";
	grad_bars.title = "gradient norms (pre-Adam)";
	loss_curve.title = "training loss";

	// Resizable layout: the grid's left pane stacks the heatmap over the
	// coverage strip (their shared row geometry is the comparison that makes
	// the band legible); the right side splits vertically into two rows,
	// each row horizontally into its two panels. Every handle is draggable.
	vleft_col.Vert(attn_grid, coverage);
	hsplit_grid.Horz(vleft_col, vsplit_rows);
	vsplit_rows.Vert(hsplit_top, hsplit_bot);
	hsplit_top.Horz(loss_curve, grad_bars);
	hsplit_bot.Horz(next_dist, output_pane);
	hsplit_grid.SetPos(4500);               // permillage: 45% left-column width
	hsplit_grid.SetMinPixels(0, 340);       // the heatmap needs gutter room
	vleft_col.SetPos(6800);                 // heatmap keeps most of the column
	vleft_col.SetMinPixels(220, 0);
	vsplit_rows.SetPos(5000);
	hsplit_top.SetPos(5000);
	hsplit_bot.SetPos(6000);              // prediction bars get the wider share so captions fit

	// Left control column: the band-width slider IS the experiment; learning
	// rate and reset come along because training still needs them.
	knob_head.SetLabel("experiment knobs");
	ctrl_col.Add(knob_head.LeftPos(6).TopPos(6));
	ctrl_col.Add(lr_label.LeftPos(6).TopPos(24));
	ctrl_col.Add(lr_slide.HSizePosZ(6, 6).TopPos(40, 22));
	ctrl_col.Add(band_label.LeftPos(6).TopPos(70));
	ctrl_col.Add(band_slide.HSizePosZ(6, 6).TopPos(86, 22));
	ctrl_col.Add(speed_label.LeftPos(6).TopPos(116));
	ctrl_col.Add(speed_slide.HSizePosZ(6, 6).TopPos(132, 22));
	reset_button.SetLabel("Reset weights");
	ctrl_col.Add(reset_button.HSizePosZ(6, 6).TopPos(162, 26));
	gen_stream_opt.SetLabel("streaming");
	gen_stream_opt.SetData(1);            // default: the animated streaming sampler

	// Hover tips (Ctrl::Tip feeds this build's global tooltip system)
	knob_head.Tip("Experiment controls: learning rate (upper slider) and the sliding-window band width (lower slider). Hover each slider for details.");
	lr_slide.Tip("Learning rate: step size per update (0 – 0.05). Too high diverges, too low crawls — watch the loss curve.");
	band_slide.Tip("Sliding-window attention (Mistral 7B, Sep 2023): each query attends only to the N most recent keys instead of the whole causal prefix. Watch the bright stripe in the heatmap and the flat-topped coverage bars slide; drag to FULL CAUSAL to restore the 2017 triangle and compare long-range access.");
	speed_slide.Tip("Streaming generation speed in tokens per second. Low = watch the heatmap, coverage bars and prediction panel morph token by token while the sample grows; high = near-instant flood. Read live — dragging mid-stream affects the very next token.");
	reset_button.Tip("Stop training, re-initialize all weights and optimizer moments, clear the loss history. The band width survives — it is experiment setup, not damage.");
	gen_stream_opt.Tip("ON (default): Generate streams token by token — every panel morphs live, and Pause/Step walk the sample manually. OFF: the classic generate-all — one blocking autoregression pass, then the finished text and its final context appear at once.");

	lr_slide.MinMax(0, 500);      lr_slide.SetData(100);    lr_slide <<= THISBACK(LrSlide);
	band_slide.MinMax(1, BandNet::WIN);
	band_slide.SetData(16);
	band_slide <<= THISBACK(BandSlide);
	speed_slide.MinMax(1, 60);    speed_slide.SetData(8);   speed_slide <<= THISBACK(SpeedSlide);
	reset_button << THISBACK(ResetClick);
	LrSlide();
	BandSlide();
	SpeedSlide();

	side_split.Horz(ctrl_col, hsplit_grid);
	side_split.SetPos(1500);               // ~15% controls column
	side_split.SetMinPixels(0, 180);       // labels must stay readable
	// TabCtrl BEFORE the full-area pages underneath it: its Paint fills the
	// body below the strip with an opaque colour, so a later-added TabCtrl
	// would paint over both pages (the documented MiniTransformer trap).
	pages.Add("Panels");
	pages.Add("Tokens");
	pages.WhenSet = THISBACK(PageChanged);
	tok_board.title = "input tokenization — what the syllable tokenizer found in the corpus";
	Add(pages.HSizePos().VSizePos(4, 96));
	const int tab_strip = 30;
	Add(side_split.HSizePos().VSizePos(tab_strip, 96));
	Add(tok_board.HSizePos().VSizePos(tab_strip, 96));
	tok_board.Hide();
	// ATTENTIONBANDS_TAB=<n> picks the startup tab (deterministic screenshots,
	// same role as MINITRANSFORMER_TAB).
	{
		const char* ts = getenv("ATTENTIONBANDS_TAB");
		if (ts && ts[0]) {
			int t = atoi(ts);
			pages.Set(t < 0 ? 0 : (t > 1 ? 1 : t));
		}
	}
	PageChanged();

	// Bottom control strip glued to the window's bottom edge — PuckWorld's
	// BottomPos(bottom-margin, height) idiom, so it tracks any resize.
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
	prompt_edit.Set(String("Alice"));
	stop_button.Enable(false);
	pause_button.Enable(false);            // transport wakes with a stream
	pause_button.Tip("Pause/resume the streaming sample without losing it: the worker holds between tokens, every panel stays live, Resume continues at the slider rate.");
	step_button.Tip("Advance exactly one token (pauses the stream first, or queues one step while paused). Each step republishes every panel — the manual way to walk the model's context window token by token. Works from idle too: starts a fresh paused session.");

	train_button << THISBACK(TrainClick);
	stop_button << THISBACK(StopClick);
	generate_button << THISBACK(GenerateClick);
	pause_button << THISBACK(PauseClick);
	step_button << THISBACK(StepClick);

	Add(param_badge.LeftPos(748, 260).BottomPos(4, 76));
	param_badge.Tip("This network's trainable-parameter count — the \"7B\"/\"27B\"-style number — with ratios against well-known reference models.");
	Add(gen_stream_opt.LeftPos(654).BottomPos(24, 18));   // right next to Step, on the button row
}

// Workers must not outlive the window: Run() returns as soon as the window
// closes, while a Training or (especially paused) Generation loop may still
// be parked mid-iteration. Without this drain the worker keeps reading and
// writing the destroyed object's members (ASAN: stack-use-after-return on
// the window local in main — the "random" corruption crash signature).
AttentionBandsWindow::~AttentionBandsWindow() {
	lock.Enter();
	running = false;
	generating = false;
	gen_paused = false;
	gen_step_q = 0;
	while (!stopped) {
		lock.Leave();
		Thread::Sleep(5);
		lock.Enter();
	}
	lock.Leave();
}

void AttentionBandsWindow::Init() {
	net.Build(GetBandNetCorpus());
	String src = GetBandNetCorpusSource();
	status_label.SetText(Format("corpus=%s, %d windows — press Train", src,
	                            net.corpus_idx.GetCount() - BandNet::WIN));

	// Shared tokenization tab: the net's own vocab/corpus data, so the panel
	// can never disagree with the model.
	tok_board.SetTokens(src, net.vocab, net.corpus_idx);
	{
		Vector<Vector<int>> words;
		GroupWords(net.corpus_idx, net.vocab, " ", words);
		tok_board.SetWords(words);
	}

	// Model-size nameplate: this toy's trainable-parameter count against the
	// reference models the "7B"/"27B" naming culture talks about.
	{
		int np = net.ParamCount();
		struct { const char* name; double n; } refs[] = {
			{ "GPT-2 (124M)",   124e6 },
			{ "7B-class model",   7e9 },
			{ "27B-class model", 27e9 },
		};
		Vector<String> ratios;
		for (int i = 0; i < 3; i++)
			ratios.Add(String("= ") + PctStr(100.0 * np / refs[i].n) + " of " + refs[i].name);
		param_badge.Set("parameters — " + CommaInt(np) + " exact", HumanScale(np), ratios);
	}
	// Output pane: dataset notes as prose, the discovered vocabulary as
	// neutral chips (no probabilities exist before any sampling ran).
	Vector<String> onotes;
	onotes.Add(Format("output — training dataset (%s), found %d tokens:", src, net.V));
	onotes.Add("Era demo (docs/era-demos-roadmap.md): sliding-window attention, the Mistral 7B (Sep 2023) lineage.");
	onotes.Add("The band-width slider confines every query to its N most recent keys; drag it to FULL CAUSAL to restore the 2017 triangle and compare.");
	onotes.Add("Press Train to start; the panels follow a fixed inspect window. Generate samples text into this pane (tint = sampling probability, '_' = space).");
	Vector<String> otoks;
	Vector<double> otp;
	for (int i = 0; i < net.V; i++) {
		otoks.Add(PrettyTok(net.vocab[i]));
		otp.Add(-1.0);
	}
	output_pane.Set(onotes, otoks, otp);

	// Cache token names once for the snapshot widgets
	snap_vocab_names.SetCount(net.V);
	for (int i = 0; i < net.V; i++)
		snap_vocab_names[i] = net.vocab[i];

	// Fill the panels from an untrained network so they are never empty
	lock.Enter();
	InspectPass();
	lock.Leave();
	PublishSnap();
	loss_hist.Clear();
	loss_pub = 0;

	// Auto-training hooks: --train / --train=N CLI args, or
	// ATTENTIONBANDS_DEMO_STEPS=<n>. Bare --train trains until Stop;
	// --train=N stops after N steps (deterministic screenshot capture).
	int demo_steps = 0;
	bool start_train = false;
	const char* ds = getenv("ATTENTIONBANDS_DEMO_STEPS");
	if (ds && ds[0]) {
		demo_steps = atoi(ds);
		start_train = true;
	}
	const Vector<String>& cl = CommandLine();
	for (int i = 0; i < cl.GetCount(); i++) {
		if (cl[i] == "--train") {
			demo_steps = 0;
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
	if (start_train)
		TrainClick();
}

void AttentionBandsWindow::TrainClick() {
	if (running)
		return;
	// Claim atomically under the lock: without this, a Train clicked in the
	// gap between Generate's Thread::Start and its GuiEnable postback would
	// run BOTH workers over the shared caches at once. stopped=false at claim
	// time also keeps ResetClick's drain-wait from slipping through a worker
	// that has not started yet.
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

void AttentionBandsWindow::StopClick() {
	lock.Enter();
	running = false;
	generating = false;
	lock.Leave();
}

void AttentionBandsWindow::Training() {
	lock.Enter();
	running = true;
	stopped = false;
	gen_mode = false;               // training owns the GUI enable state, not generation
	lock.Leave();
	PostCallback(THISBACK(GuiEnable));
	TimeStop ts;
	int iter = 0;
	int demo_steps = demo_step_limit;   // Init resolved env/CLI once; worker just reads it

	while (true) {
		lock.Enter();
		bool go = running;
		bool peeked = false;
		if (go) {
			int max_start = max(0, net.corpus_idx.GetCount() - BandNet::WIN - 1);
			net.TrainStep((int)Random(max_start + 1));
			iter++;
			if (loss_hist.GetCount() < 8000)
				loss_hist.Add(net.last_loss);
			if (ts.Elapsed() >= 250) {
				ts.Reset();
				InspectPass();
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
			continue;
		}
		Thread::Sleep(1);
	}

	lock.Enter();
	stopped = true;
	lock.Leave();
	PostCallback(THISBACK(GuiReenable));
	PostCallback(THISBACK(PublishSnap));
	PostCallback(THISBACK(RefreshStatus));
}

// Runs on the worker thread with lock held, between AdamSteps (gradients are
// exactly zero there because AdamStep zeroes them). One forward+backward on
// the fixed inspect window fills every display snapshot; the gradients it
// produced are zeroed again afterwards so the training trajectory is
// bit-identical to plain TrainStep looping.
void AttentionBandsWindow::InspectPass() {
	const int T = SNAP_WIN;
	if (net.corpus_idx.GetCount() < T + 1)
		return;

	Vector<int> iwin(T);
	for (int t = 0; t < T; t++)
		iwin[t] = net.corpus_idx[t];

	// Forward pass into the shared cache (recomputed by every TrainStep anyway)
	net.ForwardWindow(iwin, net.logits);

	// Softmax the logits ourselves (RowSoftmax is file-local in BandNet.cpp)
	for (int t = 0; t < T; t++) {
		double mx = -1e300, sum = 0.0;
		for (int j = 0; j < net.V; j++)
			mx = max(mx, net.logits(t, j));
		for (int j = 0; j < net.V; j++) {
			net.probs(t, j) = exp(net.logits(t, j) - mx);
			sum += net.probs(t, j);
		}
		for (int j = 0; j < net.V; j++)
			net.probs(t, j) /= sum;
	}

	// Analytic backward of the window-mean cross-entropy (mirrors TrainStep's
	// shifted targets and /T normalization exactly)
	MiniMat dlog(T, net.V);
	double loss_sum = 0.0;
	for (int t = 0; t < T; t++) {
		int target = net.corpus_idx[t + 1];
		loss_sum += -std::log(max(net.probs(t, target), 1e-12));
		for (int j = 0; j < net.V; j++)
			dlog(t, j) = net.probs(t, j);
		dlog(t, target) -= 1.0;
	}
	for (int t = 0; t < T; t++)
		for (int j = 0; j < net.V; j++)
			dlog(t, j) /= T;
	net.BackwardWindow(iwin, dlog);

	// Capture gradient norms in parameter order
	MiniMat* grads[11] = { &net.gWte, &net.gWpos, &net.gWq, &net.gWk, &net.gWv,
	                       &net.gWo, &net.gW1, &net.gb1, &net.gW2, &net.gb2, &net.gWh };
	snap_grad_norms.SetCount(11);
	for (int k = 0; k < 11; k++) {
		double s = 0.0;
		const MiniMat& g = *grads[k];
		for (int i = 0; i < g.d.GetCount(); i++)
			s += g.d[i] * g.d[i];
		snap_grad_norms[k] = sqrt(s);
	}

	// Zero the peek gradients again — restores the exact post-Adam state
	for (int k = 0; k < 11; k++) {
		MiniMat& g = *grads[k];
		for (int i = 0; i < g.d.GetCount(); i++)
			g.d[i] = 0.0;
	}

	// Snapshot the visible state
	snap_att.SetCount(T * T);
	for (int i = 0; i < T * T; i++)
		snap_att[i] = net.att.d[i];
	snap_win.SetCount(T);
	for (int t = 0; t < T; t++)
		snap_win[t] = iwin[t];
	snap_probs.SetCount(net.V);
	for (int j = 0; j < net.V; j++)
		snap_probs[j] = net.probs(T - 1, j);
	snap_target = net.corpus_idx[T];
	snap_source = 0;   // training inspect window (corpus truth available)
}

// Streaming sampler worker: one SampleStep per iteration, publishing the
// fresh forward cache after every token so the heatmap, coverage strip and
// prediction panel morph while the sample grows. Paced by the speed slider
// (read live under lock) unless the transport is paused; Step queues
// individual tokens into the pause. Stop or Reset cancels via the generating
// flag.
void AttentionBandsWindow::Generation() {
	String prompt;
	int count;
	lock.Enter();
	generating = true;
	stopped = false;
	gen_busy = true;
	gen_mode = true;
	prompt = gen_prompt_req;
	count = gen_count_req;
	lock.Leave();
	PostCallback(THISBACK(GuiEnable));

	Vector<int> hist = net.PrepareHistory(prompt);   // move-construct from the return

	TimeStop pace;
	while (true) {
		lock.Enter();
		// A token runs when the stream is live and either not paused or a
		// manual step is queued; pausing holds the worker between tokens.
		bool run_now = generating && gen_done < count && (!gen_paused || gen_step_q > 0);
		int spd = gen_speed;
		int pick = -1;
		if (run_now) {
			double pp;
			pick = net.SampleStep(hist, 0.75, &pp);
			gen_done++;
			if (gen_paused && gen_step_q > 0)
				gen_step_q--;               // spent one queued manual step
			gen_chips.Add(PrettyTok(net.vocab[pick]));
			gen_probs.Add(pp);

			// Snapshots straight from the cache SampleStep just filled —
			// ForwardWindow recorded this very window into win_tok, so every
			// panel describes exactly the context behind the newest chip.
			const int T = SNAP_WIN;
			snap_att.SetCount(T * T);
			for (int i = 0; i < T * T; i++)
				snap_att[i] = net.att.d[i];
			snap_win.SetCount(T);
			for (int t = 0; t < T; t++)
				snap_win[t] = net.win_tok[t];
			snap_probs.SetCount(net.V);
			for (int j = 0; j < net.V; j++)
				snap_probs[j] = net.probs(T - 1, j);
			snap_target = pick;
			snap_gen_prompt = prompt;
			snap_source = 1;
		}
		lock.Leave();
		if (!generating)
			break;                      // cancelled — even mid-pause
		if (!run_now) {
			Thread::Sleep(20);          // idle-hold while paused; cancel stays responsive
			continue;
		}
		PostCallback(THISBACK(PublishSnap));

		// Pace to the slider rate (µs per token); manual stepping skips the
		// pacing entirely — the user IS the clock. Polling Sleep keeps cancel
		// latency around 1ms whatever the speed.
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

// Classic generate-all (the toggle OFF path): one monolithic autoregression
// pass under the lock — the pre-streaming behaviour — then a single publish
// of the finished sample. The whole net.Generate call holds the lock, so the
// UI stalls exactly like the original blocking Generate did.
void AttentionBandsWindow::BatchGeneration() {
	String prompt;
	int count;
	lock.Enter();
	generating = true;
	stopped = false;
	gen_busy = true;
	gen_mode = true;
	prompt = gen_prompt_req;
	count = gen_count_req;
	Vector<int> hist;
	Vector<double> sprob;
	net.Generate(prompt, count, 0.75, &hist, &sprob);

	// Chips/probs mirror the streaming pane's shape so PublishSnap needs no
	// special case: every sampled id with its pick probability.
	int sc = sprob.GetCount();
	int base = hist.GetCount() - sc;
	gen_chips.Clear();
	gen_probs.Clear();
	for (int i = base; i < hist.GetCount(); i++) {
		gen_chips.Add(PrettyTok(net.vocab[hist[i]]));
		gen_probs.Add(sprob[i - base]);
	}
	gen_done = sc;

	// Snapshots from one forward over the sequence tail (right-aligned
	// window, softmaxed final row).
	const int T = SNAP_WIN;
	int h = min(hist.GetCount(), T);
	Vector<int> iwin(T);
	int wb = hist.GetCount() - h;
	for (int t = 0; t < T; t++) {
		int pos = t - (T - h);
		iwin[t] = pos < 0 ? hist[wb] : hist[wb + pos];
	}
	net.ForwardWindow(iwin, net.logits);
	double mx = -1e300, sum = 0.0;
	for (int j = 0; j < net.V; j++)
		mx = max(mx, net.logits(T - 1, j));
	snap_probs.SetCount(net.V);
	for (int j = 0; j < net.V; j++) {
		snap_probs[j] = exp(net.logits(T - 1, j) - mx);
		sum += snap_probs[j];
	}
	for (int j = 0; j < net.V; j++) {
		snap_probs[j] /= sum;
		net.probs(T - 1, j) = snap_probs[j];
	}
	snap_att.SetCount(T * T);
	for (int i = 0; i < T * T; i++)
		snap_att[i] = net.att.d[i];
	VCopy(snap_win, iwin);
	snap_target = hist.GetCount() ? hist[hist.GetCount() - 1] : -1;
	snap_gen_prompt = prompt;
	snap_source = 1;

	generating = false;
	gen_busy = false;           // only the worker itself may declare it done
	stopped = true;
	lock.Leave();
	PostCallback(THISBACK(GuiReenable));
	PostCallback(THISBACK(PublishSnap));
	PostCallback(THISBACK(RefreshStatus));
}

// UI-thread publisher: copies the locked snapshots into the widgets.
void AttentionBandsWindow::PublishSnap() {
	Vector<double> att, probs, norms;
	Vector<int> win;
	int target, source, band;
	String gen_prompt;
	Vector<String> gchips;
	Vector<double> gprobs;
	int gdone = 0, gtotal = 0;
	bool gpaused;
	lock.Enter();
	VCopy(att, snap_att);
	VCopy(win, snap_win);
	VCopy(probs, snap_probs);
	VCopy(norms, snap_grad_norms);
	target = snap_target;
	source = snap_source;
	band = net.swa_band;
	gen_prompt = snap_gen_prompt;
	VCopy(gchips, gen_chips);
	VCopy(gprobs, gen_probs);
	gdone = gen_done;
	gtotal = gen_count_req;
	gpaused = gen_paused;
	Vector<double> hist_tail;
	for (int i = loss_pub; i < loss_hist.GetCount(); i++)
		hist_tail.Add(loss_hist[i]);
	loss_pub = loss_hist.GetCount();
	lock.Leave();

	if (win.GetCount() == SNAP_WIN) {
		Vector<String> labs(SNAP_WIN);
		for (int t = 0; t < SNAP_WIN; t++)
			labs[t] = win[t] >= 0 && win[t] < snap_vocab_names.GetCount()
			            ? PrettyTok(snap_vocab_names[win[t]]) : "?";
		attn_grid.band = band;
		attn_grid.Set(att, SNAP_WIN, labs);

		// Coverage strip counts the live matrix, so it always agrees with the
		// heatmap above it; the caption spells out the expected shape.
		String cov_cap = band >= SNAP_WIN
			? "full causal: row t attends to t+1 keys (triangle)"
			: "band " + IntStr(band) + ": row t attends to min(t+1, " + IntStr(band) + ") keys (flat after the ramp)";
		cov_cap += "; colour = in-band entropy (dark = sharpened)";
		if (source == 1)
			cov_cap += "   [sampled tail]";
		coverage.Set(att, SNAP_WIN, cov_cap);
	}

	// Next-token bars: top entries of the final-row distribution. The caption
	// spells out input vs output so the panel reads unambiguously: what the
	// context ends with, what the model predicts, and (training mode) what
	// the corpus actually continues with. The highlighted row is the corpus
	// ground truth in training mode, the last sampled token while generating.
	if (probs.GetCount() > 0) {
		Vector<int> ord;
		for (int j = 0; j < probs.GetCount(); j++)
			ord.Add(j);
		Sort(ord, [&](int a, int b) { return probs[a] > probs[b]; });
		int keep = min(22, ord.GetCount());
		Vector<String> names;
		Vector<double> vals;
		int hi = -1;
		bool target_shown = false;
		for (int i = 0; i < keep; i++) {
			// Trim the long tail of negligible tokens so the panel stays tidy
			if (i >= 6 && probs[ord[i]] < 0.01)
				break;
			names.Add(PrettyTok(snap_vocab_names[ord[i]]));
			vals.Add(probs[ord[i]]);
			if (ord[i] == target) {
				hi = i;
				target_shown = true;
			}
		}
		// The marked token is the point of the panel — if the top-tail cut
		// hid it (the corpus truth can rank deep while training), append it
		// below with its real probability instead of leaving no highlight.
		if (!target_shown && target >= 0) {
			names.Add(PrettyTok(snap_vocab_names[target]));
			vals.Add(target < probs.GetCount() ? probs[target] : 0.0);
			hi = names.GetCount() - 1;
		}
		auto tokname = [&](int id) -> String {
			return id >= 0 && id < snap_vocab_names.GetCount() ? PrettyTok(snap_vocab_names[id]) : "?";
		};
		int wl = win.GetCount() ? win[win.GetCount() - 1] : -1;
		String cap;
		if (source == 1)
			cap = "sampling \"" + gen_prompt + "\": context = tail of the sample;"
			    + " marked = last pick \"" + tokname(target) + "\"";
		else {
			String model_top = keep ? names[0] : "?";
			cap = "input ends \"" + tokname(wl) + "\"  |  model predicts \"" + model_top
			    + "\"  |  corpus continues \"" + tokname(target) + "\"";
		}
		next_dist.Set(names, vals, hi, cap, keep ? vals[0] : 1.0);
	}

	// Streaming-generation output pane: the chip stream collected so far,
	// tinted by pick probability, with a live progress caption. Shown while
	// and after a sample (source == 1); the Init-time vocabulary listing
	// stays until the first generated token lands.
	if (source == 1 && !gchips.IsEmpty()) {
		Vector<String> onotes;
		onotes.Add(String("streaming \"") + gen_prompt + "\" — " + IntStr(gdone) + "/" + IntStr(gtotal)
		         + (gpaused ? " tokens, PAUSED (Step walks one at a time)" : " tokens")
		         + " (tint = pick probability; '_' = space); wheel scrolls");
		output_pane.Set(onotes, gchips, gprobs);
	}

	// Gradient-norm bars
	if (norms.GetCount() == 11) {
		Vector<String> gn;
		for (int k = 0; k < 11; k++)
			gn.Add(GRAD_NAMES[k]);
		double gmax = 1e-12;
		for (int k = 0; k < 11; k++)
			gmax = max(gmax, norms[k]);
		grad_bars.Set(gn, norms, -1, "", gmax, false);
	}

	// Loss curve: append newly recorded steps
	for (int i = 0; i < hist_tail.GetCount(); i++)
		loss_curve.Add(hist_tail[i]);

	RefreshStatus();
}

void AttentionBandsWindow::LrSlide() {
	double lr = (double)lr_slide.GetData() * 0.0001;
	lock.Enter();
	net.learning_rate = lr;
	lock.Leave();
	lr_label.SetLabel("learning rate " + FN(lr, 4));
}

void AttentionBandsWindow::BandSlide() {
	int b = (int)(double)band_slide.GetData();
	lock.Enter();
	net.swa_band = b;
	lock.Leave();
	band_label.SetLabel(b >= BandNet::WIN
		? "band width: FULL CAUSAL (" + IntStr(BandNet::WIN) + ")"
		: "band width: " + IntStr(b));
}

void AttentionBandsWindow::SpeedSlide() {
	int s = (int)(double)speed_slide.GetData();
	lock.Enter();
	gen_speed = s;
	lock.Leave();
	speed_label.SetLabel("speed: " + IntStr(s) + " tokens/s");
}

// Training can be pushed far by a bad learning rate; recovery needs a clean
// slate: ask the worker to stop, wait until it has, then rebuild parameters
// from scratch. The band width deliberately survives — it is experiment
// setup, not damage.
void AttentionBandsWindow::ResetClick() {
	lock.Enter();
	running = false;
	generating = false;         // cancels a streaming generation too
	gen_paused = false;
	gen_step_q = 0;
	while (!stopped) {           // poll until the worker loop has exited
		lock.Leave();
		Thread::Sleep(5);
		lock.Enter();
	}
	net.Build(net.corpus);      // re-tokenize + InitParams: fresh weights & moments
	net.last_loss = 0.0;
	lock.Leave();
	loss_hist.Clear();
	loss_pub = 0;
	lock.Enter();
	InspectPass();
	lock.Leave();
	PostCallback(THISBACK(PublishSnap));
	PostCallback(THISBACK(RefreshStatus));
}

// Tab strip -> which page shows. Both pages anchor off the window directly;
// only visibility flips (the MiniTransformer pattern, minus FullPane hosts).
void AttentionBandsWindow::PageChanged() {
	bool tok = pages.Get() == 1;
	tok_board.Show(tok);
	side_split.Show(!tok);
}

void AttentionBandsWindow::RefreshStatus() {
	double loss;
	bool stp, gen, gpause;
	int band, gd, gt;
	lock.Enter();
	loss = net.last_loss;
	stp = stopped;
	gen = generating;
	gpause = gen_paused;
	gd = gen_done;
	gt = gen_count_req;
	band = net.swa_band;
	lock.Leave();
	// Stepped, not a nested ternary: String vs const char* branch types make
	// the conditional expression ambiguous in this toolchain.
	String tag;
	if (gen)
		tag = "   [sampling " + IntStr(gd) + "/" + IntStr(gt) + (gpause ? " — paused]" : "]");
	else if (stp)
		tag = "   [idle]";
	String msg = "loss " + FN(loss, 4) + "   steps " + IntStr(loss_hist.GetCount()) + tag;
	msg += band >= SNAP_WIN ? "   [full causal]" : "   [band " + IntStr(band) + "]";
	status_label.SetText(msg);
}

void AttentionBandsWindow::GuiEnable() {
	train_button.Enable(false);
	stop_button.Enable(true);
	generate_button.Enable(false);
	// Transport belongs to the generation worker only; during training the
	// Step button stays dark too (nothing to step through yet).
	pause_button.Enable(gen_mode);
	step_button.Enable(gen_mode);
}

void AttentionBandsWindow::GuiReenable() {
	train_button.Enable(true);
	stop_button.Enable(false);
	generate_button.Enable(true);
	pause_button.Enable(false);
	pause_button.SetLabel("Pause");
	step_button.Enable(true);              // idle Step starts a manual session
}

void AttentionBandsWindow::GenerateClick() {
	if (running || generating || gen_busy)
		return;
	bool instant = !gen_stream_opt.GetData();   // widget read, UI thread only
	lock.Enter();
	gen_prompt_req = prompt_edit.Get();
	gen_count_req = 400;
	gen_chips.Clear();
	gen_probs.Clear();
	gen_done = 0;
	gen_paused = false;
	gen_step_q = 0;
	generating = true;              // claim before the worker starts (see TrainClick)
	gen_busy = true;                // held until the worker fully exits, so a
	stopped = false;                // Stop-then-Generate can't overlap two workers
	gen_mode = true;
	lock.Leave();
	if (instant)
		Thread::Start(THISBACK(BatchGeneration));
	else
		Thread::Start(THISBACK(Generation));
}

void AttentionBandsWindow::PauseClick() {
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

void AttentionBandsWindow::StepClick() {
	lock.Enter();
	if (!generating) {
		// Idle Step starts a fresh session held in manual mode
		if (running || gen_busy) {
			lock.Leave();
			return;
		}
		gen_prompt_req = prompt_edit.Get();
		gen_count_req = 400;
		gen_chips.Clear();
		gen_probs.Clear();
		gen_done = 0;
		gen_paused = true;
		gen_step_q = 0;
		generating = true;          // claim before the worker starts (see TrainClick)
		gen_busy = true;
		stopped = false;
		gen_mode = true;
		lock.Leave();
		pause_button.SetLabel("Resume");
		Thread::Start(THISBACK(Generation));
		return;
	}
	gen_paused = true;               // stepping implies holding the stream
	gen_step_q++;
	lock.Leave();
	pause_button.SetLabel("Resume");
	PostCallback(THISBACK(RefreshStatus));
}