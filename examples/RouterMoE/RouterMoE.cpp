#include "RouterMoE.h"

#include <math.h>

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

// U++ Format() has no float conversions, so numbers go through snprintf —
// BUT this app inherits the user's fi_FI locale via setlocale and "%.*f"
// would emit COMMA decimals ("0,01000"). Pure integer arithmetic only:
// round, split, join. Locale-proof everywhere.
static String FN(double v, int nd) {
	if (nd < 0)
		nd = 0;
	if (nd > 9)
		nd = 9;
	if (!isfinite(v))
		return v != v ? "nan" : (v > 0 ? "inf" : "-inf");
	bool neg = v < 0.0;
	if (neg)
		v = -v;
	long long scaled = (long long)(v * pow(10.0, (double)nd) + 0.5);
	String out;
	if (neg)
		out += '-';
	if (nd == 0) {
		char b[32];
		snprintf(b, sizeof(b), "%lld", scaled);
		out += b;
		return out;
	}
	long long ip = scaled / (long long)pow(10.0, (double)nd);
	long long fp = scaled % (long long)pow(10.0, (double)nd);
	char b[32];
	snprintf(b, sizeof(b), "%lld", ip);
	out += b;
	out += '.';
	String frac;
	for (int i = nd; i-- > 0; ) {
		frac += (char)('0' + (int)(fp % 10));
		fp /= 10;
	}
	for (int i = frac.GetLength(); i-- > 0; )
		out += frac[i];
	return out;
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
// takes CORNER coordinates, not x/y/w/h — always use the plain-int overload).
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

// ---------------------------------------------------------------------------
// RouterGrid — the MoE centerpiece
// ---------------------------------------------------------------------------

// Quantized green palette for picked cells (Color has no component accessors
// in this toolchain — tints come from fixed steps, never lerp math).
static const Color GATEINT[5] = {
	Color(235, 244, 236), Color(211, 231, 214), Color(176, 215, 182), Color(129, 193, 139), Color(63, 152, 74)
};

void RouterGrid::Set(const Vector<double>& rp, const Vector<double>& gt, const Vector<int>& pk,
                     int n_, int nexp_, const Vector<String>& labels) {
	VCopy(rprob, rp);
	VCopy(gate, gt);
	VCopy(picks, pk);
	n = n_;
	nexp = nexp_;
	VCopy(lab, labels);
	Refresh();
}

void RouterGrid::Paint(Draw& d) {
	Size sz = GetSize();
	d.DrawRect(sz, White());
	Font fnt = SansSerifZ(9);
	int title_h = title.IsEmpty() ? 4 : 18;
	if (!title.IsEmpty())
		d.DrawText(4, 3, title, SansSerifZ(11), Black());
	if (n <= 0 || nexp <= 0 || rprob.GetCount() < n * nexp) {
		if (n > 0)
			d.DrawText(6, sz.cy / 2, "(no window yet)", fnt, Gray());
		return;
	}
	// Row-label gutter on the left, column headers ("e0".."eN") along the top.
	int gut_l = 46;
	int gw = sz.cx - gut_l - 6;
	int gh = sz.cy - title_h - 16 - 6;
	if (gw < nexp * 14 || gh < n * 8)
		return;
	int cw = gw / nexp, ch = gh / n;
	for (int e = 0; e < nexp; e++) {
		String eh = "e" + IntStr(e);
		d.DrawText(gut_l + e * cw + 2, title_h + 2, eh, fnt, Color(80, 80, 88));
	}
	for (int r = 0; r < n; r++) {
		String rl = r < lab.GetCount() ? lab[r] : "";
		d.DrawText(2, title_h + 16 + r * ch + (ch - 10) / 2, rl, fnt, Color(80, 80, 88));
		// Footer bars normalize against the row's largest raw probability so
		// each row's DISTRIBUTION reads clearly regardless of its sharpness.
		double rmax = 1e-9;
		for (int e = 0; e < nexp; e++)
			rmax = max(rmax, rprob[r * nexp + e]);
		for (int e = 0; e < nexp; e++) {
			int x = gut_l + e * cw, y = title_h + 16 + r * ch;
			double p = rprob[r * nexp + e];
			double g = e < gate.GetCount() ? gate[r * nexp + e] : 0.0;
			bool sel = false;
			for (int s2 = 0; s2 < MoENet::TOPK; s2++)
				if (picks.GetCount() >= n * MoENet::TOPK
				    && picks[r * MoENet::TOPK + s2] == e)
					sel = true;
			if (sel && g > 0.0) {
				int gi = int(DClamp(g, 0.0, 0.999) * 5);
				Color fill = GATEINT[gi];
				d.DrawRect(x, y, cw, ch, fill);
				if (cw >= 34 && ch >= 14) {
					String s = FN(g * 100.0, g >= 0.995 ? 0 : 1) + "%";
					Size tsz = GetTextSize(s, fnt);
					d.DrawText(x + (cw - tsz.cx) / 2, y + (ch - tsz.cy) / 2, s, fnt,
					           gi >= 3 ? White() : Color(25, 35, 25));
				}
			}
			else {
				// Unpicked expert: dark cell whose footer bar carries the RAW
				// router probability (row-normalized) — near-miss experts glow
				// faintly, dead ones stay black.
				d.DrawRect(x, y, cw, ch, Color(46, 46, 52));
				int bw = (int)((cw - 2) * DClamp(p / rmax, 0.0, 1.0));
				d.DrawRect(x + 1, y + ch - 3, bw, 2, Color(140, 168, 220));
				if (cw >= 34 && ch >= 14) {
					String s = FN(p * 100.0, 1) + "%";
					Size tsz = GetTextSize(s, fnt);
					d.DrawText(x + (cw - tsz.cx) / 2, y + (ch - tsz.cy) / 2 - 2, s, fnt,
					           Color(150, 152, 160));
				}
			}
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
			if (!line.IsEmpty())
				cand += ' ';        // words are split on spaces — put one back
			cand += word;
			if (!line.IsEmpty() && GetTextSize(cand, fnt).cx > sz.cx - 12) {
				cap_lines.Add(line);
				line = word;        // the wrapped word starts the next line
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
			// Plain-int overload: (x, y, cx, cy). NOT the corner-coord Rect ctor.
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
			// fi_FI turns %g decimals into commas; %g never emits thousands
			// separators, so repairing them is unambiguous. (No char-write
			// operator[] in this String revision — rebuild the string.)
			String fixed;
			for (int k = 0; k < vs.GetCount(); k++)
				fixed += vs[k] == ',' ? '.' : vs[k];
			vs = fixed;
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
	// autoscaling on the smoothed series keeps an early spike from squashing
	// the whole descent into the bottom of the panel.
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
	for (int g = 0; g <= 4; g++) {
		double v = ymin + (ymax - ymin) * g / 4.0;
		int gy = t + ph - (int)((v - ymin) / (ymax - ymin) * ph);
		d.DrawLine(l, gy, l + pw, gy, 1, Color(228, 228, 232));
		d.DrawText(2, gy - 5, FN(v, 2), fnt, Gray());
	}
	// Polyline. NOTE: DrawLine's 5th parameter is the WIDTH, the 6th the Color
	// — a Color in the width slot converts implicitly into a giant ink band.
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
// TokenPane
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
	const int m = 8, sep_w = 1;              // single-pixel divider between chips
	int ch_h = chip_f.GetHeight() + 6;
	auto tokw = [&](int k) {
		int w = GetTextSize(toks[k], chip_f).cx + 10;
		if (toks[k] == "_")
			w = max(w, 24);
		return w;
	};
	int pitch = ch_h + 4;

	// Wrap the prose notes first; the token stream starts below them.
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

	// Greedy-wrap the token chips into rows (two passes so off-screen rows
	// keep the wrap consistent and the wheel clamp is exact).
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
// RouterMoEWindow
// ---------------------------------------------------------------------------

// Gradient-norm bar labels: seven shared params, one aggregate group per
// expert (its four matrices combined), then the head.
static const char* GRAD_NAMES[RouterMoEWindow::SNGB] = {
	"Wte", "Wpos", "Wq", "Wk", "Wv", "Wo", "Wr",
	"E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7",
	"Wh"
};

RouterMoEWindow::RouterMoEWindow() {
	Sizeable().Zoomable();
	SetTitle("RouterMoE example");
	SetRect(0, 0, CTRL_W, CTRL_H);
	running = false;
	stopped = true;

	router_grid.title = "router dispatch (rows=token, cols=expert — tint=gate share, footer=raw prob)";
	prob_bars.title = "router probability (mean per expert)";
	balance_gauge.title = "load balance (EMA dispatch share)";
	grad_bars.title = "gradient norms (pre-Adam)";
	next_dist.title = "next-token prediction";
	loss_curve.title = "training loss";

	// Layout: the router grid (this demo's subject) owns the tall left pane
	// over the loss curve; the right side stacks two rows — three bar panels
	// up top (probability / balance / gradients) and prediction + output
	// below. Every handle is draggable.
	vleft_col.Vert(router_grid, loss_curve);
	hsplit_grid.Horz(vleft_col, vsplit_rows);
	vsplit_rows.Vert(hsplit_top, hsplit_bot);
	trio_split.Horz(balance_gauge, grad_bars);
	hsplit_top.Horz(prob_bars, trio_split);
	hsplit_bot.Horz(next_dist, output_pane);
	hsplit_grid.SetPos(4500);
	hsplit_grid.SetMinPixels(0, 340);
	vleft_col.SetPos(4000);                 // grid gets slightly less than half
	vleft_col.SetMinPixels(200, 0);
	vsplit_rows.SetPos(5500);
	hsplit_top.SetPos(3333);
	trio_split.SetPos(5000);
	hsplit_bot.SetPos(6000);

	// Left control column: learning rate plus the aux coefficient — pushing
	// it toward zero is the experiment that makes the balance gauge collapse.
	knob_head.SetLabel("experiment knobs");
	ctrl_col.Add(knob_head.LeftPos(6).TopPos(6));
	ctrl_col.Add(lr_label.LeftPos(6).TopPos(24));
	ctrl_col.Add(lr_slide.HSizePosZ(6, 6).TopPos(40, 22));
	ctrl_col.Add(aux_label.LeftPos(6).TopPos(70));
	ctrl_col.Add(aux_slide.HSizePosZ(6, 6).TopPos(86, 22));
	ctrl_col.Add(speed_label.LeftPos(6).TopPos(116));
	ctrl_col.Add(speed_slide.HSizePosZ(6, 6).TopPos(132, 22));
	reset_button.SetLabel("Reset weights");
	ctrl_col.Add(reset_button.HSizePosZ(6, 6).TopPos(162, 26));
	gen_stream_opt.SetLabel("streaming");
	gen_stream_opt.SetData(1);

	knob_head.Tip("Experiment controls: learning rate and the load-balancing aux coefficient. Hover each slider for details.");
	lr_slide.Tip("Learning rate: step size per update (0 – 0.05). Too high diverges, too low crawls — watch the loss curve.");
	aux_slide.Tip("Switch-style load-balance coefficient (Mixtral-era recipe): the auxiliary loss rewards BALANCED dispatch and fights expert collapse. Drag toward ZERO and watch the load-balance gauge converge to one winner-takes-all expert; restore it and the bars re-spread.");
	speed_slide.Tip("Streaming generation speed in tokens per second. Low = watch the router grid morph token by token; high = near-instant flood. Read live — dragging mid-stream affects the very next token.");
	reset_button.Tip("Stop training, re-initialize all weights (including every expert and the router) and optimizer moments, clear the loss history. Slider settings survive — they are experiment setup, not damage.");
	gen_stream_opt.Tip("ON (default): Generate streams token by token — every panel morphs live, and Pause/Step walk the sample manually. OFF: the classic generate-all — one blocking pass, then the finished text appears at once.");

	lr_slide.MinMax(0, 500);      lr_slide.SetData(100);    lr_slide <<= THISBACK(LrSlide);
	aux_slide.MinMax(0, 100);     aux_slide.SetData(20);    aux_slide <<= THISBACK(AuxSlide);
	speed_slide.MinMax(1, 60);    speed_slide.SetData(8);   speed_slide <<= THISBACK(SpeedSlide);
	reset_button << THISBACK(ResetClick);
	LrSlide();
	AuxSlide();
	SpeedSlide();

	side_split.Horz(ctrl_col, hsplit_grid);
	side_split.SetPos(1500);
	side_split.SetMinPixels(0, 180);
	// TabCtrl BEFORE the full-area pages underneath it (opaque body trap).
	pages.Add("Panels");
	pages.Add("Tokens");
	pages.WhenSet = THISBACK(PageChanged);
	tok_board.title = "input tokenization — what the syllable tokenizer found in the corpus";
	Add(pages.HSizePos().VSizePos(4, 96));
	const int tab_strip = 30;
	Add(side_split.HSizePos().VSizePos(tab_strip, 96));
	Add(tok_board.HSizePos().VSizePos(tab_strip, 96));
	tok_board.Hide();
	// ROUTERMOE_TAB=<n> picks the startup tab (deterministic screenshots).
	{
		const char* ts = getenv("ROUTERMOE_TAB");
		if (ts && ts[0]) {
			int t = atoi(ts);
			pages.Set(t < 0 ? 0 : (t > 1 ? 1 : t));
		}
	}
	PageChanged();

	// Bottom control strip glued to the window's bottom edge.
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
	pause_button.Enable(false);
	pause_button.Tip("Pause/resume the streaming sample without losing it: the worker holds between tokens, every panel stays live, Resume continues at the slider rate.");
	step_button.Tip("Advance exactly one token (pauses the stream first, or queues one step while paused). Each step republishes the router grid — the manual way to inspect who processes which token. Works from idle too: starts a fresh paused session.");

	train_button << THISBACK(TrainClick);
	stop_button << THISBACK(StopClick);
	generate_button << THISBACK(GenerateClick);
	pause_button << THISBACK(PauseClick);
	step_button << THISBACK(StepClick);

	Add(param_badge.LeftPos(748, 260).BottomPos(4, 76));
	param_badge.Tip("MoE model sizes carry TWO numbers: total parameters (capacity) and ACTIVE-per-token parameters (compute). Both are shown — the ratio is the technique's pitch.");
	Add(gen_stream_opt.LeftPos(654).BottomPos(24, 18));   // right next to Step
}

// Workers must not outlive the window: Run() returns as soon as the window
// closes while a Training or Generation loop may still be parked — the drain
// guarantees each worker has exited before members die (ASAN lesson).
RouterMoEWindow::~RouterMoEWindow() {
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

void RouterMoEWindow::Init() {
	net.Build(GetRouterMoECorpus());
	String src = GetRouterMoECorpusSource();
	status_label.SetText(Format("corpus=%s, %d windows — press Train", src,
	                            net.corpus_idx.GetCount() - MoENet::WIN));

	// Shared tokenization tab: the net's own vocab/corpus data.
	tok_board.SetTokens(src, net.vocab, net.corpus_idx);
	{
		Vector<Vector<int>> words;
		GroupWords(net.corpus_idx, net.vocab, " ", words);
		tok_board.SetWords(words);
	}

	// Nameplate: TOTAL vs ACTIVE — the whole MoE story in two numbers.
	{
		int np = net.ParamCount();
		int na = net.ActiveParamCount();
		struct { const char* name; double n; } refs[] = {
			{ "GPT-2 (124M)",   124e6 },
			{ "7B-class model",   7e9 },
			{ "27B-class model", 27e9 },
		};
		Vector<String> ratios;
		ratios.Add(String("active/token ") + CommaInt(na) + "  (" + PctStr(100.0 * na / np) + " of total)");
		for (int i = 0; i < 3; i++)
			ratios.Add(String("= ") + PctStr(100.0 * np / refs[i].n) + " of " + refs[i].name);
		param_badge.Set("parameters — " + CommaInt(np) + " total / " + CommaInt(na) + " active",
		                HumanScale(np), ratios);
	}
	// Output pane: dataset notes as prose, vocabulary as neutral chips.
	Vector<String> onotes;
	onotes.Add(Format("output — training dataset (%s), found %d tokens:", src, net.V));
	onotes.Add("Era demo (docs/era-demos-roadmap.md): Mixture-of-Experts FFNs, the Mixtral 8x7B (Dec 2023) lineage.");
	onotes.Add("A softmax router picks 2 of 8 experts per token; their outputs combine with renormalized gate weights, and an aux loss fights expert collapse.");
	onotes.Add("Press Train to start; the router grid follows a fixed inspect window. Generate samples text into this pane (tint = sampling probability, '_' = space).");
	Vector<String> otoks;
	Vector<double> otp;
	for (int i = 0; i < net.V; i++) {
		otoks.Add(PrettyTok(net.vocab[i]));
		otp.Add(-1.0);
	}
	output_pane.Set(onotes, otoks, otp);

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
	// ROUTERMOE_DEMO_STEPS=<n>. Bare --train trains until Stop.
	int demo_steps = 0;
	bool start_train = false;
	const char* ds = getenv("ROUTERMOE_DEMO_STEPS");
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
			String ds2 = cl[i].Mid(8);
			demo_steps = 0;
			for (int k = 0; k < ds2.GetCount(); k++) {
				char c = ds2[k];
				if (c < '0' || c > '9') break;
				demo_steps = demo_steps * 10 + (c - '0');
			}
			start_train = true;
		}
	}
	demo_step_limit = demo_steps;
	auto_gen = getenv("ROUTERMOE_AUTOGEN") != nullptr;   // Train→Generate end-to-end runs
	if (start_train)
		TrainClick();
}

void RouterMoEWindow::TrainClick() {
	if (running)
		return;
	// Claim atomically under the lock (see AttentionBands' comment — the same
	// Train-vs-Generate race applies verbatim).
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

void RouterMoEWindow::StopClick() {
	lock.Enter();
	running = false;
	generating = false;
	lock.Leave();
}

void RouterMoEWindow::Training() {
	lock.Enter();
	running = true;
	stopped = false;
	gen_mode = false;
	lock.Leave();
	PostCallback(THISBACK(GuiEnable));
	TimeStop ts;
	int iter = 0;
	int demo_steps = demo_step_limit;

	while (true) {
		lock.Enter();
		bool go = running;
		bool peeked = false;
		if (go) {
			int max_start = max(0, net.corpus_idx.GetCount() - MoENet::WIN - 1);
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
	bool autogen = auto_gen;
	lock.Leave();
	PostCallback(THISBACK(GuiReenable));
	PostCallback(THISBACK(PublishSnap));
	PostCallback(THISBACK(RefreshStatus));
	// ROUTERMOE_AUTOGEN: post Generate once the GUI is fully re-enabled —
	// deterministic Train→Generate end-to-end runs without a click.
	if (autogen)
		PostCallback(THISBACK(GenerateClick));
}

// Runs on the worker thread with lock held, between AdamSteps (gradients are
// exactly zero there). One forward+backward on the fixed inspect window fills
// every display snapshot; the gradients it produced are zeroed again
// afterwards so the training trajectory is bit-identical to plain TrainStep.
void RouterMoEWindow::InspectPass() {
	const int T = SNAP_WIN;
	if (net.corpus_idx.GetCount() < T + 1)
		return;

	Vector<int> iwin(T);
	for (int t = 0; t < T; t++)
		iwin[t] = net.corpus_idx[t];

	net.ForwardWindow(iwin, net.logits);

	// Softmax the logits ourselves (RowSoftmax is file-local in MoENet.cpp)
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
	for (int t = 0; t < T; t++) {
		int target = net.corpus_idx[t + 1];
		for (int j = 0; j < net.V; j++)
			dlog(t, j) = net.probs(t, j);
		dlog(t, target) -= 1.0;
	}
	for (int t = 0; t < T; t++)
		for (int j = 0; j < net.V; j++)
			dlog(t, j) /= T;
	net.BackwardWindow(iwin, dlog);

	// Gradient norms in display order: 7 shared params, one aggregate group
	// per expert (its four matrices combined), then the head.
	auto sqnorm = [](const MiniMat& g) {
		double s = 0.0;
		for (int i = 0; i < g.d.GetCount(); i++)
			s += g.d[i] * g.d[i];
		return sqrt(s);
	};
	snap_grad_norms.SetCount(SNGB);
	snap_grad_norms[0] = sqnorm(net.gWte);
	snap_grad_norms[1] = sqnorm(net.gWpos);
	snap_grad_norms[2] = sqnorm(net.gWq);
	snap_grad_norms[3] = sqnorm(net.gWk);
	snap_grad_norms[4] = sqnorm(net.gWv);
	snap_grad_norms[5] = sqnorm(net.gWo);
	snap_grad_norms[6] = sqnorm(net.gWr);
	for (int e = 0; e < MoENet::NEXP; e++) {
		double s = sqnorm(net.gEw1[e]) * sqnorm(net.gEw1[e])
		         + sqnorm(net.gEb1[e]) * sqnorm(net.gEb1[e])
		         + sqnorm(net.gEw2[e]) * sqnorm(net.gEw2[e])
		         + sqnorm(net.gEb2[e]) * sqnorm(net.gEb2[e]);
		snap_grad_norms[7 + e] = sqrt(s);
	}
	snap_grad_norms[15] = sqnorm(net.gWh);

	// Zero the peek gradients again — restores the exact post-Adam state
	auto zeromat = [](MiniMat& g) { for (int i = g.d.GetCount(); i--;) g.d[i] = 0.0; };
	zeromat(net.gWte); zeromat(net.gWpos); zeromat(net.gWq);
	zeromat(net.gWk);  zeromat(net.gWv);   zeromat(net.gWo);
	zeromat(net.gWr);  zeromat(net.gWh);
	for (int e = 0; e < MoENet::NEXP; e++) {
		zeromat(net.gEw1[e]); zeromat(net.gEb1[e]);
		zeromat(net.gEw2[e]); zeromat(net.gEb2[e]);
	}

	// Snapshot the visible state
	snap_rprob.SetCount(T * MoENet::NEXP);
	for (int i = 0; i < T * MoENet::NEXP; i++)
		snap_rprob[i] = net.last_rprob[i];
	snap_gate.SetCount(T * MoENet::NEXP);
	for (int i = 0; i < T * MoENet::NEXP; i++)
		snap_gate[i] = net.last_gate[i];
	snap_picks.SetCount(T * MoENet::TOPK);
	for (int i = 0; i < T * MoENet::TOPK; i++)
		snap_picks[i] = net.last_picks[i];
	snap_win.SetCount(T);
	for (int t = 0; t < T; t++)
		snap_win[t] = iwin[t];
	snap_probs.SetCount(net.V);
	for (int j = 0; j < net.V; j++)
		snap_probs[j] = net.probs(T - 1, j);
	snap_target = net.corpus_idx[T];
	snap_ema.SetCount(MoENet::NEXP);
	for (int e = 0; e < MoENet::NEXP; e++)
		snap_ema[e] = net.ema_freq[e];
	snap_aux = net.last_aux;
	snap_source = 0;
}

// Streaming sampler worker: one SampleStep per iteration, publishing the
// fresh router state after every token so the grid and gauges morph while
// the sample grows.
void RouterMoEWindow::Generation() {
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

	Vector<int> hist = net.PrepareHistory(prompt);

	TimeStop pace;
	while (true) {
		lock.Enter();
		bool run_now = generating && gen_done < count && (!gen_paused || gen_step_q > 0);
		int spd = gen_speed;
		int pick = -1;
		if (run_now) {
			double pp;
			pick = net.SampleStep(hist, 0.75, &pp);
			gen_done++;
			if (gen_paused && gen_step_q > 0)
				gen_step_q--;
			gen_chips.Add(PrettyTok(net.vocab[pick]));
			gen_probs.Add(pp);

			// Snapshots straight from the cache SampleStep just filled.
			const int T = SNAP_WIN;
			snap_rprob.SetCount(T * MoENet::NEXP);
			for (int i = 0; i < T * MoENet::NEXP; i++)
				snap_rprob[i] = net.last_rprob[i];
			snap_gate.SetCount(T * MoENet::NEXP);
			for (int i = 0; i < T * MoENet::NEXP; i++)
				snap_gate[i] = net.last_gate[i];
			snap_picks.SetCount(T * MoENet::TOPK);
			for (int i = 0; i < T * MoENet::TOPK; i++)
				snap_picks[i] = net.last_picks[i];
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
			break;
		if (!run_now) {
			Thread::Sleep(20);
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
	gen_busy = false;
	stopped = true;
	lock.Leave();
	PostCallback(THISBACK(GuiReenable));
	PostCallback(THISBACK(PublishSnap));
	PostCallback(THISBACK(RefreshStatus));
}

// Classic generate-all (toggle OFF path): one monolithic autoregression pass
// under the lock, then a single publish of the finished sample.
void RouterMoEWindow::BatchGeneration() {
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

	int sc = sprob.GetCount();
	int base = hist.GetCount() - sc;
	gen_chips.Clear();
	gen_probs.Clear();
	for (int i = base; i < hist.GetCount(); i++) {
		gen_chips.Add(PrettyTok(net.vocab[hist[i]]));
		gen_probs.Add(sprob[i - base]);
	}
	gen_done = sc;

	// Snapshots from one forward over the sequence tail.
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
	snap_rprob.SetCount(T * MoENet::NEXP);
	for (int i = 0; i < T * MoENet::NEXP; i++)
		snap_rprob[i] = net.last_rprob[i];
	snap_gate.SetCount(T * MoENet::NEXP);
	for (int i = 0; i < T * MoENet::NEXP; i++)
		snap_gate[i] = net.last_gate[i];
	snap_picks.SetCount(T * MoENet::TOPK);
	for (int i = 0; i < T * MoENet::TOPK; i++)
		snap_picks[i] = net.last_picks[i];
	VCopy(snap_win, iwin);
	snap_target = hist.GetCount() ? hist[hist.GetCount() - 1] : -1;
	snap_gen_prompt = prompt;
	snap_source = 1;

	generating = false;
	gen_busy = false;
	stopped = true;
	lock.Leave();
	PostCallback(THISBACK(GuiReenable));
	PostCallback(THISBACK(PublishSnap));
	PostCallback(THISBACK(RefreshStatus));
}

// UI-thread publisher: copies the locked snapshots into the widgets.
void RouterMoEWindow::PublishSnap() {
	Vector<double> rprob, gate, probs, norms, ema;
	Vector<int> win, picks;
	int target, source;
	String gen_prompt;
	Vector<String> gchips;
	Vector<double> gprobs;
	int gdone = 0, gtotal = 0;
	bool gpaused;
	double aux;
	lock.Enter();
	VCopy(rprob, snap_rprob);
	VCopy(gate, snap_gate);
	VCopy(picks, snap_picks);
	VCopy(win, snap_win);
	VCopy(probs, snap_probs);
	VCopy(norms, snap_grad_norms);
	VCopy(ema, snap_ema);
	target = snap_target;
	source = snap_source;
	gen_prompt = snap_gen_prompt;
	VCopy(gchips, gen_chips);
	VCopy(gprobs, gen_probs);
	gdone = gen_done;
	gtotal = gen_count_req;
	gpaused = gen_paused;
	aux = snap_aux;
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
		router_grid.Set(rprob, gate, picks, SNAP_WIN, MoENet::NEXP, labs);
	}

	// Mean-router-probability bars: what the gate WANTS on average per expert,
	// independent of how dispatch actually landed.
	if (ema.GetCount() == MoENet::NEXP && rprob.GetCount() >= MoENet::NEXP) {
		int rows = win.GetCount() == SNAP_WIN ? SNAP_WIN : rprob.GetCount() / MoENet::NEXP;
		rows = min(rows, rprob.GetCount() / MoENet::NEXP);
		Vector<String> pn;
		Vector<double> pv;
		double vmax = 1e-12;
		for (int e = 0; e < MoENet::NEXP; e++) {
			double s = 0.0;
			for (int t = 0; t < rows; t++)
				s += rprob[t * MoENet::NEXP + e];
			double m = rows > 0 ? s / rows : 0.0;
			pn.Add("e" + IntStr(e));
			pv.Add(m);
			vmax = max(vmax, m);
		}
		String pcap = "mean routing probability per expert across the window";
		if (source == 1)
			pcap += "   [sampled tail]";
		prob_bars.Set(pn, pv, -1, pcap, vmax);

		// Load-balance gauge: EMA dispatch shares. Collapse shows as one bar
		// eating everything while the others starve.
		double fmax = 1e-12, fmin = 1e300;
		int himax = 0;
		for (int e = 0; e < MoENet::NEXP; e++) {
			if (ema[e] > fmax) { fmax = ema[e]; himax = e; }
			fmin = min(fmin, ema[e]);
		}
		String bcap = "EMA dispatch share; imbalance max/min = " + FN(fmax / fmin, 2)
		            + (source == 1 ? "   [sampled tail]" : "");
		balance_gauge.Set(pn, ema, himax, bcap, fmax);
	}

	// Next-token bars: top entries of the final-row distribution, marked with
	// the corpus truth (training mode) or the last pick (generation mode).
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
			if (i >= 6 && probs[ord[i]] < 0.01)
				break;
			names.Add(PrettyTok(snap_vocab_names[ord[i]]));
			vals.Add(probs[ord[i]]);
			if (ord[i] == target) {
				hi = i;
				target_shown = true;
			}
		}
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

	// Streaming-generation output pane
	if (source == 1 && !gchips.IsEmpty()) {
		Vector<String> onotes;
		onotes.Add(String("streaming \"") + gen_prompt + "\" — " + IntStr(gdone) + "/" + IntStr(gtotal)
		         + (gpaused ? " tokens, PAUSED (Step walks one at a time)" : " tokens")
		         + " (tint = pick probability; '_' = space); wheel scrolls");
		output_pane.Set(onotes, gchips, gprobs);
	}

	// Gradient-norm bars
	if (norms.GetCount() == SNGB) {
		Vector<String> gn;
		for (int k = 0; k < SNGB; k++)
			gn.Add(GRAD_NAMES[k]);
		double gmax = 1e-12;
		for (int k = 0; k < SNGB; k++)
			gmax = max(gmax, norms[k]);
		grad_bars.Set(gn, norms, -1, "", gmax, false);
	}

	// Loss curve: append newly recorded steps
	for (int i = 0; i < hist_tail.GetCount(); i++)
		loss_curve.Add(hist_tail[i]);

	RefreshStatus();
}

void RouterMoEWindow::LrSlide() {
	double lr = (double)lr_slide.GetData() * 0.0001;
	lock.Enter();
	net.learning_rate = lr;
	lock.Leave();
	lr_label.SetLabel("learning rate " + FN(lr, 4));
}

void RouterMoEWindow::AuxSlide() {
	double ac = (double)aux_slide.GetData() * 0.0005;
	lock.Enter();
	net.aux_coeff = ac;
	lock.Leave();
	aux_label.SetLabel(ac <= 0.0 ? "aux coeff: 0 (COLLAPSE MODE)"
	                             : "aux coeff " + FN(ac, 4));
}

void RouterMoEWindow::SpeedSlide() {
	int s = (int)(double)speed_slide.GetData();
	lock.Enter();
	gen_speed = s;
	lock.Leave();
	speed_label.SetLabel("speed: " + IntStr(s) + " tokens/s");
}

// Recovery from a bad learning rate: ask the worker to stop, wait until it
// has, rebuild parameters+moments from scratch. Sliders deliberately survive.
void RouterMoEWindow::ResetClick() {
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
	net.Build(net.corpus);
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

void RouterMoEWindow::PageChanged() {
	bool tok = pages.Get() == 1;
	tok_board.Show(tok);
	side_split.Show(!tok);
}

void RouterMoEWindow::RefreshStatus() {
	double loss, aux, imbal;
	bool stp, gen, gpause;
	int gd, gt;
	lock.Enter();
	loss = net.last_loss;
	stp = stopped;
	gen = generating;
	gpause = gen_paused;
	gd = gen_done;
	gt = gen_count_req;
	// Balance imbalance from the live EMA (cheap enough on the UI thread).
	double fmax = 1e-12, fmin = 1e300;
	for (int e = 0; e < MoENet::NEXP; e++) {
		fmax = max(fmax, net.ema_freq[e]);
		fmin = min(fmin, net.ema_freq[e]);
	}
	imbal = fmax / max(fmin, 1e-12);
	aux = net.last_aux;
	lock.Leave();
	String tag;
	if (gen)
		tag = "   [sampling " + IntStr(gd) + "/" + IntStr(gt) + (gpause ? " — paused]" : "]");
	else if (stp)
		tag = "   [idle]";
	String msg = "loss " + FN(loss, 4) + "   aux " + FN(aux, 3)
	           + "   balance " + FN(imbal, 2) + "x   steps " + IntStr(loss_hist.GetCount()) + tag;
	status_label.SetText(msg);
}

void RouterMoEWindow::GuiEnable() {
	train_button.Enable(false);
	stop_button.Enable(true);
	generate_button.Enable(false);
	pause_button.Enable(gen_mode);
	step_button.Enable(gen_mode);
}

void RouterMoEWindow::GuiReenable() {
	train_button.Enable(true);
	stop_button.Enable(false);
	generate_button.Enable(true);
	pause_button.Enable(false);
	pause_button.SetLabel("Pause");
	step_button.Enable(true);
}

void RouterMoEWindow::GenerateClick() {
	if (running || generating || gen_busy)
		return;
	bool instant = !gen_stream_opt.GetData();
	lock.Enter();
	gen_prompt_req = prompt_edit.Get();
	gen_count_req = 400;
	gen_chips.Clear();
	gen_probs.Clear();
	gen_done = 0;
	gen_paused = false;
	gen_step_q = 0;
	generating = true;
	gen_busy = true;
	stopped = false;
	gen_mode = true;
	lock.Leave();
	if (instant)
		Thread::Start(THISBACK(BatchGeneration));
	else
		Thread::Start(THISBACK(Generation));
}

void RouterMoEWindow::PauseClick() {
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

void RouterMoEWindow::StepClick() {
	lock.Enter();
	if (!generating) {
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