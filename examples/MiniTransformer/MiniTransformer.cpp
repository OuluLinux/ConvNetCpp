#include "MiniTransformer.h"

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

// Scientific notation for tiny/huge schematic numbers (FN is fixed-decimal).
static String EN(double v) {
	char b[64];
	snprintf(b, sizeof(b), "%.2e", v);
	return b;
}

static double MatRMS(const MiniMat& m) {
	double s = 0.0;
	for (int i = 0; i < m.d.GetCount(); i++)
		s += m.d[i] * m.d[i];
	return sqrt(s / max(1, m.d.GetCount()));
}

// One entry per pipeline stage the schematic labels; read from the forward
// cache both GUI paths leave behind (InspectPass and the streaming sampler).
// Must hold lock — reads net.* caches. Order: x0, q, k, v, att, ctx, x1, pre1, h1,
// x2, logits, final-row max prob.
static void FillStageStats(MiniTransformerNet& net, Vector<double>& out) {
	const int T = MiniTransformerNet::WIN;
	out.SetCount(12);
	out[0]  = MatRMS(net.x0);
	out[1]  = MatRMS(net.q);
	out[2]  = MatRMS(net.k);
	out[3]  = MatRMS(net.v);
	out[4]  = MatRMS(net.att);
	out[5]  = MatRMS(net.ctx);
	out[6]  = MatRMS(net.x1);
	out[7]  = MatRMS(net.pre1);
	out[8]  = MatRMS(net.h1);
	out[9]  = MatRMS(net.x2);
	out[10] = MatRMS(net.logits);
	double mx = 0.0;
	for (int j = 0; j < net.V; j++)
		mx = max(mx, net.probs(T - 1, j));
	out[11] = mx;
}

// 1px panel border without depending on Ink-based DrawRect overloads.
static void FrameBox(Draw& d, const Size& sz) {
	d.DrawRect(0, 0, sz.cx, 1, Color(150, 150, 158));
	d.DrawRect(0, sz.cy - 1, sz.cx, 1, Color(150, 150, 158));
	d.DrawRect(0, 0, 1, sz.cy, Color(150, 150, 158));
	d.DrawRect(sz.cx - 1, 0, 1, sz.cy, Color(150, 150, 158));
}

// This toolchain's U++ Vector is move-only (copy assignment deleted), so
// snapshot copies go through here instead of operator=.
template<class T> static void VCopy(Vector<T>& dst, const Vector<T>& src) {
	dst.SetCount(src.GetCount());
	for (int i = 0; i < src.GetCount(); i++)
		dst[i] = src[i];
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
	if (gw < n * 8 || gh < n * 8)
		return;
	int cw = gw / n, ch = gh / n;
	for (int r = 0; r < n; r++) {
		String rl = r < lab.GetCount() ? lab[r] : "";
		d.DrawText(2, gut_t + r * ch + (ch - 10) / 2, rl, fnt, Color(80, 80, 88));
		String cl = r < lab.GetCount() ? lab[r] : "";
		d.DrawText(gut_l + r * cw + 1, title_h + 2, cl, fnt, Color(80, 80, 88));
		for (int c = 0; c < n; c++) {
			int x = gut_l + c * cw, y = gut_t + r * ch;
			Color col;
			if (c > r)
				col = Color(46, 46, 52);          // causally masked slot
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
	// Autoscale on the smoothed series: an early training spike would
	// otherwise squash the whole descent into the bottom of the panel.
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
	// converts implicitly and paints a giant default-ink band (the black
	// smear seen over this panel). Always pass an explicit width here.
	// Coordinates are finite-checked and clamped as well.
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
// PipelineMap
// ---------------------------------------------------------------------------

static const char* GRAD_NAMES[11] = {
	"Wte", "Wpos", "Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2", "Wh"
};

void PipelineMap::Set(const Vector<double>& stage_, const Vector<double>& gn_, bool fresh_, const String& src_) {
	VCopy(stage, stage_);
	VCopy(grad_norms, gn_);
	grads_fresh = fresh_;
	source_line = src_;
	Refresh();
}

void PipelineMap::SetDetail(const Vector<String>& wt, double loss_, const Vector<double>& spark, const String& top) {
	VCopy(win_toks, wt);
	loss_now = loss_;
	VCopy(loss_spark, spark);
	top_pick = top;
	Refresh();
}

// 1px border rect without depending on Ink-based DrawRect overloads (the
// file-local FrameBox covers the full widget only).
static void BoxAt(Draw& d, int x, int y, int cx, int cy, Color c) {
	d.DrawRect(x, y, cx, 1, c);
	d.DrawRect(x, y + cy - 1, cx, 1, c);
	d.DrawRect(x, y, 1, cy, c);
	d.DrawRect(x + cx - 1, y, 1, cy, c);
}

void PipelineMap::Paint(Draw& d) {
	Size sz = GetSize();
	int W = sz.cx, H = sz.cy;
	if (W < 200 || H < 120) {
		FrameBox(d, sz);
		return;
	}

	Font title_f = SansSerifZ(10);
	Font blk_f   = SansSerifZ(9);
	Font sub_f   = SansSerifZ(8);
	Color ink(30, 30, 40);
	Color flow(70, 100, 190);
	Color arc_ink(150, 60, 60);

	d.DrawText(6, 3, title.IsEmpty() ? String("train/eval pipeline") : title, title_f, Black());
	if (!source_line.IsEmpty())
		d.DrawText(W - 6 - GetTextSize(source_line, sub_f).cx, 5, source_line, sub_f, DkBlue());

	// Relative geometry: block band across the middle, residual arcs above it,
	// parameter chips below. All positions are fractions of the pane so every
	// drag-rescale reflows the schematic (no hardcoded pixel layout anywhere).
	const int m = 10;
	int bt = int(H * 0.33), bh = max(34, int(H * 0.38));
	int bym = bt + bh / 2;
	struct Blk { double wgt; const char* name; const char** lines; int nline; int gbase; int gn; };
	static const char* emb_lines[]  = { "token emb + pos", "(V+WIN) x D" };
	static const char* at_lines[]   = { "Q*K^T / sqrt(d)", "causal mask + softmax", "*V -> ctx (1 head)" };
	static const char* ff_lines[]   = { "D->FF, GELU", "FF->D linear" };
	static const char* hd_lines[]   = { "D->V", "logits" };
	static const char* ls_lines[]   = { "-mean log p(truth)", "(cross-entropy)" };
	Blk blks[6] = {
		{  7, "tokens",        0,           0, 0, 0 },
		{ 11, "embed",         emb_lines,   2, 0, 2 },   // Wte, Wpos
		{ 16, "attention",     at_lines,    3, 2, 4 },   // Wq, Wk, Wv, Wo
		{ 14, "feed-forward",  ff_lines,    2, 6, 4 },   // W1, b1, W2, b2
		{ 10, "head",          hd_lines,    2, 10, 1 },  // Wh
		{  9, "loss",          ls_lines,    2, 0, 0 },
	};
	double wsum = 67;
	int gap = max(14, W / 60);
	int avail = W - 2 * m - 5 * gap;
	int x = m;
	int bx[6], bw[6];
	for (int i = 0; i < 6; i++) {
		int w = int(avail * blks[i].wgt / wsum);
		bw[i] = max(58, w);
		bx[i] = x;
		x += bw[i] + gap;
	}
	for (int i = 0; i < 6; i++) {   // remember block hit-rects for LeftDown
		bx_[i] = bx[i];
		bw_[i] = bw[i];
	}
	bt_ = bt;
	bh_ = bh;
	laid_ = true;
	double smax = 1e-12;
	for (int i = 0; i < stage.GetCount(); i++)
		smax = std::max(smax, stage[i]);
	// Quantized tints instead of component math: U++'s Color exposes no
	// accessor pair here, and the steps are coarse anyway.
	static const Color BLUTINT[5] = {
		Color(247, 249, 253), Color(234, 239, 249), Color(220, 229, 244), Color(207, 221, 241), Color(196, 214, 240)
	};
	static const Color GRNTINT[5] = {
		Color(238, 246, 239), Color(213, 233, 216), Color(178, 217, 184), Color(131, 195, 141), Color(60, 150, 70)
	};
	auto tint = [](const Color* pal, int npal, double t) -> Color {
		int i = int(DClamp(t, 0, 0.999) * npal);
		return pal[i];
	};

	// Residual arcs over attention and feed-forward: the block input joins
	// back in right after the block (x0 -> x1, x1 -> x2 junctions). Drawn
	// before the blocks so their frames overlay the arc feet.
	int ay = max(14, bt - int(H * 0.16));
	auto arc = [&](int xa, int xb, const char* lab) {
		d.DrawLine(xa, bym, xa, ay, 1, arc_ink);
		d.DrawLine(xa, ay, xb, ay, 1, arc_ink);
		d.DrawLine(xb, ay, xb, bym, 1, arc_ink);
		d.DrawLine(xb, bym, xb - 4, bym - 6, 1, arc_ink);
		d.DrawLine(xb, bym, xb + 4, bym - 6, 1, arc_ink);
		int tw = GetTextSize(lab, sub_f).cx;
		d.DrawRect((xa + xb) / 2 - tw / 2 - 2, ay - 6, tw + 4, 12, White());
		d.DrawText((xa + xb) / 2 - tw / 2, ay - 5, lab, sub_f, arc_ink);
	};
	arc(bx[1] + bw[1] / 2, bx[2] + bw[2] - 6, "+ x0 residual");
	arc(bx[3] + bw[3] / 2, bx[4] - 4,          "+ x1 residual");

	// Spine arrows between consecutive blocks with the outgoing stage value
	struct EdgeLab { const char* tag; int st; };
	EdgeLab edges[5] = {
		{ "ids",    -1 },
		{ "x0",      0 },
		{ "ctx",     5 },
		{ "x2",      9 },
		{ "logits", 10 },
	};
	for (int i = 0; i < 5; i++) {
		int xa = bx[i] + bw[i], xb = bx[i + 1];
		d.DrawLine(xa, bym, xb - 5, bym, 1, flow);
		d.DrawLine(xb - 5, bym, xb - 9, bym - 4, 1, flow);
		d.DrawLine(xb - 5, bym, xb - 9, bym + 4, 1, flow);
		String s;
		if (edges[i].st >= 0 && stage.GetCount() > edges[i].st)
			s = String(edges[i].tag) + " " + EN(stage[edges[i].st]);
		else
			s = edges[i].tag;
		d.DrawText((xa + xb) / 2 - GetTextSize(s, sub_f).cx / 2, bym + 6, s, sub_f, Gray());
	}

	// Blocks, tinted by their representative stage RMS
	int stat_idx[6] = { -1, 0, 5, 8, 10, 11 };
	for (int i = 0; i < 6; i++) {
		Color fill = White();
		if (stat_idx[i] >= 0 && stat_idx[i] < stage.GetCount())
			fill = tint(BLUTINT, 5, 0.25 + 0.75 * DClamp(stage[stat_idx[i]] / smax, 0, 1));
		d.DrawRect(bx[i], bt, bw[i], bh, fill);
		if (i == sel) {   // picked unit: double dark frame
			BoxAt(d, bx[i], bt, bw[i], bh, Color(30, 50, 120));
			BoxAt(d, bx[i] + 2, bt + 2, bw[i] - 4, bh - 4, Color(90, 110, 170));
		}
		else
			BoxAt(d, bx[i], bt, bw[i], bh, Color(120, 130, 150));
		d.DrawText(bx[i] + 4, bt + 3, blks[i].name, blk_f, ink);
		for (int li = 0; li < blks[i].nline; li++)
			d.DrawText(bx[i] + 4, bt + 15 + li * 11, blks[i].lines[li], sub_f, Color(90, 90, 100));

		// Live per-block content fills what used to be empty rectangles:
		// tokens lists the actual window, head shows its current top pick,
		// loss shows the value plus a history sparkline.
		if (i == 0 && !win_toks.IsEmpty() && bh > 70) {
			int lh = min(16, max(10, (bh - 36) / win_toks.GetCount()));
			int ty = bt + 32;
			for (int t = 0; t < win_toks.GetCount(); t++) {
				if (ty + t * lh > bt + bh - 4)
					break;
				d.DrawText(bx[0] + 5, ty + t * lh, win_toks[t], sub_f, Color(40, 50, 95));
			}
		}
		else if (i == 4 && !top_pick.IsEmpty()) {
			Font tf = SansSerifZ(9);
			String tp = top_pick;
			// Narrow block: fall back to just the trailing "NN%" when the full
			// "-> token NN%" would overrun the rectangle
			if (GetTextSize(tp, tf).cx > bw[4] - 8) {
				int sp = tp.Find(' ');
				tp = sp >= 0 ? tp.Mid(sp) : tp;
			}
			d.DrawText(bx[4] + 4, bt + bh - tf.GetHeight() - 5, tp, tf, Color(30, 70, 30));
		}
		else if (i == 5 && bh > 90) {
			Font lf = SansSerifZ(13);
			String ls = FN(loss_now, 4);
			d.DrawText(bx[5] + (bw[5] - GetTextSize(ls, lf).cx) / 2, bt + int(bh * 0.38), ls, lf, ink);
			if (loss_spark.GetCount() > 1) {
				double lo = 1e300, hi = -1e300;
				for (int j = 0; j < loss_spark.GetCount(); j++) {
					lo = std::min(lo, loss_spark[j]);
					hi = std::max(hi, loss_spark[j]);
				}
				double span = std::max(1e-9, hi - lo);
				int sx = bx[5] + 5, sw = bw[5] - 10;
				int sy0 = bt + int(bh * 0.62), sh = bh - int(bh * 0.62) - 6;
				for (int j = 1; j < loss_spark.GetCount(); j++) {
					int x0 = sx + (j - 1) * sw / (loss_spark.GetCount() - 1);
					int x1 = sx + j * sw / (loss_spark.GetCount() - 1);
					int y0 = sy0 + int((hi - loss_spark[j - 1]) / span * sh);
					int y1 = sy0 + int((hi - loss_spark[j]) / span * sh);
					d.DrawLine(x0, y0, x1, y1, 1, Color(165, 60, 45));
				}
			}
		}
	}

	// Parameter chips under their units, tinted by pre-Adam grad norm. Chips
	// wrap into two rows when the block is narrow; stale (generation-mode)
	// values render grey — sampling runs no backward pass.
	double gmax = 1e-12;
	for (int k = 0; k < grad_norms.GetCount(); k++)
		gmax = std::max(gmax, grad_norms[k]);
	int cy0 = bt + bh + max(6, int(H * 0.06));
	int chip_h = min(30, max(16, (H - cy0 - 8) / 2 - 3));
	for (int i = 1; i <= 4; i++) {
		int n = blks[i].gn;
		int cap = max(1, min(n, (bw[i] + 3) / 46));       // ~46px minimum chip width
		int chw = min(76, max(40, (bw[i] - (cap - 1) * 3) / cap));
		for (int j = 0; j < n; j++) {
			int row = j / cap, col = j % cap;
			int inrow = min(cap, n - row * cap);
			int roww = inrow * chw + (inrow - 1) * 3;
			int cx = bx[i] + (bw[i] - roww) / 2 + col * (chw + 3);
			int cy = cy0 + row * (chip_h + 3);
			int k = blks[i].gbase + j;
			bool fresh = grads_fresh && k < grad_norms.GetCount();
			Color cf = fresh
				? tint(GRNTINT, 5, 0.10 + 0.90 * DClamp(grad_norms[k] / gmax, 0, 1))
				: Color(238, 238, 240);
			d.DrawRect(cx, cy, chw, chip_h, cf);
			BoxAt(d, cx, cy, chw, chip_h, Color(150, 160, 150));
			d.DrawText(cx + 3, cy + 1, GRAD_NAMES[k], sub_f, fresh ? Color(30, 60, 30) : Gray());
			if (k < grad_norms.GetCount())
				d.DrawText(cx + 3, cy + 11, fresh ? EN(grad_norms[k]) : String("-"), sub_f, fresh ? ink : Gray());
		}
	}
	FrameBox(d, sz);
}

// ---------------------------------------------------------------------------
// MiniTransformerWindow
// ---------------------------------------------------------------------------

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
// PipelineMap interaction + StageInspector
// ---------------------------------------------------------------------------

void PipelineMap::LeftDown(Point p, dword flags) {
	if (!laid_)
		return;
	for (int i = 0; i < 6; i++) {
		if (p.x >= bx_[i] && p.x < bx_[i] + bw_[i] && p.y >= bt_ && p.y < bt_ + bh_) {
			if (sel != i) {
				sel = i;
				Refresh();
				Pick();
			}
			return;
		}
	}
}

void StageInspector::Set(const String& title_, const String& caption_, const Vector<String>& rl_,
                         const Vector<double>& g_, int r_, int c_) {
	title = title_;
	caption = caption_;
	VCopy(rowlabs, rl_);
	VCopy(grid, g_);
	rows = r_;
	cols = c_;
	Refresh();
}

void StageInspector::Paint(Draw& d) {
	Size sz = GetSize();
	int W = sz.cx, H = sz.cy;
	const int m = 8, gut = 36;             // left gutter for row labels
	Font t_f = SansSerifZ(10), s_f = SansSerifZ(8);
	d.DrawText(m, 4, title, t_f, Black());
	if (!caption.IsEmpty())
		d.DrawText(m, 4 + t_f.GetHeight(), caption, s_f, DkBlue());
	if (rows <= 0 || cols <= 0) {
		FrameBox(d, sz);
		return;
	}
	double maxabs = 1e-12;
	for (int i = 0; i < grid.GetCount(); i++)
		maxabs = std::max(maxabs, abs(grid[i]));
	int gy = 4 + t_f.GetHeight() + s_f.GetHeight() + 6;
	int avail_h = H - gy - m;
	int cw = max(3, (W - 2 * m - gut) / cols);
	int ch = max(4, min(avail_h / rows, 26));
	int y0 = gy + max(0, (avail_h - rows * ch) / 2);
	// Quantized diverging scale: warm = positive, cool = negative (Color has
	// no component accessors here, so palettes replace lerp math).
	static const Color WARM[5] = {
		Color(253, 244, 235), Color(250, 224, 197), Color(244, 196, 148), Color(233, 160, 96), Color(206, 116, 48)
	};
	static const Color COOL[5] = {
		Color(238, 243, 250), Color(214, 226, 243), Color(185, 204, 233), Color(150, 178, 219), Color(104, 140, 194)
	};
	for (int r = 0; r < rows; r++) {
		int y = y0 + r * ch;
		if (y > H || y + ch < 0)
			continue;
		String lab = r < rowlabs.GetCount() ? rowlabs[r] : String();
		if (!lab.IsEmpty()) {
			int tw = GetTextSize(lab, s_f).cx;
			d.DrawText(m + gut - 4 - min(tw, gut - 4), y + max(0, (ch - s_f.GetHeight()) / 2), lab, s_f, Color(90, 90, 100));
		}
		for (int c = 0; c < cols; c++) {
			double v = grid[r * cols + c];
			int ti = int(DClamp(abs(v) / maxabs, 0, 0.999) * 5);
			Color fill = v > 0 ? WARM[ti] : (v < 0 ? COOL[ti] : White());
			d.DrawRect(m + gut + c * cw, y, cw - 1, ch - 1, fill);
		}
	}
	FrameBox(d, sz);
}


MiniTransformerWindow::MiniTransformerWindow() {
	Sizeable().Zoomable();
	SetTitle("MiniTransformer example");
	SetRect(0, 0, CTRL_W, CTRL_H);
	running = false;
	stopped = true;

	attn_grid.title = "causal self-attention (rows=query, cols=key, dark=masked)";
	next_dist.title = "next-token prediction";
	grad_bars.title = "gradient norms (pre-Adam)";
	loss_curve.title = "training loss";

	// Resizable layout (same idiom family as PuckWorld's anchors): the grid
	// area is one outer horizontal splitter keeping the attention heatmap on
	// the left at 45% by default; its right pane splits vertically into two
	// rows, each row horizontally into its two panels. Every handle is
	// draggable, and everything reflows when the window resizes.
	hsplit_grid.Horz(attn_grid, vsplit_rows);
	vsplit_rows.Vert(hsplit_top, hsplit_bot);
	hsplit_top.Horz(loss_curve, grad_bars);
	hsplit_bot.Horz(next_dist, output_pane);
	hsplit_grid.SetPos(4500);               // permillage: 45% attention width
	hsplit_grid.SetMinPixels(0, 340);       // the heatmap needs gutter room
	vsplit_rows.SetPos(5000);
	hsplit_top.SetPos(5000);
	hsplit_bot.SetPos(6000);              // prediction bars get the wider share so captions fit

	// Left control column of the Panels page: labeled sliders for the live
	// Adam/lr knobs, then Option checkboxes toggling MiniNet's deliberate
	// degradations (engine-side abl_* flags guard forward AND backward).
	knob_head.SetLabel("training knobs");
	learner_label.SetLabel("learner:");
	ctrl_col.Add(knob_head.LeftPos(6).TopPos(6));
	ctrl_col.Add(learner_label.LeftPos(6).TopPos(24));
	updater_dl.Add("Adam").Add("RMSProp").Add("SGD+momentum").Add("Adagrad");
	ctrl_col.Add(updater_dl.HSizePosZ(6, 6).TopPos(40, 24));
	ctrl_col.Add(lr_label.LeftPos(6).TopPos(70));
	ctrl_col.Add(lr_slide.HSizePosZ(6, 6).TopPos(86, 22));
	ctrl_col.Add(b1_label.LeftPos(6).TopPos(112));
	ctrl_col.Add(b1_slide.HSizePosZ(6, 6).TopPos(128, 22));
	ctrl_col.Add(b2_label.LeftPos(6).TopPos(154));
	ctrl_col.Add(b2_slide.HSizePosZ(6, 6).TopPos(170, 22));
	ctrl_col.Add(speed_label.LeftPos(6).TopPos(196));
	ctrl_col.Add(speed_slide.HSizePosZ(6, 6).TopPos(212, 22));
	deg_head.SetLabel("degrade (compare):");
	ctrl_col.Add(deg_head.LeftPos(6).TopPos(240));
	opt_causal.SetLabel("causal mask");
	opt_resid.SetLabel("residuals");
	opt_pos.SetLabel("position emb.");
	opt_relu.SetLabel("ReLU FFN");
	ctrl_col.Add(opt_causal.LeftPos(6).TopPos(258));
	ctrl_col.Add(opt_resid.LeftPos(6).TopPos(280));
	ctrl_col.Add(opt_pos.LeftPos(6).TopPos(302));
	ctrl_col.Add(opt_relu.LeftPos(6).TopPos(324));
	imp_head.SetLabel("improve (post-transformer):");
	ctrl_col.Add(imp_head.LeftPos(6).TopPos(346));
	imp_gelu_opt.SetLabel("GELU activation");
	imp_rope_opt.SetLabel("RoPE positions");
	imp_smooth_opt.SetLabel("label smoothing");
	imp_sched_opt.SetLabel("lr warmup+decay");
	ctrl_col.Add(imp_gelu_opt.LeftPos(6).TopPos(364));
	ctrl_col.Add(imp_rope_opt.LeftPos(6).TopPos(386));
	ctrl_col.Add(imp_smooth_opt.LeftPos(6).TopPos(408));
	ctrl_col.Add(imp_sched_opt.LeftPos(6).TopPos(430));
	reset_button.SetLabel("Reset weights");
	ctrl_col.Add(reset_button.HSizePosZ(6, 6).TopPos(456, 26));
	gen_stream_opt.SetLabel("streaming");
	gen_stream_opt.SetData(1);            // default: the animated streaming sampler

	// Hover tips (Ctrl::Tip feeds this build's global tooltip system)
	updater_dl.Tip("Weight-update algorithm applied by every TrainStep. beta1 doubles as RMSProp's decay / SGD's momentum; beta2 is Adam-only.");
	lr_slide.Tip("Learning rate: step size per update (0 – 0.05). Too high diverges, too low crawls — watch the loss curve.");
	b1_slide.Tip("Adam: beta1, first-moment EMA (0.05 – 0.999). Same slider is RMSProp's decay and SGD+momentum's friction.");
	b2_slide.Tip("Adam-only: beta2, second-moment EMA (0.9 – 0.9999). Grayed out for the other learners.");
	speed_slide.Tip("Streaming generation speed in tokens per second. Low = watch the heatmap, prediction panel and output stream morph token by token while the sample grows; high = near-instant flood. Read live — dragging mid-stream affects the very next token.");
	opt_causal.Tip("ON = causal mask: a query may attend only to past tokens. OFF leaks future tokens into training — the train loss then lies while samples stay bad.");
	opt_resid.Tip("ON = residual connections (x0->x1 and x1->x2). OFF removes both skip paths; optimization gets much harder on this tiny net.");
	opt_pos.Tip("ON = positional embeddings. OFF turns the model into an orderless bag of syllables — grammar collapses.");
	opt_relu.Tip("ON = ReLU in the feed-forward block. OFF stacks two linear maps that collapse to one — shows why the nonlinearity matters.");
	imp_gelu_opt.Tip("Smooth GELU activation instead of ReLU in the feed-forward block (BERT/GPT era) — gradient everywhere, slightly gentler convergence.");
	imp_rope_opt.Tip("RoFormer rotary positions (2021) replace the learned positional table: relative offsets enter the Q/K geometry directly; length generalization improves.");
	imp_smooth_opt.Tip("Mix 10% uniform mass into the cross-entropy targets — a classic regularization against overconfident logits.");
	imp_sched_opt.Tip("LR warmup (200 steps) then cosine decay toward 10% of the slider's base rate — the standard transformer training recipe.");
	reset_button.Tip("Stop training, re-initialize all weights and optimizer moments, clear the loss history. Hyperparameters and ablations stay as set.");
	gen_stream_opt.Tip("ON (default): Generate streams token by token — every panel morphs live, and Pause/Step walk the sample manually. OFF: the classic generate-all — one blocking autoregression pass, then the finished text and its final context appear at once.");

	lr_slide.MinMax(0, 500);      lr_slide.SetData(100);    lr_slide <<= THISBACK(LrSlide);
	b1_slide.MinMax(50, 999);     b1_slide.SetData(900);    b1_slide <<= THISBACK(BetaSlides);
	b2_slide.MinMax(9000, 9999);  b2_slide.SetData(9990);   b2_slide <<= THISBACK(BetaSlides);
	speed_slide.MinMax(1, 60);    speed_slide.SetData(8);   speed_slide <<= THISBACK(SpeedSlide);
	updater_dl.GoBegin();         updater_dl <<= THISBACK(UpdaterChanged);
	opt_causal.Set(1);            opt_causal <<= THISBACK(AblSlide);
	opt_resid.Set(1);             opt_resid <<= THISBACK(AblSlide);
	opt_pos.Set(1);               opt_pos <<= THISBACK(AblSlide);
	opt_relu.Set(1);              opt_relu <<= THISBACK(AblSlide);
	imp_gelu_opt <<= THISBACK(ImpSlide);
	imp_rope_opt <<= THISBACK(ImpSlide);
	imp_smooth_opt <<= THISBACK(ImpSlide);
	imp_sched_opt <<= THISBACK(ImpSlide);
	reset_button << THISBACK(ResetClick);
	LrSlide();                    BetaSlides();             UpdaterChanged();   SpeedSlide();   AblSlide();    ImpSlide();

	side_split.Horz(ctrl_col, hsplit_grid);
	side_split.SetPos(1500);               // ~15% controls column
	side_split.SetMinPixels(0, 180);       // labels must stay readable
	// Two tabs: the panel set, and the full-width pipeline schematic. The
	// schematic owns a whole tab because a honest topology view (residual
	// arcs + parameter chips) never fits a splitter row gracefully.
	// TabCtrl is used for its tab strip only: its Slave()/pane path adds
	// children WITHOUT anchors (each lands at its GetStdSize(), zero for a
	// bare custom Ctrl — the map rendered as a blank pane through three
	// debugging rounds until this was traced into TabCtrl.cpp). Instead both
	// page contents hang off the window with real HSizePos/VSizePos anchors
	// (so they track window resizes natively) and PageChanged flips their
	// visibility, which is also what makes the schematic pane full-bleed.
	pipeline.title = "train/eval pipeline — live stage stats & pre-Adam grad norms; click a unit to inspect its tensors";
	pipe_split.Vert(pipeline, inspector);
	pipe_split.SetPos(5600);               // schematic gets the larger share
	pipe_split.SetMinPixels(0, 210);       // chips need their band back
	map_host.Put(pipe_split);
	tok_board.title = "input tokenization — what the syllable tokenizer found in the corpus";
	tok_host.Put(tok_board);
	pipeline.Pick = THISBACK(PipePicked);
	pipeline.sel = pipe_sel;
	pages.Add("Panels");
	pages.Add("Pipeline map");
	pages.Add("Tokens");
	pages.WhenSet = THISBACK(PageChanged);
	const int strip = 30;   // room for the tab strip above the content
	// TabCtrl must be ADDED FIRST: TabCtrl::Paint fills its whole body below
	// the strip with an opaque style->body colour, so a later-added,
	// full-area-anchored TabCtrl would paint right over the page contents
	// (blank-map mystery). Added first, its body just becomes the pane
	// backdrop underneath the anchored pages.
	Add(pages.HSizePos().VSizePos(4, 96));
	Add(side_split.HSizePos().VSizePos(strip, 84));
	Add(map_host.HSizePos().VSizePos(strip, 84));
	Add(tok_host.HSizePos().VSizePos(strip, 84));
	map_host.Hide();
	tok_host.Hide();
	// MINITRANSFORMER_TAB=<n> picks the startup tab, same deterministic-
	// screenshot role as MINITRANSFORMER_DEMO_STEPS.
	const char* ts = getenv("MINITRANSFORMER_TAB");
	if (ts && ts[0]) {
		pages.Set(DClamp(atoi(ts), 0, pages.GetCount() - 1));
		PageChanged();
	}
	else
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
// writing the destroyed object's members — ASAN caught exactly that as
// stack-use-after-return on `w` in main, which is the 40s–3min "random"
// corruption crash signature. Cancel first, then poll until the worker loop
// has exited (exclusivity guarantees at most one worker is alive).
MiniTransformerWindow::~MiniTransformerWindow() {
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

void MiniTransformerWindow::Init() {
	net.Build(GetMiniTransformerCorpus());
	String src = GetMiniTransformerCorpusSource();
	status_label.SetText(Format("corpus=%s, %d windows — press Train", src,
	                            net.corpus_idx.GetCount() - MiniTransformerNet::WIN));

	// Shared tokenization tab: feed it the net's own vocab/corpus data so the
	// panel can never disagree with the model (same corpus object both read).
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
	onotes.Add("Press Train to start; the panels follow a fixed inspect window so you can watch attention sharpen while training proceeds.");
	onotes.Add("Press Generate to sample text — the heatmap, prediction panel and this pane then switch to the generated context.");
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
	FillInspector();   // prime the unit-detail view (embed selected by default)
	loss_hist.Clear();
	loss_pub = 0;

	// Auto-training hooks: --train / --train=N CLI args, or
	// MINITRANSFORMER_DEMO_STEPS=<n>. Bare --train trains until Stop;
	// --train=N stops after N steps (deterministic screenshot capture).
	int demo_steps = 0;
	bool start_train = false;
	const char* ds = getenv("MINITRANSFORMER_DEMO_STEPS");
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

void MiniTransformerWindow::TrainClick() {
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

void MiniTransformerWindow::StopClick() {
	lock.Enter();
	running = false;
	generating = false;
	lock.Leave();
}

void MiniTransformerWindow::Training() {
	lock.Enter();
	running = true;
	stopped = false;
	gen_mode = false;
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
			int max_start = max(0, net.corpus_idx.GetCount() - MiniTransformerNet::WIN - 1);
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
void MiniTransformerWindow::InspectPass() {
	const int T = SNAP_WIN;
	if (net.corpus_idx.GetCount() < T + 1)
		return;

	Vector<int> iwin(T);
	for (int t = 0; t < T; t++)
		iwin[t] = net.corpus_idx[t];

	// Forward pass into the shared cache (recomputed by every TrainStep anyway)
	net.ForwardWindow(iwin, net.logits);

	// Softmax the logits ourselves (RowSoftmax is file-local in MiniNet.cpp)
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
	FillStageStats(net, snap_stage);
	snap_source = 0;   // training inspect window (corpus truth available)
}

// Streaming sampler worker: one SampleStep per iteration, publishing the
// fresh forward cache after every token so the heatmap, prediction panel and
// output stream morph while the sample grows; the pipeline map's stage stats
// come free from the same cache. Paced by the speed slider (read live under
// lock) unless the transport is paused; Step queues individual tokens into
// the pause. Stop or Reset cancels via the generating flag.
void MiniTransformerWindow::Generation() {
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
			FillStageStats(net, snap_stage);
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

void MiniTransformerWindow::PageChanged() {
	int pg = pages.Get();
	bool map = pg == 1;
	bool tok = pg == 2;
	map_host.Show(map);
	tok_host.Show(tok);
	side_split.Show(!map && !tok);
}

// Pipeline-map click -> repoint the inspector at the picked unit.
void MiniTransformerWindow::PipePicked() {
	pipe_sel = pipeline.sel;
	FillInspector();
}

// Copy the tensors behind one schematic unit (under lock) into the inspector.
// Grid per unit: tokens -> window labels only, embed -> x0, attention -> att,
// feed-forward -> h1, head -> probs, loss -> scalar caption only.
void MiniTransformerWindow::FillInspector() {
	static const char* UNAMES[6] = { "tokens", "embed", "attention", "feed-forward", "head", "loss" };
	const int T = MiniTransformerNet::WIN;
	String ttl = String(UNAMES[pipe_sel]) + " — ";
	String cap;
	Vector<String> rl;
	Vector<double> g;
	int r = 0, c = 0;
	lock.Enter();
	// Every tensor unit rows over the same window positions, so the token
	// labels apply to all of them, not just the tokens unit.
	rl.SetCount(T);
	for (int t = 0; t < T; t++)
		rl[t] = net.win_tok[t] >= 0 && net.win_tok[t] < snap_vocab_names.GetCount()
		      ? PrettyTok(snap_vocab_names[net.win_tok[t]]) : "?";
	switch (pipe_sel) {
	case 0:
		cap = "inspect/sample window (" + IntStr(T) + " tokens): ";
		for (int t = 0; t < T; t++)
			cap += (t ? " " : "") + rl[t];
		break;
	case 1:
		r = T; c = MiniTransformerNet::DIM;
		g.SetCount(r * c);
		for (int i = 0; i < r; i++)
			for (int j = 0; j < c; j++)
				g[i * c + j] = net.x0(i, j);
		cap = String("x0 = token embedding") + (net.imp_rope ? " (RoPE rotates q/k downstream)" : "")
		    + ", " + IntStr(r) + " x " + IntStr(c) + ", rms " + FN(MatRMS(net.x0), 3);
		break;
	case 2:
		r = T; c = T;
		g.SetCount(r * c);
		for (int i = 0; i < r; i++)
			for (int j = 0; j < c; j++)
				g[i * c + j] = net.att(i, j);
		cap = Format("causal attention rows=query cols=key (dark upper-right = masked), %d x %d", r, c);
		break;
	case 3:
		r = T; c = MiniTransformerNet::FFN;
		g.SetCount(r * c);
		for (int i = 0; i < r; i++)
			for (int j = 0; j < c; j++)
				g[i * c + j] = net.h1(i, j);
		cap = String("h1 = post-activation hidden states, ") + IntStr(r) + " x " + IntStr(c)
		    + ", rms " + FN(MatRMS(net.h1), 3);
		break;
	case 4:
		r = T; c = net.V;
		g.SetCount(r * c);
		for (int i = 0; i < r; i++)
			for (int j = 0; j < c; j++)
				g[i * c + j] = net.probs(i, j);
		cap = Format("next-token probabilities, %d x %d (each row sums to 1)", r, c);
		break;
	case 5:
		cap = String("mean cross-entropy over the ") + IntStr(T) + " shifted targets — last loss "
		    + FN(net.last_loss, 4) + ", steps " + IntStr(net.step_count);
		break;
	}
	lock.Leave();
	inspector.Set(ttl, cap, rl, g, r, c);
}

// Classic generate-all (the toggle OFF path): one monolithic autoregression
// pass under the lock — the pre-streaming behaviour — then a single publish
// of the finished sample. The whole net.Generate call holds the lock, so the
// UI stalls exactly like the original blocking Generate did.
void MiniTransformerWindow::BatchGeneration() {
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

	// Snapshots from one forward over the sequence tail (the old
	// FillGenSnapshot body): right-aligned window, softmaxed final row.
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
		net.probs(T - 1, j) = snap_probs[j];   // keep the shared cache coherent for stage stats
	}
	snap_att.SetCount(T * T);
	for (int i = 0; i < T * T; i++)
		snap_att[i] = net.att.d[i];
	VCopy(snap_win, iwin);
	snap_target = hist.GetCount() ? hist[hist.GetCount() - 1] : -1;
	FillStageStats(net, snap_stage);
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
void MiniTransformerWindow::PublishSnap() {
	Vector<double> att, probs, norms, stage;
	Vector<int> win;
	int target, source;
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
	VCopy(stage, snap_stage);
	target = snap_target;
	source = snap_source;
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
		attn_grid.Set(att, SNAP_WIN, labs);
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

	// Pipeline schematic: same numbers as the bar panel, arranged as the
	// process topology. Generation mode runs no backward, so its grad chips
	// stay greyed while showing the last inspect norms ("-").
	if (stage.GetCount() > 0) {
		String src_line = source == 1
			? "context: sampled tail \"" + gen_prompt + "\" (no backward here)"
			: "context: fixed inspect window (live gradients)";
		pipeline.Set(stage, norms, source == 0, src_line);

		// Per-block live content: window token list, current loss + history
		// sparkline, and the head's current top pick with its probability.
		Vector<String> wlabs;
		for (int t = 0; t < win.GetCount(); t++)
			wlabs.Add(win[t] >= 0 && win[t] < snap_vocab_names.GetCount()
			          ? PrettyTok(snap_vocab_names[win[t]]) : "?");
		double loss_last = 0.0;
		if (loss_hist.GetCount())
			loss_last = loss_hist[loss_hist.GetCount() - 1];
		Vector<double> spark;
		for (int i = max(0, loss_hist.GetCount() - 100); i < loss_hist.GetCount(); i++)
			spark.Add(loss_hist[i]);
		String tpick;
		double bmax = -1.0;
		int bj = -1;
		for (int j = 0; j < probs.GetCount(); j++)
			if (probs[j] > bmax) {
				bmax = probs[j];
				bj = j;
			}
		if (bj >= 0 && bj < snap_vocab_names.GetCount())
			tpick = "-> " + PrettyTok(snap_vocab_names[bj]) + " " + FN(bmax * 100.0, 0) + "%";
		pipeline.SetDetail(wlabs, loss_last, spark, tpick);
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

	FillInspector();   // keep the picked unit's grid live while values change
	RefreshStatus();
}

void MiniTransformerWindow::LrSlide() {
	double lr = (double)lr_slide.GetData() * 0.0001;
	lock.Enter();
	net.learning_rate = lr;
	lock.Leave();
	lr_label.SetLabel("learning rate " + FN(lr, 4));
}

void MiniTransformerWindow::BetaSlides() {
	double b1 = (double)b1_slide.GetData() / 1000.0;
	double b2 = (double)b2_slide.GetData() / 10000.0;
	lock.Enter();
	net.adam_beta1 = b1;
	net.adam_beta2 = b2;
	lock.Leave();
	// The same slider means different things per learner; label it accordingly
	int idx = updater_dl.GetIndex();
	String p1 = idx == MiniTransformerNet::UP_RMSPROP ? "rmsprop decay "
	          : idx == MiniTransformerNet::UP_SGD_MOM ? "sgd momentum " : "adam beta1 ";
	String p2 = idx == MiniTransformerNet::UP_ADAGRAD ? "(unused by adagrad) " : "adam beta2 ";
	b1_label.SetLabel(p1 + FN(b1, 3));
	b2_label.SetLabel(p2 + FN(b2, 4));
}

void MiniTransformerWindow::SpeedSlide() {
	int s = (int)(double)speed_slide.GetData();
	lock.Enter();
	gen_speed = s;
	lock.Leave();
	speed_label.SetLabel("speed: " + IntStr(s) + " tokens/s");
}

void MiniTransformerWindow::UpdaterChanged() {
	int idx = updater_dl.GetIndex();
	if (idx < 0)
		return;
	bool needs_b1 = idx != MiniTransformerNet::UP_ADAGRAD;
	bool needs_b2 = idx == MiniTransformerNet::UP_ADAM;
	b1_slide.Enable(needs_b1);
	b1_label.Enable(needs_b1);
	b2_slide.Enable(needs_b2);
	b2_label.Enable(needs_b2);
	lock.Enter();
	net.updater = idx;
	lock.Leave();
	BetaSlides();   // refresh the per-learner labels
}

// Degrading weights (diverged loss, poisoned Adam moments) needs a clean
// slate: ask the worker to stop, wait until it has, then rebuild parameters
// from scratch. Hyperparameters and ablation flags deliberately survive —
// they are the experiment setup, not the damage.
void MiniTransformerWindow::ResetClick() {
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

void MiniTransformerWindow::AblSlide() {
	lock.Enter();
	net.abl_causal_mask = opt_causal.Get() != 0;
	net.abl_residual    = opt_resid.Get() != 0;
	net.abl_pos_enc     = opt_pos.Get() != 0;
	net.abl_relu        = opt_relu.Get() != 0;
	lock.Leave();
	RefreshStatus();
}

void MiniTransformerWindow::ImpSlide() {
	lock.Enter();
	net.imp_gelu         = imp_gelu_opt.Get() != 0;
	net.imp_rope         = imp_rope_opt.Get() != 0;
	net.imp_label_smooth = imp_smooth_opt.Get() != 0;
	net.imp_lr_schedule  = imp_sched_opt.Get() != 0;
	lock.Leave();
	RefreshStatus();
}

void MiniTransformerWindow::RefreshStatus() {
	double loss;
	bool stp, gen, gpause;
	int gd, gt;
	bool ac, ar, ap, al, ig, ir, il, is;
	lock.Enter();
	loss = net.last_loss;
	stp = stopped;
	gen = generating;
	gpause = gen_paused;
	gd = gen_done;
	gt = gen_count_req;
	ac = net.abl_causal_mask;
	ar = net.abl_residual;
	ap = net.abl_pos_enc;
	al = net.abl_relu;
	ig = net.imp_gelu;
	ir = net.imp_rope;
	il = net.imp_label_smooth;
	is = net.imp_lr_schedule;
	lock.Leave();
	// Stepped tag building, not a nested ternary: String vs const char*
	// branch types make the conditional expression ambiguous here.
	String tag;
	if (gen)
		tag = "   [sampling " + IntStr(gd) + "/" + IntStr(gt) + (gpause ? " — paused]" : "]");
	else if (stp)
		tag = "   [idle]";
	String msg = "loss " + FN(loss, 4) + "   steps " + IntStr(loss_hist.GetCount()) + tag;
	String deg;
	if (!ac) deg += " no-causal-mask";
	if (!ar) deg += " no-residuals";
	if (!ap) deg += " no-posenc";
	if (!al) deg += " linear-ffn";
	if (!deg.IsEmpty())
		msg += "   [degraded:" + deg + "]";
	String enh;
	if (ig) enh += " gelu";
	if (ir) enh += " rope";
	if (il) enh += " smooth";
	if (is) enh += " schedule";
	if (!enh.IsEmpty())
		msg += "   [enhanced:" + enh + "]";
	status_label.SetText(msg);
}

void MiniTransformerWindow::GuiEnable() {
	train_button.Enable(false);
	stop_button.Enable(true);
	generate_button.Enable(false);
	// Transport belongs to the generation worker only; during training the
	// Step button stays dark too (nothing to step through yet).
	pause_button.Enable(gen_mode);
	step_button.Enable(gen_mode);
}

void MiniTransformerWindow::GuiReenable() {
	train_button.Enable(true);
	stop_button.Enable(false);
	generate_button.Enable(true);
	pause_button.Enable(false);
	pause_button.SetLabel("Pause");
	step_button.Enable(true);              // idle Step starts a manual session
}

void MiniTransformerWindow::GenerateClick() {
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

void MiniTransformerWindow::PauseClick() {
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

void MiniTransformerWindow::StepClick() {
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