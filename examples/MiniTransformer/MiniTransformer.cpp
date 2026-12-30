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
	int name_w = 64, val_w = 44;
	int bar_x = name_w + 4;
	int bar_w = sz.cx - bar_x - val_w - 6;
	int row_h = (sz.cy - y - (caption.IsEmpty() ? 4 : 18)) / cnt;
	if (row_h > 16)
		row_h = 16;
	for (int i = 0; i < cnt; i++) {
		int ry = y + (caption.IsEmpty() ? 0 : 16) + i * row_h;
		if (ry + row_h > sz.cy)
			break;
		bool hot = i == hi;
		if (hot)
			d.DrawRect(Rect(0, ry - 1, sz.cx, row_h + 1), Color(222, 240, 218));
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
	// Caption last so no row highlight can paint over it
	if (!caption.IsEmpty())
		d.DrawText(6, title.IsEmpty() ? 4 : 20, caption, fnt, DkBlue());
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
// MiniTransformerWindow
// ---------------------------------------------------------------------------

static String TokensView(const Vector<String>& vocab) {
	String s;
	for (int i = 0; i < vocab.GetCount(); i++) {
		if (i)
			s += ' ';
		s += vocab[i];
	}
	return s;
}

// The corpus tokenizes whitespace runs into a literal " " entry; on screen an
// empty string looks like a bug, so display it as "_" instead.
static String PrettyTok(const String& tok) {
	for (int i = 0; i < tok.GetCount(); i++)
		if (tok[i] != ' ' && tok[i] != '\t')
			return tok;
	return "_";
}

static const char* GRAD_NAMES[11] = {
	"Wte", "Wpos", "Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2", "Wh"
};

MiniTransformerWindow::MiniTransformerWindow() {
	Sizeable().Zoomable();
	SetTitle("MiniTransformer example");
	SetRect(0, 0, CTRL_W, CTRL_H);
	running = false;
	stopped = true;

	const int MAIN_BOT = CTRL_H - 96;   // bottom strip holds status + controls
	const int W_ATTN = 470;
	const int W_MID = 300;
	const int W_RIGHT = CTRL_W - 8 - W_ATTN - W_MID - 16;
	const int X_MID = 8 + W_ATTN;
	const int X_RIGHT = 8 + W_ATTN + W_MID;

	attn_grid.title = "causal self-attention — inspect window (tokens along both axes)";
	next_dist.title = "next-token distribution";
	grad_bars.title = "gradient norms (pre-Adam)";
	loss_curve.title = "training loss";

	Add(attn_grid.LeftPos(4, W_ATTN).TopPos(4, MAIN_BOT - 4));
	Add(loss_curve.LeftPos(X_MID, W_MID).TopPos(4, (MAIN_BOT - 12) / 2));
	Add(next_dist.LeftPos(X_MID, W_MID).TopPos((MAIN_BOT - 12) / 2 + 8, (MAIN_BOT - 12) / 2));
	Add(grad_bars.LeftPos(X_RIGHT, W_RIGHT).TopPos(4, (MAIN_BOT - 12) / 2));
	Add(log.LeftPos(X_RIGHT, W_RIGHT).TopPos((MAIN_BOT - 12) / 2 + 8, (MAIN_BOT - 12) / 2));

	Add(status_label.LeftPos(6).TopPos(CTRL_H - 52));
	Add(prompt_edit.LeftPos(6, 240).TopPos(CTRL_H - 28, 24));
	Add(train_button.LeftPos(256, 70).TopPos(CTRL_H - 28, 24));
	Add(stop_button.LeftPos(332, 70).TopPos(CTRL_H - 28, 24));
	Add(generate_button.LeftPos(408, 96).TopPos(CTRL_H - 28, 24));

	train_button.SetLabel("Train");
	stop_button.SetLabel("Stop");
	generate_button.SetLabel("Generate");
	prompt_edit.Set(String("Alice"));
	stop_button.Enable(false);

	train_button << THISBACK(TrainClick);
	stop_button << THISBACK(StopClick);
	generate_button << THISBACK(GenerateClick);
}

void MiniTransformerWindow::Init() {
	net.Build(GetMiniTransformerCorpus());
	String src = GetMiniTransformerCorpusSource();
	status_label.SetText(Format("corpus=%s, %d windows — press Train", src,
	                            net.corpus_idx.GetCount() - MiniTransformerNet::WIN));
	log.Set(Format("Training dataset (%s)\nfound %d tokens:\n%s\n\n"
	               "Press Train to start; the panels follow a fixed inspect window\n"
	               "so you can watch attention sharpen while training proceeds.",
	               src, net.V, TokensView(net.vocab)));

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

	// Screenshot helper: MINITRANSFORMER_DEMO_STEPS=<n> auto-trains n steps
	// at startup and stops, giving a deterministic trained-state capture.
	int demo_steps = 0;
	const char* ds = getenv("MINITRANSFORMER_DEMO_STEPS");
	if (ds && ds[0])
		demo_steps = atoi(ds);
	if (demo_steps > 0)
		TrainClick();
}

void MiniTransformerWindow::TrainClick() {
	if (running)
		return;
	Thread::Start(THISBACK(Training));
}

void MiniTransformerWindow::StopClick() {
	lock.Enter();
	running = false;
	lock.Leave();
}

void MiniTransformerWindow::Training() {
	lock.Enter();
	running = true;
	stopped = false;
	lock.Leave();
	PostCallback(THISBACK(GuiEnable));
	TimeStop ts;
	int iter = 0;
	int demo_steps = 0;
	const char* ds = getenv("MINITRANSFORMER_DEMO_STEPS");
	if (ds && ds[0])
		demo_steps = atoi(ds);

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
}

// UI-thread publisher: copies the locked snapshots into the widgets.
void MiniTransformerWindow::PublishSnap() {
	Vector<double> att, probs, norms;
	Vector<int> win;
	int target;
	lock.Enter();
	VCopy(att, snap_att);
	VCopy(win, snap_win);
	VCopy(probs, snap_probs);
	VCopy(norms, snap_grad_norms);
	target = snap_target;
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

	// Next-token bars: top entries of the final-row distribution
	if (probs.GetCount() > 0) {
		Vector<int> ord;
		for (int j = 0; j < probs.GetCount(); j++)
			ord.Add(j);
		Sort(ord, [&](int a, int b) { return probs[a] > probs[b]; });
		int keep = min(22, ord.GetCount());
		Vector<String> names;
		Vector<double> vals;
		int hi = -1;
		for (int i = 0; i < keep; i++) {
			// Trim the long tail of negligible tokens so the panel stays tidy
			if (i >= 6 && probs[ord[i]] < 0.01)
				break;
			names.Add(PrettyTok(snap_vocab_names[ord[i]]));
			vals.Add(probs[ord[i]]);
			if (ord[i] == target)
				hi = i;
		}
		int wl = win.GetCount() ? win[win.GetCount() - 1] : -1;
		String last_tok = wl >= 0 && wl < snap_vocab_names.GetCount() ? PrettyTok(snap_vocab_names[wl]) : "?";
		String tgt_tok = target >= 0 && target < snap_vocab_names.GetCount()
		                 ? PrettyTok(snap_vocab_names[target]) : "?";
		String cap = "after \"" + last_tok + "\"  ->  actual next: \"" + tgt_tok + "\"";
		next_dist.Set(names, vals, hi, cap, keep ? vals[0] : 1.0);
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

void MiniTransformerWindow::RefreshStatus() {
	double loss;
	bool stp;
	lock.Enter();
	loss = net.last_loss;
	stp = stopped;
	lock.Leave();
	String msg = "loss " + FN(loss, 4) + "   steps " + IntStr(loss_hist.GetCount())
	           + (stp ? "   [idle]" : "");
	status_label.SetText(msg);
}

void MiniTransformerWindow::GuiEnable() {
	train_button.Enable(false);
	stop_button.Enable(true);
	generate_button.Enable(false);
}

void MiniTransformerWindow::GuiReenable() {
	train_button.Enable(true);
	stop_button.Enable(false);
	generate_button.Enable(true);
}

void MiniTransformerWindow::GenerateClick() {
	String prompt = prompt_edit.Get();
	lock.Enter();
	String out = net.Generate(prompt, 400, 0.75);
	lock.Leave();
	log.Set(out);
}