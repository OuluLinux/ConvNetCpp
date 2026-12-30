#ifndef _MINITRANSFORMER_h_
#define _MINITRANSFORMER_h_

#include <CtrlLib/CtrlLib.h>
#include "MiniNet.h"

// GUI shell around the hand-rolled MiniTransformerNet: Train/Stop/Generate
// controls over a background training thread, plus live inspection panels in
// the spirit of the Classify2D toy — causal-attention heatmap, next-token
// distribution against the true target, pre-Adam gradient norms and the
// training-loss curve. The net is trained on a worker thread; every few
// hundred milliseconds an "inspect pass" (one extra forward+backward on a
// fixed window, gradients zeroed again afterwards so the training math is
// untouched) fills the display snapshots that the UI publishes.

// ---------------------------------------------------------------------------
// Display widgets (plain Draw, no engine dependencies)
// ---------------------------------------------------------------------------

// Colored grid of the causal attention matrix with token labels along both
// axes; masked positions (key after query) stay dark grey.
class AttentionGrid : public Ctrl {
	typedef AttentionGrid CLASSNAME;
public:
	String title;
	Vector<double> mat;   // n x n, row-major
	Vector<String> lab;   // per-row/column token labels
	int n = 0;

	void Set(const Vector<double>& m, int n_, const Vector<String>& labels);
	virtual void Paint(Draw& w);
};

// Horizontal bar list: name, proportional bar, value; optional highlighted
// entry (the ground-truth target) and a caption line above.
class BarList : public Ctrl {
	typedef BarList CLASSNAME;
public:
	String title;
	Vector<String> names;
	Vector<double> vals;
	int hi = -1;                 // highlighted row, or -1
	String caption;              // drawn above the bars
	double vmax = 1.0;           // bar scale (largest value)
	bool pct_mode = true;        // labels as percents vs raw %g values

	// pct=false renders raw values (%g) instead of probability percents —
	// used by the gradient-norm panel whose values are norms, not shares.
	void Set(const Vector<String>& names_, const Vector<double>& vals_, int hi_, const String& caption_, double vmax_, bool pct = true);
	virtual void Paint(Draw& w);
};

// Rolling loss curve with autoscaled y axis and the latest value called out.
class LossCurve : public Ctrl {
	typedef LossCurve CLASSNAME;
public:
	String title;
	Vector<double> pts;          // chronological losses (capped by caller)

	void Add(double v);
	virtual void Paint(Draw& w);
};

// Read-only wrapped-text console panel (generation output, dataset notes).
// Hand-drawn instead of TextCtrl/RichText because those kept rendering blank
// in this shell regardless of the set content.
class TextPanel : public Ctrl {
	typedef TextPanel CLASSNAME;
public:
	String title;
	String body;

	void Set(const String& s);
	virtual void Paint(Draw& w);
};

// ---------------------------------------------------------------------------
// Main window
// ---------------------------------------------------------------------------

struct MiniTransformerWindow : public TopWindow {
	typedef MiniTransformerWindow CLASSNAME;

	MiniTransformerNet net;
	TextPanel log_panel;                  // generation output / dataset notes
	Label status_label;
	Button train_button, stop_button, generate_button;
	LineEdit prompt_edit;

	AttentionGrid attn_grid;
	BarList next_dist, grad_bars;
	LossCurve loss_curve;

	// Resizable layout: outer horizontal splitter (attention grid | rest),
	// the right side splits vertically into two rows, each row horizontally
	// into its two panels. Drag handles let the user re-balance panes;
	// initial proportions follow the 45% attention split.
	Splitter hsplit_grid, vsplit_rows, hsplit_top, hsplit_bot;

	Mutex lock;
	bool running = false;
	bool stopped = true;

	enum { CTRL_W = 1060, CTRL_H = 760 };

	MiniTransformerWindow();
	void Init();
	void TrainClick();
	void StopClick();
	void GenerateClick();
	void Training();
	void InspectPass();                       // must hold lock
	void PublishSnap();                       // UI-thread refresh
	void RefreshStatus();
	void GuiEnable();
	void GuiReenable();

	// Snapshot fields written by the worker under lock, copied to the
	// widgets in PublishSnap on the UI thread.
	Vector<double> snap_att;                  // WIN x WIN attention of inspect window
	Vector<int> snap_win;                     // inspect-window token ids
	Vector<double> snap_probs;                // WIN x V next-token distribution
	int snap_target = -1;                     // true next token after the window
	Vector<String> snap_vocab_names;          // cached TokensView split (V names)
	Vector<double> snap_grad_norms;           // per-parameter gradient norms
	Vector<double> loss_hist;                 // capped training-loss history
	int loss_pub = 0;                         // loss_hist entries already shown

	// Which context the snapshots describe: 0 = training inspect window
	// (snap_target = corpus truth), 1 = end of a generated sequence
	// (snap_target = last sampled token, no corpus truth).
	int snap_source = 0;
	String snap_gen_prompt;                   // prompt behind snap_source == 1

	void FillGenSnapshot(const Vector<int>& hist, const String& prompt);  // holds lock

	static const int SNAP_WIN = MiniTransformerNet::WIN;
};

#endif