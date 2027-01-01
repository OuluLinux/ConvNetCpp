#ifndef _MINITRANSFORMER_h_
#define _MINITRANSFORMER_h_

#include <CtrlLib/CtrlLib.h>
#include <TokenViz/TokenViz.h>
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

// Full-width schematic of one train/eval pass: the dataflow spine (tokens ->
// embedding -> attention -> feed-forward -> head -> loss) with residual arcs
// over the blocks, live activation RMS values on the edges, and per-unit
// parameter chips tinted by their pre-Adam gradient norm. Everything is laid
// out in relative units so the map scales with the pane; stale gradients
// (generation mode computes no backward) render greyed.
class PipelineMap : public Ctrl {
	typedef PipelineMap CLASSNAME;
public:
	String title;
	Vector<double> stage;                  // 12 per-stage stat values (see FillStageStats)
	Vector<double> grad_norms;             // 11 pre-Adam norms, GRAD_NAMES order
	bool grads_fresh = false;              // false = grey/stale chips (gen mode)
	String source_line;                    // which context the numbers describe
	int sel = -1;                          // highlighted unit (-1 none), click-selected

	// Per-block live content drawn inside the schematic rectangles
	Vector<String> win_toks;               // pretty window labels listed in the tokens block
	double loss_now = 0.0;                 // current loss shown big in the loss block
	Vector<double> loss_spark;             // recent-loss tail drawn as a sparkline
	String top_pick;                       // e.g. "-> get 32%" inside the head block

	void Set(const Vector<double>& stage_, const Vector<double>& gn_, bool fresh_, const String& src_);
	void SetDetail(const Vector<String>& wt, double loss_, const Vector<double>& spark, const String& top);
	virtual void Paint(Draw& w);
	virtual void LeftDown(Point p, dword flags);

	Event<> Pick;                          // fired when the user picks a different unit

private:
	int bx_[6] = {}, bw_[6] = {}, bt_ = 0, bh_ = 0;   // hit rects recorded by Paint
	bool laid_ = false;
};

// Detail view under the pipeline schematic: the tensors behind one clicked
// unit, drawn as a labeled heat grid (diverging warm/cool scale on the value
// magnitude) plus a caption line. Empty grids render caption-only.
class StageInspector : public Ctrl {
	typedef StageInspector CLASSNAME;
public:
	String title;
	String caption;                        // stats / description line
	Vector<String> rowlabs;                // one label per row (window tokens etc.)
	Vector<double> grid;                   // rows * cols values
	int rows = 0, cols = 0;

	void Set(const String& title_, const String& caption_, const Vector<String>& rl_,
	         const Vector<double>& g_, int r_, int c_);
	virtual void Paint(Draw& w);
};

// Scrollable custom-drawn output pane: each token renders as its own chip
// separated by a thin vertical rule, background-tinted green proportionally
// to the sampling probability supplied for it (dark = confident pick);
// tokens without a probability get neutral chips. Prose note lines are drawn
// as wrapped text above the stream. Replaces the plain DocEdit it supersedes:
// DocEdit in this U++ build has no per-range styling API, so colored tokens
// are impossible inside it.
class TokenPane : public Ctrl {
	typedef TokenPane CLASSNAME;
public:
	Vector<String> notes;             // plain lines drawn above the stream
	Vector<String> toks;              // token labels (already pretty-printed)
	Vector<double> tp;                // per-token confidence, < 0 = untinted

	void Set(const Vector<String>& notes_, const Vector<String>& toks_, const Vector<double>& tp_);
	virtual void Paint(Draw& w);
	virtual void MouseWheel(int zdelta, int cx, int cy, dword flags);

private:
	int scroll_y = 0;
};

// Nameplate for the model-size culture: the network's trainable-parameter
// count rendered big in the spirit of "7B"/"27B" naming, with the exact count
// in the caption line and ratio lines against well-known reference models.
class ParamBadge : public Ctrl {
	typedef ParamBadge CLASSNAME;
public:
	String head;                  // small caption line (exact count lives here)
	String big;                   // human-scaled big number, e.g. "5.5K"
	Vector<String> ratios;        // one comparison line each

	void Set(const String& head_, const String& big_, const Vector<String>& r_) {
		head = head_;
		big = big_;
		ratios.Clear();
		for (int i = 0; i < r_.GetCount(); i++)
			ratios.Add(r_[i]);
	}
	virtual void Paint(Draw& w);
};

// Unanchored children of a ParentCtrl pane sit at their GetStdSize(), which
// is zero for a bare custom Ctrl — this host adds its single child full-area
// anchored so it tracks every pane relayout.
class FullPane : public Ctrl {
	typedef FullPane CLASSNAME;
public:
	Ptr<Ctrl> page;

	void Put(Ctrl& c) { page = &c; Add(c.HSizePos().VSizePos()); }
};

// ---------------------------------------------------------------------------
// Main window
// ---------------------------------------------------------------------------

struct MiniTransformerWindow : public TopWindow {
	typedef MiniTransformerWindow CLASSNAME;

	MiniTransformerNet net;
	TokenPane output_pane;                // token-stream output (tinted chips)
	Label status_label;
	ParamBadge param_badge;               // big model-size nameplate + reference ratios
	Button train_button, stop_button, generate_button;
	Button pause_button, step_button;     // streaming-generation transport
	LineEdit prompt_edit;

	AttentionGrid attn_grid;
	BarList next_dist, grad_bars;
	LossCurve loss_curve;

	// Live training knobs on the Panels page: a left column with three
	// labeled sliders (learning rate, Adam betas) plus four Option checkboxes
	// toggling MiniNet's deliberate degradations, so any run can be compared
	// against its intact baseline.
	Splitter side_split;              // [control column | panel grid]
	Ctrl ctrl_col;
	Label knob_head, learner_label, lr_label, b1_label, b2_label, speed_label, deg_head, imp_head;
	DropList updater_dl;              // weight-update algorithm choice
	Button reset_button;
	SliderCtrl lr_slide, b1_slide, b2_slide, speed_slide;
	Option opt_causal, opt_resid, opt_pos, opt_relu;
	Option imp_gelu_opt, imp_rope_opt, imp_smooth_opt, imp_sched_opt;
	Option gen_stream_opt;               // ON = animated streaming sample, OFF = classic generate-all
	void LrSlide();
	void BetaSlides();
	void UpdaterChanged();
	void SpeedSlide();
	void AblSlide();
	void ImpSlide();
	void ResetClick();

	// The panel set lives as one tab; the pipeline map gets its own full-width
	// tab so the schematic never has to squeeze into a splitter row.
	TabCtrl pages;
	FullPane map_host;
	TokenBoard tok_board;                  // shared input-tokenization / vocab board
	FullPane tok_host;
	Splitter pipe_split;                   // [pipeline schematic | stage inspector]
	PipelineMap pipeline;
	StageInspector inspector;
	int pipe_sel = 1;                      // unit shown by the inspector (embed default)
	void PipePicked();                     // map click -> refresh inspector
	void FillInspector();                  // copy the picked unit's tensors under lock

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
	~MiniTransformerWindow();          // drains the worker threads before members die
	void Init();
	void TrainClick();
	void StopClick();
	void GenerateClick();
	void PauseClick();                      // pause/resume toggle mid-stream
	void StepClick();                       // advance exactly one token (pauses)
	void Generation();                      // streaming sampler worker
	void BatchGeneration();                 // classic generate-all worker (toggle OFF)
	void Training();
	void InspectPass();                       // must hold lock
	void PublishSnap();                       // UI-thread refresh
	void PageChanged();                       // tab strip -> which content shows
	void RefreshStatus();
	void GuiEnable();
	void GuiReenable();

	// Snapshot fields written by the worker under lock, copied to the
	// widgets in PublishSnap on the UI thread.
	Vector<double> snap_att;                  // WIN x WIN attention of inspect window
	Vector<int> snap_win;                     // inspect-window token ids
	Vector<double> snap_probs;                // WIN x V next-token distribution
	int snap_target = -1;                     // true next token after the window
	Vector<String> snap_vocab_names;          // vocab token names by id
	Vector<double> snap_grad_norms;           // per-parameter gradient norms
	Vector<double> snap_stage;                // per-stage stats for the pipeline map
	Vector<double> loss_hist;                 // capped training-loss history
	int loss_pub = 0;                         // loss_hist entries already shown

	// Which context the snapshots describe: 0 = training inspect window
	// (snap_target = corpus truth), 1 = end of a generated sequence
	// (snap_target = last sampled token, no corpus truth).
	int snap_source = 0;
	String snap_gen_prompt;                   // prompt behind snap_source == 1

	// Streaming-generation state (worker-written under lock, published by
	// PublishSnap): the chip stream collected so far, its progress, and the
	// requested total. The speed slider writes gen_speed live so dragging it
	// mid-stream takes effect on the very next token.
	bool generating = false;
	bool gen_busy = false;                    // worker truly alive (only it clears this)
	bool gen_paused = false;                  // transport pause (Resume clears)
	int gen_step_q = 0;                       // queued manual step-next tokens
	bool gen_mode = false;                    // which worker owns the GUI enable state
	int gen_speed = 8;                        // tokens/s
	int demo_step_limit = 0;                  // 0 = free-run training (env/CLI driven)
	String gen_prompt_req;
	int gen_count_req = 400;
	Vector<String> gen_chips;                 // sampled-token labels only
	Vector<double> gen_probs;                 // their pick probabilities
	int gen_done = 0;

	static const int SNAP_WIN = MiniTransformerNet::WIN;
};

#endif