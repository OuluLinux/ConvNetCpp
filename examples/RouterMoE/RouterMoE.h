#ifndef _ROUTERMOE_h_
#define _ROUTERMOE_h_

#include <CtrlLib/CtrlLib.h>
#include <TokenViz/TokenViz.h>
#include "MoENet.h"

// GUI shell around the mixture-of-experts toy core (MoENet = MiniTransformer's
// MiniNet copied per the era-demo convention, with ONE deliberate divergence:
// routed top-2 FFN experts instead of the dense feed-forward block). Era demo
// of docs/era-demos-roadmap.md: Mixture-of-Experts, the Mixtral 8x7B (Dec
// 2023) lineage. The net trains on a worker thread; every few hundred
// milliseconds an inspect pass (one extra forward+backward on a fixed window,
// gradients zeroed again afterwards so the training math is untouched) fills
// the display snapshots the UI publishes.
//
// Panels: the router dispatch grid (one row per window token, one column per
// expert — picked experts light up with their renormalized gate weight and a
// pale footer bar carries the raw router probability), mean-router-probability
// bars, the load-balance gauge (EMA dispatch shares with a max/min imbalance
// readout — collapse would show one bar eating everything), gradient norms,
// next-token distribution, loss curve and the token-stream output pane. The
// nameplate carries the whole MoE pitch: TOTAL vs ACTIVE-per-token counts.

// ---------------------------------------------------------------------------
// Display widgets (plain Draw, no engine dependencies)
// ---------------------------------------------------------------------------

// The MoE centerpiece: a WIN x NEXP grid. Each row is a window token, each
// column an expert. A picked cell fills with a quantized tint proportional to
// its renormalized GATE weight (the share of the expert output that enters
// the blend) and prints the percentage when the cell is roomy; unpicked cells
// stay dark with a thin pale footer bar whose length is the RAW router
// probability. Watch a row: the two brightest cells are exactly who processes
// that token.
class RouterGrid : public Ctrl {
	typedef RouterGrid CLASSNAME;
public:
	String title;
	Vector<double> rprob;   // WIN*NEXP raw router probabilities, row-major
	Vector<double> gate;    // WIN*NEXP renormalized gate weights (0 = unused)
	Vector<int> picks;      // WIN*TOPK picked expert ids, row-major
	Vector<String> lab;     // per-row token labels
	int n = 0;              // number of rows
	int nexp = 0;           // number of expert columns

	void Set(const Vector<double>& rp, const Vector<double>& gt, const Vector<int>& pk,
	         int n_, int nexp_, const Vector<String>& labels);
	virtual void Paint(Draw& d);
};

// Horizontal bar list: name, proportional bar, value; optional highlighted
// entry and a caption line above. (Inherited pattern from AttentionBands'
// slim shell — duplicated per the roadmap until two demos prove identical.)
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

	void Set(const Vector<String>& names_, const Vector<double>& vals_, int hi_, const String& caption_, double vmax_, bool pct = true);
	virtual void Paint(Draw& d);
};

// Rolling loss curve with autoscaled y axis and the latest value called out.
class LossCurve : public Ctrl {
	typedef LossCurve CLASSNAME;
public:
	String title;
	Vector<double> pts;          // chronological losses (capped by caller)

	void Add(double v);
	virtual void Paint(Draw& d);
};

// Scrollable custom-drawn output pane: each token renders as its own chip
// separated by a thin vertical rule, background-tinted green proportionally
// to the sampling probability supplied for it (dark = confident pick);
// tokens without a probability get neutral chips. Prose note lines are drawn
// as wrapped text above the stream.
class TokenPane : public Ctrl {
	typedef TokenPane CLASSNAME;
public:
	Vector<String> notes;             // plain lines drawn above the stream
	Vector<String> toks;              // token labels (already pretty-printed)
	Vector<double> tp;                // per-token confidence, < 0 = untinted

	void Set(const Vector<String>& notes_, const Vector<String>& toks_, const Vector<double>& tp_);
	virtual void Paint(Draw& d);
	virtual void MouseWheel(Point p, int zdelta, dword keyflags);

private:
	int scroll_y = 0;
};

// Nameplate for the model-size culture. For MoE the card carries BOTH counts
// ("47B total / 12B active") because that ratio IS the technique's pitch —
// sparse activation buys capacity without buying compute per token.
class ParamBadge : public Ctrl {
	typedef ParamBadge CLASSNAME;
public:
	String head;                  // small caption line (exact counts live here)
	String big;                   // human-scaled big number
	Vector<String> ratios;        // one comparison line each

	void Set(const String& head_, const String& big_, const Vector<String>& r_) {
		head = head_;
		big = big_;
		ratios.Clear();
		for (int i = 0; i < r_.GetCount(); i++)
			ratios.Add(r_[i]);
	}
	virtual void Paint(Draw& d);
};

// ---------------------------------------------------------------------------
// Main window
// ---------------------------------------------------------------------------

struct RouterMoEWindow : public TopWindow {
	typedef RouterMoEWindow CLASSNAME;

	MoENet net;
	TokenPane output_pane;                // token-stream output (tinted chips)
	Label status_label;
	ParamBadge param_badge;               // total-vs-active nameplate
	Button train_button, stop_button, generate_button;
	Button pause_button, step_button;     // streaming-generation transport
	LineEdit prompt_edit;

	RouterGrid router_grid;
	BarList prob_bars, balance_gauge, grad_bars, next_dist;
	LossCurve loss_curve;

	// Control column: learning-rate and aux-coefficient sliders plus the
	// speed slider and reset. The aux slider is this example's experiment
	// knob — push it toward zero and watch the balance gauge collapse.
	Splitter side_split;              // [control column | panel grid]
	Ctrl ctrl_col;
	Label knob_head, lr_label, aux_label, speed_label;
	SliderCtrl lr_slide, aux_slide, speed_slide;
	Button reset_button;
	Option gen_stream_opt;               // ON = animated streaming sample, OFF = classic generate-all
	void LrSlide();
	void AuxSlide();
	void SpeedSlide();
	void ResetClick();

	// (Splitter::Horz takes exactly two children in this U++ build, so the
	// three-bar top row nests one splitter deep.)
	Splitter hsplit_grid, vleft_col, vsplit_rows, hsplit_top, hsplit_bot, trio_split;

	// Two-page tab strip: panels + shared input-tokenization board (the
	// strip-first + direct-anchor + PageChanged pattern from AttentionBands).
	TabCtrl pages;
	TokenBoard tok_board;
	void PageChanged();

	Mutex lock;
	bool running = false;
	bool stopped = true;

	enum { CTRL_W = 1060, CTRL_H = 760 };

	RouterMoEWindow();
	~RouterMoEWindow();            // drains the worker threads before members die
	void Init();
	void TrainClick();
	void StopClick();
	void GenerateClick();
	void PauseClick();
	void StepClick();
	void Generation();                      // streaming sampler worker
	void BatchGeneration();                 // classic generate-all worker
	void Training();
	void InspectPass();                       // must hold lock
	void PublishSnap();                       // UI-thread refresh
	void RefreshStatus();
	void GuiEnable();
	void GuiReenable();

	// Snapshot fields written by the worker under lock, copied to the
	// widgets in PublishSnap on the UI thread.
	Vector<double> snap_rprob;               // WIN*NEXP raw router probabilities
	Vector<double> snap_gate;                // WIN*NEXP renormalized gate weights
	Vector<int>    snap_picks;               // WIN*TOPK picked expert ids
	Vector<int> snap_win;                    // inspect-window token ids
	Vector<double> snap_probs;               // final-row next-token distribution
	int snap_target = -1;                    // true next token after the window
	Vector<String> snap_vocab_names;         // vocab token names by id
	Vector<double> snap_grad_norms;          // per-parameter-group gradient norms
	Vector<double> snap_ema;                 // NEXP load-balance EMA shares
	double snap_aux = 0.0;                   // last window's aux term
	Vector<double> loss_hist;                // capped training-loss history
	int loss_pub = 0;                        // loss_hist entries already shown

	// Which context the snapshots describe: 0 = training inspect window
	// (snap_target = corpus truth), 1 = end of a generated sequence.
	int snap_source = 0;
	String snap_gen_prompt;

	// Streaming-generation state (worker-written under lock, published by
	// PublishSnap). The speed slider writes gen_speed live mid-stream.
	bool generating = false;
	bool gen_busy = false;                    // worker truly alive (only it clears this)
	bool gen_paused = false;
	int gen_step_q = 0;
	bool gen_mode = false;                    // which worker owns the GUI enable state
	int gen_speed = 8;
	int demo_step_limit = 0;                  // 0 = free-run training (env/CLI driven)
	bool auto_gen = false;                   // ROUTERMOE_AUTOGEN: Generate after capped training
	String gen_prompt_req;
	int gen_count_req = 400;
	Vector<String> gen_chips;
	Vector<double> gen_probs;
	int gen_done = 0;

	static const int SNAP_WIN = MoENet::WIN;
	static const int SNGB = 16;   // gradient-norm bar groups: 7 shared + 8 experts + Wh
};

#endif