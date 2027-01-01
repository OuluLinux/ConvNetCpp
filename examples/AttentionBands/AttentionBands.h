#ifndef _ATTENTIONBANDS_h_
#define _ATTENTIONBANDS_h_

#include <CtrlLib/CtrlLib.h>
#include <TokenViz/TokenViz.h>
#include "BandNet.h"

// GUI shell around the sliding-window-attention toy core (BandNet = a copy
// of MiniNet with a live band width and WIN raised to 48 so local-vs-global
// attention is actually visible). Era demo #1 of docs/era-demos-roadmap.md:
// sliding-window attention, the Mistral 7B (Sep 2023) lineage that later
// became the Gemma 3 / gpt-oss default. The net trains on a worker thread;
// every few hundred milliseconds an inspect pass (one extra forward+backward
// on a fixed window, gradients zeroed again afterwards so the training math
// is untouched) fills the display snapshots the UI publishes.
//
// Panels: band-aware attention heatmap (dark = masked OR outside the band,
// white outline marks each row's band edge), receptive-field coverage strip
// (visible keys per query — ramps to the band width and stays flat, the
// visual signature of local attention), next-token distribution, pre-Adam
// gradient norms, loss curve and the token-stream output pane.

// ---------------------------------------------------------------------------
// Display widgets (plain Draw, no engine dependencies)
// ---------------------------------------------------------------------------

// Colored grid of the attention matrix with token labels along both axes;
// causally masked AND out-of-band positions stay dark grey, and the first
// in-band key of each row gets a light outline so the sliding boundary reads
// instantly.
class AttentionGrid : public Ctrl {
	typedef AttentionGrid CLASSNAME;
public:
	String title;
	Vector<double> mat;   // n x n, row-major
	Vector<String> lab;   // per-row/column token labels
	int n = 0;
	int band = 0;         // current sliding-window width (0 = full causal)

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

// Receptive-field strip: one horizontal bar per query row showing how many
// keys it may attend to (counted from the live attention matrix). With a
// band active the bars ramp up to the band width and stay flat; full causal
// gives the plain triangle — the two shapes side by side are the whole story
// of this example.
class CoverageStrip : public Ctrl {
	typedef CoverageStrip CLASSNAME;
public:
	String title;
	String caption;

	void Set(const Vector<double>& mat, int n_, const String& cap_);
	virtual void Paint(Draw& w);

private:
	Vector<double> mat;
	int n = 0;
};

// Scrollable custom-drawn output pane: each token renders as its own chip
// separated by a thin vertical rule, background-tinted green proportionally
// to the sampling probability supplied for it (dark = confident pick);
// tokens without a probability get neutral chips. Prose note lines are drawn
// as wrapped text above the stream. (Pattern inherited from MiniTransformer's
// TokenPane; DocEdit in this U++ build has no per-range styling API.)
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

// ---------------------------------------------------------------------------
// Main window
// ---------------------------------------------------------------------------

struct AttentionBandsWindow : public TopWindow {
	typedef AttentionBandsWindow CLASSNAME;

	BandNet net;
	TokenPane output_pane;                // token-stream output (tinted chips)
	Label status_label;
	ParamBadge param_badge;               // big model-size nameplate + reference ratios
	Button train_button, stop_button, generate_button;
	Button pause_button, step_button;     // streaming-generation transport
	LineEdit prompt_edit;

	AttentionGrid attn_grid;
	CoverageStrip coverage;
	BarList next_dist, grad_bars;
	LossCurve loss_curve;

	// Control column: learning-rate and band-width sliders plus the reset
	// button. The band slider is this example's subject — everything else
	// on the screen exists to show what it does.
	Splitter side_split;              // [control column | panel grid]
	Ctrl ctrl_col;
	Label knob_head, lr_label, band_label, speed_label;
	SliderCtrl lr_slide, band_slide, speed_slide;
	Button reset_button;
	Option gen_stream_opt;               // ON = animated streaming sample, OFF = classic generate-all
	void LrSlide();
	void BandSlide();
	void SpeedSlide();
	void ResetClick();

	// Resizable layout: outer horizontal splitter (control column | panel
	// grid); the grid's left pane stacks the attention heatmap over the
	// coverage strip, its right side splits into two rows of two panels.
	Splitter hsplit_grid, vleft_col, vsplit_rows, hsplit_top, hsplit_bot;

	// Two-page tab strip: the panel page above, and the shared input-
	// tokenization / vocabulary board. The strip is used for its tabs only —
	// both pages anchor off the window directly and PageChanged flips their
	// visibility (the MiniTransformer pattern; this shell had no TabCtrl
	// before the Tokens tab arrived).
	TabCtrl pages;
	TokenBoard tok_board;                // shared package examples/TokenViz
	void PageChanged();

	Mutex lock;
	bool running = false;
	bool stopped = true;

	enum { CTRL_W = 1060, CTRL_H = 760 };

	AttentionBandsWindow();
	~AttentionBandsWindow();           // drains the worker threads before members die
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

	static const int SNAP_WIN = BandNet::WIN;
};

#endif