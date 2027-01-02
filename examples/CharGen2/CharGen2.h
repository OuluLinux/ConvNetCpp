#ifndef _CHARGEN2_h_
#define _CHARGEN2_h_

#include <CtrlLib/CtrlLib.h>

using namespace Upp;

#include <ConvNet/RecurrentSession.h>
#include <TokenViz/TokenViz.h>

// CharGen2 — era demo #2 of docs/era-demos-roadmap.md: recurrent character
// models (the Karpathy-char-RNN / LSTM lineage, 2015) rendered with the same
// live-panel grammar the Transformer demos established: architecture
// schematic, per-timestep hidden-state heat grid with character row labels,
// next-character distribution vs ground truth, perplexity curve, streaming
// generation with Pause/Step transport + speed slider + instant toggle, and
// the parameter-count nameplate. v1 (examples/CharGen) stays untouched as
// the historical reference; this package drives the SAME engine
// (ConvNet::RecurrentSession) through its public API plus the additive
// introspection/streaming hooks added for it.
//
// Character-level vocabulary on the shared toy corpus ($CHARGEN2_CORPUS
// override -> repo-root corpus.txt -> embedded default), ids from 1 up with
// 0 reserved as START input / END target — the RecurrentSession convention.

using namespace ConvNet;

// Headless verification harness (main.cpp runs it under CHARGEN2_SELFTEST=1):
// convergence on the toy corpus PLUS a bit-identity guard proving the
// PrepareGeneration/GenerationStep streaming path reproduces Predict's
// sampled trajectory exactly under an identical seed.
int CharGen2SelfTest();

// Toy-family dataset convention (same lookup order and self-describing
// source reporting as MiniTransformer/AttentionBands).
String GetCharGen2Corpus();
String GetCharGen2CorpusSource();

// ---------------------------------------------------------------------------
// Display widgets (plain Draw, no engine dependencies)
// ---------------------------------------------------------------------------

// Architecture schematic: input chars -> embedding -> stacked recurrent
// blocks (each with its self-recurrence arrow) -> decoder -> softmax -> next
// char. Per-model internals are annotated: ReLU for RNN, the four gate
// sub-chips for LSTM, the t-gate carry for Highway. Sizes come from the live
// session so switching models re-labels the diagram automatically.
class SchematicPane : public Ctrl {
	typedef SchematicPane CLASSNAME;
public:
	String title;
	int model = 1;               // 0=RNN 1=LSTM 2=Highway
	Vector<int> layer_sizes;     // hidden units per depth
	int letter_size = 5;         // embedding width (-1 for Highway: none)
	int vocab = 0;               // character vocabulary size

	void Set(int model_, const Vector<int>& sizes_, int ls_, int vocab_);
	virtual void Paint(Draw& w);
};

// Hidden-state heat grid: rows = timesteps of the most recent forward pass,
// columns = hidden units grouped into per-layer blocks separated by heavier
// rules; each row labelled with the character that timestep consumed.
// Diverging warm/cool colormap over values normalized by the block max.
class HiddenGrid : public Ctrl {
	typedef HiddenGrid CLASSNAME;
public:
	String title;
	String caption;
	Vector<double> mat;          // rows x cols, row-major
	int rows = 0;
	int cols = 0;
	Vector<int> layer_cols;      // unit count per layer (block boundaries)
	Vector<String> row_lab;      // one character label per timestep

	void Set(const Vector<double>& m_, int rows_, int cols_, const Vector<int>& lc_, const Vector<String>& rl_, const String& cap_);
	virtual void Paint(Draw& w);
};

// Horizontal bar list: name, proportional bar, value; optional highlighted
// entry (the ground-truth character) and a wrapped caption line above.
class BarList : public Ctrl {
	typedef BarList CLASSNAME;
public:
	String title;
	Vector<String> names;
	Vector<double> vals;
	int hi = -1;                 // highlighted row, or -1
	String caption;              // drawn above the bars
	double vmax = 1.0;           // bar scale (largest value)

	void Set(const Vector<String>& names_, const Vector<double>& vals_, int hi_, const String& caption_, double vmax_);
	virtual void Paint(Draw& w);
};

// Rolling perplexity curve with bucket-mean smoothing and autoscaled axis.
class LossCurve : public Ctrl {
	typedef LossCurve CLASSNAME;
public:
	String title;
	Vector<double> pts;          // chronological perplexities (capped by caller)

	void Add(double v);
	virtual void Paint(Draw& w);
};

// Scrollable custom-drawn output pane: each generated CHARACTER renders as
// its own chip tinted by its sampling probability (dark = confident pick);
// spaces get a distinct cool-grey wide chip so word boundaries stay visible.
// Prose note lines wrap above the stream.
class TokenPane : public Ctrl {
	typedef TokenPane CLASSNAME;
public:
	Vector<String> notes;
	Vector<String> toks;         // single-character chips (space = "_")
	Vector<double> tp;           // per-token confidence, < 0 = untinted

	void Set(const Vector<String>& notes_, const Vector<String>& toks_, const Vector<double>& tp_);
	virtual void Paint(Draw& w);
	virtual void MouseWheel(Point p, int zdelta, dword keyflags);

private:
	int scroll_y = 0;
};

// Nameplate for the model-size culture: exact trainable-parameter count in
// the caption, human-scaled big number, ratios against reference models.
class ParamBadge : public Ctrl {
	typedef ParamBadge CLASSNAME;
public:
	String head;
	String big;
	Vector<String> ratios;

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

struct CharGen2Window : public TopWindow {
	typedef CharGen2Window CLASSNAME;

	RecurrentSession ses;

	// Corpus-side state (UI thread, fixed after Init/Reload)
	Vector<String> lines;            // corpus sentences (one example each)
	Vector<String> vocab;            // printable chars by id (id 0 = START/END)
	Vector<int> char_id;             // 256-entry byte -> id table (-1 = unknown)

	SchematicPane schematic;
	HiddenGrid hidden_grid;
	BarList next_dist;
	LossCurve loss_curve;
	TokenPane output_pane;
	ParamBadge param_badge;

	Label status_label;
	Button train_button, stop_button, generate_button;
	Button pause_button, step_button;
	LineEdit prompt_edit;
	DropList model_list;
	DropList token_list;              // tokenization mode: syllables | char
	Button reset_tokens_button;       // rebuild vocab+session (weights reset)
	Option gen_stream_opt;

	// Tokenization mode: 0 = char-level (legacy), 1 = syllable subwords
	// (the DEFAULT — the toy trade-off the user chose even though pure
	// character modelling is the historically canonical char-RNN setup).
	int tok_mode = 1;

	Splitter side_split;             // [control column | panel grid]
	Ctrl ctrl_col;
	Label knob_head, lr_label, temp_label, speed_label, model_label, tok_label;
	SliderCtrl lr_slide, temp_slide, speed_slide;
	Button reset_button;

	Splitter hsplit_grid, vleft_col, vsplit_bot, hsplit_out;   // hsplit_out = [prediction | output pane]

	// Two-page tab strip: the panel page above, and the shared input-
	// tokenization / vocabulary board (examples/TokenViz) showing this demo's
	// character-level vocab and space-grouped words. Strip used for tabs only;
	// both pages anchor off the window and PageChanged flips visibility.
	TabCtrl pages;
	TokenBoard tok_board;
	void PageChanged();

	int ui_model = -1;                          // last architecture index applied
	Vector<double> hook_step_probs;             // engine-hook stream, folded per tick
	int gen_count_req = 98;                     // engine hard-caps samples near 100 steps
	int demo_step_limit = 0;                    // 0 = free-run training (env/CLI driven)
	bool auto_gen = false;                      // CHARGEN2_AUTOGEN: stream one sample after capped training
	void AutoGen();

	Mutex lock;
	bool running = false;
	bool stopped = true;

	enum { CTRL_W = 1120, CTRL_H = 780 };

	CharGen2Window();
	~CharGen2Window();                 // drains the worker threads before members die
	void Init();
	void BuildSession();                       // (re)load JSON preset + Init weights
	String ModelName() const;
	void ReloadBadge();
	String CorpusNext(const Vector<int>& tail) const;   // corpus continuation snippet

	void TrainClick();
	void StopClick();
	void GenerateClick();
	void PauseClick();
	void StepClick();
	void Training();                           // worker: Learn loop
	void Generation();                         // worker: streaming sampler
	void BatchGeneration();                    // worker: classic generate-all (toggle OFF)
	void PublishSnap();                        // UI-thread publisher
	void RefreshStatus();
	void GuiEnable();
	void GuiReenable();
	void FillPreviewSnap();                    // untrained greedy preview (Init/model switch/reset)
	void FCopyHiddenRows(int r0, int r_end, const Vector<int>& consumed); // must hold lock
	void DrainWorkers();                       // stop both workers and wait (UI thread)
	void LrSlide();
	void TempSlide();
	void SpeedSlide();
	void ModelChange();
	void ResetClick();
	void TokenModeChange();           // droplist: char <-> syllables, then full rebuild
	void ResetTokensClick();          // same rebuild path, manual trigger
	void RebuildTokens();             // DrainWorkers + re-vocab + BuildSession + panels
	Vector<int> TokenizeText(const String& s) const;   // prompt/preview -> ids in the live mode
	void FillTokBoard();              // (re)feed the TokenViz board from vocab+lines
	void FillOutputVocab();           // neutral-chip vocabulary listing in the output pane

	// ---- snapshot fields written by the worker under lock ----
	// Training view: the last trained example and every step's distribution.
	Vector<int> snap_tokseq;                   // index_sequence view: [START, c0..c(n-1)]
	Vector<double> snap_step_probs;            // nsteps x Vout flattened distributions
	Vector<int> snap_targets;                  // ground-truth target id per step
	int snap_nsteps = 0;
	int snap_show = -1;                        // step the prediction panel points at
	// Hidden-state view: rows x total-units flattened, captured right after Learn.
	Vector<double> snap_hidden;
	int snap_hrows = 0;
	int snap_hcols = 0;
	Vector<int> snap_layer_cols;               // units per depth (blocks)
	Vector<String> snap_row_lab;               // one character label per hidden row
	// Metrics
	Vector<double> loss_hist;                  // perplexity history (capped)
	int loss_pub = 0;
	double snap_ppl = 0.0;
	double snap_clip = 0.0;
	int snap_ticks = 0;
	// Generation view
	bool generating = false;
	bool gen_busy = false;                     // worker truly alive (only it clears this)
	bool gen_paused = false;
	int gen_step_q = 0;
	bool gen_mode = false;                     // which worker owns the GUI enable state
	int gen_speed = 12;                        // characters/s
	double gen_temp = 0.75;
	Vector<int> gen_seed;                      // ids mapped from the prompt field
	Vector<String> gen_chips;                  // sampled characters
	Vector<double> gen_probs;                  // their pick probabilities
	Vector<double> snap_gen_probs;             // full distribution behind latest pick
	Vector<int> snap_gen_tail;                 // generation token ids (for hidden rows)
	int gen_done = 0;
	String snap_corpus_next;
	int snap_source = 0;                       // 0 = training, 1 = generation
};

#endif