#ifndef _TOKENVIZ_h_
#define _TOKENVIZ_h_

#include <CtrlLib/CtrlLib.h>

using namespace Upp;

// Shared input-tokenization / vocabulary board for the era-demo GUIs
// (MiniTransformer, AttentionBands, CharGen2). Pure display widget — no
// engine dependencies: each example feeds it whatever token data its own
// net/vocab already holds, so the panel never disagrees with the model.
//
// Two stacked sections in one scrollable pane:
//   VOCABULARY — one row per discovered token: id, chip, corpus occurrence
//                count and a proportional bar (frequency view).
//   WORDS      — the corpus re-grouped into words (chip runs separated by a
//                wider boundary rule), so multi-token words like
//                rab+bit are visible as words instead of loose syllables.
// The chip grammar matches the output TokenPanes (quantized tint steps,
// space tokens drawn as '_', single-pixel rules) so input and output read
// as one system.

class TokenBoard : public Ctrl {
	typedef TokenBoard CLASSNAME;
public:
	String title;        // section caption above everything
	String source_line;  // which corpus file was actually used (self-describing run)

	// Flat data: vocabulary labels by id + the corpus as a token-id sequence.
	// Occurrence counts are derived here from idx (the engines do not track
	// them); call SetWords after this.
	void SetTokens(const String& src_, const Vector<String>& vocab_, const Vector<int>& idx_);

	// Word view: each entry is one word as a run of token ids.
	void SetWords(const Vector<Vector<int>>& words_);

	virtual void Paint(Draw& w);
	// NOTE: the real Ctrl virtual in this toolchain takes (Point, zdelta,
	// keyflags) — an (int,int,int,dword) override matches NOTHING and silently
	// never fires (that dead-signature bug froze every pane's wheel until
	// found here). LeftDown/LeftDrag/LeftUp drive the visible scrollbar.
	virtual void MouseWheel(Point p, int zdelta, dword keyflags);
	virtual void LeftDown(Point p, dword keyflags);
	virtual void LeftDrag(Point p, dword keyflags);
	virtual void LeftUp(Point p, dword keyflags);

private:
	void ScrollTo(double frac);        // fraction-of-content -> scroll_y clamp
	bool Scrollable() const { return lay_total > lay_view && lay_view > 0; }

	mutable int lay_total = 0;         // Paint-recorded content height
	mutable int lay_view = 0;          // viewport height
	mutable int lay_row = 0;           // Paint-recorded pitch of one token row
	                                   // (1 row = 1 token); the wheel steps a
	                                   // fixed multiple of it per notch
	bool sb_drag = false;
	enum { SB_W = 14 };                // right-edge scrollbar gutter

	int scroll_y = 0;
	Vector<String> vocab;
	Vector<int> counts;         // per vocab id, from idx
	Vector<Vector<int>> words;  // move-only Vector: filled element-by-element
};

// Groups a flat token-id sequence into words by breaking at every token
// whose label equals space_label (e.g. " " for the toy syllable tokenizer,
// or the space character for the char-level demo). Empty groups are
// dropped. Used by the examples at startup; lives here so all three demos
// segment identically.
void GroupWords(const Vector<int>& idx, const Vector<String>& vocab,
                const String& space_label, Vector<Vector<int>>& out);

#endif