#ifndef _TOKENVIZ_h_
#define _TOKENVIZ_h_

#include <CtrlLib/CtrlLib.h>

using namespace Upp;

// Shared input-tokenization / vocabulary viewer for the era-demo GUIs
// (MiniTransformer, AttentionBands, CharGen2). Pure presentation widgets —
// no engine dependencies: each example feeds it whatever token data its own
// net/vocab already holds, so the panel can never disagree with the model.
//
// Layout per the user's spec: TWO independent scroll areas separated by a
// real U++ Splitter (horz — the lists sit side by side):
//   vocab list — own ArrayCtrl, one row per discovered token
//                (id | tinted chip | occurrence count | frequency bar)
//   word list  — own ArrayCtrl, one row per word:
//                column 1 = the full word (syllables concatenated back),
//                column 2 = the word separated into its token chips
// Each ArrayCtrl carries its own framework scrollbar / wheel / keyboard.
// The first version merged both sections into ONE custom-drawn pane with a
// hand-rolled fake scrollbar — replaced after the user flagged both the
// merged scroll area and the missing Splitter/ArrayCtrl structure.
//
// Chip grammar matches the output TokenPanes (quantized tint steps, space
// tokens drawn as '_', thin rules between adjacent chips).

// Lookup context shared by the chip/bar Display objects (they live inside
// this file's anonymous namespace; the vectors are TokenBoard members whose
// addresses stay stable, so raw pointers are safe for the widget lifetime).
struct TokenVizCtx {
	const Vector<String>* vocab;    // label by id (' ' for the toy tokenizer)
	const Vector<int>*    counts;   // occurrence count by id
	double cmax = 1;                // highest count, for normalized tints
};

class TokenBoard : public Ctrl {
	typedef TokenBoard CLASSNAME;
public:
	TokenBoard();

	String title;        // section caption above everything
	String source_line;  // which corpus file was actually used (self-describing run)

	// Flat data: vocabulary labels by id + the corpus as a token-id sequence.
	// Occurrence counts are derived here from idx (the engines do not track
	// them); call SetWords after this.
	void SetTokens(const String& src_, const Vector<String>& vocab_, const Vector<int>& idx_);

	// Word view: each entry is one word as a run of token ids.
	void SetWords(const Vector<Vector<int>>& words_);

	// Captions are custom-painted (framework text widgets — TextCtrl/
	// RichText, and Label here too — render BLANK in this shell regardless
	// of content, a trap already documented for the output panes).
	virtual void Paint(Draw& w);
	// Positions the splitter strip under the painted caption band.
	virtual void Layout();

private:
	Splitter split;         // horz divider between the two lists
	ArrayCtrl vocab_list;
	ArrayCtrl words_list;

	// Data (addresses handed to the Display objects once, in the ctor):
	Vector<String> vocab;
	Vector<int>    counts;      // per vocab id, from idx
	TokenVizCtx    ctx;
};

// Groups a flat token-id sequence into words by breaking at every token
// whose label equals space_label (e.g. " " for the toy syllable tokenizer,
// or the space character for the char-level demo). Empty groups are
// dropped. Used by the examples at startup; lives here so all three demos
// segment identically.
void GroupWords(const Vector<int>& idx, const Vector<String>& vocab,
                const String& space_label, Vector<Vector<int>>& out);

#endif