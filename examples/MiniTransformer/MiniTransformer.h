#ifndef _MINITRANSFORMER_h_
#define _MINITRANSFORMER_h_

#include <CtrlLib/CtrlLib.h>
#include "MiniNet.h"

// GUI shell around the hand-rolled MiniTransformerNet: Train/Stop/Generate
// controls over a background training thread.

struct MiniTransformerWindow : public TopWindow {
	typedef MiniTransformerWindow CLASSNAME;

	MiniTransformerNet net;
	TextCtrl log;
	Label status_label;
	Button train_button, stop_button, generate_button;
	LineEdit prompt_edit;

	Mutex lock;
	bool running = false;
	bool stopped = true;

	enum { CTRL_W = 640, CTRL_H = 480 };

	MiniTransformerWindow();
	void Init();
	void TrainClick();
	void StopClick();
	void GenerateClick();
	void Training();
	void RefreshStatus();
	void GuiEnable();
	void GuiReenable();
};

#endif