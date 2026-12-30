#include "MiniTransformer.h"

// Renders the discovered vocabulary so the tokens found in the training
// dataset are directly viewable; the tokenizer only emits printable ASCII
// tokens (control characters and non-ASCII bytes never enter the vocab),
// so no sanitizing is needed here.
static String TokensView(const Vector<String>& vocab) {
	String s;
	for (int i = 0; i < vocab.GetCount(); i++) {
		if (i)
			s += ' ';
		s += vocab[i];
	}
	return s;
}

// ---------------------------------------------------------------------------
// GUI shell
// ---------------------------------------------------------------------------

MiniTransformerWindow::MiniTransformerWindow() {
	Sizeable().Zoomable();
	SetTitle("MiniTransformer example");
	SetRect(0, 0, CTRL_W, CTRL_H);
	running = false;
	stopped = true;

	Add(log.SizePos());

	Add(status_label.LeftPos(6).TopPos(CTRL_H - 52).RightPos(0));
	Add(prompt_edit.LeftPos(6, 220).TopPos(CTRL_H - 28, 24));
	Add(train_button.LeftPos(236, 70).TopPos(CTRL_H - 28, 24));
	Add(stop_button.LeftPos(312, 70).TopPos(CTRL_H - 28, 24));
	Add(generate_button.LeftPos(388, 96).TopPos(CTRL_H - 28, 24));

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
	log.Set(Format("Training dataset (%s)\nfound %d tokens:\n%s\n\nPress Train to start,",
	               src, net.V, TokensView(net.vocab)));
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

	while (true) {
		lock.Enter();
		bool go = running;
		if (go) {
			int max_start = max(0, net.corpus_idx.GetCount() - MiniTransformerNet::WIN - 1);
			net.TrainStep((int)Random(max_start + 1));
			iter++;
		}
		lock.Leave();
		if (!go)
			break;
		if (ts.Elapsed() >= 250) {
			ts.Reset();
			PostCallback(THISBACK(RefreshStatus));
		}
	}

	lock.Enter();
	stopped = true;
	lock.Leave();
	PostCallback(THISBACK(GuiReenable));
	PostCallback(THISBACK(RefreshStatus));
}

void MiniTransformerWindow::RefreshStatus() {
	double loss;
	bool stp;
	lock.Enter();
	loss = net.last_loss;
	stp = stopped;
	lock.Leave();
	String msg = Format("loss %.4f%s", loss, stp ? "   [idle]" : "");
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