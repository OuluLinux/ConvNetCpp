#include "DiffusionModel.h"

// Render a [-1,1]-valued volume as a nearest-neighbour-scaled grayscale image
static Image VolumeToImage(const Volume& v, int scale) {
	int W = v.GetWidth() * scale;
	int H = v.GetHeight() * scale;

	ImageBuffer buf(W, H);
	RGBA* px = buf.Begin();

	for (int y = 0; y < v.GetHeight(); y++) {
		for (int x = 0; x < v.GetWidth(); x++) {
			int g = (int)((v.Get(x, y, 0) + 1.0) * 0.5 * 255.0);
			g = max(0, min(255, g));
			RGBA c;
			c.r = c.g = c.b = (byte)g;
			c.a = 255;
			for (int sy = 0; sy < scale; sy++)
				for (int sx = 0; sx < scale; sx++)
					px[(y * scale + sy) * W + x * scale + sx] = c;
		}
	}

	return Image(buf);
}

DiffusionModel::DiffusionModel() {
	Sizeable().MaximizeBox().MinimizeBox().Zoomable();
	Title("DiffusionModel example");
	SetRect(0, 0, 900, 640);
	running = false; stopped = true;

	Add(options_panel.LeftPos(0, 300).VSizePos());
	Add(vsplit.HSizePos(300, 0).VSizePos());

	options_panel.Add(ctrl_panel.SizePos());
	ctrl_panel.CtrlLayout(options_panel);
	ctrl_panel.sample_button << THISBACK(Sample);

	vsplit.Vert();
	vsplit << model_layer_view;

	model_layer_view.SetColor();
}

void DiffusionModel::Init() {
	l.Init();

	model_layer_view.SetSession(l.GetSession());
	model_layer_view.RefreshLayers();

	ctrl_panel.loss_graph.SetSession(l.GetSession());
	ctrl_panel.loss_graph.SetModeLoss();

	Thread::Start(THISBACK(Training));
}

void DiffusionModel::Training() {
	running = true; stopped = false;

	TimeStop ts;
	int iter = 0;

	while (running) {
		lock.Enter();
		l.Train();
		iter++;
		lock.Leave();

		if (ts.Elapsed() >= 1000 / 60) {
			PostCallback(THISBACK(RefreshData));
			ts.Reset();
		}

		if (iter % 10 == 0)
			ctrl_panel.loss_graph.PostAddValue(l.PickAverageCost());
	}

	stopped = true;
}

void DiffusionModel::RefreshData() {
	model_layer_view.Refresh();
	ctrl_panel.loss_graph.RefreshData();
}

void DiffusionModel::Sample() {
	lock.Enter();
	Volume generated = l.Generate();
	lock.Leave();
	ctrl_panel.sample_view.SetImage(VolumeToImage(generated, 8));
}