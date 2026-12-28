#include "GangGallery.h"
#include "GanLayers.h"

String GanModeTitle(int mode) {
	switch (mode) {
		case GAN_MODE_VANILLA:    return "Vanilla GAN";
		case GAN_MODE_CONDITIONAL:return "Conditional GAN";
		case GAN_MODE_TOY1D:      return "1D Toy GAN";
	}
	return "GAN";
}

GanLayerBase* CreateGanLayer(int mode) {
	switch (mode) {
		case GAN_MODE_VANILLA:    return new GANLayer;
		case GAN_MODE_CONDITIONAL:return new ConditionalGANLayer;
	}
	return NULL;
}

ConvGanWindow::ConvGanWindow(GanLayerBase* layer, const String& title) : l(layer) {
	Title("GAN Gallery: " + title);
	Sizeable().MaximizeBox().MinimizeBox().Zoomable();
	SetRect(0, 0, 900, 640);

	Add(options_panel.LeftPos(0, 300).VSizePos());
	Add(vsplit.HSizePos(300, 0).VSizePos());

	vsplit.Vert();
	vsplit << gen_layer_view << disc_layer_view;

	gen_layer_view.SetColor();
	disc_layer_view.SetColor();

	ctrl_panel.CtrlLayout(options_panel);
}

void ConvGanWindow::Init() {
	l->Init(0);

	disc_layer_view.SetSession(l->GetDiscriminator());
	gen_layer_view.SetSession(l->GetGenerator());
	disc_layer_view.RefreshLayers();
	gen_layer_view.RefreshLayers();

	ctrl_panel.disc_graph.SetSession(l->GetDiscriminator());
	ctrl_panel.gen_graph.SetSession(l->GetGenerator());
	ctrl_panel.disc_graph.SetModeLoss();
	ctrl_panel.gen_graph.SetModeLoss();

	Thread::Start(THISBACK(Training));
}

void ConvGanWindow::Training() {
	running = true;
	stopped = false;

	TimeStop ts;

	int iter = 0;

	while (running) {
		lock.Enter();
		l->Train();
		iter++;
		lock.Leave();

		if (ts.Elapsed() >= 1000 / 60) {
			PostCallback(THISBACK(RefreshData));
			ts.Reset();
		}

		if (iter % 10 == 0) {
			ctrl_panel.disc_graph.PostAddValue(l->PickAverageDiscriminatorCost());
			ctrl_panel.gen_graph.PostAddValue(l->PickAverageGeneratorCost());
		}
	}

	stopped = true;
}

void ConvGanWindow::RefreshData() {
	disc_layer_view.Refresh();
	gen_layer_view.Refresh();
	ctrl_panel.disc_graph.RefreshData();
	ctrl_panel.gen_graph.RefreshData();
}