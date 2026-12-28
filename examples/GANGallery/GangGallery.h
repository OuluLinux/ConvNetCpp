#ifndef _GANGALLERY_GangGallery_h
#define _GANGALLERY_GangGallery_h

#include <CtrlLib/CtrlLib.h>
#include <ConvNet/ConvNet.h>
#include <ConvNetCtrl/ConvNetCtrl.h>

#include "GanLayers.h"

using namespace Upp;
using namespace ConvNet;

#define IMAGECLASS GANGalleryImg
#define IMAGEFILE <GANGallery/GANGallery.iml>
#include <Draw/iml_header.h>

enum GanMode {
	GAN_MODE_VANILLA = 0,
	GAN_MODE_CONDITIONAL,
	GAN_MODE_TOY1D
};

String GanModeTitle(int mode);

// Returns a fresh variant layer, or NULL for modes without a ConvNet variant
// (e.g. the 1D toy demo, which is handled outside this window).
GanLayerBase* CreateGanLayer(int mode);

// Shared demo window for the ConvNet-based GAN variants: loss graphs of the
// discriminator/generator plus their layer views. Training starts on Init().
class ConvGanWindow : public TopWindow {
	Splitter vsplit;
	ParentCtrl options_panel;

	struct PanelCtrl : ParentCtrl {
		TrainingGraph disc_graph, gen_graph;
		void CtrlLayout(ParentCtrl& parent) {
			parent.Add(disc_graph.HSizePos().TopPos(0, 200));
			parent.Add(gen_graph.HSizePos().TopPos(200, 200));
		}
	};

	PanelCtrl ctrl_panel;
	ConvNet::SessionConvLayers disc_layer_view, gen_layer_view;
	Mutex lock;
	bool running = false, stopped = true;
	GanLayerBase* l;

public:
	typedef ConvGanWindow CLASSNAME;

	ConvGanWindow(GanLayerBase* layer, const String& title);
	~ConvGanWindow() { running = false; while (!stopped) Sleep(100); delete l; }

	Session& DiscriminatorSession() { return l->GetDiscriminator(); }

	void Init();
	void Training();
	void RefreshData();
};

#endif