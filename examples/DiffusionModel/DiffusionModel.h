#ifndef _DiffusionModel_h
#define _DiffusionModel_h

#include <CtrlLib/CtrlLib.h>
#include <ConvNet/ConvNet.h>
#include <ConvNetCtrl/ConvNetCtrl.h>

using namespace Upp;
using namespace ConvNet;

// Toy DDPM-style diffusion model (Ho et al. 2020) on MNIST-sized images:
// a conv net predicts the noise added at a randomly chosen timestep, and
// sampling runs the reverse process starting from pure noise. A single
// Session hosts the noise-prediction network - there is no discriminator
// or generator pair here.
class DiffusionModelLayer {
protected:
	Session model;
	ConvNet::OnlineAverage loss_av;

	int timesteps = 50;
	int input_width = 28, input_height = 28, input_depth = 1;

	// Linear noise schedule as in the original DDPM paper
	Vector<double> betas, alphas, alpha_bars;

	void BuildSchedule();
	String NetworkJson() const;
	Volume DenoiseStep(Volume& x, int t);

public:
	DiffusionModelLayer();

	void Init();               // build schedule + network via Session::MakeLayers
	void Train();              // one forward-diffusion MSE step
	Volume Generate();         // full reverse-process sampling run

	double PickAverageCost();
	Session& GetSession() { return model; }
};

class DiffusionModel : public TopWindow {
	Splitter vsplit;
	ParentCtrl options_panel;

	struct PanelCtrl : ParentCtrl {
		TrainingGraph loss_graph;
		Button sample_button;
		ImageCtrl sample_view;

		void CtrlLayout(ParentCtrl& parent) {
			parent.Add(loss_graph.HSizePos().TopPos(0, 200));
			parent.Add(sample_button.TopPos(200, 32));
			parent.Add(sample_view.LeftPos(0, 260).TopPos(240, 260));
		}
	};

	PanelCtrl ctrl_panel;
	ConvNet::SessionConvLayers model_layer_view;
	Mutex lock;
	bool running = false, stopped = true;
	DiffusionModelLayer l;

public:
	typedef DiffusionModel CLASSNAME;

	DiffusionModel();
	~DiffusionModel() { running = false; while (!stopped) Sleep(100); }

	Session& ModelSession() { return l.GetSession(); }

	void Init();
	void Training();
	void RefreshData();
	void Sample();             // button handler: Generate() into sample_view
};

#endif