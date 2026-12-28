#include "GangGallery.h"
#include "GanLayers.h"
#include "ToyGan.h"
#include "LoaderMNIST.h"

#define IMAGECLASS GANGalleryImg
#define IMAGEFILE <GANGallery/GANGallery.iml>
#include <Draw/iml_source.h>

class GanModeDialog : public TopWindow {
	Array<Button> btns;
	Splitter split;

public:
	typedef GanModeDialog CLASSNAME;

	GanModeDialog() {
		Add(split.SizePos());
		split.Vert();
		AddButton("Vanilla GAN (MNIST)",        THISBACK1(Set, (int)GAN_MODE_VANILLA));
		AddButton("Conditional GAN",            THISBACK1(Set, (int)GAN_MODE_CONDITIONAL));
		AddButton("1D toy GAN (two Gaussians)", THISBACK1(Set, (int)GAN_MODE_TOY1D));
		AddButton("Exit",                       THISBACK(Close));
		SetRect(0, 0, 340, 440);
		Title("ConvNetC++ GAN Gallery");
	}

	void AddButton(String s, Callback cb) {
		Button& btn = btns.Add();
		btn.SetLabel(s);
		btn <<= cb;
		split << btn;
	}

	void Set(int i) {ret = i; Close();}
	void Close0() {Close();}

	int ret = -1;
};

GUI_APP_MAIN
{
	try {
		GanModeDialog dlg;
		dlg.Run();
		if (dlg.ret < 0)
			return;

		if (dlg.ret == GAN_MODE_TOY1D) {
			ToyGan g;
			g.Run();
			return;
		}

		GanLayerBase* l = CreateGanLayer(dlg.ret);
		if (l == NULL)
			return;

		{
			ConvNet::LoaderMNIST loader(l->GetDiscriminator());
			loader.Run();
			if (loader.IsFail()) {
				delete l;
				return;
			}
		}

		ConvGanWindow w(l, GanModeTitle(dlg.ret));
		w.Icon(GANGalleryImg::icon());
		w.Init();
		w.Run();
	}
	catch (Exc e) {
		PromptOK(e);
	}

	Thread::ShutdownThreads();
}