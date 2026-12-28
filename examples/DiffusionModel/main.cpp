#include "DiffusionModel.h"
#include "LoaderMNIST.h"

GUI_APP_MAIN
{
	try {
		DiffusionModel app;

		{
			ConvNet::LoaderMNIST loader(app.ModelSession());
			loader.Run();
			if (loader.IsFail())
				return;
		}

		app.Init();
		app.Run();
	}
	catch (Exc e) {
		PromptOK(e);
	}

	Thread::ShutdownThreads();
}