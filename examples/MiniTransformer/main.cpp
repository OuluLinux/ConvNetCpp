#include "MiniTransformer.h"

#include <stdlib.h>

GUI_APP_MAIN {
	// Headless verification mode for CI-style checking:
	//   MINITRANSFORMER_SELFTEST=1 ./bin/MiniTransformer
	if (getenv("MINITRANSFORMER_SELFTEST")) {
		SetExitCode(MiniTransformerSelfTest());
		return;
	}

	try {
		MiniTransformerWindow w;
		w.Init();
		w.Run();
	}
	catch (Exc e) {
		PromptOK(e);
	}
}