#include "AttentionBands.h"

#include <stdlib.h>

GUI_APP_MAIN {
	// Headless verification mode for CI-style checking:
	//   ATTENTIONBANDS_SELFTEST=1 ./bin/AttentionBands
	if (getenv("ATTENTIONBANDS_SELFTEST")) {
		SetExitCode(BandNetSelfTest());
		return;
	}

	try {
		AttentionBandsWindow w;
		w.Init();
		w.Run();
	}
	catch (Exc e) {
		PromptOK(e);
	}
}