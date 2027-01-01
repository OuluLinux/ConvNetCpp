#include "CharGen2.h"

#include <stdlib.h>

GUI_APP_MAIN {
	// Headless verification mode for CI-style checking:
	//   CHARGEN2_SELFTEST=1 ./bin/CharGen2
	if (getenv("CHARGEN2_SELFTEST")) {
		SetExitCode(CharGen2SelfTest());
		return;
	}

	try {
		CharGen2Window w;
		w.Init();
		w.Run();
	}
	catch (Exc e) {
		PromptOK(e);
	}
}