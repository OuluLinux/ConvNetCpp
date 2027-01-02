#include "RouterMoE.h"

#include <stdlib.h>

GUI_APP_MAIN {
        // Headless verification mode:
        //   ROUTERMOE_SELFTEST=1 ./bin/RouterMoE
        if (getenv("ROUTERMOE_SELFTEST")) {
                SetExitCode(RouterMoESelfTest());
                return;
        }

        try {
                RouterMoEWindow w;
                w.Init();
                w.Run();
        }
        catch (Exc e) {
                PromptOK(e);
        }
}