#include <Core/Core.h>

using namespace Upp;

// Headless runner for the RouterMoE (MoENet) mixture-of-experts self-test:
// pulls the net implementation straight in so this console harness needs no
// dependency on the GUI package's config, and needs no display session
// (unlike the same self-test inside the GUI binary). Run from the repo root
// so corpus.txt is found by relative path; exits nonzero when the self-test
// fails.
#include "../../examples/RouterMoE/MoENet.cpp"

CONSOLE_APP_MAIN {
        SetExitCode(RouterMoESelfTest());
}