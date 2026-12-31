// Phase 9 (v0.9) — Strict -fno-exceptions -fno-rtti C++20 Compilation & C ABI Implementation Unit
// Verifies P9-REQ-05: wedderburn_abi.h, wedderburn_cpu.h, wedderburn_octonion.h, wedderburn_c_api.h
// ALL compile cleanly under `-std=c++20 -fno-exceptions -fno-rtti -Wall -Wextra -Werror`.

#define WB_C_API_IMPLEMENTATION
#include "../exports/cirnomars_v0.9/wedderburn_abi.h"
#include "../exports/cirnomars_v0.9/wedderburn_cpu.h"
#include "../exports/cirnomars_v0.9/wedderburn_octonion.h"
#include "../exports/cirnomars_v0.9/wedderburn_c_api.h"

// Compile-time check that v0.9 autotune lock metadata was embedded into wedderburn_abi.h
static_assert(WB_AUTOTUNE_LOCK_COUNT >= 12U, "Expected >= 12 zero-spill lock entries in v0.9 ABI");
