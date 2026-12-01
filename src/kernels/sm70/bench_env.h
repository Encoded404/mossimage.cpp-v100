// Benchmark-only environment knobs of the Volta kernels (documented in docs/sm70.md, "Benchmark knobs"). Unset
// keeps the shipped behaviour; a malformed or out-of-range value is ignored rather than fatal, the way the harness
// treats its own MI_* hooks (MI_RUN_PERF, MI_QUANT_PERF_WINDOW_MS). The callers read a knob once per process into a
// function-local static, so comparing two settings needs two processes and never a getenv on a launch path.
#pragma once

#include <cstdlib>
#include <string_view>

namespace mi::kernels::sm70::bench {

// Case-insensitive ASCII comparison (MSVC has no strcasecmp).
inline bool equals_ci(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const char ca = a[i], cb = b[i];
    const char la = (ca >= 'A' && ca <= 'Z') ? static_cast<char>(ca - 'A' + 'a') : ca;
    const char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<char>(cb - 'A' + 'a') : cb;
    if (la != lb) return false;
  }
  return true;
}

// The variable's value, or nullptr when unset or empty.
inline const char* value(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && *v != '\0' ? v : nullptr;
}

// True when the variable is set and equals `want`, ignoring case.
inline bool is(const char* name, std::string_view want) {
  const char* v = value(name);
  return v != nullptr && equals_ci(v, want);
}

// The variable as an integer in [lo, hi]; `fallback` when it is unset, malformed or out of range.
inline int integer(const char* name, int fallback, int lo, int hi) {
  const char* v = value(name);
  if (v == nullptr) return fallback;
  char* end = nullptr;
  const long n = std::strtol(v, &end, 10);
  if (end == v || *end != '\0' || n < lo || n > hi) return fallback;
  return static_cast<int>(n);
}

}  // namespace mi::kernels::sm70::bench
