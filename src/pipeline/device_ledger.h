// The device-memory ledger passed to the planner: engine-owned bytes outside the arena, the opaque driver/other
// remainder, and the reserve. Pure host code so the planning tests can inject measured values.
#pragma once

#include <cstddef>
#include <optional>

#include "planner/planner.h"

namespace mi::pipeline {

// The ledger categories that are known to the engine. `outside_live_bytes` is the part of `outside` currently
// allocated (plan-only control and layout-only side branches are budgeted but not measured as live).
struct DeviceMemoryLedger {
  std::size_t arena_bytes = 0;
  std::size_t graph_bytes = 0;
  planner::KnownOutsideMemory outside;
  std::size_t outside_live_bytes = 0;

  std::size_t known_outside_bytes() const { return outside.total(); }
  std::size_t known_live_bytes() const { return arena_bytes + graph_bytes + outside_live_bytes; }
};

struct MeasuredDriverMemory {
  std::size_t bytes = 0;
  planner::DriverSource source = planner::DriverSource::kFallback;
  std::optional<std::size_t> process_used_bytes;
};

// Resolve the opaque driver/other allowance: an explicit override wins; else a measured process total minus the known
// live engine allocations; else the fixed fallback. A measured value that is not above the known live sum is treated as
// unavailable, since that means the query missed part of this process.
MeasuredDriverMemory resolve_driver_memory(std::optional<std::size_t> process_used_bytes, std::size_t known_live_bytes,
                                           std::size_t override_bytes);

}  // namespace mi::pipeline
