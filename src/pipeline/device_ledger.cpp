#include "pipeline/device_ledger.h"

namespace mi::pipeline {

MeasuredDriverMemory resolve_driver_memory(std::optional<std::size_t> process_used_bytes, std::size_t known_live_bytes,
                                           std::size_t override_bytes) {
  if (override_bytes != 0) return {override_bytes, planner::DriverSource::kOverride, std::nullopt};
  if (process_used_bytes && *process_used_bytes > known_live_bytes) {
    return {*process_used_bytes - known_live_bytes, planner::DriverSource::kMeasured, process_used_bytes};
  }
  return {planner::kDriverFallbackBytes, planner::DriverSource::kFallback, std::nullopt};
}

}  // namespace mi::pipeline
