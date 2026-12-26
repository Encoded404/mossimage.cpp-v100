// The pure device-memory ledger: measured process use -> driver remainder, explicit override, fallback, and the
// engine-owned known buckets. No GPU or NVML is needed; the pipeline injects the query result.
#include <gtest/gtest.h>

#include "pipeline/device_ledger.h"
#include "planner/planner.h"

namespace {

using mi::pipeline::DeviceMemoryLedger;
using mi::pipeline::resolve_driver_memory;
using mi::planner::DriverSource;
using mi::planner::kDriverFallbackBytes;

TEST(DeviceLedger, MeasuredProcessMinusKnownLive) {
  const auto r = resolve_driver_memory(std::size_t{1} << 30, std::size_t{700} << 20, 0);
  EXPECT_EQ(r.source, DriverSource::kMeasured);
  EXPECT_EQ(r.bytes, (std::size_t{1} << 30) - (std::size_t{700} << 20));
  ASSERT_TRUE(r.process_used_bytes.has_value());
  EXPECT_EQ(*r.process_used_bytes, std::size_t{1} << 30);
}

TEST(DeviceLedger, ExplicitOverrideWins) {
  const auto r = resolve_driver_memory(std::size_t{4} << 30, std::size_t{1} << 30, std::size_t{256} << 20);
  EXPECT_EQ(r.source, DriverSource::kOverride);
  EXPECT_EQ(r.bytes, std::size_t{256} << 20);
  EXPECT_FALSE(r.process_used_bytes.has_value());
}

TEST(DeviceLedger, MissingOrIncompleteMeasurementFallsBack) {
  for (const auto used : {std::optional<std::size_t>{}, std::optional<std::size_t>{std::size_t{512} << 20}}) {
    const auto r = resolve_driver_memory(used, std::size_t{512} << 20, 0);
    EXPECT_EQ(r.source, DriverSource::kFallback);
    EXPECT_EQ(r.bytes, kDriverFallbackBytes);
    EXPECT_FALSE(r.process_used_bytes.has_value());
  }
}

TEST(DeviceLedger, KnownBucketsAndLiveSubset) {
  DeviceMemoryLedger l;
  l.arena_bytes = std::size_t{2} << 30;
  l.graph_bytes = 64 << 20;
  l.outside.lora_side_branches = std::size_t{128} << 20;
  l.outside.control_embedder = 16 << 20;
  l.outside.control_plan = 32 << 20;       // plan-only: budgeted, not live
  l.outside.time_embedding = 108 << 10;
  l.outside.static_kernels = 264 << 10;
  l.outside_live_bytes = l.outside.lora_side_branches + l.outside.control_embedder + l.outside.time_embedding +
                         l.outside.static_kernels;
  EXPECT_EQ(l.known_outside_bytes(), l.outside.total());
  EXPECT_EQ(l.known_live_bytes(), l.arena_bytes + l.graph_bytes + l.outside_live_bytes);
  EXPECT_EQ(l.known_outside_bytes() - l.outside_live_bytes, l.outside.control_plan);
}

TEST(DeviceLedger, DriverSourceNames) {
  EXPECT_STREQ(mi::planner::driver_source_name(DriverSource::kFallback), "fallback");
  EXPECT_STREQ(mi::planner::driver_source_name(DriverSource::kMeasured), "measured");
  EXPECT_STREQ(mi::planner::driver_source_name(DriverSource::kOverride), "override");
}

}  // namespace
