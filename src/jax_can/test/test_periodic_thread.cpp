// PeriodicThread: can_node's AK45 hold resend runs on it, away from the executor thread that writes DDS, so a stalled
// DDS write never pauses the resend (docs/ARCHITECTURE.md §5.1, §7.1).
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <vector>

#include "jax_can/periodic_thread.hpp"

using jax_can::PeriodicThread;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

namespace {

struct Calls {
  std::mutex mu;
  std::vector<Clock::time_point> t;
  void add() {
    std::lock_guard<std::mutex> lk(mu);
    t.push_back(Clock::now());
  }
  std::vector<Clock::time_point> get() {
    std::lock_guard<std::mutex> lk(mu);
    return t;
  }
};

double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }

}  // namespace

TEST(PeriodicThread, FirstCallOnePeriodAfterStartThenFixedRate) {
  Calls c;
  const auto start = Clock::now();
  {
    PeriodicThread p(20ms, [&] { c.add(); });
    std::this_thread::sleep_for(1010ms);
  }
  const auto t = c.get();
  ASSERT_GE(t.size(), 45u);
  EXPECT_LE(t.size(), 50u);
  EXPECT_GE(ms(t[0] - start), 19.0);
}

TEST(PeriodicThread, ScheduleDoesNotDriftWithTheCallDuration) {
  // A sleep(period) after each call would give 1000 / (10 + 4) = 71 calls; the fixed schedule keeps 100.
  Calls c;
  {
    PeriodicThread p(10ms, [&] {
      c.add();
      std::this_thread::sleep_for(4ms);
    });
    std::this_thread::sleep_for(1005ms);
  }
  EXPECT_GE(c.get().size(), 90u);
  EXPECT_LE(c.get().size(), 100u);
}

TEST(PeriodicThread, OverrunGetsOneLateCallThenTheGridWithoutABurst) {
  // Same rule as the rclcpp wall timer it replaces (rcl_timer_call): the slot missed while a call ran is served once,
  // as soon as that call returns; the other missed slots are skipped and the original grid resumes.
  Calls c;
  std::atomic<int> n{0};
  {
    PeriodicThread p(20ms, [&] {
      c.add();
      if (++n == 3) std::this_thread::sleep_for(110ms);
    });
    std::this_thread::sleep_for(500ms);
  }
  const auto t = c.get();
  ASSERT_GE(t.size(), 6u);
  // calls 1, 2, 3 at 20, 40, 60 ms; call 3 returns at 170 ms
  EXPECT_NEAR(ms(t[3] - t[2]), 110.0, 8.0) << "the missed 80 ms slot is served as soon as call 3 returns";
  EXPECT_NEAR(ms(t[4] - t[2]), 120.0, 8.0) << "then the 180 ms slot: 100..160 skipped, no burst";
  EXPECT_NEAR(ms(t[5] - t[4]), 20.0, 8.0);
  EXPECT_LE(t.size(), 21u);  // 25 slots in 500 ms, 4 skipped
}

TEST(PeriodicThread, StopIsPromptAndNoCallAfterIt) {
  std::atomic<int> n{0};
  PeriodicThread p(1s, [&] { ++n; });
  std::this_thread::sleep_for(20ms);
  const auto t0 = Clock::now();
  p.stop();
  EXPECT_LT(ms(Clock::now() - t0), 50.0) << "stop must not wait out the period";
  std::this_thread::sleep_for(1100ms);
  EXPECT_EQ(n.load(), 0);
  p.stop();  // idempotent
}

TEST(PeriodicThread, StopWaitsForARunningCall) {
  // can_node destroys the CAN socket after stop(): no call may still be using it.
  std::atomic<bool> inside{false};
  std::atomic<bool> entered{false};
  PeriodicThread p(5ms, [&] {
    inside = true;
    entered = true;
    std::this_thread::sleep_for(50ms);
    inside = false;
  });
  while (!entered) std::this_thread::sleep_for(1ms);
  p.stop();
  EXPECT_FALSE(inside.load());
}
