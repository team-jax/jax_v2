// Calls a function on a thread of its own at a fixed steady-clock period (docs/ARCHITECTURE.md §5.1). No ROS.
// can_node runs the AK45 hold resend on it: the executor thread writes DDS, and a DDS write can block for hundreds of
// ms (§7.1). The motor lets go when the resend stops, so the resend must not share that thread.
//
// Schedule (same rule as the rclcpp wall timer it replaces, rcl_timer_call): the first call one period after
// construction, then on a fixed grid (start + k * period), so the call's own duration does not stretch the period.
// Each call, as it starts, sets the next slot to the first grid slot after its own. If that slot passes while the call
// runs (or the thread is late), it is served once as soon as possible; any further missed slots are skipped, never
// sent in a burst, and the grid resumes.
#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace jax_can {

class PeriodicThread {
 public:
  using Clock = std::chrono::steady_clock;

  PeriodicThread(Clock::duration period, std::function<void()> fn)
      : period_(period), fn_(std::move(fn)), thread_([this] { run(); }) {}

  ~PeriodicThread() { stop(); }
  PeriodicThread(const PeriodicThread&) = delete;
  PeriodicThread& operator=(const PeriodicThread&) = delete;

  // Wakes the thread at once (no waiting out the period), waits for a call in progress to finish and joins.
  // No call starts after stop() returns. Idempotent; not to be called from inside fn.
  void stop() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    std::lock_guard<std::mutex> lk(join_mu_);
    if (thread_.joinable()) thread_.join();
  }

 private:
  void run() {
    auto next = Clock::now() + period_;
    std::unique_lock<std::mutex> lk(mu_);
    while (!cv_.wait_until(lk, next, [this] { return stop_; })) {
      const auto now = Clock::now();
      next += period_;
      // Started more than a period late: jump to the first slot >= now (rounded up, as rcl does).
      if (next < now) next += period_ * (1 + (now - next - Clock::duration(1)) / period_);
      lk.unlock();
      fn_();
      lk.lock();
    }
  }

  const Clock::duration period_;
  const std::function<void()> fn_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::mutex join_mu_;
  std::thread thread_;  // last: starts after everything run() uses is constructed
};

}  // namespace jax_can
