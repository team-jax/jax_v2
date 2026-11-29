// Decides whether can_node may send a position command to an AK45 (docs/ARCHITECTURE.md §5.1, §8).
// Pure C++, no ROS. Thread-safe: the receive thread and ROS callbacks both call it.
#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>

#include "jax_can/protocol.hpp"

namespace jax_can {

using Clock = std::chrono::steady_clock;

enum class Block { None, NotArmed, Released, EStop, NoFeedback, NeedsRearm, MotorError, OverTemp };
const char* to_string(Block b);

class Ak45Guard {
 public:
  Ak45Guard(std::chrono::milliseconds feedback_timeout, int max_temperature_c);

  // A feedback that arrives after a gap >= feedback_timeout latches NeedsRearm and drops the
  // stored target: the motor may have been power-cycled, so its zero (power-on position) moved.
  // A non-zero error code drops the target and latches NeedsRearm the same way.
  // temperature >= max_temperature_c latches OverTemp until the process restarts.
  void on_feedback(const Ak45Feedback& fb, Clock::time_point now);

  void arm();    // armed, estop cleared, NeedsRearm cleared. Targets are kept.
  void estop();  // new commands refused; stored targets are kept and resent (hold)
  // Not armed, e-stop cleared, targets dropped: the resend stops and the motors let go. A motor that was armed and
  // keeps sending feedback is Released (it kept its power, so its zero is still right); after a gap it is NotArmed.
  void release();
  bool armed() const;
  bool estopped() const;

  Block check(uint8_t id, Clock::time_point now) const;       // for a new command
  Block check_hold(uint8_t id, Clock::time_point now) const;  // for the resend (ignores EStop)

  void set_target(uint8_t id, double deg);
  std::optional<double> target(uint8_t id) const;
  std::optional<Ak45Feedback> last(uint8_t id) const;
  double age_s(uint8_t id, Clock::time_point now) const;  // inf if no feedback yet

 private:
  struct Slot {
    std::optional<Ak45Feedback> last;
    Clock::time_point last_rx{};
    std::optional<double> target;
    bool needs_rearm = false;
    bool over_temp = false;
    bool released = false;
  };
  static int index(uint8_t id);
  Block check_hold_locked(int i, Clock::time_point now) const;

  const std::chrono::milliseconds timeout_;
  const int max_temp_c_;
  mutable std::mutex mu_;
  bool armed_ = false;
  bool estop_ = false;
  std::array<Slot, kAk45Ids.size()> slots_{};
};

}  // namespace jax_can
