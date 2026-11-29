#include "jax_can/ak45_guard.hpp"

#include <limits>

namespace jax_can {

const char* to_string(Block b) {
  switch (b) {
    case Block::None: return "None";
    case Block::NotArmed: return "NotArmed";
    case Block::Released: return "Released";
    case Block::EStop: return "EStop";
    case Block::NoFeedback: return "NoFeedback";
    case Block::NeedsRearm: return "NeedsRearm";
    case Block::MotorError: return "MotorError";
    case Block::OverTemp: return "OverTemp";
  }
  return "?";
}

Ak45Guard::Ak45Guard(std::chrono::milliseconds feedback_timeout, int max_temperature_c)
    : timeout_(feedback_timeout), max_temp_c_(max_temperature_c) {}

int Ak45Guard::index(uint8_t id) {
  for (size_t i = 0; i < kAk45Ids.size(); ++i) {
    if (kAk45Ids[i] == id) return static_cast<int>(i);
  }
  return -1;
}

void Ak45Guard::on_feedback(const Ak45Feedback& fb, Clock::time_point now) {
  const int i = index(fb.id);
  if (i < 0) return;
  std::lock_guard<std::mutex> lk(mu_);
  Slot& s = slots_[i];
  if (s.last && now - s.last_rx >= timeout_) {
    s.needs_rearm = true;
    s.released = false;
    s.target.reset();
  }
  if (fb.error != 0) {  // stall/over-current etc.: do not drive back to the old pose by itself
    s.needs_rearm = true;
    s.target.reset();
  }
  if (fb.temperature_c >= max_temp_c_) s.over_temp = true;
  s.last = fb;
  s.last_rx = now;
}

void Ak45Guard::arm() {
  std::lock_guard<std::mutex> lk(mu_);
  armed_ = true;
  estop_ = false;
  for (auto& s : slots_) s.needs_rearm = s.released = false;
}

void Ak45Guard::estop() {
  std::lock_guard<std::mutex> lk(mu_);
  estop_ = true;
}

void Ak45Guard::release() {
  std::lock_guard<std::mutex> lk(mu_);
  for (auto& s : slots_) {
    s.released = s.released || (armed_ && s.last && !s.needs_rearm);
    s.target.reset();
  }
  armed_ = false;
  estop_ = false;
}

bool Ak45Guard::armed() const {
  std::lock_guard<std::mutex> lk(mu_);
  return armed_;
}

bool Ak45Guard::estopped() const {
  std::lock_guard<std::mutex> lk(mu_);
  return estop_;
}

Block Ak45Guard::check_hold_locked(int i, Clock::time_point now) const {
  if (i < 0) return Block::NoFeedback;
  const Slot& s = slots_[i];
  if (!armed_) {
    if (!s.released) return Block::NotArmed;
    return now - s.last_rx >= timeout_ ? Block::NoFeedback : Block::Released;
  }
  if (!s.last || now - s.last_rx >= timeout_) return Block::NoFeedback;
  if (s.last->error != 0) return Block::MotorError;
  if (s.needs_rearm) return Block::NeedsRearm;
  if (s.over_temp) return Block::OverTemp;
  return Block::None;
}

Block Ak45Guard::check(uint8_t id, Clock::time_point now) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (armed_ && estop_) return Block::EStop;
  return check_hold_locked(index(id), now);
}

Block Ak45Guard::check_hold(uint8_t id, Clock::time_point now) const {
  std::lock_guard<std::mutex> lk(mu_);
  return check_hold_locked(index(id), now);
}

void Ak45Guard::set_target(uint8_t id, double deg) {
  const int i = index(id);
  if (i < 0) return;
  std::lock_guard<std::mutex> lk(mu_);
  slots_[i].target = deg;
}

std::optional<double> Ak45Guard::target(uint8_t id) const {
  const int i = index(id);
  if (i < 0) return std::nullopt;
  std::lock_guard<std::mutex> lk(mu_);
  return slots_[i].target;
}

std::optional<Ak45Feedback> Ak45Guard::last(uint8_t id) const {
  const int i = index(id);
  if (i < 0) return std::nullopt;
  std::lock_guard<std::mutex> lk(mu_);
  return slots_[i].last;
}

double Ak45Guard::age_s(uint8_t id, Clock::time_point now) const {
  const int i = index(id);
  std::lock_guard<std::mutex> lk(mu_);
  if (i < 0 || !slots_[i].last) return std::numeric_limits<double>::infinity();
  return std::chrono::duration<double>(now - slots_[i].last_rx).count();
}

}  // namespace jax_can
