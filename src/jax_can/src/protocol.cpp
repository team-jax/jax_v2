#include "jax_can/protocol.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace jax_can {

std::string to_string(const Frame& f) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), f.extended ? "%08X#" : "%03X#", f.id);
  std::string s(buf);
  for (uint8_t i = 0; i < f.len && i < 8; ++i) {
    std::snprintf(buf, sizeof(buf), "%02X", f.data[i]);
    s += buf;
  }
  return s;
}

bool is_ak45_id(uint8_t id) {
  for (auto k : kAk45Ids) {
    if (k == id) return true;
  }
  return false;
}

bool is_sendable(const Frame& f) {
  if (f.extended) return (f.id >> 8) == kAk45PosMode && is_ak45_id(static_cast<uint8_t>(f.id & 0xFF)) && f.len == 4;
  return f.id == kServoStdId && f.len == 3;
}

std::optional<Frame> ak45_position_frame(uint8_t id, double deg) {
  if (!is_ak45_id(id) || !std::isfinite(deg) || std::fabs(deg) > kAk45MaxAbsDeg) return std::nullopt;
  // double + round: v1 used float and truncation (10 deg -> 99981).
  const auto v = static_cast<int32_t>(std::lround(deg * 10000.0));
  const auto u = static_cast<uint32_t>(v);
  Frame f{(kAk45PosMode << 8) | id, true, 4, {}};
  f.data[0] = static_cast<uint8_t>(u >> 24);
  f.data[1] = static_cast<uint8_t>(u >> 16);
  f.data[2] = static_cast<uint8_t>(u >> 8);
  f.data[3] = static_cast<uint8_t>(u);
  return f;
}

std::optional<Frame> servo_frame(uint8_t id, double deg) {
  if (id >= kServoCount || !std::isfinite(deg)) return std::nullopt;
  const long x10 = std::lround(deg * 10.0);
  if (x10 < 0 || x10 > kServoMaxX10) return std::nullopt;
  Frame f{kServoStdId, false, 3, {}};
  f.data[0] = id;
  f.data[1] = static_cast<uint8_t>(x10 >> 8);
  f.data[2] = static_cast<uint8_t>(x10 & 0xFF);
  return f;
}

static int16_t be16(const Frame& f, int i) {
  return static_cast<int16_t>((static_cast<uint16_t>(f.data[i]) << 8) | f.data[i + 1]);
}

std::optional<Ak45Feedback> parse_ak45_feedback(const Frame& f) {
  if (!f.extended || f.len < 8 || (f.id >> 8) != kAk45FeedbackFunc) return std::nullopt;
  const auto id = static_cast<uint8_t>(f.id & 0xFF);
  if (!is_ak45_id(id)) return std::nullopt;
  return Ak45Feedback{id, be16(f, 0) * 0.1, be16(f, 2) * 10.0, be16(f, 4) * 0.01,
                      static_cast<int8_t>(f.data[6]), f.data[7]};
}

std::optional<std::vector<uint8_t>> parse_pressure_raw(const Frame& f) {
  if (f.extended || f.id != kPressureStdId) return std::nullopt;
  return std::vector<uint8_t>(f.data.begin(), f.data.begin() + std::min<uint8_t>(f.len, 8));
}

}  // namespace jax_can
