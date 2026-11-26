// CAN frames of the JAX robot (docs/ARCHITECTURE.md §4). Pure C++, no ROS.
//
// AK45-36 (servo mode, CubeMars manual 5.1/5.2):
//   command  extended id (mode << 8) | motor, mode 4 = position, int32 BE deg * 10000
//   feedback extended id (0x29 << 8) | motor, int16 pos*0.1 deg, int16 speed*10 ERPM,
//            int16 current*0.01 A, int8 temperature C, uint8 error
// STM32 servo board: standard id 0x005, [servo id][deg*10 H][deg*10 L], 0..1800
// STM32 pressure: standard id 0x006, layout not decided (docs/TODO.md #1) -> raw bytes
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace jax_can {

struct Frame {
  uint32_t id;
  bool extended;
  uint8_t len;
  std::array<uint8_t, 8> data{};
};

// cansend notation: extended "%08X#<hex>", standard "%03X#<hex>", upper-case hex.
std::string to_string(const Frame& f);

inline constexpr std::array<uint8_t, 4> kAk45Ids{1, 2, 3, 4};
inline constexpr double kAk45MaxAbsDeg = 360.0;
inline constexpr uint8_t kServoCount = 10;
inline constexpr int kServoMaxX10 = 1800;
inline constexpr uint32_t kServoStdId = 0x005;
inline constexpr uint32_t kPressureStdId = 0x006;
inline constexpr uint32_t kAk45PosMode = 4;
inline constexpr uint32_t kAk45FeedbackFunc = 0x29;

bool is_ak45_id(uint8_t id);

// The only frames can_node may write: extended 0x401-0x404 (len 4), standard 0x005 (len 3).
bool is_sendable(const Frame& f);

// nullopt: unknown id, non-finite angle, or |deg| > kAk45MaxAbsDeg. Never clamps.
std::optional<Frame> ak45_position_frame(uint8_t id, double deg);

// nullopt: id >= kServoCount, non-finite angle, or round(deg*10) outside 0..1800. Never clamps.
std::optional<Frame> servo_frame(uint8_t id, double deg);

struct Ak45Feedback {
  uint8_t id;
  double position_deg;
  double speed_erpm;
  double current_a;
  int8_t temperature_c;
  uint8_t error;
};

// nullopt for anything that is not an 8-byte extended 0x29xx frame of a known motor.
std::optional<Ak45Feedback> parse_ak45_feedback(const Frame& f);

// Data of a standard 0x006 frame, nullopt otherwise.
std::optional<std::vector<uint8_t>> parse_pressure_raw(const Frame& f);

}  // namespace jax_can
