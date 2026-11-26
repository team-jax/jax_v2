// SocketCAN socket owned by can_node (docs/ARCHITECTURE.md §5.1). Pure C++, no ROS.
// - kernel filters: extended 0x29xx (AK45 feedback) and standard 0x006 (pressure) only
// - non-blocking send: a full tx queue drops the frame and counts it (no stale backlog)
// - poll-based receive with timeout, so shutdown never hangs on a silent bus (v1 did)
// - bus error frames update counters/state (same transitions as v1 ak45_can)
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "jax_can/protocol.hpp"

namespace jax_can {

enum class BusState { Active, Warning, Passive, BusOff, Down };
const char* to_string(BusState s);

struct BusCounters {
  uint64_t tx_ok = 0;
  uint64_t tx_dropped = 0;
  uint64_t tx_refused = 0;  // frames outside the send allowlist (never written)
  uint64_t rx_frames = 0;
  uint64_t err_frames = 0;
  uint64_t ack_errors = 0;
  uint64_t bus_off = 0;
  BusState state = BusState::Active;
};

class SocketCan {
 public:
  // nullptr on failure; *error gets "<iface>: <reason>".
  static std::unique_ptr<SocketCan> open(const std::string& iface, std::string* error);
  ~SocketCan();
  SocketCan(const SocketCan&) = delete;
  SocketCan& operator=(const SocketCan&) = delete;

  bool send(const Frame& f);
  // Next data frame, or nullopt on timeout / error frame (error frames only update counters).
  std::optional<Frame> receive(std::chrono::milliseconds timeout);
  BusCounters counters() const;

 private:
  explicit SocketCan(int fd);
  void on_error_frame(uint32_t can_id, const uint8_t* data);

  int fd_;
  mutable std::mutex mu_;
  BusCounters c_;
};

}  // namespace jax_can
