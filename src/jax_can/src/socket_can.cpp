#include "jax_can/socket_can.hpp"

#include <fcntl.h>
#include <linux/can.h>
#include <linux/can/error.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <thread>

namespace jax_can {

const char* to_string(BusState s) {
  switch (s) {
    case BusState::Active: return "error-active";
    case BusState::Warning: return "error-warning";
    case BusState::Passive: return "error-passive";
    case BusState::BusOff: return "bus-off";
    case BusState::Down: return "link-down";
  }
  return "?";
}

std::unique_ptr<SocketCan> SocketCan::open(const std::string& iface, std::string* error) {
  auto fail = [&](const char* what, int fd) -> std::unique_ptr<SocketCan> {
    if (error) *error = iface + ": " + what + ": " + std::strerror(errno);
    if (fd >= 0) ::close(fd);
    return nullptr;
  };
  const unsigned idx = if_nametoindex(iface.c_str());
  if (idx == 0) return fail("no such interface", -1);

  const int fd = ::socket(PF_CAN, SOCK_RAW | SOCK_NONBLOCK | SOCK_CLOEXEC, CAN_RAW);
  if (fd < 0) return fail("socket", -1);

  // bind() succeeds on a down interface; check explicitly so we fail at start.
  ifreq ifr{};
  std::strncpy(ifr.ifr_name, iface.c_str(), IFNAMSIZ - 1);
  if (ioctl(fd, SIOCGIFFLAGS, &ifr) < 0) return fail("SIOCGIFFLAGS", fd);
  if (!(ifr.ifr_flags & IFF_UP)) {
    if (error) *error = iface + ": interface is down (ip link set " + iface + " up type can bitrate 1000000)";
    ::close(fd);
    return nullptr;
  }

  const can_filter filters[2] = {
      {0x00002900u | CAN_EFF_FLAG, (CAN_EFF_MASK & ~0xFFu) | CAN_EFF_FLAG},
      {kPressureStdId, CAN_SFF_MASK | CAN_EFF_FLAG},
  };
  if (setsockopt(fd, SOL_CAN_RAW, CAN_RAW_FILTER, filters, sizeof(filters)) < 0) return fail("CAN_RAW_FILTER", fd);

  const can_err_mask_t err_mask = CAN_ERR_TX_TIMEOUT | CAN_ERR_LOSTARB | CAN_ERR_CRTL | CAN_ERR_PROT | CAN_ERR_TRX |
                                  CAN_ERR_ACK | CAN_ERR_BUSOFF | CAN_ERR_BUSERROR | CAN_ERR_RESTARTED;
  if (setsockopt(fd, SOL_CAN_RAW, CAN_RAW_ERR_FILTER, &err_mask, sizeof(err_mask)) < 0) {
    return fail("CAN_RAW_ERR_FILTER", fd);
  }

  sockaddr_can addr{};
  addr.can_family = AF_CAN;
  addr.can_ifindex = static_cast<int>(idx);
  if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) return fail("bind", fd);
  return std::unique_ptr<SocketCan>(new SocketCan(fd));
}

SocketCan::SocketCan(int fd) : fd_(fd) {}

SocketCan::~SocketCan() { ::close(fd_); }

bool SocketCan::send(const Frame& f) {
  if (!is_sendable(f)) {
    std::lock_guard<std::mutex> lk(mu_);
    ++c_.tx_refused;
    return false;
  }
  can_frame cf{};
  cf.can_id = f.extended ? ((f.id & CAN_EFF_MASK) | CAN_EFF_FLAG) : (f.id & CAN_SFF_MASK);
  cf.can_dlc = f.len;
  std::memcpy(cf.data, f.data.data(), f.len);
  const ssize_t n = ::write(fd_, &cf, sizeof(cf));
  std::lock_guard<std::mutex> lk(mu_);
  if (n == static_cast<ssize_t>(sizeof(cf))) {
    ++c_.tx_ok;
    return true;
  }
  ++c_.tx_dropped;  // EAGAIN / ENOBUFS / ENETDOWN: drop, the next cycle sends the latest value
  return false;
}

std::optional<Frame> SocketCan::receive(std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  pollfd p{fd_, POLLIN, 0};
  const int r = ::poll(&p, 1, static_cast<int>(timeout.count()));
  if (r <= 0) return std::nullopt;
  if (p.revents & (POLLERR | POLLHUP | POLLNVAL)) {
    // e.g. ENETDOWN after `ip link set can0 down`. Read SO_ERROR to clear it, record the
    // state, and wait out the timeout so the caller's loop does not spin.
    int err = 0;
    socklen_t len = sizeof(err);
    getsockopt(fd_, SOL_SOCKET, SO_ERROR, &err, &len);
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (err == ENETDOWN || (p.revents & (POLLHUP | POLLNVAL))) c_.state = BusState::Down;
    }
    std::this_thread::sleep_until(deadline);
    return std::nullopt;
  }
  if (!(p.revents & POLLIN)) return std::nullopt;
  can_frame cf{};
  const ssize_t n = ::read(fd_, &cf, sizeof(cf));
  if (n != static_cast<ssize_t>(sizeof(cf))) {
    if (n < 0 && errno == ENETDOWN) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        c_.state = BusState::Down;
      }
      std::this_thread::sleep_until(deadline);
    }
    return std::nullopt;
  }
  if (cf.can_id & CAN_ERR_FLAG) {
    on_error_frame(cf.can_id, cf.data);
    return std::nullopt;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    ++c_.rx_frames;
    if (c_.state == BusState::Down) c_.state = BusState::Active;  // link is back
  }
  Frame f{};
  f.extended = (cf.can_id & CAN_EFF_FLAG) != 0;
  f.id = f.extended ? (cf.can_id & CAN_EFF_MASK) : (cf.can_id & CAN_SFF_MASK);
  f.len = cf.can_dlc > 8 ? 8 : cf.can_dlc;
  std::memcpy(f.data.data(), cf.data, f.len);
  return f;
}

void SocketCan::on_error_frame(uint32_t can_id, const uint8_t* data) {
  std::lock_guard<std::mutex> lk(mu_);
  ++c_.err_frames;
  if (can_id & CAN_ERR_BUSOFF) {
    c_.state = BusState::BusOff;
    ++c_.bus_off;
  } else if (can_id & CAN_ERR_RESTARTED) {
    c_.state = BusState::Active;
  } else if (can_id & CAN_ERR_CRTL) {
    const uint8_t c = data[1];
    if (c & (CAN_ERR_CRTL_RX_PASSIVE | CAN_ERR_CRTL_TX_PASSIVE)) {
      c_.state = BusState::Passive;
    } else if (c & (CAN_ERR_CRTL_RX_WARNING | CAN_ERR_CRTL_TX_WARNING)) {
      c_.state = BusState::Warning;
    } else if (c & CAN_ERR_CRTL_ACTIVE) {
      c_.state = BusState::Active;
    }
  }
  if (can_id & CAN_ERR_ACK) ++c_.ack_errors;
}

BusCounters SocketCan::counters() const {
  std::lock_guard<std::mutex> lk(mu_);
  return c_;
}

}  // namespace jax_can
