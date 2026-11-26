#include <gtest/gtest.h>

#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <vector>

#include "jax_can/socket_can.hpp"

using namespace jax_can;
using namespace std::chrono_literals;

namespace {
bool have_vcan0() { return if_nametoindex("vcan0") != 0; }

// Plain raw socket standing in for the other nodes on the bus.
class RawPeer {
 public:
  RawPeer() {
    fd_ = socket(PF_CAN, SOCK_RAW, CAN_RAW);
    sockaddr_can addr{};
    addr.can_family = AF_CAN;
    addr.can_ifindex = static_cast<int>(if_nametoindex("vcan0"));
    bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    timeval tv{0, 300000};
    setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  }
  ~RawPeer() { close(fd_); }
  void send(uint32_t id, bool ext, std::vector<uint8_t> data) {
    can_frame f{};
    f.can_id = ext ? (id | CAN_EFF_FLAG) : id;
    f.can_dlc = static_cast<uint8_t>(data.size());
    std::memcpy(f.data, data.data(), data.size());
    ASSERT_EQ(write(fd_, &f, sizeof(f)), static_cast<ssize_t>(sizeof(f)));
  }
  bool recv(can_frame* f) { return read(fd_, f, sizeof(*f)) == static_cast<ssize_t>(sizeof(*f)); }

 private:
  int fd_;
};
}  // namespace

TEST(SocketCan, OpenMissingInterfaceFails) {
  std::string e;
  EXPECT_EQ(SocketCan::open("nocan9", &e), nullptr);
  EXPECT_NE(e.find("nocan9"), std::string::npos);
}

TEST(SocketCan, FiltersOnlyFeedbackAndPressure) {
  if (!have_vcan0()) GTEST_SKIP() << "vcan0 not present";
  std::string e;
  auto s = SocketCan::open("vcan0", &e);
  ASSERT_NE(s, nullptr) << e;
  RawPeer peer;
  peer.send(0x2901, true, {0, 0, 0, 0, 0, 0, 30, 0});
  peer.send(0x401, true, {0, 0, 0, 0});
  peer.send(0x005, false, {1, 2, 3});
  peer.send(0x006, false, {1, 2, 3, 4, 5, 6});
  peer.send(0x2901, false, {0, 0, 0, 0, 0, 0, 0, 0});
  std::vector<Frame> got;
  while (auto f = s->receive(200ms)) got.push_back(*f);
  ASSERT_EQ(got.size(), 2u);
  EXPECT_EQ(got[0].id, 0x2901u);
  EXPECT_TRUE(got[0].extended);
  EXPECT_EQ(got[1].id, 0x006u);
  EXPECT_FALSE(got[1].extended);
  EXPECT_EQ(got[1].len, 6);
}

TEST(SocketCan, SendIsSeenOnBus) {
  if (!have_vcan0()) GTEST_SKIP() << "vcan0 not present";
  std::string e;
  auto s = SocketCan::open("vcan0", &e);
  ASSERT_NE(s, nullptr) << e;
  RawPeer peer;
  ASSERT_TRUE(s->send(*ak45_position_frame(1, 90.0)));
  can_frame f{};
  ASSERT_TRUE(peer.recv(&f));
  EXPECT_EQ(f.can_id, 0x401u | CAN_EFF_FLAG);
  EXPECT_EQ(f.can_dlc, 4);
  EXPECT_EQ(f.data[1], 0x0D);
  EXPECT_EQ(f.data[2], 0xBB);
  EXPECT_EQ(f.data[3], 0xA0);
  EXPECT_EQ(s->counters().tx_ok, 1u);
}

TEST(SocketCan, ReceiveTimesOut) {
  if (!have_vcan0()) GTEST_SKIP() << "vcan0 not present";
  std::string e;
  auto s = SocketCan::open("vcan0", &e);
  ASSERT_NE(s, nullptr) << e;
  auto t = std::chrono::steady_clock::now();
  EXPECT_FALSE(s->receive(50ms));
  EXPECT_LT(std::chrono::steady_clock::now() - t, 200ms);
}
