// can_node: the only process that owns the SocketCAN socket (docs/ARCHITECTURE.md §5.1).
//
// - Commands are in MOTOR-frame degrees. Any invalid entry rejects the whole message.
// - Nothing moves before /can/arm. /can/estop refuses new commands and keeps resending the
//   last AK45 targets (hold). Current Brake 0A is never sent.
// - AK45 targets are resent at resend_hz while Ak45Guard allows it (feedback fresh, no error,
//   no over-temperature, no feedback gap since arm).
// - Threads: the receive thread only parses frames and updates state; it never touches DDS. A DDS write can block
//   for hundreds of ms (docs/ARCHITECTURE.md §7.1), and AK45 feedback processed that late latches NeedsRearm.
//   STM pressure frames are stamped at reception and handed to a publisher thread (HandoffQueue).
// - The AK45 hold resend has a thread of its own (PeriodicThread) for the same reason: the executor thread writes DDS,
//   and the motor lets go when the resend stops. It touches only Ak45Guard and the CAN socket, never rclcpp or DDS.
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "jax_can/ak45_guard.hpp"
#include "jax_can/handoff_queue.hpp"
#include "jax_can/periodic_thread.hpp"
#include "jax_can/protocol.hpp"
#include "jax_can/socket_can.hpp"
#include "jax_interfaces/msg/ak45_feedback.hpp"
#include "jax_interfaces/msg/command_result.hpp"
#include "jax_interfaces/msg/motor_command.hpp"
#include "jax_interfaces/msg/pressure_raw.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_srvs/srv/trigger.hpp"

namespace jax_can {

using FeedbackMsg = jax_interfaces::msg::Ak45Feedback;
using jax_interfaces::msg::CommandResult;
using jax_interfaces::msg::MotorCommand;
using jax_interfaces::msg::PressureRaw;
using std_srvs::srv::Trigger;

// 5 s of 10 Hz STM frames: only a publisher thread blocked that long drops (the oldest) frames.
constexpr std::size_t kPressureQueue = 50;

class CanNode : public rclcpp::Node {
 public:
  CanNode()
      : Node("can_node"),
        iface_(declare_parameter<std::string>("can_interface", "can0")),
        guard_(std::chrono::milliseconds(declare_parameter<int>("feedback_timeout_ms", 200)),
               static_cast<int>(declare_parameter<int>("max_temperature_c", 100))) {
    const double resend_hz = declare_parameter<double>("resend_hz", 10.0);
    const double feedback_hz = declare_parameter<double>("feedback_publish_hz", 50.0);
    const double status_hz = declare_parameter<double>("status_hz", 2.0);
    for (double hz : {resend_hz, feedback_hz, status_hz}) {
      if (!(hz > 0.0 && hz <= 1000.0)) throw std::runtime_error("rates must be in (0, 1000] Hz");
    }

    // One owner per CAN interface. An abstract unix socket name lives in the network namespace,
    // exactly where the interface is visible, so it also stops a second can_node started from
    // another container on the host network (a /tmp lock file would not: each container has its own /tmp).
    // The kernel releases it when the process dies.
    const std::string lock_name = "jax_can_" + iface_;
    lock_fd_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_un ua{};
    ua.sun_family = AF_UNIX;
    std::memcpy(ua.sun_path + 1, lock_name.data(), std::min(lock_name.size(), sizeof(ua.sun_path) - 2));
    const auto ua_len = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + 1 + std::min(lock_name.size(), sizeof(ua.sun_path) - 2));
    if (lock_fd_ < 0 || ::bind(lock_fd_, reinterpret_cast<sockaddr*>(&ua), ua_len) < 0) {
      throw std::runtime_error("another can_node already owns " + iface_ + " (abstract socket @" + lock_name + ")");
    }
    std::string err;
    can_ = SocketCan::open(iface_, &err);
    if (!can_) throw std::runtime_error("cannot open CAN: " + err + " (is the interface up?)");

    const auto rel = rclcpp::QoS(10).reliable();
    result_pub_ = create_publisher<CommandResult>("/can/command_result", rel);
    feedback_pub_ = create_publisher<FeedbackMsg>("/can/ak45/feedback", rclcpp::SensorDataQoS());
    pressure_pub_ = create_publisher<PressureRaw>("/can/pressure_raw", rel);
    status_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/can/status", rel);

    ak45_sub_ = create_subscription<MotorCommand>(
        "/can/ak45/command", rel, [this](const MotorCommand& m) { on_ak45_command(m); });
    servo_sub_ = create_subscription<MotorCommand>(
        "/can/servo/command", rel, [this](const MotorCommand& m) { on_servo_command(m); });

    arm_srv_ = create_service<Trigger>("/can/arm", [this](const Trigger::Request::SharedPtr,
                                                          Trigger::Response::SharedPtr res) {
      guard_.arm();
      RCLCPP_INFO(get_logger(), "armed");
      res->success = true;
      res->message = "armed";
    });
    estop_srv_ = create_service<Trigger>("/can/estop", [this](const Trigger::Request::SharedPtr,
                                                              Trigger::Response::SharedPtr res) {
      guard_.estop();
      RCLCPP_WARN(get_logger(), "ESTOP: new commands refused, holding last AK45 targets");
      res->success = true;
      res->message = "estop: holding last targets";
    });

    release_srv_ = create_service<Trigger>("/can/release", [this](const Trigger::Request::SharedPtr,
                                                                  Trigger::Response::SharedPtr res) {
      std::lock_guard<std::mutex> tx(ak45_tx_mu_);  // not between the resend thread's read and its send
      guard_.release();
      RCLCPP_WARN(get_logger(), "RELEASED: AK45 targets dropped, the arm is limp; /init to move again");
      res->success = true;
      res->message = "released: the arm is limp, Init to move again";
    });

    feedback_timer_ = create_wall_timer(period(feedback_hz), [this] { publish_feedback(); });
    status_timer_ = create_wall_timer(period(status_hz), [this] { publish_status(); });

    pressure_thread_ = std::thread([this] { pressure_publish_loop(); });
    rx_thread_ = std::thread([this] { rx_loop(); });
    resend_thread_ = std::make_unique<PeriodicThread>(period(resend_hz), [this] { resend(); });
    RCLCPP_INFO(get_logger(), "can_node on %s: not armed (no motion until /can/arm)", iface_.c_str());
  }

  ~CanNode() override {
    if (resend_thread_) resend_thread_->stop();  // before can_ goes; the resend stops with the node, as the timer did
    running_ = false;
    if (rx_thread_.joinable()) rx_thread_.join();  // receive() polls with 100 ms timeout
    pressure_q_.close();
    if (pressure_thread_.joinable()) pressure_thread_.join();
    if (lock_fd_ >= 0) ::close(lock_fd_);
  }

 private:
  static std::chrono::nanoseconds period(double hz) {
    return std::chrono::nanoseconds(static_cast<int64_t>(1e9 / hz));
  }

  // Whole-message validation shared by AK45 and servo commands. Fills frames on success.
  template <typename Encode>
  static std::string validate(const MotorCommand& m, Encode encode, std::vector<Frame>* frames) {
    if (m.id.empty()) return "empty command";
    if (m.id.size() != m.angle_deg.size()) return "id/angle_deg length mismatch";
    std::set<uint8_t> seen;
    for (size_t i = 0; i < m.id.size(); ++i) {
      if (!seen.insert(m.id[i]).second) return "duplicate id " + std::to_string(m.id[i]);
      auto f = encode(m.id[i], m.angle_deg[i]);
      if (!f) {
        std::ostringstream os;
        os << "id " << int(m.id[i]) << " angle " << m.angle_deg[i] << " deg invalid (unknown id or out of range)";
        return os.str();
      }
      frames->push_back(*f);
    }
    return "";
  }

  void publish_result(const MotorCommand& m, const char* target, bool accepted, std::vector<uint8_t> sent,
                      const std::string& reason) {
    CommandResult r;
    r.header = m.header;
    r.target = target;
    r.accepted = accepted;
    r.sent_id = std::move(sent);
    r.reason = reason;
    result_pub_->publish(r);
    if (!accepted) RCLCPP_WARN(get_logger(), "%s command rejected: %s", target, reason.c_str());
  }

  void on_ak45_command(const MotorCommand& m) {
    std::vector<Frame> frames;
    const std::string bad = validate(m, ak45_position_frame, &frames);
    if (!bad.empty()) return publish_result(m, "ak45", false, {}, bad);

    std::vector<uint8_t> sent;
    std::string reason;
    {
      std::lock_guard<std::mutex> tx(ak45_tx_mu_);
      const auto now = Clock::now();
      for (size_t i = 0; i < m.id.size(); ++i) {
        const Block b = guard_.check(m.id[i], now);
        if (b != Block::None) {
          reason += "id " + std::to_string(m.id[i]) + ": " + to_string(b) + "; ";
          continue;
        }
        guard_.set_target(m.id[i], m.angle_deg[i]);
        if (can_->send(frames[i])) {
          sent.push_back(m.id[i]);
        } else {
          reason += "id " + std::to_string(m.id[i]) + ": tx dropped (resend will retry); ";
        }
      }
    }
    publish_result(m, "ak45", true, std::move(sent), reason);
  }

  void on_servo_command(const MotorCommand& m) {
    std::vector<Frame> frames;
    const std::string bad = validate(m, servo_frame, &frames);
    if (!bad.empty()) return publish_result(m, "servo", false, {}, bad);
    if (!guard_.armed()) return publish_result(m, "servo", true, {}, "NotArmed");
    if (guard_.estopped()) return publish_result(m, "servo", true, {}, "EStop");

    std::vector<uint8_t> sent;
    std::string reason;
    for (size_t i = 0; i < frames.size(); ++i) {
      if (can_->send(frames[i])) {
        sent.push_back(m.id[i]);
      } else {
        reason += "id " + std::to_string(m.id[i]) + ": tx dropped; ";
      }
    }
    publish_result(m, "servo", true, std::move(sent), reason);
  }

  // Resend thread. Under ak45_tx_mu_ so it cannot read a target, lose the CPU to a new command that stores and sends
  // a newer one, and then put the older target on the bus after it.
  void resend() {
    std::lock_guard<std::mutex> tx(ak45_tx_mu_);
    const auto now = Clock::now();
    for (uint8_t id : kAk45Ids) {
      const auto t = guard_.target(id);
      if (t && guard_.check_hold(id, now) == Block::None) can_->send(*ak45_position_frame(id, *t));
    }
  }

  void rx_loop() {
    while (running_) {
      auto f = can_->receive(std::chrono::milliseconds(100));
      if (!f) continue;
      if (auto fb = parse_ak45_feedback(*f)) {
        guard_.on_feedback(*fb, Clock::now());
      } else if (auto p = parse_pressure_raw(*f)) {
        PressureRaw msg;
        msg.header.stamp = now();  // reception time
        msg.data = std::move(*p);
        pressure_q_.push(std::move(msg));
      }
    }
  }

  // The only thread that writes /can/pressure_raw: frames in reception order, drained as they come.
  void pressure_publish_loop() {
    for (;;) {
      auto msgs = pressure_q_.wait_pop_all();
      if (msgs.empty()) return;  // closed
      for (const auto& m : msgs) {
        try {
          pressure_pub_->publish(m);
        } catch (const std::exception& e) {
          if (rclcpp::ok()) RCLCPP_ERROR(get_logger(), "/can/pressure_raw publish failed: %s", e.what());
        }
      }
    }
  }

  void publish_feedback() {
    const auto t = Clock::now();
    FeedbackMsg m;
    m.header.stamp = now();
    for (uint8_t id : kAk45Ids) {
      const auto fb = guard_.last(id);
      m.id.push_back(id);
      m.position_deg.push_back(fb ? fb->position_deg : std::nan(""));
      m.speed_erpm.push_back(fb ? fb->speed_erpm : std::nan(""));
      m.current_a.push_back(fb ? fb->current_a : std::nan(""));
      m.temperature_c.push_back(fb ? fb->temperature_c : 0);
      m.error.push_back(fb ? fb->error : 0);
      m.age_s.push_back(guard_.age_s(id, t));
      m.commandable.push_back(guard_.check(id, t) == Block::None);
    }
    feedback_pub_->publish(m);
  }

  void publish_status() {
    using diagnostic_msgs::msg::DiagnosticStatus;
    using diagnostic_msgs::msg::KeyValue;
    const auto c = can_->counters();
    const auto t = Clock::now();
    DiagnosticStatus s;
    s.name = "can_node";
    s.hardware_id = iface_;
    auto kv = [&](const std::string& k, const std::string& v) {
      KeyValue x;
      x.key = k;
      x.value = v;
      s.values.push_back(x);
    };
    kv("armed", guard_.armed() ? "true" : "false");
    kv("estop", guard_.estopped() ? "true" : "false");
    kv("bus_state", to_string(c.state));
    kv("tx_ok", std::to_string(c.tx_ok));
    kv("tx_dropped", std::to_string(c.tx_dropped));
    kv("rx_frames", std::to_string(c.rx_frames));
    kv("err_frames", std::to_string(c.err_frames));
    kv("ack_errors", std::to_string(c.ack_errors));
    kv("bus_off", std::to_string(c.bus_off));
    kv("pressure_dropped", std::to_string(pressure_q_.dropped()));
    bool blocked = false;
    for (uint8_t id : kAk45Ids) {
      const Block b = guard_.check(id, t);
      blocked |= b != Block::None;
      kv("ak45_" + std::to_string(id), to_string(b));
      // Hold state ignores the e-stop: init_service needs to know whether a motor rebooted (NeedsRearm)
      // while e-stopped, which check() hides behind EStop.
      kv("ak45_" + std::to_string(id) + "_hold", to_string(guard_.check_hold(id, t)));
    }
    if (c.state == BusState::BusOff || c.state == BusState::Passive || c.state == BusState::Down) {
      s.level = DiagnosticStatus::ERROR;
      s.message = std::string("CAN ") + to_string(c.state);
    } else if (blocked) {
      s.level = DiagnosticStatus::WARN;
      s.message = "some AK45 not commandable";
    } else {
      s.level = DiagnosticStatus::OK;
      s.message = "ok";
    }
    diagnostic_msgs::msg::DiagnosticArray a;
    a.header.stamp = now();
    a.status.push_back(s);
    status_pub_->publish(a);
  }

  const std::string iface_;
  Ak45Guard guard_;
  int lock_fd_ = -1;
  std::unique_ptr<SocketCan> can_;
  std::atomic<bool> running_{true};
  HandoffQueue<PressureRaw> pressure_q_{kPressureQueue};
  std::thread pressure_thread_;
  std::thread rx_thread_;
  // Held while an AK45 target is stored and sent (command) or read and resent (resend thread). Only guard calls and
  // non-blocking CAN writes run under it, never DDS.
  std::mutex ak45_tx_mu_;
  std::unique_ptr<PeriodicThread> resend_thread_;

  rclcpp::Publisher<CommandResult>::SharedPtr result_pub_;
  rclcpp::Publisher<FeedbackMsg>::SharedPtr feedback_pub_;
  rclcpp::Publisher<PressureRaw>::SharedPtr pressure_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr status_pub_;
  rclcpp::Subscription<MotorCommand>::SharedPtr ak45_sub_, servo_sub_;
  rclcpp::Service<Trigger>::SharedPtr arm_srv_, estop_srv_, release_srv_;
  rclcpp::TimerBase::SharedPtr feedback_timer_, status_timer_;
};

}  // namespace jax_can

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  int rc = 0;
  try {
    auto node = std::make_shared<jax_can::CanNode>();
    rclcpp::spin(node);
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("can_node"), "%s", e.what());
    rc = 1;
  }
  rclcpp::shutdown();
  return rc;
}
