#include <gtest/gtest.h>

#include <cmath>

#include "jax_can/ak45_guard.hpp"

using namespace jax_can;
using namespace std::chrono_literals;

namespace {
const Clock::time_point t0{};
std::chrono::milliseconds ms(int n) { return std::chrono::milliseconds(n); }
Ak45Feedback fb(uint8_t id, int8_t temp = 30, uint8_t err = 0) { return {id, 0.0, 0.0, 0.0, temp, err}; }

class Guard : public ::testing::Test {
 protected:
  Ak45Guard g{200ms, 60};
};
}  // namespace

TEST_F(Guard, NotArmedFirst) {
  g.on_feedback(fb(1), t0);
  EXPECT_EQ(g.check(1, t0), Block::NotArmed);
  EXPECT_EQ(g.check_hold(1, t0), Block::NotArmed);
}

TEST_F(Guard, NoFeedbackAfterArm) {
  g.arm();
  EXPECT_EQ(g.check(1, t0), Block::NoFeedback);
}

TEST_F(Guard, FreshFeedbackAllows) {
  g.arm();
  g.on_feedback(fb(1), t0);
  EXPECT_EQ(g.check(1, t0 + ms(199)), Block::None);
  EXPECT_EQ(g.check(1, t0 + ms(200)), Block::NoFeedback);
}

TEST_F(Guard, MotorErrorBlocks) {
  g.arm();
  g.on_feedback(fb(1, 30, 2), t0);
  EXPECT_EQ(g.check(1, t0), Block::MotorError);
}

TEST_F(Guard, OverTempLatches) {
  g.arm();
  g.on_feedback(fb(1, 60), t0);
  g.on_feedback(fb(1, 40), t0 + ms(20));
  EXPECT_EQ(g.check(1, t0 + ms(20)), Block::OverTemp);
  g.arm();
  EXPECT_EQ(g.check(1, t0 + ms(20)), Block::OverTemp);
}

TEST_F(Guard, EStopBlocksNewButKeepsHold) {
  g.arm();
  g.on_feedback(fb(1), t0);
  g.set_target(1, 10.0);
  g.estop();
  EXPECT_TRUE(g.estopped());
  EXPECT_EQ(g.check(1, t0), Block::EStop);
  EXPECT_EQ(g.check_hold(1, t0), Block::None);
  EXPECT_EQ(*g.target(1), 10.0);
  g.arm();
  EXPECT_FALSE(g.estopped());
  EXPECT_EQ(g.check(1, t0), Block::None);
  EXPECT_EQ(*g.target(1), 10.0);
}

TEST_F(Guard, ReleaseDropsTheTargetsAndDisarms) {
  g.arm();
  g.on_feedback(fb(1), t0);
  g.set_target(1, 10.0);
  g.estop();
  g.release();
  EXPECT_FALSE(g.armed());
  EXPECT_FALSE(g.estopped());
  EXPECT_FALSE(g.target(1).has_value());
  EXPECT_EQ(g.check(1, t0), Block::Released);
  EXPECT_EQ(g.check_hold(1, t0), Block::Released);
  g.arm();                                     // the old target must not come back
  EXPECT_FALSE(g.target(1).has_value());
  EXPECT_EQ(g.check(1, t0), Block::None);
}

// A released motor keeps its zero (it never lost power), one that rebooted meanwhile does not.
TEST_F(Guard, ReleasedMotorThatRebootedIsNotArmed) {
  g.arm();
  g.on_feedback(fb(1), t0);
  g.on_feedback(fb(2), t0);
  g.release();
  EXPECT_EQ(g.check(1, t0 + ms(300)), Block::NoFeedback);
  g.on_feedback(fb(1), t0 + ms(300));          // back after a gap
  EXPECT_EQ(g.check(1, t0 + ms(300)), Block::NotArmed);
  EXPECT_EQ(g.check(3, t0), Block::NotArmed);  // never heard of
}

TEST_F(Guard, ReleaseBeforeArmChangesNothing) {
  g.on_feedback(fb(1), t0);
  g.release();
  EXPECT_EQ(g.check(1, t0), Block::NotArmed);
}

TEST_F(Guard, MotorThatLostPowerBeforeTheReleaseStaysNotArmed) {
  g.arm();
  g.on_feedback(fb(1), t0);
  g.on_feedback(fb(1), t0 + ms(300));          // NeedsRearm
  g.release();
  EXPECT_EQ(g.check(1, t0 + ms(300)), Block::NotArmed);
}

TEST_F(Guard, FeedbackGapRequiresRearm) {
  g.arm();
  g.on_feedback(fb(1), t0);
  g.set_target(1, 10.0);
  g.on_feedback(fb(1), t0 + ms(500));  // feedback stopped, then came back (motor may have rebooted)
  EXPECT_EQ(g.check_hold(1, t0 + ms(500)), Block::NeedsRearm);
  EXPECT_FALSE(g.target(1));
  g.arm();
  EXPECT_EQ(g.check(1, t0 + ms(500)), Block::None);
}

TEST_F(Guard, MotorsIndependent) {
  g.arm();
  g.on_feedback(fb(1), t0);
  g.on_feedback(fb(2, 30, 1), t0);
  EXPECT_EQ(g.check(1, t0), Block::None);
  EXPECT_EQ(g.check(2, t0), Block::MotorError);
}

TEST_F(Guard, AgeInfWithoutFeedback) {
  EXPECT_TRUE(std::isinf(g.age_s(3, t0)));
  g.on_feedback(fb(3), t0);
  EXPECT_NEAR(g.age_s(3, t0 + ms(50)), 0.05, 1e-9);
  EXPECT_EQ(g.last(3)->id, 3);
  EXPECT_FALSE(g.last(4));
}

TEST_F(Guard, MotorErrorLatchesUntilRearm) {
  g.arm();
  g.on_feedback(fb(1), t0);
  g.set_target(1, 10.0);
  g.on_feedback(fb(1, 30, 7), t0 + ms(20));  // stall
  EXPECT_EQ(g.check_hold(1, t0 + ms(20)), Block::MotorError);
  EXPECT_FALSE(g.target(1));
  g.on_feedback(fb(1), t0 + ms(40));  // error cleared by itself
  EXPECT_EQ(g.check_hold(1, t0 + ms(40)), Block::NeedsRearm);
  g.arm();
  EXPECT_EQ(g.check(1, t0 + ms(40)), Block::None);
}
