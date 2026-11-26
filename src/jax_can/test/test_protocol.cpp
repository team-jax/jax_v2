#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "jax_can/protocol.hpp"

using namespace jax_can;

TEST(Ak45Encode, UserExamplesAndV1Bug) {
  EXPECT_EQ(to_string(*ak45_position_frame(1, 90.0)), "00000401#000DBBA0");  // user example
  EXPECT_EQ(to_string(*ak45_position_frame(1, 10.0)), "00000401#000186A0");  // v1 sent 0001868D
  EXPECT_EQ(to_string(*ak45_position_frame(4, -10.0)), "00000404#FFFE7960");
  EXPECT_EQ(to_string(*ak45_position_frame(2, 360.0)), "00000402#0036EE80");
  EXPECT_TRUE(ak45_position_frame(1, 90.0)->extended);
}

TEST(Ak45Encode, RejectsOutOfRangeAndUnknownId) {
  EXPECT_FALSE(ak45_position_frame(2, 360.01));
  EXPECT_FALSE(ak45_position_frame(2, -360.01));
  EXPECT_FALSE(ak45_position_frame(0, 0.0));
  EXPECT_FALSE(ak45_position_frame(5, 0.0));
}

TEST(Ak45Encode, RejectsNonFinite) {
  EXPECT_FALSE(ak45_position_frame(1, std::nan("")));
  EXPECT_FALSE(ak45_position_frame(1, INFINITY));
  EXPECT_FALSE(servo_frame(1, std::nan("")));
}

TEST(ServoEncode, UserExamples) {
  EXPECT_EQ(to_string(*servo_frame(3, 80.0)), "005#030320");  // user example
  EXPECT_EQ(to_string(*servo_frame(9, 90.0)), "005#090384");
  EXPECT_EQ(to_string(*servo_frame(0, 0.0)), "005#000000");
  EXPECT_EQ(to_string(*servo_frame(9, 180.0)), "005#090708");
  EXPECT_EQ(to_string(*servo_frame(9, -0.04)), "005#090000");  // rounds to 0
  EXPECT_FALSE(servo_frame(9, 180.1));
  EXPECT_FALSE(servo_frame(1, -0.1));
  EXPECT_FALSE(servo_frame(10, 90.0));
  EXPECT_FALSE(servo_frame(3, 80.0)->extended);
}

TEST(Ak45Feedback, ParsesV1MeasuredFrames) {
  Frame f{0x2902, true, 8, {0x01, 0x2B, 0x00, 0x00, 0x00, 0x00, 0x35, 0x00}};  // ak45_can FINDINGS.md
  auto s = parse_ak45_feedback(f);
  ASSERT_TRUE(s);
  EXPECT_EQ(s->id, 2);
  EXPECT_NEAR(s->position_deg, 29.9, 1e-9);
  EXPECT_EQ(s->temperature_c, 53);
  EXPECT_EQ(s->error, 0);
  Frame g{0x2901, true, 8, {0xFF, 0x9E, 0xFF, 0xF6, 0x00, 0x0D, 0x1A, 0x02}};
  auto t = parse_ak45_feedback(g);
  ASSERT_TRUE(t);
  EXPECT_NEAR(t->position_deg, -9.8, 1e-9);
  EXPECT_NEAR(t->speed_erpm, -100.0, 1e-9);
  EXPECT_NEAR(t->current_a, 0.13, 1e-9);
  EXPECT_EQ(t->temperature_c, 26);
  EXPECT_EQ(t->error, 2);
}

TEST(Ak45Feedback, RejectsOtherFrames) {
  EXPECT_FALSE(parse_ak45_feedback({0x2902, false, 8, {}}));  // standard frame
  EXPECT_FALSE(parse_ak45_feedback({0x2802, true, 8, {}}));   // other function code
  EXPECT_FALSE(parse_ak45_feedback({0x2905, true, 8, {}}));   // unknown motor
  EXPECT_FALSE(parse_ak45_feedback({0x2902, true, 7, {}}));   // too short
}

TEST(Pressure, RawPassThrough) {
  auto p = parse_pressure_raw({0x006, false, 6, {1, 2, 3, 4, 5, 6}});
  ASSERT_TRUE(p);
  EXPECT_EQ(*p, (std::vector<uint8_t>{1, 2, 3, 4, 5, 6}));
  EXPECT_FALSE(parse_pressure_raw({0x006, true, 6, {}}));
  EXPECT_FALSE(parse_pressure_raw({0x005, false, 6, {}}));
}
