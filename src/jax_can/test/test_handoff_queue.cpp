// HandoffQueue: can_node's receive thread hands STM pressure frames to the publisher thread through it, so a
// stalled DDS write never delays AK45 feedback processing (docs/ARCHITECTURE.md §7.1).
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include "jax_can/handoff_queue.hpp"

using jax_can::HandoffQueue;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

TEST(HandoffQueue, FifoAndNothingDroppedBelowCapacity) {
  HandoffQueue<int> q(8);
  for (int i = 1; i <= 5; ++i) q.push(i);
  EXPECT_EQ(q.wait_pop_all(), (std::vector<int>{1, 2, 3, 4, 5}));
  EXPECT_EQ(q.dropped(), 0u);
}

TEST(HandoffQueue, FullQueueDropsOldestAndCountsIt) {
  HandoffQueue<int> q(3);
  for (int i = 1; i <= 5; ++i) q.push(i);
  EXPECT_EQ(q.wait_pop_all(), (std::vector<int>{3, 4, 5}));
  EXPECT_EQ(q.dropped(), 2u);
}

TEST(HandoffQueue, PushNeverWaitsForAStalledConsumer) {
  HandoffQueue<int> q(16);
  std::vector<int> got;
  std::thread consumer([&] {
    for (;;) {
      auto items = q.wait_pop_all();
      if (items.empty()) return;
      std::this_thread::sleep_for(400ms);  // the "DDS write" stalls like the demo's 330-400 ms
      got.insert(got.end(), items.begin(), items.end());
    }
  });
  auto worst = Clock::duration::zero();
  for (int i = 0; i < 10; ++i) {  // 10 Hz frames for 1 s
    const auto t = Clock::now();
    q.push(i);
    worst = std::max(worst, Clock::now() - t);
    std::this_thread::sleep_for(100ms);
  }
  std::this_thread::sleep_for(900ms);  // let the consumer drain
  q.close();
  consumer.join();
  EXPECT_LT(worst, 5ms);
  EXPECT_EQ(got, (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}));
  EXPECT_EQ(q.dropped(), 0u);
}

TEST(HandoffQueue, CloseWakesAWaitingConsumer) {
  HandoffQueue<int> q(4);
  std::atomic<bool> returned{false};
  std::thread consumer([&] {
    EXPECT_TRUE(q.wait_pop_all().empty());
    returned = true;
  });
  std::this_thread::sleep_for(50ms);
  EXPECT_FALSE(returned);
  const auto t = Clock::now();
  q.close();
  consumer.join();
  EXPECT_LT(Clock::now() - t, 100ms);
}

TEST(HandoffQueue, ItemsQueuedBeforeCloseAreStillHandedOver) {
  HandoffQueue<int> q(4);
  q.push(7);
  q.close();
  EXPECT_EQ(q.wait_pop_all(), (std::vector<int>{7}));
  EXPECT_TRUE(q.wait_pop_all().empty());
}
