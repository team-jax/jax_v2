// Bounded FIFO from one producer thread to one consumer thread (docs/ARCHITECTURE.md §7.1). Pure C++, no ROS.
// can_node's receive thread pushes STM pressure frames; a publisher thread takes them and writes them to DDS.
// The mutex is held only to append or to take everything, never while the consumer works on what it took, so a
// consumer stuck in a DDS write (330-400 ms seen in the demo) cannot delay the producer.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <mutex>
#include <vector>

namespace jax_can {

template <typename T>
class HandoffQueue {
 public:
  explicit HandoffQueue(std::size_t capacity) : capacity_(capacity > 0 ? capacity : 1) {}

  // Appends. When full, drops the oldest item and counts it (dropped()).
  void push(T item) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (q_.size() >= capacity_) {
        q_.pop_front();
        ++dropped_;
      }
      q_.push_back(std::move(item));
    }
    cv_.notify_one();
  }

  // Blocks until something is queued or close() was called, then returns everything queued, oldest first.
  // Returns empty only after close() with nothing left.
  std::vector<T> wait_pop_all() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this] { return !q_.empty() || closed_; });
    std::vector<T> out(std::make_move_iterator(q_.begin()), std::make_move_iterator(q_.end()));
    q_.clear();
    return out;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      closed_ = true;
    }
    cv_.notify_all();
  }

  std::uint64_t dropped() const {
    std::lock_guard<std::mutex> lk(mu_);
    return dropped_;
  }

 private:
  const std::size_t capacity_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<T> q_;
  std::uint64_t dropped_ = 0;
  bool closed_ = false;
};

}  // namespace jax_can
