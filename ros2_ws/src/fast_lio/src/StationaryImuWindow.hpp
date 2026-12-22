#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <sensor_msgs/msg/imu.hpp>

// Startup-only gate for the X2 E1R (~200 Hz). Stamps, not ROS receipt order
// or playback speed, determine how much consecutive IMU data is available.
class StationaryImuWindow
{
public:
  using Samples = std::deque<sensor_msgs::msg::Imu::ConstSharedPtr>;
  static constexpr int64_t max_gap_ns = 30000000;

  void clear() { samples_.clear(); }
  const Samples &samples() const { return samples_; }

  void add(const sensor_msgs::msg::Imu::ConstSharedPtr &m)
  {
    const auto &a = m->linear_acceleration;
    const auto &g = m->angular_velocity;
    if (!(std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z) &&
          std::isfinite(g.x) && std::isfinite(g.y) && std::isfinite(g.z)))
    {
      clear();
      return;
    }
    const auto now = stamp(*m);
    if (!samples_.empty())
    {
      const auto gap = now - stamp(*samples_.back());
      if (gap <= 0 || gap > max_gap_ns) clear();
    }
    samples_.push_back(m);
    while (now - stamp(*samples_.front()) > 510000000 || samples_.size() > 256)
      samples_.pop_front();
  }

  struct Status
  {
    const char *reason = "collecting continuous IMU samples";
    double span_s = 0, acc_std = 0, gyr_std = 0, acc_norm = 0, gyr_norm = 0;
    bool ready = false;
  };

  Status status() const
  {
    Status s;
    if (samples_.empty()) return s;
    s.span_s = (stamp(*samples_.back()) - stamp(*samples_.front())) * 1e-9;
    if (samples_.size() < 92 || s.span_s < 0.48) return s;
    double mean[6] = {}, m2[6] = {};
    size_t n = 0;
    for (const auto &m : samples_)
    {
      ++n;
      const auto &a = m->linear_acceleration;
      const auto &g = m->angular_velocity;
      const double v[] = {a.x, a.y, a.z, g.x, g.y, g.z};
      for (unsigned i = 0; i < 6; ++i)
      {
        const double delta = v[i] - mean[i];
        mean[i] += delta / n;
        m2[i] += delta * (v[i] - mean[i]);
      }
    }
    s.acc_std = std::sqrt(std::max(0., (m2[0] + m2[1] + m2[2]) / (3 * n)));
    s.gyr_std = std::sqrt(std::max(0., (m2[3] + m2[4] + m2[5]) / (3 * n)));
    s.acc_norm = std::hypot(mean[0], mean[1], mean[2]);
    s.gyr_norm = std::hypot(mean[3], mean[4], mean[5]);
    if (std::abs(s.acc_norm - 9.80665) > 0.30) s.reason = "gravity magnitude out of range";
    else if (s.acc_std > 0.025) s.reason = "accelerometer is moving";
    else if (s.gyr_std > 0.012 || s.gyr_norm > 0.07) s.reason = "gyroscope is moving";
    else { s.reason = "stationary"; s.ready = true; }
    return s;
  }

private:
  static int64_t stamp(const sensor_msgs::msg::Imu &m)
  {
    return static_cast<int64_t>(m.header.stamp.sec) * 1000000000 + m.header.stamp.nanosec;
  }
  Samples samples_;
};
