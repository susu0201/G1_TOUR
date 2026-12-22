#include "StationaryImuWindow.hpp"
#include <iostream>
#include <limits>

int main()
{
  StationaryImuWindow window;
  auto fill = [&](int from, int count, double gravity = 9.77, double gyro = .023,
                  double acc_swing = 0, double gyr_swing = 0) {
    for (int i = from; i < from + count; ++i)
    {
      auto m = std::make_shared<sensor_msgs::msg::Imu>();
      m->header.stamp.sec = i / 200;
      m->header.stamp.nanosec = (i % 200) * 5000000;
      m->linear_acceleration.z = gravity;
      m->linear_acceleration.x = (i % 2 ? 1 : -1) * acc_swing;
      m->angular_velocity.z = gyro;
      m->angular_velocity.x = (i % 2 ? 1 : -1) * gyr_swing;
      window.add(m);
    }
  };
  auto expect = [&](bool ready, const char *check) {
    if (window.status().ready == ready) return true;
    std::cerr << check << ": " << window.status().reason << '\n';
    return false;
  };

  fill(0, 96);
  if (!expect(false, "insufficient duration")) return 1;
  fill(96, 10);
  if (!expect(true, "quiet 200 Hz")) return 1;
  fill(400, 35);
  if (!expect(false, "gap clears samples")) return 1;
  fill(435, 75);
  if (!expect(true, "quiet after a gap")) return 1;
  fill(0, 30);
  if (!expect(false, "clock regression clears samples")) return 1;
  fill(30, 100, 1.0);
  if (!expect(false, "acceleration in g rejected")) return 1;
  fill(130, 400, 9.77, 0.1);
  if (!expect(false, "constant rotation does not time out to ready")) return 1;
  fill(530, 120, 9.77, .023, .08);
  if (!expect(false, "acceleration variation")) return 1;
  fill(650, 120, 9.77, .023, 0, .04);
  if (!expect(false, "rotation variation")) return 1;
  fill(770, 200);
  if (!expect(true, "recovers when quiet") || window.samples().size() > 103) return 1;
  fill(970, 1, std::numeric_limits<double>::quiet_NaN());
  if (!expect(false, "invalid sample clears window")) return 1;
  fill(971, 110);
  window.clear();
  return expect(false, "new mapping session") ? 0 : 1;
}
