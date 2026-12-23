// Enable Unitree G1 PC1 lidar_driver service so /utlidar/cloud_livox_mid360 & imu stream.
#include <cstdio>
#include <string>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/go2/robot_state/robot_state_client.hpp>

int main(int argc, char** argv) {
  std::string iface = (argc >= 2 && argv[1][0]) ? argv[1] : "eth0";
  unitree::robot::ChannelFactory::Instance()->Init(0, iface);
  unitree::robot::go2::RobotStateClient state;
  state.SetTimeout(5.0f);
  state.Init();
  int32_t status = 0;
  int32_t rc = state.ServiceSwitch("lidar_driver", 1, status);
  std::printf("ServiceSwitch(lidar_driver, 1) rc=%d status=%d\n", rc, status);
  return rc == 0 ? 0 : 1;
}
