// Configure Unitree G1 onboard services for tour guide:
//   1) Enable PC1 lidar_driver so /utlidar/cloud_livox_mid360 & imu stream.
//   2) Disable video_hub_pc4 so D435i /dev/video0 (depth) & /dev/video5 (RGB)
//      are exclusively available to g1_d435i_depth and g1_pc2_media_bridge.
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
  int32_t lidar_status = 0;
  int32_t rc_lidar = state.ServiceSwitch("lidar_driver", 1, lidar_status);
  std::printf("ServiceSwitch(lidar_driver, 1) rc=%d status=%d\n", rc_lidar, lidar_status);
  int32_t vhub_status = 0;
  int32_t rc_vhub = state.ServiceSwitch("video_hub_pc4", 0, vhub_status);
  std::printf("ServiceSwitch(video_hub_pc4, 0) rc=%d status=%d\n", rc_vhub, vhub_status);
  return rc_lidar == 0 ? 0 : 1;
}
