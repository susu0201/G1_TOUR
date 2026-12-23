// Read-only query of Unitree G1 built-in arm gesture list (api_id = 7107).
#include <cstdio>
#include <string>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/g1/arm/g1_arm_action_client.hpp>

int main(int argc, char** argv) {
  std::string iface = (argc >= 2 && argv[1][0]) ? argv[1] : "eth0";
  unitree::robot::ChannelFactory::Instance()->Init(0, iface);
  unitree::robot::g1::G1ArmActionClient client;
  client.SetTimeout(3.0f);
  client.Init();
  std::string list_json;
  int32_t ret = client.GetActionList(list_json);
  std::printf("GetActionList ret=%d\n%s\n", ret, list_json.c_str());
  return ret == 0 ? 0 : 1;
}
