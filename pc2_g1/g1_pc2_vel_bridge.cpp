// Lean, non-trapping Unitree G1 PC2 UDP Velocity Bridge (Unitree SDK2).
//
// Enforces ONLY essential, transparent hardware safety rules:
//   1. Physical RC override (highest priority, 2.0s cooldown after stick returns neutral)
//   2. Excessive tilt guard (> 12 deg) or estop / enable=false -> zero velocity
//   3. Watchdog timeout (0.80s without 5090 UDP packet) -> zero velocity
//   4. Clean speed clamping -> LocoClient::SetVelocity(vx, vy, wz, 0.25f)
//
// No brittle PC1 RPC echo loops, no 85cm spherical near-field traps, no one-shot SSH lockouts.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#include <unitree/idl/go2/WirelessController_.hpp>
#include <unitree/idl/hg/BmsState_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/g1/arm/g1_arm_action_client.hpp>
#include <unitree/robot/g1/loco/g1_loco_client.hpp>

namespace {

using BmsState = unitree_hg::msg::dds_::BmsState_;
using LowState = unitree_hg::msg::dds_::LowState_;
using WirelessController = unitree_go::msg::dds_::WirelessController_;
using unitree::robot::g1::G1ArmActionClient;
using unitree::robot::g1::LocoClient;

constexpr int kDefaultPort = 19520;
constexpr double kWatchdogSec = 0.80;
constexpr double kLowStateTimeoutSec = 1.00;
constexpr double kRcCooldownSec = 2.00;
constexpr double kMaxTiltRad = 0.21;  // ~12 degrees
constexpr float kMaxVx = 0.40f;
constexpr float kMinVx = -0.15f;
constexpr float kMaxVy = 0.15f;
constexpr float kMaxWz = 0.60f;

std::atomic<bool> g_running{true};

void handle_signal(int) { g_running.store(false); }

double steady_sec() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Tiny zero-dependency JSON field parsers for compact 5090 UDP datagrams
bool parse_json_double(const std::string& s, const char* key, double& out) {
  std::string pat = std::string("\"") + key + "\":";
  auto pos = s.find(pat);
  if (pos == std::string::npos) return false;
  pos += pat.size();
  while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
  char* end = nullptr;
  double v = std::strtod(s.c_str() + pos, &end);
  if (end == s.c_str() + pos || !std::isfinite(v)) return false;
  out = v;
  return true;
}

bool parse_json_string(const std::string& s, const char* key, std::string& out) {
  std::string pat = std::string("\"") + key + "\":";
  auto pos = s.find(pat);
  if (pos == std::string::npos) return false;
  pos += pat.size();
  while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
  if (pos >= s.size() || s[pos] != '"') return false;
  ++pos;
  auto end = s.find('"', pos);
  if (end == std::string::npos) return false;
  out = s.substr(pos, end - pos);
  return true;
}

bool parse_json_bool(const std::string& s, const char* key, bool& out) {
  std::string pat = std::string("\"") + key + "\":";
  auto pos = s.find(pat);
  if (pos == std::string::npos) return false;
  pos += pat.size();
  while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
  if (s.compare(pos, 4, "true") == 0) {
    out = true;
    return true;
  }
  if (s.compare(pos, 5, "false") == 0) {
    out = false;
    return true;
  }
  return false;
}

constexpr uint16_t kRcBtnSelect = (1u << 3);  // Single-press Select: cancel active nav/tour
constexpr uint16_t kRcBtnF1 = (1u << 6);      // Single-press F1: cancel nav/tour + lock locomotion
constexpr double kRcShortcutDebounceSec = 0.50;

uint16_t decode_rc_buttons(const std::array<uint8_t, 40>& raw) {
  if (raw[0] != 0x55 || raw[1] != 0x51) return 0;
  return static_cast<uint16_t>(raw[2] | (unsigned(raw[3]) << 8));
}

bool decode_rc_active(const std::array<uint8_t, 40>& raw) {
  if (raw[0] != 0x55 || raw[1] != 0x51) return false;
  unsigned buttons = raw[2] | (unsigned(raw[3]) << 8);
  if (buttons != 0) return true;
  for (int pos = 4; pos <= 20; pos += 4) {
    float axis = 0.0f;
    std::memcpy(&axis, raw.data() + pos, sizeof(axis));
    if (!std::isfinite(axis) || std::fabs(axis) > 0.05f) return true;
  }
  return false;
}

struct SharedState {
  std::mutex mx;
  double last_low_t = -1.0;
  double tilt_rad = 0.0;
  double rc_override_until = 0.0;
  bool rc_raw_active = false;
  uint16_t rc_prev_buttons = 0;
  double rc_last_shortcut_t = -10.0;
  int rc_cancel_seq = 0;
  int rc_lock_seq = 0;
  float battery_pct = -1.0f;
  float battery_voltage = -1.0f;
  float chassis_temp_c = -1.0f;

  // Latest UDP command from 5090
  double last_cmd_t = -1.0;
  double cmd_vx = 0.0;
  double cmd_vy = 0.0;
  double cmd_wz = 0.0;
  bool cmd_enable = false;
  bool cmd_estop = true;
  bool has_peer = false;
  sockaddr_in peer_addr{};

  // Arm gesture command state
  int pending_gesture_id = -1;
  std::string pending_gesture_name;
  int pending_gesture_seq = 0;
  int last_gesture_seq = 0;
  int last_gesture_ret = 0;
};

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  std::string iface = (argc >= 2 && argv[1][0]) ? argv[1] : "eth0";
  int port = (argc >= 3) ? std::atoi(argv[2]) : kDefaultPort;

  std::fprintf(stderr, "[g1_pc2_vel_bridge] Initializing Unitree SDK2 on iface=%s, UDP port=%d\n",
               iface.c_str(), port);
  unitree::robot::ChannelFactory::Instance()->Init(0, iface);

  SharedState st;

  auto handle_rc_buttons_locked = [&st](uint16_t btns, double now) {
    // Only trigger on clean single-key rising edge so Unitree native combos (L1/L2/R1/R2 + key) are never affected
    const uint16_t rising = static_cast<uint16_t>(btns & (~st.rc_prev_buttons));
    st.rc_prev_buttons = btns;
    if ((now - st.rc_last_shortcut_t) < kRcShortcutDebounceSec) {
      return;
    }
    if (btns == kRcBtnSelect && (rising & kRcBtnSelect)) {
      st.rc_cancel_seq += 1;
      st.rc_last_shortcut_t = now;
      std::fprintf(stderr, "[g1_pc2_vel_bridge] RC shortcut: Select -> cancel nav/tour (seq=%d)\n", st.rc_cancel_seq);
    } else if (btns == kRcBtnF1 && (rising & kRcBtnF1)) {
      st.rc_cancel_seq += 1;
      st.rc_lock_seq += 1;
      st.rc_last_shortcut_t = now;
      std::fprintf(stderr, "[g1_pc2_vel_bridge] RC shortcut: F1 -> cancel nav/tour & lock locomotion (cancel=%d, lock=%d)\n",
                   st.rc_cancel_seq, st.rc_lock_seq);
    }
  };

  auto low_sub = unitree::robot::ChannelFactory::Instance()->CreateRecvChannel<LowState>(
      "rt/lowstate",
      [&st, &handle_rc_buttons_locked](const void* ptr) {
        const auto& m = *static_cast<const LowState*>(ptr);
        const double now = steady_sec();
        const auto rpy = m.imu_state().rpy();
        double tilt = 0.0;
        if (std::isfinite(rpy[0]) && std::isfinite(rpy[1])) {
          tilt = std::hypot(double(rpy[0]), double(rpy[1]));
        }
        const bool rc_now = decode_rc_active(m.wireless_remote());
        const uint16_t btns = decode_rc_buttons(m.wireless_remote());
        std::lock_guard<std::mutex> lk(st.mx);
        st.last_low_t = now;
        st.tilt_rad = tilt;
        st.rc_raw_active = rc_now;
        if (rc_now) {
          st.rc_override_until = std::max(st.rc_override_until, now + kRcCooldownSec);
        }
        handle_rc_buttons_locked(btns, now);
      },
      1);

  auto pad_sub = unitree::robot::ChannelFactory::Instance()->CreateRecvChannel<WirelessController>(
      "rt/wirelesscontroller",
      [&st, &handle_rc_buttons_locked](const void* ptr) {
        const auto& m = *static_cast<const WirelessController*>(ptr);
        const uint16_t btns = static_cast<uint16_t>(m.keys());
        const bool active = btns != 0 || std::fabs(m.lx()) > 0.05f || std::fabs(m.ly()) > 0.05f ||
                            std::fabs(m.rx()) > 0.05f || std::fabs(m.ry()) > 0.05f;
        const double now = steady_sec();
        std::lock_guard<std::mutex> lk(st.mx);
        if (active) {
          st.rc_raw_active = true;
          st.rc_override_until = std::max(st.rc_override_until, now + kRcCooldownSec);
        }
        handle_rc_buttons_locked(btns, now);
      },
      1);

  auto on_bms = [&st](const void* ptr) {
    const auto& m = *static_cast<const BmsState*>(ptr);
    const float soc = static_cast<float>(m.soc());
    const auto& bv = m.bmsvoltage();
    float volt = -1.0f;
    if (bv[0] > 0) {
      volt = (bv[0] > 1000) ? (static_cast<float>(bv[0]) / 1000.0f) : static_cast<float>(bv[0]);
    }
    const auto& temps = m.temperature();
    float max_t = -100.0f;
    for (auto t : temps) {
      if (t > -40 && t < 150) {
        max_t = std::max(max_t, static_cast<float>(t));
      }
    }
    std::lock_guard<std::mutex> lk(st.mx);
    if (soc >= 0.0f && soc <= 100.0f) {
      st.battery_pct = soc;
    }
    if (volt > 0.0f) {
      st.battery_voltage = volt;
    }
    if (max_t > -50.0f) {
      st.chassis_temp_c = max_t;
    }
  };
  auto bms_lf_sub = unitree::robot::ChannelFactory::Instance()->CreateRecvChannel<BmsState>(
      "rt/lf/bmsstate", on_bms, 1);
  auto bms_sub = unitree::robot::ChannelFactory::Instance()->CreateRecvChannel<BmsState>(
      "rt/bmsstate", on_bms, 1);

  LocoClient loco;
  loco.SetTimeout(0.25f);
  loco.Init();

  G1ArmActionClient arm;
  arm.SetTimeout(6.0f);
  arm.Init();

  std::mutex arm_mx;
  std::thread arm_worker([&]() {
    while (g_running.load()) {
      int gid = -1;
      std::string gname;
      int gseq = 0;
      bool can_run = false;
      {
        std::lock_guard<std::mutex> lk(st.mx);
        const double now = steady_sec();
        const bool rc_ov = st.rc_raw_active || (now < st.rc_override_until);
        const bool tilt_ok = (st.tilt_rad <= kMaxTiltRad);
        if (st.pending_gesture_seq > 0 && st.pending_gesture_seq != st.last_gesture_seq &&
            (st.pending_gesture_id >= 0 || !st.pending_gesture_name.empty())) {
          gid = st.pending_gesture_id;
          gname = st.pending_gesture_name;
          gseq = st.pending_gesture_seq;
          st.last_gesture_seq = gseq;
          can_run = (!st.cmd_estop) && (!rc_ov) && tilt_ok;
        }
      }
      if (gid >= 0 || !gname.empty()) {
        int32_t ret = -1;
        if (can_run) {
          std::lock_guard<std::mutex> alk(arm_mx);
          if (!gname.empty()) {
            ret = arm.ExecuteAction(gname);
            std::fprintf(stderr, "[g1_pc2_vel_bridge] ExecuteAction(name=%s, seq=%d) -> ret=%d\n",
                         gname.c_str(), gseq, ret);
          } else {
            ret = arm.ExecuteAction(gid);
            std::fprintf(stderr, "[g1_pc2_vel_bridge] ExecuteAction(id=%d, seq=%d) -> ret=%d\n",
                         gid, gseq, ret);
          }
        } else {
          std::fprintf(stderr, "[g1_pc2_vel_bridge] Gesture id=%d name=%s blocked by safety gate\n",
                       gid, gname.c_str());
        }
        std::lock_guard<std::mutex> lk(st.mx);
        st.last_gesture_ret = ret;
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    }
  });

  int sock = ::socket(AF_INET, SOCK_DGRAM, 0);
  if (sock < 0) {
    std::perror("socket");
    return 1;
  }
  int reuse = 1;
  ::setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
  timeval tv{};
  tv.tv_sec = 0;
  tv.tv_usec = 10000;  // 10ms poll
  ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = INADDR_ANY;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::bind(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::perror("bind");
    ::close(sock);
    return 1;
  }

  std::fprintf(stderr, "[g1_pc2_vel_bridge] Ready on UDP :%d (waiting for 5090 commands)\n", port);

  bool was_driving = false;
  double last_tick = steady_sec();
  char buf[2048];

  while (g_running.load()) {
    // Drain all pending UDP packets
    while (true) {
      sockaddr_in src{};
      socklen_t slen = sizeof(src);
      ssize_t n = ::recvfrom(sock, buf, sizeof(buf) - 1, MSG_DONTWAIT,
                             reinterpret_cast<sockaddr*>(&src), &slen);
      if (n <= 0) break;
      buf[n] = '\0';
      std::string s(buf, static_cast<size_t>(n));
      double vx = 0.0, vy = 0.0, wz = 0.0;
      double gid_d = -1.0, gseq_d = 0.0;
      std::string gname;
      bool en = false, es = true;
      parse_json_double(s, "vx", vx);
      parse_json_double(s, "vy", vy);
      parse_json_double(s, "wz", wz);
      parse_json_bool(s, "enable", en);
      parse_json_bool(s, "estop", es);
      bool has_gid = parse_json_double(s, "gesture_id", gid_d);
      bool has_gname = parse_json_string(s, "gesture_name", gname);
      bool has_gseq = parse_json_double(s, "gesture_seq", gseq_d);
      const double now = steady_sec();
      std::lock_guard<std::mutex> lk(st.mx);
      st.cmd_vx = vx;
      st.cmd_vy = vy;
      st.cmd_wz = wz;
      st.cmd_enable = en;
      st.cmd_estop = es;
      if ((has_gid || (has_gname && !gname.empty())) && has_gseq && static_cast<int>(gseq_d) > 0 &&
          static_cast<int>(gseq_d) != st.pending_gesture_seq) {
        st.pending_gesture_id = has_gid ? static_cast<int>(gid_d) : -1;
        st.pending_gesture_name = has_gname ? gname : "";
        st.pending_gesture_seq = static_cast<int>(gseq_d);
      }
      st.last_cmd_t = now;
      st.peer_addr = src;
      st.has_peer = true;
    }

    const double now = steady_sec();
    if (now - last_tick < 0.05) {  // 20 Hz control loop
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      continue;
    }
    last_tick = now;

    bool rc_override = false;
    bool watchdog_ok = false;
    bool lowstate_ok = false;
    bool tilt_ok = true;
    bool enable = false;
    bool estop = true;
    double tilt_deg = 0.0;
    float vx = 0.0f, vy = 0.0f, wz = 0.0f;
    bool has_peer = false;
    sockaddr_in peer{};

    {
      std::lock_guard<std::mutex> lk(st.mx);
      rc_override = st.rc_raw_active || (now < st.rc_override_until);
      watchdog_ok = (st.last_cmd_t > 0.0) && ((now - st.last_cmd_t) <= kWatchdogSec);
      lowstate_ok = (st.last_low_t > 0.0) && ((now - st.last_low_t) <= kLowStateTimeoutSec);
      tilt_deg = st.tilt_rad * 180.0 / M_PI;
      tilt_ok = lowstate_ok && (st.tilt_rad <= kMaxTiltRad);
      enable = st.cmd_enable;
      estop = st.cmd_estop;
      vx = std::clamp(static_cast<float>(st.cmd_vx), kMinVx, kMaxVx);
      vy = std::clamp(static_cast<float>(st.cmd_vy), -kMaxVy, kMaxVy);
      wz = std::clamp(static_cast<float>(st.cmd_wz), -kMaxWz, kMaxWz);
      has_peer = st.has_peer;
      peer = st.peer_addr;
    }

    const char* block_reason = "ok";
    if (rc_override) {
      block_reason = "rc_override";
    } else if (estop) {
      block_reason = "estop";
    } else if (!enable) {
      block_reason = "locomotion_locked";
    } else if (!watchdog_ok) {
      block_reason = "watchdog_timeout";
    } else if (!lowstate_ok) {
      block_reason = "lowstate_stale";
    } else if (!tilt_ok) {
      block_reason = "tilt_exceeded";
    }

    const bool allow_drive = (!rc_override) && (!estop) && enable && watchdog_ok && lowstate_ok && tilt_ok;
    const bool nonzero = (std::fabs(vx) > 0.005f || std::fabs(vy) > 0.005f || std::fabs(wz) > 0.005f);

    float applied_vx = 0.0f, applied_wz = 0.0f;
    if (allow_drive && nonzero) {
      loco.SetVelocity(vx, vy, wz, 0.25f);
      applied_vx = vx;
      applied_wz = wz;
      was_driving = true;
    } else if (was_driving) {
      // Send a single clean stop frame and then stay quiet so we never fight the physical RC
      loco.SetVelocity(0.0f, 0.0f, 0.0f, 0.25f);
      was_driving = false;
    }

    if (has_peer) {
      int gseq_done = 0, gret = 0;
      int rc_cseq = 0, rc_lseq = 0;
      float bat_pct = -1.0f, bat_v = -1.0f, temp_c = -1.0f;
      {
        std::lock_guard<std::mutex> lk(st.mx);
        gseq_done = st.last_gesture_seq;
        gret = st.last_gesture_ret;
        rc_cseq = st.rc_cancel_seq;
        rc_lseq = st.rc_lock_seq;
        bat_pct = st.battery_pct;
        bat_v = st.battery_voltage;
        temp_c = st.chassis_temp_c;
      }
      char rep[512];
      int rlen = std::snprintf(
          rep, sizeof(rep),
          "{\"rc_override\":%s,\"rc_cancel_seq\":%d,\"rc_lock_seq\":%d,\"tilt_deg\":%.2f,"
          "\"watchdog_ok\":%s,\"lowstate_ok\":%s,\"block_reason\":\"%s\","
          "\"applied_vx\":%.3f,\"applied_wz\":%.3f,\"gesture_seq\":%d,\"gesture_ret\":%d,"
          "\"battery_pct\":%.1f,\"battery_voltage\":%.2f,\"chassis_temp_c\":%.1f}",
          rc_override ? "true" : "false", rc_cseq, rc_lseq, tilt_deg,
          watchdog_ok ? "true" : "false", lowstate_ok ? "true" : "false", block_reason,
          applied_vx, applied_wz, gseq_done, gret, bat_pct, bat_v, temp_c);
      if (rlen > 0) {
        ::sendto(sock, rep, static_cast<size_t>(rlen), MSG_DONTWAIT,
                 reinterpret_cast<sockaddr*>(&peer), sizeof(peer));
      }
    }
  }

  if (was_driving) {
    loco.SetVelocity(0.0f, 0.0f, 0.0f, 0.25f);
  }
  if (arm_worker.joinable()) arm_worker.join();
  ::close(sock);
  std::fprintf(stderr, "[g1_pc2_vel_bridge] Shutdown clean.\n");
  return 0;
}
