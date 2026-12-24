# G1_TOUR · 宇树 G1 展厅自主导览机器人

基于 **Unitree G1 EDU** 人形机器人的 18F 展厅多模态自主导览与讲解系统：语音对话（唤醒词“小宇”）、自主导航到展品、到站自动讲解并配合手势，提供 Web / 手机控制台。

本项目从同学的 AgiBot X2 导览项目（基线 `354f1fe`）移植而来，复用了大脑服务、Web 控制台、ROS 接口和 18F 知识库，并为 G1 重写了定位、导航、底盘 / 手势 / 音视频桥接与部署。

> [!WARNING]
> 项目仍在真机调试中，**还不是稳定版本**。`master` 为相对稳定的基线；最新调参（导航、语音、手势）在 `dev/*` 分支上。

---

## 1. 系统架构：5090 + PC2 分工

```text
┌──────────── 5090 工作站 (192.168.1.107) ─────────────┐        ┌──────── G1 机载 PC2 (192.168.1.50) ────────┐
│ g1_tour_guide_humble  (ROS 2 Humble)                 │        │ g1_pc2_vel_bridge   (C++, Unitree SDK2)     │
│   AS2 定位 → Nav2 规划/避障 → cmd_vel_bridge  ───────┼─UDP────┼→ :19520  行走 / 手势 / 遥控优先 / 安全刹停  │
│   tour_bridge 导览状态机 · Web 控制台 :8090   ←──────┼─TCP────┼─ :19521  MID-360 点云 + IMU 推流           │
│                                               ←─────→┼─HTTP───┼─ :19522  麦克风收音 / 喇叭播报 / D435i 图像 │
│ g1_tour_guide_brain   (CUDA 12.8, sm_120)            │ 5G WiFi│                                             │
│   :8110 Qwen3VL-8B   :8115 ASR+TTS   :8100 Brain     │        │  eth0 192.168.123.x → G1 底层 DDS           │
└──────────────────────────────────────────────────────┘        └─────────────────────────────────────────────┘
```

- **PC2 = 感官 + 四肢 + 硬件安全兜底**：只做传感器采集、执行运动 / 手势 / 播报，以及遥控器接管、倾角保护、断网 0.8s 本地刹停。不跑定位、导航和 AI 模型。
- **5090 = 大脑 + 小脑 + 控制台**：所有重计算都在这里，包括 3D 定位、Nav2、VLM、ASR / TTS、导览状态机和 Web 控制台。

### PC2 机载进程（[`pc2_g1/`](pc2_g1)）

| 进程 | 端口 | 职责 |
| :--- | ---: | :--- |
| `g1_pc2_vel_bridge.cpp` | UDP `19520` | `LocoClient` 行走、`G1ArmActionClient` 手势（23 个内置手势 + 4 个表演）；物理遥控器最高优先级；单按 `Select` 取消导航，单按 `F1` 取消并锁底盘；>12° 倾角保护；0.8s 看门狗；20Hz 回传电量 / 温度 / 遥控状态 |
| `g1_pc2_sensor_stream.py` | TCP `19521` | 打开 Livox MID-360，推送原始点云 + IMU |
| `g1_pc2_media_bridge.py` | HTTP `19522` | 机载麦克风组播收音 + VAD 切段上传；接管 G1 喇叭播放 TTS（自适应响度）；D435i RGB 帧上传 |

### 5090 容器与服务

| 容器 | 端口 / 模块 | 职责 |
| :--- | :--- | :--- |
| `g1_tour_guide_humble` | `as2_localizer_node` | AS2 全局重定位 + 10Hz 跟踪，发布 `map→odom→base_link`，输出去地面后的障碍点云 |
| | Nav2 | `NavfnPlanner (A*)` + `RegulatedPurePursuit`（备用 `MPPI`），自定义双足行为树 [`g1_nav_bt.xml`](ros2_ws/src/g1_tour_bridge/config/g1_nav_bt.xml) |
| | `cmd_vel_bridge_node` | 底盘锁 / 急停 / 遥控 / 定位丢失 / 前向硬刹门控，20Hz 下发 PC2 |
| | `tour_bridge_node` | 多站导览与单点到站讲解、AS2 闭环短距移动 / 转向、讲话伴随手势、TTS 下发；预览代理 `:8095` |
| | Web 控制台 `:8090` | 桌面 / 手机端控制台、地图点位与知识库管理、唤醒词门控 |
| `g1_tour_guide_brain` | `:8110` | `llama-server`：`Qwen3VL-8B-Instruct Q4_K_M`（可切换 `Bonsai-27B`） |
| | `:8115` | ASR：`SeACo-Paraformer-large` + `FSMN-VAD` + 热词；TTS：`CosyVoice2-0.5B` 流式 |
| | `:8100` | `brain_server`：快路径指令、ReAct Agent + MCP 工具、18F 知识库 RAG |

---

## 2. 日常使用

**前提**：G1 开机，PC2 与 5090 都连上 `1801_5G`。

```bash
cd /home/swf/ROBOT/g1_tour_guide

# 1) 部署并启动 PC2 机载端（G1 每次开机后执行）
./pc2_g1/deploy_to_pc2.sh

# 2) 启动 AI 大脑（qwen3_vl_8b | bonsai_27b | bonsai_27b_medium）
./scripts/g1_brain.sh start qwen3_vl_8b

# 3) 启动导航栈 + 控制台（live 真机 | sim 离线仿真）
./scripts/g1_console.sh start live

# 状态 / 停止
./scripts/g1_console.sh status
./scripts/g1_brain.sh status
./scripts/g1_console.sh stop
```

- 控制台：本机 http://127.0.0.1:8090 ，手机（同一 Wi-Fi）http://192.168.1.107:8090
- 启动后底盘和手势**默认锁定**（`ENABLE_LOCOMOTION=false`、`ENABLE_GESTURES=false`），需要在控制台手动解锁。
- 现场紧急停止：控制台“急停”，或遥控器单按 `Select`（取消导航）/ `F1`（取消导航并锁底盘）。随时推摇杆即可接管。
- 语音交互需带唤醒词，例如“小宇，带我去看看机械狗”“小宇，前进一米”。

---

## 3. 当前进度

| 模块 | 状态 |
| :--- | :--- |
| AS2 定位（MID-360 + IMU，10Hz） | ✅ 真机稳定 |
| Nav2 单点 / 多点导航、遥控接管、急停 | ✅ 真机可用；🔧 直行跑偏、绕行人、跨房间仍在调 |
| 闭环短距移动 / 转向（“前进一米”“左转 90 度”） | 🔧 已实现，待真机复测 |
| 语音（Paraformer ASR + CosyVoice2 TTS + 唤醒词） | ✅ 近场可用；🔧 远场识别、TTS 偶发多余字 |
| G1 内置手势 / 讲话伴随手势 | ✅ 可用；⚠️ `id=33` 右手抚胸会导致后退失稳 |
| 视觉问答（D435i + Qwen3VL） | ✅ 可用 |
| 到站自动讲解 / 多站导览状态机 | ✅ 已接通，待完整真机验收 |
| 电量遥测、遥控快捷键、控制台 G1 化 | ✅ 完成 |

**待办**：远场 ASR 继续优化、PC2 安装 `onnxruntime` 启用 Silero VAD、18F 14 个房间点位与讲解词补全、禁行区（KeepoutFilter）、YOLOE 视觉寻物。

---

## 4. 目录结构

```text
g1_tour_guide/
├── pc2_g1/                         # ★ G1 机载端：速度/手势桥、雷达推流、音视频桥、部署脚本
├── ros2_ws/src/g1_tour_bridge/     # ★ G1 ROS 2 包：AS2 定位、Nav2 参数与行为树、底盘桥、导览桥
├── scripts/g1_console.sh           # ★ 导航栈 + 控制台启停
├── scripts/g1_brain.sh             # ★ AI 大脑启停
├── docker-compose.g1.yml           # ★ G1 双容器编排
├── docker/Dockerfile.g1.{ros,brain}
├── config/                         # 动作库 robot_actions.yaml、人设、TTS 读法、scenes/floor_18f 场景点位
├── services/                       # brain_server（大脑/ASR/TTS/RAG）、web_console（Flask + React 前端）
├── tests/                          # pytest 回归测试（大部分继承自 X2 基线）
├── docs/                           # X2 时期文档（含原 README：docs/README_X2_baseline.md）
└── ros2_ws/src/agibot_x2_*  等     # X2 遗留包（接口消息仍在复用）
```

带 ★ 的是 G1 新增的核心部分。

---

## 5. 约定

- **不提交到 Git**：模型权重（`models/`、`*.gguf`、`*.onnx`）、地图（`config/scenes/*/maps/`）、日志、ROS 构建产物。模型和 AS2 地图通过只读挂载引用 `/home/swf/ROBOT/from_4090/`。
- **只读目录**：`/home/swf/ROBOT/from_4090/` 和 `/home/swf/ROBOT/g1_nav/` 是旧 4090 的备份，不要修改。
- **分支**：`master` 放相对稳定的版本；调试改动先进 `dev/*` 分支，真机验证通过后再合并并打 tag。
- **安全**：任何脚本和自动化测试都不能绕过遥控器接管、急停、倾角保护和看门狗。
