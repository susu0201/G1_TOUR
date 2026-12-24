# agibot_x2_tour_guide

智元灵犀 X2 Ultra（AgiBot Lingxi X2 Ultra）展厅多模态自主导览与智能讲解系统。当前生产现场场景为 `floor_18f`（激活地图 `18F_edit`，房间 `1801` / `1814` / `wc` / `meet`，11 个已标定设备 POI）。

## 真机日常使用

**首次使用前**，需由维护人员完成机载 Nav2 依赖修复和新版部署。启动命令会使用机器人上已有的版本，底盘和手势保持锁定。

**启动**　机器人开机联网后，在 5090 工作站执行。

```bash
cd /home/zzh/workspace/agibot_x2_tour_guide
ENABLE_LOCOMOTION=false ENABLE_GESTURES=false ./scripts/x2.sh start
```

启动完成后打开 [导览控制台](http://192.168.1.105:8090)。

**结束导览**　在同一目录执行。

```bash
./scripts/x2.sh stop-all
```

若机器人断网或远程停止失败，工作站仍会关闭本项目服务，机载导览可能继续运行。部分关闭和状态查询见[真机启停手册](docs/快速启动与手动验证手册.md)。

## 1. 工作站与机载硬件基线

| 节点 | 硬件 / 系统 | 网络与容器 |
| :--- | :--- | :--- |
| **算力工作站** | Ubuntu 24.04.5 LTS，Intel Core i7-14700KF，64 GB RAM（可见 ~62 GiB），**NVIDIA RTX 5090 D v2（24,455 MiB VRAM）**，Driver `580.196.07`，CUDA 12.8（`sm_120`） | 有线 `enp4s0` / `192.168.1.105/24`（可通过 `X2_WORKSTATION_IP` 覆盖）；运行本项目两个正式容器：`agibot_x2_tour_guide_humble` 与 `tour_guide_brain` |
| **机载端 (X2 Ultra)** | NVIDIA Jetson Orin NX，Ubuntu 22.04.5 LTS，ROS 2 Humble（Fast DDS；未安装 CycloneDDS RMW），Nav2（MPPI + SmacPlanner2D），AimDK HAL，FAST-LIO2，RGB-D/E1R 安全制动 | 默认 `run@192.168.1.200`（支持 `ROBOT_IP` 覆盖） |

> 严禁触碰无关项目或容器；本项目的 Docker 启停与测试脚本均限定在 `agibot_x2_tour_guide_humble` 与 `tour_guide_brain` 两个容器范围内。

## 2. 正式容器与服务端口拓扑

| 容器 / 位置 | 端口 | 服务与核心模型 |
| :--- | ---: | :--- |
| `agibot_x2_tour_guide_humble` (`agibot_x2_tour_guide:humble-dev`) | `8090` | **Web Gateway** (`web_console.server_gateway`，备用端口 `GATEWAY_PORT=8091`)：托管前端静态资源、本地离线精修与代理转发至机载 Console |
| `agibot_x2_tour_guide_humble` | `8120` | **Vision Detector** (`vision_detector.py`)：`YOLOE-26s-seg` + `mobileclip2_b.ts` 文本编码（当前容器未安装 `open_clip`，图像裁切特征如实降级为 `hsv_descriptor`、`image_encoder_real=false`） |
| `tour_guide_brain` (`agibot_x2_tour_guide:brain-gpu`) | `8100` | **Brain Server** (`brain_server.app`)：ReAct Agent (`max_steps=8`)、WorkingMemory、RAG、工具策略校验与追踪（`/v1/observability/traces`） |
| `tour_guide_brain` | `8110` | **llama-server**（CUDA 12.8 `sm_120`）：`Ternary-Bonsai-2.5-27B-Q2_0.gguf` + `mmproj-Q8_0.gguf`（`-ngl 99 -fa on -c 8192 -np 1 --jinja`，默认 `nothink`） |
| `tour_guide_brain` | `8115` | **Speech Service** (`speech_service.py`)：`SenseVoiceSmall` ASR + `CosyVoice2-0.5B` 流式 TTS（stdlib `wave` PCM16 WAV 编码，规避 torchcodec `BytesIO` 崩溃） |
| X2 Orin NX | `8090` / `8095` | 机载 `web_console.flask_app`（`:8090`）与 `rgbd_locator`（`:8095`） |

## 3. 核心能力与安全红线

- **导览与交互**：多轮上下文 + RAG 讲解、有界 ReAct Agent（`L0_QA_ONLY` / `L1_VISUAL_APPROACH` / `L2_AUTONOMOUS_EXPLORE`）、`LocalVQE`（`/agent/process_audio_output`）+ `Silero VAD` + `SenseVoiceSmall` + `CosyVoice2-0.5B` 流式语音链路。
- **感知与 3D 场景图**：以 `SceneGraph3DStore` 作为发现对象唯一权威持久化存储（通过 `SceneGraph3DFusion.ingest_observation` 融合，带删除墓碑、编码器/地图隔离与手动锁定），与人工确认的 `scene.yaml` 明确分离；三路相机按源独立加锁、绑定 `frame_id`/时间戳并在帧龄过期时清空旧检测框。
- **导航与安全门控**：默认唯一导航主后端为 **Nav2**（`SmacPlanner2D` + `MPPI` → `velocity_smoother` `/cmd_vel` → `x2_nav2_cmd_vel_bridge` → AimDK HAL），禁止无提示静默回退；`nav2_cmd_vel_bridge` 已修复 `CameraInfo.k` NumPy 数组崩溃，并强化 E1R/RGB-D/MC 姿态/速度 watchdog 的失效闭锁语义。
- **机载部署默认保护现场**：`scripts/deploy_to_x2.sh` 默认开启 `--preserve-poi`（保护 `scene.yaml`、`maps/`、`poi_photos` 与知识库），`scripts/x2.sh sync-scene` 默认拒绝覆盖本地现场配置。
- **默认安全锁定**：真机与仿真启动均默认 `ENABLE_LOCOMOTION=false`、`ENABLE_GESTURES=false`；禁止通过自动化脚本或压测触发真实运动、手势或绕过 E-STOP / 防摔保护。
- **第二轮安全加固**：已修复无效全零 RGB-D 深度放行、双传感器失效允许倒退、空 `{}` 安全消息续期、`SetMcInputSource` 空响应误判租约成功、Nav2 任务归属与任务级限速、删除墓碑防重载复活、PGM 加载导入错误与压测工具/空流统计（工作站侧已验证，尚未部署至 Orin）。
- **现场数据保护**：`config/scenes/floor_18f/scene.yaml` 与 `config/scenes/floor_18f/maps/`（20 目录、103 文件）受严格保护，机载同步必须使用 `./scripts/deploy_to_x2.sh --preserve-poi`。

## 4. 文档导航

| 文档 | 说明 |
| :--- | :--- |
| [`README.md`](README.md) | 系统总览、新机基线、端口拓扑与常用入口 |
| [`docs/快速启动与手动验证手册.md`](docs/快速启动与手动验证手册.md) | 真机启动、打开控制台、结束导览与按需关闭 |
| [`docs/系统架构与接口说明.md`](docs/系统架构与接口说明.md) | 真实网关/Console 拓扑、DDS/HTTP 通信、VQE/ASR、Brain/Agent API、Nav2 速度链与 3D 场景图 |
| [`docs/具身Agent能力与使用说明书.md`](docs/具身Agent能力与使用说明书.md) | 模型配置、L0–L2 权限矩阵、工具约束、导航/语音边界、云端/离线降级与已知限制 |
| [`docs/人形机器人建图漂移排查与G1复用指南.md`](docs/人形机器人建图漂移排查与G1复用指南.md) | 历史 bag 结论适用范围、`prior_reloc` 优化与工作站离线 profiling、G1 复用边界 |
| [`docs/新机迁移修复与架构重构验收报告.md`](docs/新机迁移修复与架构重构验收报告.md) | RTX 5090 D v2 迁移修复对照表、文件清单、测试/压测数据、现场哈希与待授权事项 |

## 5. 目录结构

```text
agibot_x2_tour_guide/
├── config/                    # brain_backends.yaml, cyclonedds_lan.xml, object_lexicon.json, robot_actions.yaml, scenes/
├── data/                      # knowledge_base/, benchmark/ (含 ab_eval_suite.json), audio_cache/
├── docker/                    # Dockerfile.ros, Dockerfile.brain.gpu
├── docs/                      # 5 份核心文档 + 新机迁移修复与架构重构验收报告.md
├── ros2_ws/src/               # agibot_x2_interfaces, agibot_x2_hal, tour_guide_fsm, tour_guide_bringup, fast_lio
├── scripts/                   # x2.sh, serve_web_gateway.sh, test_all.sh, start_mvp_stack.sh, benchmark_stack.py, eval_models_ab.py
├── services/                  # observability.py, brain_server/, web_console/, robot_mcp/, scene_graph_3d/
└── tests/                     # 回归与安全测试集（fixtures/ 隔离现场配置）
```
