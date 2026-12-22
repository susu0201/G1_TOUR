# 智元灵犀 X2 Ultra 具身智能导览 Agent 能力与使用说明书

> 本文档面向实验室操作员与工程维护人员，说明当前版本具身 Agent 的真实模型、工具权限矩阵、L0/L1/L2 分级、导航与语音边界、云端与离线降级行为以及已知限制。
> 真机启动与关闭见 [真机启停手册](快速启动与手动验证手册.md)，接口与拓扑见 [系统架构与接口说明.md](系统架构与接口说明.md)。

---

## 1. 当前真实模型与可选候选模型

配置源：`config/brain_backends.yaml`。

| Profile | 模型 | 视觉能力 | 默认已安装 | 备注 |
| :--- | :--- | :---: | :---: | :--- |
| `modular_bonsai_27b_nothink`（**默认**） | `Ternary-Bonsai-2.5-27B-Q2_0.gguf` + `mmproj-Q8_0.gguf` | 是 | **是** | 工作站 RTX 5090 D v2 主力，`-c 8192 -np 1 --jinja` |
| `modular_bonsai_27b_medium` | 同上（启用思考） | 是 | **是** | 延迟高于 `nothink` |
| `qwen3_vl_8b_q4km` | `Qwen/Qwen3-VL-8B-Instruct-GGUF`（约 5.78 GB） | 是 | 否（候选） | 需单独授权下载后实测 A/B |
| `qwen25_vl_7b_q4km` | `ggml-org/Qwen2.5-VL-7B-Instruct-GGUF`（约 5.53 GB） | 是 | 否（候选） | 需单独授权下载后实测 A/B |
| `qwen3_14b_q4km_text_only` | `Qwen/Qwen3-14B-GGUF`（约 9.0 GB） | **否** | 否（候选） | 仅文本，不可用于视觉问答（A/B dry-run 自动跳过 40 道 VQA） |

- 历史 MiniCPM-o 默认路线已退出 24 GB 工程（旧默认端口 `8111` 与前端不可用切换入口已清理）。
- **语音与视觉配套模型**：`SenseVoiceSmall`（ASR）、`CosyVoice2-0.5B`（流式 TTS）、`YOLOE-26s-seg` + `MobileCLIP2`（开放词汇检测与特征编码）、`Silero VAD`。
- **A/B 评测工具**：`scripts/eval_models_ab.py` + `data/benchmark/ab_eval_suite.json`（50 条中文导览 + 60 条工具调用 + 40 条视觉方位 + 30 条知识库拒答 + 20 条安全策略 = 200 条），目前仅完成了无权重 Mock 安全干跑（`unsafe_tool_executions=0`）。

---

## 2. 权限分级（L0 / L1 / L2）与工具约束

LLM **不直接拥有底层电机控制能力**，所有动作必须经确定性 `SafetyPolicyGate`、参数校验、HAL 锁与安全桥检查。

| 权限级别 | 允许范围 | 安全约束 |
| :--- | :--- | :--- |
| **`L0_QA_ONLY`** | 问答、知识库讲解、状态查询、只读视觉观察、停止指令、纯上身手势/表情 | 锁定一切底盘移动与环视找物 |
| **`L1_VISUAL_APPROACH`** | 在 L0 基础上增加有界原地环视、视野内安全趋近、小步微动与相对转身 | 受 `enable_locomotion`、姿态、E1R/RGB-D 与 watchdog 约束 |
| **`L2_AUTONOMOUS_EXPLORE`** | 在 L1 基础上增加跨房间导航与进房搜寻 | 仅在地图加载且重定位收敛、导航后端就绪时可用 |

- **急停自动降级**：触发 E-STOP 或点击「一键打断 / 人工接管」时自动降级为 `L0_QA_ONLY` 并取消在途任务。
- **单调代际与防重入**：`WorkingMemory` 为每次任务分配单调 `generation` 与 `trace_id`；新请求自动取消旧任务，`ReActOrchestrator`（`max_steps=8`）拦截过期代际回调并阻止同一轮内重复执行非幂等物理工具（`DUPLICATE_ACTION_BLOCKED`）。
- **禁止断线重播与盲目重试**：通用 Agent 自动重试不应用于物理运动；断线重连后不会重播历史运动指令。

### 标准化 MCP 工具矩阵 (`services/robot_mcp/schemas.py`)

| 类别 | 工具名 | 最低权限 |
| :--- | :--- | :---: |
| 感知与查询 | `telemetry.get_state`, `scene_graph.query`, `vision.observe_and_locate`, `speech.explain_node` | `L0_QA_ONLY` |
| 身体表达与安全 | `body.play_gesture`, `body.stop_gesture`, `body.set_expression`, `safety.stop_all` | `L0_QA_ONLY` |
| 视觉主动搜索与微动 | `skill.active_visual_search`, `motion.turn_and_approach`, `motion.move_relative`, `motion.turn_body` | `L1_VISUAL_APPROACH` |
| 跨区导航 | `nav.navigate_to_node`, `nav.explore_room_for_object`（以及默认关闭的可选槽 `skill.vla_local_nav`） | `L2_AUTONOMOUS_EXPLORE` |

---

## 3. 安全站位、导航、停止取消与语音打断

- **默认锁定**：真机与本地仿真默认 `ENABLE_LOCOMOTION=false`、`ENABLE_GESTURES=false`。本轮迁移验证未对真机发送任何解锁或运动指令。
- **统一导航执行**：默认仅使用 **Nav2**（`SmacPlanner2D` + `MPPI` → `/cmd_vel` → `x2_nav2_cmd_vel_bridge` → AimDK HAL），取消使用统一 `nav_task_id` 与 `(nav_epoch, active_nav_task_id)` 防止迟到回调重新激活任务；Nav2 不可用时不静默切换至其他控制器。
- **安全站位 (`compute_safe_standpoint`)**：3D 场景图节点结合代价地图计算无碰撞观测站立点，避免机器人直接撞向展品。
- **语音打断与取消**：`x2_multimodal_bridge.py` 采用 `/agent/process_audio_output`（`LocalVQE`）与 `Silero VAD`，拼接等待默认 `0.55s`；队列容量与丢弃计数可观测（`get_audio_queue_stats()`），但实机多人群噪/脚步声误打断率仍需后续真实现场录音验证。

---

## 4. 视觉找物：现场数据与开放词汇对象的区别

| 类型 | 存储来源 | 可信度与生命周期 |
| :--- | :--- | :--- |
| **现场已确认事实 (`verified_poi`)** | `config/scenes/floor_18f/scene.yaml`（当前 `1801`/`1814`/`wc`/`meet`、11 设备） | 人工标定确认，视觉检测不可覆盖或删除 |
| **开放词汇候选对象 (`open_vocab_3d`)** | `SceneGraph3DStore`（`scene_graph_3d.json` + `.npz`） | 机器自动观测沉淀；单帧低置信（`< 0.55`）仅标为 `tentative` 不持久化；删除写墓碑防止复活；人工确认后方可晋升为 `verified_poi` |

- **特征编码诚实性**：仅当 `/health` 显示 `image_encoder_real=true` 时，才表示真实 `MobileCLIP2`/OpenCLIP 图像编码器可用；否则 `instance_matching_reliable=false`，不得将其等同于可靠的实例识别。
- **三路相机同步边界**：`/api/vision/yolo_boxes` 绑定 `frame_id` 与时间戳；帧龄超过 `2500 ms` 或相机离线时清空检测框，避免前端持续显示过期框。

---

## 5. 云端使用边界与离线降级

- **本地优先**：默认使用工作站 `local_omni`（`192.168.1.105`），现场地图、知识库与实机画面不发送至外部云端。
- **云端可选 (`cloud_api`)**：仅在操作员显式配置 OpenAI 兼容 API（Base URL / Key / Model ID）后才可启用；未配置时 `cloud_llm_configured=false`。
- **离线降级 (`offline_fallback`)**：Brain 或 Orin 不可达时，网关与界面清晰显示 `unreachable` / `robot_online=false` / `degraded=true`，禁止伪装正常推理或放行运动。

---

## 6. 已知能力限制（请勿对现场承诺未验证功能）

1. **无双臂物理操作**：不支持抓取、开门、按电梯或搬运。
2. **真机联调尚未完成**：本轮迁移验收期间 Orin NX（`192.168.1.200`）SSH 超时不可达；Nav2 机载 `diagnostic-updater` 依赖与真机三路相机持续出流需在恢复连通并授权后复核。
3. **无实测新候选模型**：`Qwen3-VL-8B` / `Qwen2.5-VL-7B` / `Qwen3-14B` 尚未下载权重与实测真实准确率。
4. **未引入额外重型框架**：`mcp` Python SDK、`langgraph`、`pipecat` 均未安装，当前仍以项目内置轻量化 `ReActOrchestrator` 与 HTTP/NDJSON 链路运行。
5. **语音复杂环境限制**：远场多人群噪、脚步声误打断及真实展厅声学回声尚未开展授权现场采集与定量评估。
