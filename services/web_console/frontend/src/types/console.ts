export type RobotState =
  | 'CONNECTING'
  | 'IDLE'
  | 'WELCOMING'
  | 'NAVIGATING'
  | 'RETURNING'
  | 'ALIGNING'
  | 'EXPLAINING'
  | 'QA'
  | 'PAUSED'
  | 'WAITING_DOOR'
  | 'YIELDING_CROWD'
  | 'ESTOP';

export type AudienceLevel = 'brief' | 'standard' | 'expert';

export type InterruptMode = 'group_anti_false_trigger' | 'one_on_one_free';

export type BrainLinkState = 'ONLINE' | 'DEGRADED' | 'OFFLINE_FALLBACK';

export type BrainBackend = 'local_omni' | 'cloud_api' | 'offline_fallback';

export interface CloudLlmPreset {
  id: string;
  label: string;
  base_url: string;
  default_model: string;
  supports_vision: boolean;
}

export interface CloudLlmConfig {
  provider: string;
  base_url: string;
  model_id: string;
  supports_vision: boolean;
  temperature: number;
  max_tokens: number;
  timeout_s: number;
  has_api_key: boolean;
  api_key_masked: string;
  configured: boolean;
  presets?: CloudLlmPreset[];
}

export interface CloudLlmTestResponse {
  ok: boolean;
  latency_ms?: number;
  model_id?: string;
  reply_preview?: string;
  error?: string;
  status_code?: number;
}

export type BrainProfile =
  | 'modular_bonsai_27b_nothink'
  | 'modular_bonsai_27b_medium'
  | string;

export type RoomZone = 'east_wing' | 'mid_wing' | 'west_wing' | string;

export type TtsEngineMode = 'cosyvoice_stream' | 'hybrid_fast' | 'onboard_tts';

export interface AudioFluencyConfig {
  allow_barge_in: boolean;
  barge_in_min_rms: number;
  auto_speaking_gestures: boolean;
  tts_engine_mode: TtsEngineMode;
  unbounded_motion: boolean;
  motion_max_dx_m: number;
  wake_word_required?: boolean;
  wake_word?: string;
  supported_tts_modes?: TtsEngineMode[];
  success?: boolean;
  message?: string;
  status?: RobotStatus;
}

export interface GestureRpcStatus {
  gesture_id: string;
  area: number;
  motion: number;
  ok: boolean;
  task_id?: number;
  code?: number | null;
  state?: number | null;
  detail?: string;
  retrying?: boolean;
  ts?: number;
}

export interface RobotPose {
  x: number;
  y: number;
  yaw: number;
}

export interface GatewayStatus {
  mode: 'server_proxy' | string;
  robot_online: boolean;
  robot_url?: string;
  offline_reason?: string;
  brain_url?: string;
  speech_url?: string;
}

export interface BagRefineJob {
  job_id: string;
  status: 'running' | 'done' | 'failed';
  bag_name: string;
  output_name: string;
  output_dir?: string;
  started_ts?: number;
  finished_ts?: number | null;
  error?: string;
  metrics?: Record<string, unknown> | null;
}

export interface RobotStatus {
  voice_session?: {
    wake_word: string;
    wake_word_required?: boolean;
    listening: boolean;
    speaking: boolean;
    remaining_s: number;
    last_unwoken_hint?: string;
  };
  state: RobotState;
  current_room_id: string | null;
  current_poi_id: string | null;
  target_room_id: string | null;
  audience_level: AudienceLevel;
  interrupt_mode: InterruptMode;
  brain_link_state: BrainLinkState;
  brain_rtt_ms: number | null;
  active_backend: BrainBackend;
  active_profile?: BrainProfile | string;
  brain_mode?: string;
  muted: boolean;
  speaker_volume?: number;
  task_mode?: TaskMode;
  paused: boolean;
  detail_message: string;
  bridge_mode: 'ros2' | 'standalone';
  latest_dialogue_seq?: number;
  console_build_id?: string;
  hal_backend?: string;
  is_real_robot?: boolean;
  robot_online?: boolean;
  brain_online?: boolean;
  gateway?: GatewayStatus;
  // Stage-3 hardware telemetry slots (optional on backend)
  battery_pct?: number | null;
  battery_voltage?: number | null;
  chassis_temp_c?: number | null;
  robot_pose?: RobotPose | null;
  door_closed?: boolean;
  crowd_blocked?: boolean;
  mc_action?: string;
  mc_fsm_state?: number;
  alert_count?: number;
  enable_locomotion?: boolean;
  enable_gestures?: boolean;
  local_vqe_active?: boolean;
  audio_frontend_source?: 'vqe_primary' | 'capture_vad' | 'unknown' | string;
  audio_vqe_stream_id?: number;
  audio_vqe_rx_count?: number;
  audio_capture_layout?: string;
  audio_noise_floor?: number;
  agent_run_mode?: string;
  agent_effective_run_mode?: string;
  builtin_voice_enabled?: boolean;
  agent_pid?: number | null;
  vision_frames_available?: boolean;
  vision_ring_len?: number;
  vision_detector_ready?: boolean;
  web_search_enabled?: boolean;
  default_weather_city?: string;
  front_obstacle_m?: number | null;
  left_obstacle_m?: number | null;
  right_obstacle_m?: number | null;
  motion_active?: boolean;
  last_motion_status?: string;
  unbounded_motion?: boolean;
  motion_max_dx_m?: number;
  auto_speaking_gestures?: boolean;
  tts_engine_mode?: TtsEngineMode | string;
  allow_barge_in?: boolean;
  barge_in_min_rms?: number;
  motion_input_warm?: boolean;
  official_nav_active?: boolean;
  last_gesture_reject_reason?: string;
  last_gesture_rpc_status?: GestureRpcStatus | null;
  target_pose?: RobotPose | null;
  distance_remaining_m?: number | null;
  teleop_active?: boolean;
  target_pose_label?: string;
  waypoint_remaining?: number;
  waypoint_total?: number;
  waypoint_completed?: number;
  motion_posture_ready?: boolean;
  motion_block_reason?: string;
  active_scene_id?: string;
  active_scene_name?: string;
  map_source?: 'svg_18f' | 'slam_grid' | string;
  active_map_name?: string;
  block_mic_when_paused?: boolean;
  tour_progress?: TourProgressStatus;
  autonomy_level?: AutonomyLevel;
  require_confirm_for_nav?: boolean;
  active_agent_task?: Partial<AgentTaskState> | null;
}

export type ConsoleStatus = RobotStatus;

export type AutonomyLevel = 'L0_QA_ONLY' | 'L1_VISUAL_APPROACH' | 'L2_AUTONOMOUS_EXPLORE';

export type AgentSubgoalStatus = 'pending' | 'running' | 'done' | 'failed' | 'blocked';

export interface AgentSubgoal {
  id: string;
  title: string;
  status: AgentSubgoalStatus;
  detail?: string;
  tool?: string;
  started_at?: number;
  finished_at?: number;
}

export interface AgentVisionHit {
  found?: boolean;
  label?: string;
  canonical_label?: string;
  query?: string;
  conf?: number;
  confidence?: number;
  distance_m?: number | null;
  range_source?: string;
  bearing_deg?: number | null;
  direction_cn?: string;
  camera_id?: string;
  camera_source?: string;
  bbox_xyxy?: [number, number, number, number] | number[] | null;
  polygon_uv?: Array<[number, number]> | null;
  image_size?: [number, number] | { width: number; height: number } | null;
  image_width?: number;
  image_height?: number;
  snapshot_b64?: string;
  thumbnail_b64?: string;
  snapshot_url?: string;
  world_x?: number;
  world_y?: number;
  world_z?: number;
  summary_cn?: string;
}

export type AgentTraceEventType =
  | 'agent_plan'
  | 'agent_step'
  | 'mcp_tool_call'
  | 'vision_hit'
  | 'mcp_tool_result'
  | 'policy_gate';

export interface AgentTraceEvent {
  id?: string;
  type: AgentTraceEventType;
  task_id?: string;
  session_id?: string;
  step_index?: number;
  step?: number;
  ts?: number;
  timestamp?: string;
  goal?: string;
  autonomy_level?: AutonomyLevel;
  subgoals?: AgentSubgoal[];
  thought?: string;
  thought_summary?: string;
  subgoal_id?: string;
  status?: string;
  tool?: string;
  tool_name?: string;
  name?: string;
  arguments?: Record<string, unknown>;
  args?: Record<string, unknown>;
  call_id?: string;
  vision_hit?: AgentVisionHit;
  label?: string;
  conf?: number;
  confidence?: number;
  distance_m?: number | null;
  range_source?: string;
  bbox_xyxy?: [number, number, number, number] | number[] | null;
  polygon_uv?: Array<[number, number]> | null;
  image_size?: [number, number] | { width: number; height: number } | null;
  image_width?: number;
  image_height?: number;
  snapshot_b64?: string;
  thumbnail_b64?: string;
  snapshot_url?: string;
  ok?: boolean;
  success?: boolean;
  result?: unknown;
  summary?: string;
  result_summary?: string;
  latency_ms?: number;
  error?: string;
  allowed?: boolean;
  decision?: 'ALLOW' | 'POLICY_DENIED' | 'SAFETY_BLOCKED' | 'CONFIRM_REQUIRED' | string;
  gate_code?: 'POLICY_DENIED' | 'SAFETY_BLOCKED' | string;
  reason?: string;
  detail?: string;
}

export type AgentTaskStatus =
  | 'idle'
  | 'planning'
  | 'running'
  | 'waiting_confirm'
  | 'done'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'blocked';

export interface AgentTaskState {
  task_id: string;
  session_id?: string;
  goal: string;
  autonomy_level: AutonomyLevel;
  status: AgentTaskStatus;
  current_step?: number;
  max_steps?: number;
  current_step_summary?: string;
  subgoals: AgentSubgoal[];
  events: AgentTraceEvent[];
  started_at?: number;
  updated_at?: number;
  finished_at?: number | null;
  error?: string;
  summary?: string;
}

export interface AgentPolicyState {
  autonomy_level: AutonomyLevel;
  require_confirm_for_nav: boolean;
  enable_locomotion?: boolean;
  estop?: boolean;
  allowed_tools?: string[];
  max_steps?: number;
  updated_at?: number;
  message?: string;
  status?: RobotStatus;
}

export interface AgentToolSpec {
  name: string;
  description?: string;
  parameters?: Record<string, unknown>;
  min_autonomy?: AutonomyLevel;
  requires_locomotion?: boolean;
}

export type SceneNodeLayerFilter = 'all' | 'verified_poi' | 'open_vocab_3d';

export interface SceneNodeSafeStandpoint {
  x: number;
  y: number;
  z?: number;
  yaw?: number;
}

export interface SceneNode3D {
  node_id: string;
  node_kind?: 'verified_poi' | 'open_vocab_3d' | string;
  label: string;
  display_name?: string;
  canonical_label?: string;
  category?: string;
  room_id?: string;
  poi_id?: string;
  color?: string;
  color_cn?: string;
  world_x: number;
  world_y: number;
  world_z: number;
  yaw?: number;
  safe_standpoint?: SceneNodeSafeStandpoint | null;
  geometry_source?: 'surveyed' | 'estimate' | string;
  footprint_bounds?: FootprintBounds | [];
  footprint_polygon?: Array<[number, number]>;
  bbox_3d?: {
    center?: [number, number, number];
    size?: [number, number, number];
    min?: [number, number, number];
    max?: [number, number, number];
  };
  confidence?: number;
  seen_count?: number;
  range_source?: string;
  camera_id?: string;
  bbox_xyxy?: [number, number, number, number] | number[] | null;
  polygon_uv?: Array<[number, number]> | null;
  image_size?: [number, number] | null;
  thumbnail_b64?: string;
  thumbnail_url?: string;
  promoted_poi_id?: string;
  attributes?: Record<string, unknown>;
  first_seen_at?: number;
  last_seen_at?: number;
}

export interface SceneGraph3DQueryHit {
  node: SceneNode3D;
  score: number;
  distance_from_robot_m?: number | null;
  match_reason?: string;
}

export interface RouteStopSpec {
  room_id: string;
  poi_ids?: string[];
  include_room_intro?: boolean;
}

export interface RouteStopStatusItem {
  index: number;
  kind: 'room' | 'device' | string;
  room_id: string;
  poi_id: string;
  label: string;
  x: number;
  y: number;
  yaw: number;
  status: 'pending' | 'active' | 'done' | 'skipped' | string;
}

export interface TourProgressStatus {
  active: boolean;
  route_id: string;
  route_name: string;
  stop_index: number;
  total_stops: number;
  completed_stops: number;
  stops: RouteStopStatusItem[];
}

export interface RoutePreviewResponse {
  success: boolean;
  route_id: string;
  stops: RouteStopStatusItem[];
  polyline: Array<[number, number]>;
  total_distance_m: number;
  return_to_standby: boolean;
}

export type TaskMode = 'tour' | 'inspection' | 'general';
export type ConsolePageId =
  | 'tasks'
  | 'mapping'
  | 'navigation'
  | 'space'
  | 'system';
export type WorkspaceMode = 'tour' | 'slam';
export type CameraSource = 'rgbd_head' | 'rgb_front' | 'rgb_rear';
export type SlamViewMode = '3d' | '2d' | 'split';
export type SlamCameraMode = 'free' | 'follow' | 'top';
export type SlamToolMode =
  | 'rotate'
  | 'pan'
  | 'nav_goal'
  | 'waypoint'
  | 'reloc_pose'
  | 'draw_room'
  | 'draw_device'
  | 'draw_device_poly'
  | 'pick_poi'
  | 'pick_room_entry'
  | 'pick_standby'
  | 'pick_welcome';
export type SlamRightTab = 'nav' | 'mapping' | 'annotate';

export interface RvizLayerFlags {
  pointCloud: boolean;
  liveScan: boolean;
  grid2d: boolean;
  globalCostmap: boolean;
  localCostmap: boolean;
  globalPath: boolean;
  localPath: boolean;
  trail: boolean;
  axes: boolean;
  gridHelper: boolean;
  annotations: boolean;
  semanticLabels: boolean;
  tf: boolean;
  floorPlan18F?: boolean;
}

export interface SlamGridMeta {
  available: boolean;
  source: string;
  resolution: number;
  width: number;
  height: number;
  origin: [number, number, number];
  pose?: RobotPose;
}

export interface MonitoredTopicStat {
  key: string;
  name: string;
  expected_hz: number;
  publishers: number;
  hz: number;
  age_s: number | null;
  healthy: boolean;
}

export interface TfEdgeStat {
  parent: string;
  child: string;
  present: boolean;
  static: boolean;
  age_s: number | null;
  hz: number;
  simulated?: boolean;
}

export interface BagRecordStatus {
  recording: boolean;
  storage?: 'mcap' | 'sqlite3' | string;
  mode?: 'all' | 'custom' | string;
  topics?: string[];
  bag_path: string;
  duration_s: number;
  size_mb: number;
  last_error?: string;
  path?: string;
  free_gb?: number | null;
  total_gb?: number | null;
  success?: boolean;
  message?: string;
}

export interface CameraChannelStatus {
  camera_id: CameraSource | string;
  available: boolean;
  age_s: number | null;
  fps: number;
  width?: number;
  height?: number;
}

export interface MappingProcessStatus {
  active: boolean;
  mode: string;
  pid?: number | null;
  message?: string;
}

export interface CostmapLayerMeta {
  available: boolean;
  width: number;
  height: number;
  resolution: number;
  origin: [number, number, number];
  version?: number;
  source?: string;
}

export type FootprintBounds = [number, number, number, number];

export interface SlamSceneOverlay {
  scene_id: string;
  floor_name: string;
  map_source: 'svg_18f' | 'slam_grid' | string;
  active_map_name?: string;
  standby_point?: RobotPose;
  welcome_point?: RobotPose;
  rooms: Array<{
    room_id: string;
    name: string;
    zone?: string;
    polygon?: Array<[number, number]>;
    entry_anchor?: RobotPose;
  }>;
  devices: Array<{
    poi_id: string;
    name: string;
    room_id: string;
    pose?: RobotPose;
    footprint_bounds?: FootprintBounds | [];
    footprint_polygon?: Array<[number, number]>;
    arrival_tolerance_m?: number;
  }>;
}

export interface RecordedBagTopic {
  name: string;
  type?: string;
  count: number;
}

export interface RecordedBagItem {
  name: string;
  path: string;
  storage: string;
  duration_s: number;
  message_count: number;
  topic_count: number;
  topics: RecordedBagTopic[];
  size_mb: number;
  mtime: number;
  modified_at: string;
}

export interface BagPlaybackStatus {
  playing: boolean;
  paused: boolean;
  bag_name: string;
  bag_path?: string;
  rate: number;
  loop: boolean;
  elapsed_s: number;
  duration_s: number;
  progress_pct: number;
  progress?: number;
  frame_index?: number;
  total_frames?: number;
  odom_topic?: string;
  lidar_topic?: string;
  odom_hit_rate?: number;
  isolated?: boolean;
  simulated?: boolean;
  last_error?: string;
  success?: boolean;
  message?: string;
}

export interface LidarSpecs {
  model: string;
  fov_h_deg: number;
  fov_v_deg: number;
  range_min_m: number;
  range_max_m: number;
  note: string;
}

export interface KbSourceItem {
  name: string;
  size_bytes: number;
  modified_at: string;
}

export interface KbRoomBindingDraft {
  room_id: string;
  name: string;
  summary: string;
  details: string;
}

export interface KbDeviceBindingDraft {
  poi_id: string;
  room_id: string;
  name: string;
  brief: string;
  standard: string;
  expert: string;
}

export interface KbBindingDraft {
  rooms: KbRoomBindingDraft[];
  devices: KbDeviceBindingDraft[];
  general_notes: string;
  parser_mode?: string;
}

export type SlamEngineId = 'official' | 'fast_lio' | 'lightweight';

export interface SlamEngineOption {
  id: SlamEngineId;
  label: string;
  short_label: string;
  available: boolean;
  running: boolean;
  description: string;
}

export interface SlamEngineStatus {
  selected: SlamEngineId;
  active: SlamEngineId | 'none' | 'conflict';
  external?: boolean;
  running: boolean;
  official_slam_running: boolean;
  official_map_manager_running: boolean;
  fast_lio_running: boolean;
  localization_mode?: string;
  prior_map_path?: string;
  simulated?: boolean;
  last_error?: string;
  engines: SlamEngineOption[];
}

export interface OpenVocabConfig {
  enabled: boolean;
  prompts: string[];
  interval_s: number;
  conf_thresh: number;
  detector_url?: string;
  count: number;
  scan_count: number;
  last_scan_at?: number | null;
  last_error?: string;
}

export interface DiscoveredObjectItem {
  id: string;
  label: string;
  canonical_label?: string;
  raw_label?: string;
  color?: string;
  color_cn?: string;
  world_x: number;
  world_y: number;
  world_z?: number;
  yaw: number;
  confidence: number;
  seen_count: number;
  distance_m?: number;
  camera_id?: string;
  bbox_xyxy?: [number, number, number, number];
  image_width?: number;
  image_height?: number;
  first_seen_at?: number;
  last_seen_at?: number;
  thumbnail_b64?: string;
  has_thumbnail?: boolean;
  thumbnail_url?: string;
  promoted_poi_id?: string;
  promoted_room_id?: string;
}

export interface SlamMonitorSnapshot {
  bridge_mode: 'ros2' | 'standalone';
  pose: RobotPose;
  trajectory: Array<[number, number, number]>;
  global_path?: Array<[number, number, number]>;
  local_path?: Array<[number, number, number]>;
  live_scan_2d?: Array<[number, number]>;
  topics: MonitoredTopicStat[];
  tf_edges: TfEdgeStat[];
  ros_nodes: string[];
  official_mapping_available: boolean;
  bag: BagRecordStatus;
  bag_playback?: BagPlaybackStatus;
  accumulate_enabled?: boolean;
  odom_source?: 'slam' | 'fast_lio' | 'official' | 'imu_icp' | 'none' | string;
  odom_stuck_warning?: string;
  open_vocab?: OpenVocabConfig;
  discovered_objects?: DiscoveredObjectItem[];
  lidar_specs?: LidarSpecs;
  active_map_name?: string;
  mapping_active?: boolean;
  mapping?: MappingProcessStatus;
  slam_engine?: SlamEngineStatus;
  relocalization?: {
    state?: string;
    mode?: string;
    message?: string;
    inlier_ratio?: number;
    rmse_m?: number;
    ts?: number | null;
  };
  camera_sources: CameraSource[];
  cameras?: Record<string, CameraChannelStatus>;
  costmaps?: {
    global?: CostmapLayerMeta;
    local?: CostmapLayerMeta;
  };
  scene_overlay?: SlamSceneOverlay;
  map_point_count: number;
}

export interface WaypointItem {
  id: string;
  room_id?: string;
  poi_id?: string;
  x?: number;
  y?: number;
  yaw?: number;
  label: string;
}

export interface PoiCaptureTarget {
  id: string;
  kind: string;
  room_id?: string;
  label: string;
  pose: RobotPose;
}

export interface PoiCaptureResponse {
  success: boolean;
  poi_id: string;
  label: string;
  before: RobotPose;
  after: RobotPose;
  dry_run: boolean;
  message: string;
}

export interface WorldToMapCalibration {
  calibrated: boolean;
  origin_x: number;
  origin_y: number;
  scale_x: number;
  scale_y: number;
  rotation_deg: number;
  svg_origin_x: number;
  svg_origin_y: number;
  view_width: number;
  view_height: number;
  overlay_opacity?: number;
  overlay_enabled?: boolean;
}

export interface SlamCloudConfig {
  dynamic_filter: boolean;
  min_static_hits: number;
  level_single_floor_z?: boolean;
  map_voxel?: number;
  scan_voxel?: number;
}

export interface LatestVisionFrame {
  available: boolean;
  image_b64: string;
  frame_id?: string;
  camera_id?: CameraSource | string;
  timestamp_s?: number | null;
  age_s?: number | null;
  width?: number;
  height?: number;
  is_hd?: boolean;
  fps?: number;
  ring_buffer_len?: number;
  source?: string;
}

export interface YoloBoxDetection {
  label: string;
  canonical_label?: string;
  conf: number;
  bbox_xyxy: [number, number, number, number] | number[];
}

export interface VisionYoloBoxesResponse {
  ok: boolean;
  source: CameraSource | string;
  image_width?: number;
  image_height?: number;
  detections: YoloBoxDetection[];
  latency_ms?: number;
  ts?: number;
  cached?: boolean;
  reason?: string;
  detail?: string;
}

export interface VisionConfigResponse {
  multiview_mode: 'all_3' | 'front_only';
  supported_modes?: string[];
  offline?: boolean;
}

export interface ActionPresetItem {
  id: string;
  label: string;
  desc?: string;
  category?: string;
  control_area?: number;
  motion_id?: number;
  verified?: boolean;
}

export interface ActionPresetsResponse {
  expressions: ActionPresetItem[];
  gestures: ActionPresetItem[];
  enable_gestures: boolean;
  enable_locomotion: boolean;
  motion_posture_ready: boolean;
  motion_block_reason: string;
}

export interface BagTopicOption {
  id: string;
  topic: string;
  label: string;
  category: 'slam' | 'robot' | 'camera' | string;
  group?: string;
  default_selected?: boolean;
  default_in_all?: boolean;
  heavy_bandwidth?: boolean;
  bandwidth_note?: string;
  warning?: string;
}

export interface BagTopicsResponse {
  topics: BagTopicOption[];
  default_all_topics: string[];
}

export interface SavedMapItem {
  name: string;
  yaml_path?: string;
  pgm_path?: string;
  size_kb?: number;
  file_size_kb?: number;
  mtime_s?: number;
  saved_at?: string;
  resolution?: number;
  width?: number;
  height?: number;
  origin?: [number, number, number];
  size_m?: [number, number];
  point_count?: number;
  has_cloud?: boolean;
  has_grid?: boolean;
  source?: string;
  engine?: string;
  parent?: string;
  storage_type?: string;
  map_id?: string;
  map_version?: string | number;
  floor_z_m?: number;
  floor_plan_calibration?: WorldToMapCalibration | null;
  edits?: Array<{
    parent?: string;
    time?: string;
    cells?: { free?: number; occupied?: number; unknown?: number };
    tool?: string;
  }>;
  active?: boolean;
}

export interface MapEditGridData {
  cells: Uint8Array;
  width: number;
  height: number;
  resolution: number;
  origin: [number, number, number];
}

export interface SavedMapsResponse {
  scene_id: string;
  active_map_name: string;
  maps: SavedMapItem[];
  official_maps?: SavedMapItem[];
  official_db_error?: string;
}

export interface CustomRouteItem {
  route_id: string;
  name: string;
  description?: string;
  room_ids: string[];
  stops?: RouteStopSpec[];
  return_to_standby?: boolean;
}

export interface CustomRoutesResponse {
  scene_id: string;
  custom_routes: CustomRouteItem[];
}

export interface SceneSummary {
  scene_id: string;
  floor_name: string;
  description?: string;
  map_source: 'svg_18f' | 'slam_grid' | string;
  active_map_name?: string;
  room_count: number;
  device_count: number;
  route_count: number;
  map_files?: number;
  is_active: boolean;
  is_builtin: boolean;
}

export interface ScenesListResponse {
  active_scene_id: string;
  scenes: SceneSummary[];
}

export interface WebSearchConfig {
  enabled: boolean;
  default_city: string;
  weather_timeout_s?: number;
  search_timeout_s?: number;
  status?: RobotStatus;
}

export interface BuiltinVoiceStatus {
  supported: boolean;
  simulated?: boolean;
  success?: boolean;
  reloaded?: boolean;
  enabled: boolean;
  configured_mode: string;
  effective_mode: string;
  omnis_run_mode?: number | null;
  in_sync?: boolean;
  agent_reachable?: boolean;
  agent_pid?: number | null;
  agent_status?: string;
  message?: string;
  status?: RobotStatus;
}

export interface DevicePOI {
  aliases?: string[];
  visual_desc?: string;
  reference_images?: string[];
  poi_id: string;
  name: string;
  room_id?: string;
  movable: boolean;
  standoff_distance_m?: number;
  footprint_bounds?: FootprintBounds | [];
  footprint_polygon?: Array<[number, number]>;
  arrival_tolerance_m?: number;
  gesture_cue?: string;
  expression_cue?: string;
  pose?: RobotPose;
  summary?: string;
  x_offset?: number;
  y_offset?: number;
}

export interface RoomInfo {
  room_id: string;
  name: string;
  zone: RoomZone;
  summary: string;
  door_check_required?: boolean;
  door_waypoint?: RobotPose;
  entry_anchor?: RobotPose;
  polygon?: Array<[number, number]>;
  devices: DevicePOI[];
}

export interface RoomsResponse {
  scene_id?: string;
  floor_name?: string;
  description?: string;
  map_source?: 'svg_18f' | 'slam_grid' | string;
  active_map_name?: string;
  standby_point?: RobotPose;
  welcome_point?: RobotPose;
  rooms: RoomInfo[];
  routes: Record<string, string[]>;
  custom_routes?: CustomRouteItem[];
  map_calibration?: WorldToMapCalibration;
}

export type CommandName =
  | 'start_welcome'
  | 'pause'
  | 'resume'
  | 'skip_stop'
  | 'next_stop'
  | 'return_standby'
  | 'jump_room'
  | 'navigate_to_room'
  | 'explain_poi'
  | 'explain_device'
  | 'play_gesture'
  | 'set_expression'
  | 'turn_body'
  | 'move_relative'
  | 'mute'
  | 'unmute'
  | 'audience_level'
  | 'interrupt_mode'
  | 'offline_fallback'
  | 'set_locomotion_enabled'
  | 'set_gestures_enabled'
  | 'set_unbounded_motion'
  | 'set_auto_speaking_gestures'
  | 'set_tts_engine_mode'
  | 'stop_motion'
  | 'stop_speaking'
  | 'suppress_speak'
  | 'estop'
  | 'clear_estop'
  | 'step'
  | 'navigate_pose'
  | 'waypoint_mission'
  | 'cancel_nav'
  | 'teleop_vel'
  | 'teleop_stop';

export interface CommandRequest {
  command: CommandName;
  room_id?: string;
  poi_id?: string;
  audience_level?: AudienceLevel;
  interrupt_mode?: InterruptMode;
  enabled?: boolean;
}

export interface CommandResponse {
  result: {
    success: boolean;
    state: RobotState;
    message: string;
  };
  status: RobotStatus;
}

export interface ToolCallRecord {
  name: string;
  arguments: Record<string, unknown>;
}

interface ExecutionReceipt {
  status?: string;
  task_id?: string | number;
  reason?: string;
  success?: boolean;
  message?: string;
  state?: RobotState;
}

export interface ToolExecutionRecord extends ExecutionReceipt {
  tool?: string;
  name?: string;
  arguments?: Record<string, unknown>;
  result?: string | ExecutionReceipt;
}

export interface BrainMetadata {
  profile?: string;
  ttft_answer_ms?: number;
  mock_inference?: boolean;
  frames_attached?: number;
}

export interface BrainReply {
  reply_text: string;
  grounded: boolean;
  confidence: number;
  latency_ms: number;
  citations: string[];
  tool_calls: ToolCallRecord[];
  metadata?: BrainMetadata;
  transcript?: string;
  asr_ms?: number;
  tts_audio_b64?: string;
  tts_ttfa_ms?: number;
  e2e_audio_ms?: number;
}

export interface InteractResponse {
  brain: BrainReply;
  tool_executions: ToolExecutionRecord[];
  status: RobotStatus;
  user_seq?: number;
  assistant_seq?: number;
}

export interface DialogueItem {
  seq: number;
  role: 'user' | 'assistant';
  text: string;
  source: 'chat' | 'audio' | 'fsm';
  timestamp_s: number;
  room_id?: string;
  poi_id?: string;
  state?: string;
  audience_level?: string;
  gesture_id?: string;
  expression_id?: string;
  detail_message?: string;
  grounded?: boolean;
  confidence?: number;
  citations?: string[];
  latency_ms?: number;
  ttft_ms?: number;
  tool_calls?: ToolCallRecord[];
  tool_executions?: ToolExecutionRecord[];
  has_audio?: boolean;
  mock_inference?: boolean;
  has_image?: boolean;
}

export interface DialogueResponse {
  items: DialogueItem[];
  latest_seq: number;
  date?: string;
  is_today?: boolean;
}

export interface DialogueDateSummary {
  date: string;
  count: number;
  last_timestamp_s: number;
  preview: string;
  is_today: boolean;
}

export interface DialogueDatesResponse {
  today: string;
  dates: DialogueDateSummary[];
}

export interface TtsSynthesizeResponse {
  tts_audio_b64: string;
  tts_ttfa_ms: number;
  sample_rate: number;
  speed?: number;
  tts_mode?: string;
  prompt_wav?: string;
}

export interface TtsStreamChunkEvent {
  type: 'audio_chunk' | 'done' | 'error';
  index?: number;
  clause_index?: number;
  total_clauses?: number;
  chunk_in_clause?: number;
  is_final?: boolean;
  text?: string;
  wav_b64?: string;
  sample_rate?: number;
  ttfa_ms?: number;
  elapsed_ms?: number;
  chunk_duration_s?: number;
  total_chunks?: number;
  total_tts_ms?: number;
  speed?: number;
  detail?: string;
}

export interface InteractStreamEvent {
  type:
    | 'text_delta'
    | 'audio_chunk'
    | 'audio_reset'
    | 'action_cue'
    | 'final'
    | 'error'
    | AgentTraceEventType;
  turn_id?: string;
  delta?: string;
  expression_id?: string;
  gesture_id?: string;
  index?: number;
  text?: string;
  spoken_text?: string;
  wav_b64?: string;
  sample_rate?: number;
  tts_ms?: number;
  ttfa_ms?: number;
  elapsed_ms?: number;
  brain?: BrainReply;
  tool_executions?: ToolExecutionRecord[];
  status?: RobotStatus;
  user_seq?: number;
  assistant_seq?: number;
  detail?: string;
  // Agent trace fields
  id?: string;
  task_id?: string;
  session_id?: string;
  step_index?: number;
  step?: number;
  ts?: number;
  timestamp?: string;
  goal?: string;
  autonomy_level?: AutonomyLevel;
  subgoals?: AgentSubgoal[];
  thought?: string;
  thought_summary?: string;
  subgoal_id?: string;
  agent_status?: string;
  tool?: string;
  tool_name?: string;
  name?: string;
  arguments?: Record<string, unknown>;
  args?: Record<string, unknown>;
  call_id?: string;
  vision_hit?: AgentVisionHit;
  label?: string;
  conf?: number;
  confidence?: number;
  distance_m?: number | null;
  range_source?: string;
  bbox_xyxy?: [number, number, number, number] | number[] | null;
  polygon_uv?: Array<[number, number]> | null;
  image_size?: [number, number] | { width: number; height: number } | null;
  image_width?: number;
  image_height?: number;
  snapshot_b64?: string;
  thumbnail_b64?: string;
  snapshot_url?: string;
  ok?: boolean;
  success?: boolean;
  result?: unknown;
  summary?: string;
  result_summary?: string;
  latency_ms?: number;
  error?: string;
  allowed?: boolean;
  decision?: string;
  gate_code?: string;
  reason?: string;
}

export type TtsVoiceMode = 'instruct2' | 'zero_shot';

export interface TtsVoicePreset {
  id: string;
  label: string;
  badge: string;
  mode: TtsVoiceMode | string;
  prompt_wav: string;
  instruct_text: string;
  description: string;
}

export interface TtsVoiceConfig {
  preset_id: string;
  mode: TtsVoiceMode | string;
  instruct_text: string;
  prompt_wav: string;
  speed: number;
  speed_min: number;
  speed_max: number;
  speed_step: number;
  presets: TtsVoicePreset[];
  source?: string;
}

export interface TtsVoiceConfigUpdate {
  preset_id?: string;
  speed?: number;
  mode?: TtsVoiceMode | string;
  instruct_text?: string;
  prompt_wav?: string;
}

export interface VisionSamplerStats {
  accepted_frames: number;
  dropped_frames: number;
  ring_buffer_len: number;
  current_target_fps: number;
  boost_active: boolean;
}

export interface VisionFrameResponse {
  accepted: boolean;
  stats: VisionSamplerStats;
}

export interface BrainSwitchResponse {
  active_backend: BrainBackend;
  active_profile?: BrainProfile | string;
  status?: RobotStatus;
}

export interface ChatMessage {
  id: string;
  seq?: number;
  role: 'visitor' | 'assistant';
  source?: 'chat' | 'audio' | 'fsm';
  timestamp: string;
  text: string;
  roomId?: string;
  poiId?: string;
  isVoice?: boolean;
  asrMs?: number;
  imagePreviewUrl?: string;
  grounded?: boolean;
  confidence?: number;
  citations?: string[];
  toolExecutions?: ToolExecutionRecord[];
  ttsAudioB64?: string;
  ttsAudioChunks?: string[];
  ttsTtfaMs?: number;
  ttsLoading?: boolean;
  ttsStreaming?: boolean;
  ttsError?: string;
  e2eAudioMs?: number;
  latencyMs?: number;
  ttftMs?: number;
  profile?: string;
  mockInference?: boolean;
  framesAttached?: number;
}

export interface EventLogItem {
  id: string;
  time: string;
  level: 'info' | 'state' | 'warn' | 'error';
  source: string;
  message: string;
}

export interface AsrDebugClip {
  id: string;
  timestamp: string;
  engine: string;
  raw_wav: string;
  proc_wav: string;
  raw_bytes: number;
  proc_bytes: number;
  duration_ms: number;
  asr_ms: number;
  raw_text?: string;
  text: string;
  audio_prep?: {
    applied?: boolean;
    is_silence?: boolean;
    gain_db?: number;
    orig_rms_dbfs?: number | null;
    out_rms_dbfs?: number | null;
    trimmed_ms?: number;
  };
}

export interface AsrDebugResponse {
  enabled: boolean;
  dir: string;
  engine: string;
  clips: AsrDebugClip[];
  error?: string;
}

export type DeviceMode = 'mobile' | 'desktop';

export type PromptSection = 'persona' | 'tour_rules' | 'safety' | 'spoken_style';

export interface SystemPromptConfig {
  sections: Record<PromptSection, string>;
  source: 'default' | 'override' | 'invalid_override';
  tool_protocol: string;
}
