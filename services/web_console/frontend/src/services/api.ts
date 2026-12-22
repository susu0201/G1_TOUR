import type {
  ActionPresetsResponse,
  AgentPolicyState,
  AgentTaskState,
  AgentToolSpec,
  AsrDebugResponse,
  AudioFluencyConfig,
  AutonomyLevel,
  BagPlaybackStatus,
  BagRecordStatus,
  BagRefineJob,
  BagTopicsResponse,
  BrainBackend,
  BrainProfile,
  BrainSwitchResponse,
  BuiltinVoiceStatus,
  CameraSource,
  CloudLlmConfig,
  CloudLlmTestResponse,
  CommandRequest,
  CommandResponse,
  CustomRouteItem,
  CustomRoutesResponse,
  DialogueDatesResponse,
  DialogueResponse,
  DiscoveredObjectItem,
  FootprintBounds,
  InteractResponse,
  InteractStreamEvent,
  KbBindingDraft,
  KbSourceItem,
  LatestVisionFrame,
  MapEditGridData,
  OpenVocabConfig,
  PoiCaptureResponse,
  PoiCaptureTarget,
  RecordedBagItem,
  RobotStatus,
  RoomsResponse,
  RoutePreviewResponse,
  RouteStopSpec,
  SavedMapItem,
  SavedMapsResponse,
  SceneGraph3DQueryHit,
  SceneNode3D,
  VisionYoloBoxesResponse,
  ScenesListResponse,
  SlamCloudConfig,
  SlamEngineId,
  SlamEngineStatus,
  SlamGridMeta,
  SlamMonitorSnapshot,
  TaskMode,
  SystemPromptConfig,
  TtsEngineMode,
  TtsStreamChunkEvent,
  TtsVoiceConfig,
  TtsVoiceConfigUpdate,
  VisionConfigResponse,
  VisionFrameResponse,
  WaypointItem,
  WebSearchConfig,
  WorldToMapCalibration,
} from '../types/console';
import { decodeCloudBinaryFrame, type DecodedCloudFrame } from '../utils/pointCloudStream';

const DEFAULT_TIMEOUT_MS = 18000;

async function fetchJson<T>(
  url: string,
  options: RequestInit = {},
  timeoutMs = DEFAULT_TIMEOUT_MS
): Promise<T> {
  const controller = new AbortController();
  const externalSignal = options.signal;
  const abortFromExternal = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener('abort', abortFromExternal, { once: true });
    }
  }
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(url, {
      ...options,
      signal: controller.signal,
    });

    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const errBody = await response.json();
        detail = errBody?.detail || errBody?.error || errBody?.message || detail;
      } catch {
        // fallback to status code
      }
      throw new Error(
        response.status === 502 || response.status === 503
          ? `后端服务暂不可用 (${response.status})：${detail}`
          : detail
      );
    }

    return (await response.json()) as T;
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error('请求超时，请检查 4090 链路或局域网连接');
    }
    throw err instanceof Error ? err : new Error('网络通信异常');
  } finally {
    window.clearTimeout(timer);
    if (externalSignal) {
      externalSignal.removeEventListener('abort', abortFromExternal);
    }
  }
}

async function consumeNdjsonStream<T extends { type?: string; detail?: string }>(
  url: string,
  options: RequestInit,
  onEvent: (event: T) => void,
  timeoutMs = 90000
): Promise<void> {
  const controller = new AbortController();
  const externalSignal = options.signal;
  const abortFromExternal = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener('abort', abortFromExternal, { once: true });
    }
  }
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(url, {
      ...options,
      signal: controller.signal,
    });
    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const errBody = await response.json();
        detail = errBody?.detail || errBody?.error || errBody?.message || detail;
      } catch {
        // ignore non-json error body
      }
      throw new Error(
        response.status === 502 || response.status === 503
          ? `后端服务暂不可用 (${response.status})：${detail}`
          : detail
      );
    }

    if (!response.body) {
      throw new Error('浏览器不支持流式响应读取');
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';

    const handleLine = (line: string) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      const obj = JSON.parse(trimmed) as T;
      if (obj.type === 'error') {
        throw new Error(obj.detail || '流式服务异常');
      }
      onEvent(obj);
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let nl = buffer.indexOf('\n');
      while (nl !== -1) {
        const line = buffer.slice(0, nl);
        buffer = buffer.slice(nl + 1);
        handleLine(line);
        nl = buffer.indexOf('\n');
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      handleLine(buffer);
    }
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error('流式请求已中断或超时');
    }
    throw err instanceof Error ? err : new Error('流式网络通信异常');
  } finally {
    window.clearTimeout(timer);
    if (externalSignal) {
      externalSignal.removeEventListener('abort', abortFromExternal);
    }
  }
}

export const consoleApi = {
  getStatus(probeBrain = false): Promise<RobotStatus> {
    return fetchJson<RobotStatus>(
      `/api/status?probe_brain=${probeBrain ? 'true' : 'false'}`,
      { method: 'GET', cache: 'no-store' },
      8000
    );
  },

  getRooms(): Promise<RoomsResponse> {
    return fetchJson<RoomsResponse>('/api/rooms', { method: 'GET' }, 8000);
  },

  getLatestVisionFrame(source: CameraSource | string = 'rgb_front', signal?: AbortSignal): Promise<LatestVisionFrame> {
    const qs = new URLSearchParams({ source: String(source || 'rgb_front') });
    return fetchJson<LatestVisionFrame>(
      `/api/vision/latest?${qs.toString()}`,
      { method: 'GET', cache: 'no-store', signal },
      4000
    );
  },

  getVisionYoloBoxes(
    source: CameraSource | string = 'rgb_front',
    signal?: AbortSignal
  ): Promise<VisionYoloBoxesResponse> {
    const qs = new URLSearchParams({ source: String(source || 'rgb_front') });
    return fetchJson<VisionYoloBoxesResponse>(
      `/api/vision/yolo_boxes?${qs.toString()}`,
      { method: 'GET', cache: 'no-store', signal },
      4500
    );
  },

  locateObject(payload: {
    object_name: string;
    prompt_en?: string;
    conf_thresh?: number;
  }): Promise<{
    found: boolean;
    query?: string;
    label?: string;
    canonical_label?: string;
    confidence?: number;
    distance_m?: number | null;
    bearing_deg?: number;
    direction_cn?: string;
    camera_source?: string;
    bbox_xyxy?: [number, number, number, number] | number[] | null;
    summary_cn?: string;
    reason?: string;
  }> {
    return fetchJson(
      '/api/vision/locate',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      12000
    );
  },

  sendCommand(payload: CommandRequest): Promise<CommandResponse> {
    return fetchJson<CommandResponse>('/api/command', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  getDialogue(sinceSeq = 0, dateStr = ''): Promise<DialogueResponse> {
    const qs = new URLSearchParams({ since_seq: String(sinceSeq) });
    if (dateStr) qs.set('date', dateStr);
    return fetchJson<DialogueResponse>(
      `/api/dialogue?${qs.toString()}`,
      { method: 'GET', cache: 'no-store' },
      6000
    );
  },

  getDialogueDates(): Promise<DialogueDatesResponse> {
    return fetchJson<DialogueDatesResponse>(
      '/api/dialogue/dates',
      { method: 'GET', cache: 'no-store' },
      6000
    );
  },

  clearDialogue(dateStr = '', deleteAll = false): Promise<{ cleared: boolean; latest_seq: number }> {
    const qs = new URLSearchParams();
    if (dateStr) qs.set('date', dateStr);
    if (deleteAll) qs.set('all', 'true');
    const q = qs.toString();
    return fetchJson<{ cleared: boolean; latest_seq: number }>(
      `/api/dialogue${q ? `?${q}` : ''}`,
      { method: 'DELETE' },
      6000
    );
  },

  streamTts(
    text: string,
    opts: {
      stream?: boolean;
      speakOnRobot?: boolean;
      onChunk: (ev: TtsStreamChunkEvent) => void;
      signal?: AbortSignal;
    }
  ): Promise<void> {
    const bodyPayload: Record<string, unknown> = { text, stream: opts.stream ?? true };
    if (opts.speakOnRobot !== undefined) {
      bodyPayload.speak_on_robot = opts.speakOnRobot;
    }
    return consumeNdjsonStream<TtsStreamChunkEvent>(
      '/api/tts/stream',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(bodyPayload),
        signal: opts.signal,
      },
      opts.onChunk,
      90000
    );
  },

  streamInteract(
    payload: {
      query_text: string;
      attach_recent_frames?: boolean;
      image_b64?: string;
      enable_tts?: boolean;
      session_id?: string;
      enable_agent_loop?: boolean;
    },
    opts: {
      onTextDelta?: (ev: InteractStreamEvent) => void;
      onAudioChunk?: (ev: InteractStreamEvent) => void;
      onAudioReset?: (ev: InteractStreamEvent) => void;
      onActionCue?: (ev: InteractStreamEvent) => void;
      onAgentPlan?: (ev: InteractStreamEvent) => void;
      onAgentStep?: (ev: InteractStreamEvent) => void;
      onMcpToolCall?: (ev: InteractStreamEvent) => void;
      onVisionHit?: (ev: InteractStreamEvent) => void;
      onMcpToolResult?: (ev: InteractStreamEvent) => void;
      onPolicyGate?: (ev: InteractStreamEvent) => void;
      onAgentEvent?: (ev: InteractStreamEvent) => void;
      onFinal?: (ev: InteractStreamEvent) => void;
      signal?: AbortSignal;
    }
  ): Promise<void> {
    return consumeNdjsonStream<InteractStreamEvent>(
      '/api/interact/stream',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: opts.signal,
      },
      (ev) => {
        if (ev.type === 'text_delta') opts.onTextDelta?.(ev);
        else if (ev.type === 'audio_chunk') opts.onAudioChunk?.(ev);
        else if (ev.type === 'audio_reset') opts.onAudioReset?.(ev);
        else if (ev.type === 'action_cue') opts.onActionCue?.(ev);
        else if (ev.type === 'agent_plan') {
          opts.onAgentPlan?.(ev);
          opts.onAgentEvent?.(ev);
        } else if (ev.type === 'agent_step') {
          opts.onAgentStep?.(ev);
          opts.onAgentEvent?.(ev);
        } else if (ev.type === 'mcp_tool_call') {
          opts.onMcpToolCall?.(ev);
          opts.onAgentEvent?.(ev);
        } else if (ev.type === 'vision_hit') {
          opts.onVisionHit?.(ev);
          opts.onAgentEvent?.(ev);
        } else if (ev.type === 'mcp_tool_result') {
          opts.onMcpToolResult?.(ev);
          opts.onAgentEvent?.(ev);
        } else if (ev.type === 'policy_gate') {
          opts.onPolicyGate?.(ev);
          opts.onAgentEvent?.(ev);
        } else if (ev.type === 'final') opts.onFinal?.(ev);
      },
      90000
    );
  },

  getTtsConfig(): Promise<TtsVoiceConfig> {
    return fetchJson<TtsVoiceConfig>(
      '/api/tts/config',
      { method: 'GET', cache: 'no-store' },
      6000
    );
  },

  updateTtsConfig(payload: TtsVoiceConfigUpdate): Promise<TtsVoiceConfig> {
    return fetchJson<TtsVoiceConfig>(
      '/api/tts/config',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      10000
    );
  },

  interactAudio(params: {
    audio: Blob;
    fileName?: string;
    attachRecentFrames?: boolean;
    imageB64?: string;
    enableTts?: boolean;
  }): Promise<InteractResponse> {
    const form = new FormData();
    form.append('audio', params.audio, params.fileName || 'recording.wav');
    form.append('attach_recent_frames', params.attachRecentFrames ? 'true' : 'false');
    form.append('enable_tts', params.enableTts === false ? 'false' : 'true');
    if (params.imageB64) {
      form.append('image_b64', params.imageB64);
    }
    return fetchJson<InteractResponse>(
      '/api/audio/interact',
      {
        method: 'POST',
        body: form,
      },
      90000
    );
  },

  pushVisionFrame(payload: {
    image_b64: string;
    is_hd?: boolean;
    trigger_boost?: boolean;
    reason?: string;
  }): Promise<VisionFrameResponse> {
    return fetchJson<VisionFrameResponse>(
      '/api/vision/frame',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      6000
    );
  },

  switchBrain(backend: BrainBackend, profile?: BrainProfile): Promise<BrainSwitchResponse> {
    return fetchJson<BrainSwitchResponse>('/api/brain/switch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ backend, ...(profile ? { profile } : {}) }),
    });
  },

  getCloudLlmConfig(): Promise<CloudLlmConfig> {
    return fetchJson<CloudLlmConfig>('/api/brain/cloud_llm', { method: 'GET', cache: 'no-store' }, 5000);
  },

  updateCloudLlmConfig(payload: {
    provider?: string;
    base_url?: string;
    api_key?: string;
    clear_api_key?: boolean;
    model_id?: string;
    supports_vision?: boolean;
    temperature?: number;
    max_tokens?: number;
    timeout_s?: number;
  }): Promise<CloudLlmConfig> {
    return fetchJson<CloudLlmConfig>(
      '/api/brain/cloud_llm',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      6000
    );
  },

  testCloudLlmConfig(payload?: {
    base_url?: string;
    api_key?: string;
    model_id?: string;
  }): Promise<CloudLlmTestResponse> {
    return fetchJson<CloudLlmTestResponse>(
      '/api/brain/cloud_llm/test',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload || {}),
      },
      20000
    );
  },

  getVisionConfig(): Promise<VisionConfigResponse> {
    return fetchJson<VisionConfigResponse>('/api/vision/config', { method: 'GET', cache: 'no-store' }, 5000);
  },

  updateVisionConfig(multiview_mode: 'all_3' | 'front_only'): Promise<VisionConfigResponse> {
    return fetchJson<VisionConfigResponse>('/api/vision/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ multiview_mode }),
    });
  },

  getActionPresets(): Promise<ActionPresetsResponse> {
    return fetchJson<ActionPresetsResponse>('/api/actions/presets', { method: 'GET', cache: 'no-store' }, 5000);
  },

  reloadRag(): Promise<{ success: boolean; chunk_count?: number; message: string }> {
    return fetchJson('/api/rag/reload', { method: 'POST' }, 10000);
  },

  getWebSearchConfig(): Promise<WebSearchConfig> {
    return fetchJson<WebSearchConfig>(
      '/api/web_search/config',
      { method: 'GET', cache: 'no-store' },
      5000
    );
  },

  updateWebSearchConfig(payload: {
    enabled?: boolean;
    default_city?: string;
  }): Promise<WebSearchConfig> {
    return fetchJson<WebSearchConfig>(
      '/api/web_search/config',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      6000
    );
  },

  getBuiltinVoice(): Promise<BuiltinVoiceStatus> {
    return fetchJson<BuiltinVoiceStatus>(
      '/api/builtin_voice',
      { method: 'GET', cache: 'no-store' },
      6000
    );
  },

  setBuiltinVoice(enabled: boolean, force = false): Promise<BuiltinVoiceStatus> {
    return fetchJson<BuiltinVoiceStatus>(
      '/api/builtin_voice',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled, force }),
      },
      35000
    );
  },

  calibratePoi(payload: {
    poi_id: string;
    x_offset: number;
    y_offset: number;
  }): Promise<{ success: boolean; message: string }> {
    return fetchJson('/api/poi/calibrate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  async getPointCloudBinary(
    params: { mode?: 'live' | 'map'; epoch?: number; offset?: number; maxPoints?: number },
    signal?: AbortSignal
  ): Promise<DecodedCloudFrame> {
    const qs = new URLSearchParams({
      mode: params.mode ?? 'map',
      epoch: String(params.epoch ?? -1),
      offset: String(params.offset ?? 0),
      max_points: String(params.maxPoints ?? 250000),
    });
    const res = await fetch(`/api/slam/pointcloud.bin?${qs.toString()}`, {
      method: 'GET',
      cache: 'no-store',
      signal,
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} fetching pointcloud`);
    }
    const buf = await res.arrayBuffer();
    return decodeCloudBinaryFrame(buf);
  },

  clearPointCloud(): Promise<{ success: boolean; epoch: number; message: string }> {
    return fetchJson('/api/slam/pointcloud/clear', { method: 'POST' }, 6000);
  },

  setSlamAccumulate(enabled: boolean): Promise<{ success: boolean; accumulate_enabled: boolean; message: string }> {
    return fetchJson('/api/slam/accumulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled }),
    });
  },

  getRecordedBags(): Promise<{ bags: RecordedBagItem[]; playback: BagPlaybackStatus }> {
    return fetchJson('/api/mapping/bags', { method: 'GET', cache: 'no-store' }, 8000);
  },

  startBagPlayback(payload: {
    bag_name: string;
    rate?: number;
    loop?: boolean;
    clear_cloud?: boolean;
  }): Promise<BagPlaybackStatus> {
    return fetchJson<BagPlaybackStatus>(
      '/api/mapping/bag/play/start',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      10000
    );
  },

  toggleBagPlaybackPause(): Promise<BagPlaybackStatus> {
    return fetchJson<BagPlaybackStatus>('/api/mapping/bag/play/pause', { method: 'POST' }, 6000);
  },

  seekBagPlayback(payload: { position_s?: number; rate?: number }): Promise<BagPlaybackStatus> {
    return fetchJson<BagPlaybackStatus>(
      '/api/mapping/bag/play/seek',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      6000
    );
  },

  stopBagPlayback(): Promise<BagPlaybackStatus> {
    return fetchJson<BagPlaybackStatus>('/api/mapping/bag/play/stop', { method: 'POST' }, 8000);
  },

  getKbSources(): Promise<{ files: KbSourceItem[]; total_chunks: number }> {
    return fetchJson('/api/kb/sources', { method: 'GET', cache: 'no-store' }, 6000);
  },

  deleteKbSource(filename: string): Promise<{
    success: boolean;
    deleted: string;
    total_chunks: number;
    files: KbSourceItem[];
    message: string;
  }> {
    return fetchJson(`/api/kb/sources/${encodeURIComponent(filename)}`, { method: 'DELETE' }, 10000);
  },

  extractKbFile(file: File): Promise<{
    success: boolean;
    filename: string;
    source_name: string;
    text: string;
    char_count: number;
  }> {
    const fd = new FormData();
    fd.append('file', file);
    return fetchJson('/api/kb/extract_file', { method: 'POST', body: fd }, 25000);
  },

  aiParseKbMaterial(raw_text: string): Promise<KbBindingDraft> {
    return fetchJson<KbBindingDraft>(
      '/api/kb/ai_parse',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ raw_text }),
      },
      50000
    );
  },

  applyKbBinding(payload: {
    bindings: KbBindingDraft;
    source_name: string;
  }): Promise<{
    success: boolean;
    rooms_updated: number;
    devices_updated: number;
    raw_file: string;
    total_chunks: number;
    files: KbSourceItem[];
    message: string;
  }> {
    return fetchJson(
      '/api/kb/apply_binding',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      15000
    );
  },

  getSlamGrid(signal?: AbortSignal): Promise<SlamGridMeta> {
    return fetchJson<SlamGridMeta>('/api/slam/grid', { method: 'GET', cache: 'no-store', signal }, 6000);
  },

  getSlamMonitor(signal?: AbortSignal): Promise<SlamMonitorSnapshot> {
    return fetchJson<SlamMonitorSnapshot>('/api/slam/monitor', { method: 'GET', cache: 'no-store', signal }, 6000);
  },

  sendNavGoal(payload: { x: number; y: number; yaw?: number; label?: string }): Promise<CommandResponse> {
    return fetchJson<CommandResponse>('/api/nav/goal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  sendWaypoints(waypoints: Array<Omit<WaypointItem, 'id'>>, action: 'start' | 'stop' = 'start'): Promise<CommandResponse> {
    return fetchJson<CommandResponse>('/api/nav/waypoints', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, waypoints }),
    });
  },

  cancelNav(): Promise<CommandResponse> {
    return fetchJson<CommandResponse>('/api/nav/cancel', { method: 'POST' });
  },

  sendTeleopVel(payload: { vx: number; vy?: number; wz: number; timeout_s?: number }): Promise<CommandResponse> {
    return fetchJson<CommandResponse>(
      '/api/teleop/vel',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      4000
    );
  },

  stopTeleop(): Promise<CommandResponse> {
    return fetchJson<CommandResponse>('/api/teleop/stop', { method: 'POST' }, 4000);
  },

  getBagTopics(): Promise<BagTopicsResponse> {
    return fetchJson<BagTopicsResponse>('/api/mapping/bag/topics', { method: 'GET', cache: 'no-store' }, 6000);
  },

  controlBag(
    action: 'start' | 'stop' | 'status',
    prefix = 'floor18_mapping',
    opts?: { mode?: 'all' | 'custom'; topics?: string[]; include_cameras?: boolean }
  ): Promise<BagRecordStatus> {
    return fetchJson<BagRecordStatus>('/api/mapping/bag', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, prefix, ...(opts ?? {}) }),
    });
  },

  getSlamEngines(): Promise<SlamEngineStatus> {
    return fetchJson<SlamEngineStatus>('/api/mapping/engines', { method: 'GET', cache: 'no-store' }, 5000);
  },

  selectSlamEngine(engine: SlamEngineId, start_now = false): Promise<{
    success: boolean;
    slam_engine: SlamEngineStatus;
    message: string;
  }> {
    return fetchJson('/api/mapping/engine', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ engine, start_now }),
    });
  },

  stopSlamEngine(): Promise<{
    success: boolean;
    active?: boolean;
    slam_engine?: SlamEngineStatus;
    message?: string;
  }> {
    return fetchJson('/api/slam/engines/stop', { method: 'POST' }, 10000);
  },

  getSlamCloudConfig(): Promise<SlamCloudConfig> {
    return fetchJson<SlamCloudConfig>('/api/slam/cloud_config', { method: 'GET', cache: 'no-store' }, 5000);
  },

  updateSlamCloudConfig(payload: {
    dynamic_filter?: boolean;
    min_static_hits?: number;
    level_single_floor_z?: boolean;
  }): Promise<{ success: boolean; cloud_config: SlamCloudConfig }> {
    return fetchJson(
      '/api/slam/cloud_config',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      6000
    );
  },

  controlLocalization(
    action: 'start' | 'stop' | 'status',
    map_name?: string,
    slam_engine: 'official' | 'fast_lio' = 'fast_lio'
  ): Promise<{
    success: boolean;
    active: boolean;
    active_map_name?: string;
    slam_engine?: SlamEngineStatus;
    relocalization?: Record<string, unknown>;
    message?: string;
  }> {
    return fetchJson(
      '/api/slam/localization',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action, slam_engine, ...(map_name ? { map_name } : {}) }),
      },
      12000
    );
  },

  startMapping(payload: {
    slam_engine?: SlamEngineId;
    record_bag: boolean;
    bag_mode?: 'all' | 'custom';
    topics?: string[];
    include_cameras?: boolean;
    prefix?: string;
    enable_open_vocab?: boolean;
    open_vocab_prompts?: string | string[];
    open_vocab_interval_s?: number;
  }): Promise<{
    success: boolean;
    message: string;
    active: boolean;
    slam_engine?: SlamEngineStatus;
    open_vocab?: OpenVocabConfig;
    bag?: BagRecordStatus;
  }> {
    return fetchJson('/api/mapping/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  configureOpenVocab(payload: {
    enabled?: boolean;
    prompts?: string | string[];
    interval_s?: number;
    conf_thresh?: number;
    scan_now?: boolean;
  }): Promise<{
    success: boolean;
    open_vocab: OpenVocabConfig;
    discovered_objects: DiscoveredObjectItem[];
    scan_result?: Record<string, unknown> | null;
    message: string;
  }> {
    return fetchJson('/api/mapping/open_vocab', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  getDiscoveredObjects(): Promise<{
    open_vocab: OpenVocabConfig;
    objects: DiscoveredObjectItem[];
  }> {
    return fetchJson('/api/mapping/discovered_objects', { method: 'GET', cache: 'no-store' }, 6000);
  },

  deleteDiscoveredObject(objId: string): Promise<{
    success: boolean;
    deleted: string;
    objects: DiscoveredObjectItem[];
    message: string;
  }> {
    return fetchJson(`/api/mapping/discovered_objects/${encodeURIComponent(objId)}`, { method: 'DELETE' });
  },

  clearDiscoveredObjects(): Promise<{
    success: boolean;
    cleared: number;
    objects: DiscoveredObjectItem[];
    message: string;
  }> {
    return fetchJson('/api/mapping/discovered_objects/clear', { method: 'POST' });
  },

  promoteDiscoveredObject(
    objId: string,
    payload: { name?: string; room_id?: string; poi_id?: string; standoff_distance_m?: number }
  ): Promise<{
    success: boolean;
    poi_id: string;
    promoted_from: string;
    objects: DiscoveredObjectItem[];
    message: string;
  }> {
    return fetchJson(`/api/mapping/discovered_objects/${encodeURIComponent(objId)}/promote_poi`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  stopMapping(): Promise<{ success: boolean; message: string; active: boolean }> {
    return fetchJson('/api/mapping/stop', { method: 'POST' });
  },

  saveMap(map_name: string, set_as_default = false): Promise<{ success: boolean; map_name: string; active_map_name?: string; message: string }> {
    return fetchJson('/api/mapping/save_map', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ map_name, set_as_default }),
    });
  },

  getSavedMaps(): Promise<SavedMapsResponse> {
    return fetchJson<SavedMapsResponse>('/api/mapping/maps', { method: 'GET', cache: 'no-store' }, 6000);
  },

  activateMap(map_name: string): Promise<{ success: boolean; map_name: string; message: string }> {
    return fetchJson('/api/mapping/maps/activate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ map_name }),
    });
  },

  deactivateMap(): Promise<{ success: boolean; active_map_name: string; message: string }> {
    return fetchJson('/api/mapping/maps/deactivate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
  },

  importExternalMapArchive(
    file: File,
    opts?: {
      map_name?: string;
      humanoid_regrid?: boolean;
      z_offset_m?: number;
      resolution?: number;
    }
  ): Promise<{
    success: boolean;
    map_name: string;
    name: string;
    has_cloud: boolean;
    point_count: number;
    width: number;
    height: number;
    resolution: number;
    reprojected_2d?: boolean;
    message: string;
  }> {
    const fd = new FormData();
    fd.append('file', file);
    if (opts?.map_name) fd.append('map_name', opts.map_name);
    if (typeof opts?.humanoid_regrid === 'boolean') {
      fd.append('humanoid_regrid', opts.humanoid_regrid ? 'true' : 'false');
    }
    if (typeof opts?.z_offset_m === 'number') fd.append('z_offset_m', String(opts.z_offset_m));
    if (typeof opts?.resolution === 'number') fd.append('resolution', String(opts.resolution));
    return fetchJson('/api/mapping/maps/import_archive', { method: 'POST', body: fd }, 60000);
  },

  relocalize(payload: { mode: 'global' | 'pose'; x?: number; y?: number; yaw?: number }): Promise<{
    success: boolean;
    message: string;
  }> {
    return fetchJson('/api/mapping/relocalize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  getCustomRoutes(): Promise<CustomRoutesResponse> {
    return fetchJson<CustomRoutesResponse>('/api/routes', { method: 'GET', cache: 'no-store' }, 6000);
  },

  saveCustomRoute(payload: {
    route_id?: string;
    name: string;
    room_ids?: string[];
    stops?: RouteStopSpec[];
    return_to_standby?: boolean;
    description?: string;
  }): Promise<{ success: boolean; route: CustomRouteItem; custom_routes: CustomRouteItem[]; message: string }> {
    return fetchJson('/api/routes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  previewRoutePath(routeId: string): Promise<RoutePreviewResponse> {
    return fetchJson<RoutePreviewResponse>(
      `/api/routes/${encodeURIComponent(routeId)}/preview_path`,
      { method: 'GET', cache: 'no-store' },
      8000
    );
  },

  previewDraftRoutePath(payload: {
    route_id?: string;
    stops?: RouteStopSpec[];
    room_ids?: string[];
    return_to_standby?: boolean;
  }): Promise<RoutePreviewResponse> {
    return fetchJson<RoutePreviewResponse>(
      '/api/routes/preview_path',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      8000
    );
  },

  deleteCustomRoute(routeId: string): Promise<{ success: boolean; custom_routes: CustomRouteItem[]; message: string }> {
    return fetchJson(`/api/routes/${encodeURIComponent(routeId)}`, { method: 'DELETE' });
  },

  getScenes(): Promise<ScenesListResponse> {
    return fetchJson<ScenesListResponse>('/api/scenes', { method: 'GET', cache: 'no-store' }, 6000);
  },

  createScene(payload: {
    scene_id: string;
    floor_name: string;
    description?: string;
    map_source?: 'svg_18f' | 'slam_grid';
    clone_from?: string;
    activate?: boolean;
  }): Promise<{ success: boolean; scene_id: string; message: string; scenes: ScenesListResponse }> {
    return fetchJson('/api/scenes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  activateScene(scene_id: string): Promise<{ success: boolean; message: string; scenes: ScenesListResponse; status?: RobotStatus }> {
    return fetchJson('/api/scenes/activate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scene_id }),
    });
  },

  deleteScene(sceneId: string): Promise<{ success: boolean; message: string; scenes: ScenesListResponse }> {
    return fetchJson(`/api/scenes/${encodeURIComponent(sceneId)}`, { method: 'DELETE' });
  },

  exportSceneUrl(sceneId: string): string {
    return `/api/scenes/${encodeURIComponent(sceneId)}/export`;
  },

  importSceneBundle(file: File, sceneId = '', activate = true): Promise<{ success: boolean; scene_id: string; message: string; scenes: ScenesListResponse }> {
    const fd = new FormData();
    fd.append('bundle', file);
    if (sceneId) fd.append('scene_id', sceneId);
    fd.append('activate', activate ? 'true' : 'false');
    return fetchJson('/api/scenes/import', { method: 'POST', body: fd }, 20000);
  },

  upsertSceneRoom(payload: {
    room_id: string;
    name: string;
    zone?: string;
    summary?: string;
    polygon?: Array<[number, number]>;
    door_waypoint?: { x: number; y: number; yaw?: number };
    entry_anchor?: { x: number; y: number; yaw?: number };
    door_check_required?: boolean;
  }): Promise<{ success: boolean; room_id: string; message: string }> {
    return fetchJson('/api/scene/rooms', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  deleteSceneRoom(roomId: string): Promise<{ success: boolean; message: string }> {
    return fetchJson(`/api/scene/rooms/${encodeURIComponent(roomId)}`, { method: 'DELETE' });
  },

  getSystemPrompt(): Promise<SystemPromptConfig> {
    return fetchJson('/api/prompt/config');
  },

  saveSystemPrompt(sections: SystemPromptConfig['sections']): Promise<SystemPromptConfig> {
    return fetchJson('/api/prompt/config', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sections }),
    });
  },

  resetSystemPrompt(): Promise<SystemPromptConfig> {
    return fetchJson('/api/prompt/reset', { method: 'POST' });
  },

  upsertScenePoi(payload: {
    poi_id: string;
    name: string;
    room_id: string;
    pose: { x: number; y: number; yaw?: number };
    standoff_distance_m?: number;
    footprint_bounds?: FootprintBounds;
    footprint_polygon?: Array<[number, number]>;
    arrival_tolerance_m?: number;
    movable?: boolean;
    aliases?: string[];
    visual_desc?: string;
    gesture_cue?: string;
    expression_cue?: string;
  }): Promise<{ success: boolean; poi_id: string; message: string }> {
    return fetchJson('/api/scene/pois', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  deleteScenePoi(poiId: string): Promise<{ success: boolean; message: string }> {
    return fetchJson(`/api/scene/pois/${encodeURIComponent(poiId)}`, { method: 'DELETE' });
  },

  uploadPoiPhoto(
    poiId: string,
    payload: File | { capture_live?: boolean; image_b64?: string; auto_describe?: boolean }
  ): Promise<{
    success: boolean;
    poi_id: string;
    filename: string;
    url: string;
    embedding_ok: boolean;
    encoder: string;
    visual_desc?: string;
    suggested_aliases?: string[];
    reference_images: string[];
    aliases?: string[];
  }> {
    const endpoint = `/api/scene/pois/${encodeURIComponent(poiId)}/photos`;
    if (payload instanceof File) {
      const form = new FormData();
      form.append('file', payload);
      form.append('auto_describe', 'true');
      return fetchJson(endpoint, { method: 'POST', body: form }, 15000);
    }
    return fetchJson(
      endpoint,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      15000
    );
  },

  deletePoiPhoto(
    poiId: string,
    filename: string
  ): Promise<{ success: boolean; poi_id: string; deleted: string; reference_images: string[] }> {
    return fetchJson(
      `/api/scene/pois/${encodeURIComponent(poiId)}/photos/${encodeURIComponent(filename)}`,
      { method: 'DELETE' }
    );
  },

  poiPhotoUrl(poiId: string, filename: string): string {
    return `/api/scene/pois/${encodeURIComponent(poiId)}/photos/${encodeURIComponent(filename)}`;
  },

  setSceneAnchor(payload: {
    target_id: string;
    use_live?: boolean;
    x?: number;
    y?: number;
    yaw?: number;
  }): Promise<PoiCaptureResponse> {
    return fetchJson<PoiCaptureResponse>('/api/scene/anchor', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  getPoiCaptureTargets(): Promise<{ targets: PoiCaptureTarget[] }> {
    return fetchJson<{ targets: PoiCaptureTarget[] }>(
      '/api/mapping/poi/targets',
      { method: 'GET', cache: 'no-store' },
      6000
    );
  },

  capturePoi(payload: { poi_id: string; dry_run?: boolean }): Promise<PoiCaptureResponse> {
    return fetchJson<PoiCaptureResponse>('/api/mapping/poi/capture', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  updateMapCalibration(payload: Partial<WorldToMapCalibration>): Promise<{
    success: boolean;
    world_to_map: WorldToMapCalibration;
    message: string;
  }> {
    return fetchJson('/api/map/calibration', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  calibrateMapTwoPoint(payload: {
    slam_p1: { x: number; y: number };
    svg_p1: { x: number; y: number };
    slam_p2?: { x: number; y: number };
    svg_p2?: { x: number; y: number };
    scale?: number;
    rotation_deg?: number;
  }): Promise<{
    success: boolean;
    world_to_map: WorldToMapCalibration;
    message: string;
  }> {
    return fetchJson('/api/map/calibrate/two_point', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  getSpeakerVolume(): Promise<{ volume: number; muted: boolean }> {
    return fetchJson('/api/audio/volume', { method: 'GET', cache: 'no-store' }, 4000);
  },

  setSpeakerVolume(volume: number): Promise<{
    success: boolean;
    volume: number;
    muted: boolean;
    message: string;
    status?: RobotStatus;
  }> {
    return fetchJson(
      '/api/audio/volume',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ volume: Math.round(volume) }),
      },
      6000
    );
  },

  setMotionRangeLimit(unbounded: boolean): Promise<{
    success: boolean;
    unbounded_motion: boolean;
    motion_max_dx_m: number;
    message: string;
    status?: RobotStatus;
  }> {
    return fetchJson(
      '/api/motion/range_limit',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ unbounded }),
      },
      6000
    );
  },

  getAudioFluency(): Promise<AudioFluencyConfig> {
    return fetchJson<AudioFluencyConfig>('/api/audio/fluency', { method: 'GET', cache: 'no-store' }, 5000);
  },

  updateAudioFluency(patch: {
    allow_barge_in?: boolean;
    barge_in_min_rms?: number;
    auto_speaking_gestures?: boolean;
    tts_engine_mode?: TtsEngineMode;
    unbounded_motion?: boolean;
    wake_word_required?: boolean;
    wake_word?: string;
  }): Promise<AudioFluencyConfig> {
    return fetchJson<AudioFluencyConfig>(
      '/api/audio/fluency',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      },
      6000
    );
  },

  updateVoiceWakeConfig(payload: {
    wake_word_required?: boolean;
    wake_word?: string;
  }): Promise<{
    success: boolean;
    wake_word_required: boolean;
    wake_word: string;
    message: string;
    status?: RobotStatus;
  }> {
    return fetchJson(
      '/api/voice/wake_config',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      6000
    );
  },

  saveMapFloorPlanCalibration(
    mapName: string,
    payload: Record<string, unknown>
  ): Promise<{
    success: boolean;
    map_name?: string;
    world_to_map: WorldToMapCalibration;
    floor_plan_calibration?: WorldToMapCalibration;
    message: string;
  }> {
    return fetchJson(
      `/api/maps/${encodeURIComponent(mapName)}/floor_plan_calibration`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      8000
    );
  },

  autoAlignFloorPlan(
    mapName: string,
    payload?: { initial_calibration?: Partial<WorldToMapCalibration>; save?: boolean }
  ): Promise<{
    success: boolean;
    map_name: string;
    world_to_map: WorldToMapCalibration;
    floor_plan_calibration: WorldToMapCalibration;
    inlier_ratio: number;
    mean_err_m: number;
    message: string;
  }> {
    return fetchJson(
      `/api/maps/${encodeURIComponent(mapName)}/auto_align_floorplan`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload || {}),
      },
      25000
    );
  },

  setTaskMode(mode: TaskMode): Promise<{
    success: boolean;
    task_mode: TaskMode;
    message: string;
    status?: RobotStatus;
  }> {
    return fetchJson(
      '/api/task/mode',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode }),
      },
      5000
    );
  },

  getMapDetail(mapName: string): Promise<SavedMapItem> {
    return fetchJson<SavedMapItem>(
      `/api/maps/${encodeURIComponent(mapName)}`,
      { method: 'GET', cache: 'no-store' },
      6000
    );
  },

  async getMapCloudBinary(mapName: string, signal?: AbortSignal): Promise<DecodedCloudFrame> {
    const res = await fetch(`/api/maps/${encodeURIComponent(mapName)}/cloud.bin`, {
      method: 'GET',
      cache: 'no-store',
      signal,
    });
    if (!res.ok) throw new Error(`HTTP ${res.status} loading map cloud`);
    return decodeCloudBinaryFrame(await res.arrayBuffer());
  },

  async getMapEditGrid(mapName: string, signal?: AbortSignal): Promise<MapEditGridData> {
    const res = await fetch(`/api/maps/${encodeURIComponent(mapName)}/edit/grid`, {
      method: 'GET',
      cache: 'no-store',
      signal,
    });
    if (!res.ok) {
      const txt = await res.text().catch(() => '');
      throw new Error(txt || `HTTP ${res.status} loading edit grid`);
    }
    const width = Number(res.headers.get('X-Grid-Width') || '0');
    const height = Number(res.headers.get('X-Grid-Height') || '0');
    const resolution = Number(res.headers.get('X-Grid-Resolution') || '0.15');
    const oriRaw = (res.headers.get('X-Grid-Origin') || '0,0,0').split(',').map(Number);
    const origin: [number, number, number] = [oriRaw[0] || 0, oriRaw[1] || 0, oriRaw[2] || 0];
    const cells = new Uint8Array(await res.arrayBuffer());
    return { cells, width, height, resolution, origin };
  },

  async saveEditedMap(
    sourceName: string,
    newName: string,
    cells: Uint8Array,
    overwrite = false
  ): Promise<{ success: boolean; name: string; message: string; changed: { free: number; occupied: number; unknown: number } }> {
    const qs = new URLSearchParams({
      new_name: overwrite && !newName.trim() ? sourceName : newName,
      ...(overwrite ? { overwrite: 'true' } : {}),
    });
    const bodyBuf = new Uint8Array(cells.byteLength);
    bodyBuf.set(cells);
    const res = await fetch(`/api/maps/${encodeURIComponent(sourceName)}/edit/save?${qs.toString()}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-New-Map-Name': overwrite && !newName.trim() ? sourceName : newName,
        ...(overwrite ? { 'X-Overwrite-Map': 'true' } : {}),
      },
      body: bodyBuf,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(String((data as Record<string, unknown>).detail || `HTTP ${res.status} saving edited map`));
    }
    return data;
  },

  regridMap(
    sourceName: string,
    payload: {
      new_name: string;
      res: number;
      obs_min: number;
      obs_max: number;
      ground_tol?: number;
      inflate_m?: number;
      min_points?: number;
    }
  ): Promise<{ success: boolean; name: string; message: string; map?: SavedMapItem }> {
    return fetchJson(
      `/api/maps/${encodeURIComponent(sourceName)}/regrid`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      25000
    );
  },

  deleteSavedMap(mapName: string): Promise<{ success: boolean; deleted: string; message: string }> {
    return fetchJson(`/api/maps/${encodeURIComponent(mapName)}`, { method: 'DELETE' }, 8000);
  },

  getAsrDebugRecent(limit = 20): Promise<AsrDebugResponse> {
    return fetchJson<AsrDebugResponse>(`/api/asr/debug/recent?limit=${limit}`, { method: 'GET', cache: 'no-store' }, 5000);
  },

  startBagRefine(payload: { bag_name: string; output_name?: string }): Promise<{
    ok: boolean;
    job_id: string;
    status: 'running';
    bag_name: string;
    output_name: string;
  }> {
    return fetchJson(
      '/api/mapping/bag/refine',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      12000
    );
  },

  getBagRefineStatus(jobId?: string): Promise<{ ok: boolean; job: BagRefineJob | null; jobs?: BagRefineJob[] }> {
    const qs = jobId ? `?job_id=${encodeURIComponent(jobId)}` : '';
    return fetchJson(`/api/mapping/bag/refine/status${qs}`, { method: 'GET', cache: 'no-store' }, 5000);
  },

  getGatewayInfo(): Promise<{
    ok: boolean;
    gateway_mode: string;
    robot_online: boolean;
    robot_url: string;
    robot_ip: string;
    offline_reason: string;
    cache_stats: Record<string, number>;
    refine_jobs: BagRefineJob[];
  }> {
    return fetchJson('/api/gateway/info', { method: 'GET', cache: 'no-store' }, 5000);
  },

  getOfficialMaps(): Promise<{
    maps: Array<{
      map_id: string;
      map_name: string;
      is_current?: boolean;
      has_pcd?: boolean;
      has_occupancy_png?: boolean;
    }>;
  }> {
    return fetchJson('/api/slam/official_maps', { method: 'GET', cache: 'no-store' }, 5000);
  },

  importOfficialMap(payload: { map_id: string; target_name?: string }): Promise<{
    success: boolean;
    name?: string;
    message?: string;
    point_count?: number;
  }> {
    return fetchJson(
      '/api/slam/official_maps/import',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      15000
    );
  },

  getAgentPolicy(): Promise<AgentPolicyState> {
    return fetchJson<AgentPolicyState>('/api/agent/policy', { method: 'GET', cache: 'no-store' }, 5000);
  },

  setAgentPolicy(payload: {
    autonomy_level?: AutonomyLevel;
    require_confirm_for_nav?: boolean;
    max_steps?: number;
  }): Promise<AgentPolicyState> {
    return fetchJson<AgentPolicyState>(
      '/api/agent/policy',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      6000
    );
  },

  cancelAgentTask(taskId?: string): Promise<{
    success: boolean;
    cancelled?: boolean;
    task_id?: string;
    message?: string;
    task?: AgentTaskState | null;
    status?: RobotStatus;
  }> {
    return fetchJson(
      '/api/agent/cancel',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(taskId ? { task_id: taskId } : {}),
      },
      6000
    );
  },

  getRecentAgentTasks(limit = 10): Promise<{
    tasks: AgentTaskState[];
    active_task?: AgentTaskState | null;
  }> {
    return fetchJson(
      `/api/agent/tasks?limit=${encodeURIComponent(String(limit))}`,
      { method: 'GET', cache: 'no-store' },
      6000
    );
  },

  getAgentTools(): Promise<{
    tools: AgentToolSpec[];
  }> {
    return fetchJson('/api/agent/tools', { method: 'GET', cache: 'no-store' }, 5000);
  },

  listSceneGraph3DNodes(params?: {
    room_id?: string;
    label?: string;
    limit?: number;
  }): Promise<{
    nodes: SceneNode3D[];
    total?: number;
  }> {
    const qs = new URLSearchParams();
    if (params?.room_id) qs.set('room_id', params.room_id);
    if (params?.label) qs.set('label', params.label);
    if (typeof params?.limit === 'number') qs.set('limit', String(params.limit));
    const q = qs.toString();
    return fetchJson(
      `/api/scene_graph_3d/nodes${q ? `?${q}` : ''}`,
      { method: 'GET', cache: 'no-store' },
      6000
    );
  },

  querySceneGraph3D(payload: {
    query: string;
    room_id?: string;
    top_k?: number;
    min_score?: number;
  }): Promise<{
    hits: SceneGraph3DQueryHit[];
    query?: string;
  }> {
    return fetchJson(
      '/api/scene_graph_3d/query',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      8000
    );
  },

  promoteSceneGraphNode(
    nodeId: string,
    payload?: {
      name?: string;
      room_id?: string;
      poi_id?: string;
      standoff_distance_m?: number;
    }
  ): Promise<{
    success: boolean;
    poi_id?: string;
    node?: SceneNode3D;
    message?: string;
  }> {
    return fetchJson(
      `/api/scene_graph_3d/nodes/${encodeURIComponent(nodeId)}/promote`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload ?? {}),
      },
      8000
    );
  },

  navigateToSceneGraphNode(nodeId: string): Promise<CommandResponse> {
    return fetchJson<CommandResponse>(
      `/api/scene_graph_3d/nodes/${encodeURIComponent(nodeId)}/navigate`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      },
      10000
    );
  },

  deleteSceneGraphNode(nodeId: string): Promise<{
    success: boolean;
    ok?: boolean;
    deleted?: string;
    message?: string;
  }> {
    return fetchJson(
      `/api/scene_graph_3d/nodes/${encodeURIComponent(nodeId)}`,
      { method: 'DELETE' },
      8000
    );
  },

  clearOpenVocabSceneNodes(roomId = ''): Promise<{
    success: boolean;
    ok?: boolean;
    cleared?: number;
    message?: string;
  }> {
    return fetchJson(
      '/api/scene_graph_3d/clear',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(roomId ? { room_id: roomId } : {}),
      },
      8000
    );
  },
};
