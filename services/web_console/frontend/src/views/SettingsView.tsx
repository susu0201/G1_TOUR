/**
 * System Settings View (系统设置):
 * Dedicated spacious settings page covering:
 * - Speaker Volume Control (0~100% slider + quick presets + mute) & TTS Voice
 * - 4090 Brain Profile, Built-in Cloud Voice, Web Search
 * - Robot Gesture & Expression Preset Library
 * - Multi-Scene Management & Import/Export
 * - Daily Dialogue History Archive.
 */

import { useEffect, useState } from 'react';
import {
  Brain,
  CalendarDays,
  ChevronDown,
  ChevronRight,
  FolderSync,
  Hand,
  Mic,
  RefreshCw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
  Zap,
} from 'lucide-react';
import type {
  ActionPresetsResponse,
  AsrDebugResponse,
  AudioFluencyConfig,
  BrainBackend,
  BrainProfile,
  BuiltinVoiceStatus,
  CloudLlmConfig,
  CloudLlmTestResponse,
  DialogueDateSummary,
  RobotStatus,
  SceneSummary,
  TtsEngineMode,
  TtsVoiceConfig,
  TtsVoiceConfigUpdate,
  WebSearchConfig,
} from '../types/console';
import { consoleApi } from '../services/api';
import { SystemPromptPanel } from '../components/SystemPromptPanel';

export type SettingsSection = 'audio' | 'brain' | 'prompt' | 'presets' | 'scenes' | 'history';

interface SettingsViewProps {
  initialSection?: SettingsSection;
  status: RobotStatus;
  speakerVolume: number;
  volumeBusy?: boolean;
  ttsConfig: TtsVoiceConfig | null;
  ttsConfigSaving: boolean;
  builtinVoice: BuiltinVoiceStatus | null;
  builtinVoiceBusy: boolean;
  webSearchConfig: WebSearchConfig | null;
  webSearchBusy: boolean;
  dialogueDates: DialogueDateSummary[];
  todayDate: string;
  selectedDialogueDate: string;
  onChangeVolume: (vol: number) => void;
  onToggleMute: () => void;
  onUpdateTtsConfig: (patch: TtsVoiceConfigUpdate) => void;
  onRefreshTtsConfig: () => void;
  onToggleBuiltinVoice: (enabled: boolean) => void;
  onRefreshBuiltinVoice: () => void;
  onUpdateWebSearch: (patch: { enabled?: boolean; default_city?: string }) => void;
  onSwitchBrain: (backend: BrainBackend, profile?: BrainProfile) => void;
  onSelectDialogueDate: (dateStr: string) => void;
  onDeleteDialogueDate: (dateStr: string) => void;
  onDeleteAllDialogues: () => void;
  onSceneChanged: () => void;
  onStatusUpdate?: (st: RobotStatus) => void;
  onNotify: (msg: string, level?: 'info' | 'success' | 'warn' | 'error') => void;
}

export function SettingsView({
  initialSection = 'audio',
  status,
  speakerVolume,
  volumeBusy = false,
  ttsConfig,
  ttsConfigSaving,
  builtinVoice,
  builtinVoiceBusy,
  webSearchConfig,
  webSearchBusy,
  dialogueDates,
  todayDate,
  selectedDialogueDate,
  onChangeVolume,
  onToggleMute,
  onUpdateTtsConfig,
  onRefreshTtsConfig,
  onToggleBuiltinVoice,
  onRefreshBuiltinVoice,
  onUpdateWebSearch,
  onSwitchBrain,
  onSelectDialogueDate,
  onDeleteDialogueDate,
  onDeleteAllDialogues,
  onSceneChanged,
  onStatusUpdate,
  onNotify,
}: SettingsViewProps) {
  const [section, setSection] = useState<SettingsSection>(initialSection);

  useEffect(() => {
    setSection(initialSection);
  }, [initialSection]);
  const [presets, setPresets] = useState<ActionPresetsResponse | null>(null);
  const [showExperimentalGestures, setShowExperimentalGestures] = useState(false);
  const [scenes, setScenes] = useState<SceneSummary[]>([]);
  const [newSceneId, setNewSceneId] = useState('');
  const [newSceneName, setNewSceneName] = useState('');
  const [busyKey, setBusyKey] = useState('');
  const [cityInput, setCityInput] = useState(webSearchConfig?.default_city || '珠海');
  const [fluency, setFluency] = useState<AudioFluencyConfig>({
    allow_barge_in: status.allow_barge_in !== false,
    barge_in_min_rms: typeof status.barge_in_min_rms === 'number' ? status.barge_in_min_rms : 340,
    auto_speaking_gestures: status.auto_speaking_gestures !== false,
    tts_engine_mode: (status.tts_engine_mode as TtsEngineMode) || 'cosyvoice_stream',
    unbounded_motion: Boolean(status.unbounded_motion),
    motion_max_dx_m: typeof status.motion_max_dx_m === 'number' ? status.motion_max_dx_m : 1.0,
    wake_word_required: Boolean(status.voice_session?.wake_word_required),
    wake_word: status.voice_session?.wake_word || '小宇',
  });
  const [fluencyBusy, setFluencyBusy] = useState(false);
  const [asrDebug, setAsrDebug] = useState<AsrDebugResponse | null>(null);
  const [asrDebugLoading, setAsrDebugLoading] = useState(false);
  const [cloudCfg, setCloudCfg] = useState<CloudLlmConfig | null>(null);
  const [cloudForm, setCloudForm] = useState({
    provider: 'deepseek',
    base_url: 'https://api.deepseek.com/v1',
    model_id: 'deepseek-chat',
    api_key: '',
    supports_vision: false,
    temperature: 0.45,
    max_tokens: 320,
    timeout_s: 45,
  });
  const [cloudBusy, setCloudBusy] = useState(false);
  const [cloudTestRes, setCloudTestRes] = useState<CloudLlmTestResponse | null>(null);

  const loadAsrDebug = () => {
    setAsrDebugLoading(true);
    consoleApi
      .getAsrDebugRecent(20)
      .then(setAsrDebug)
      .catch(() => {})
      .finally(() => setAsrDebugLoading(false));
  };

  useEffect(() => {
    if (section === 'audio') {
      consoleApi.getAudioFluency().then(setFluency).catch(() => {});
      loadAsrDebug();
    }
    if (section === 'brain') {
      consoleApi
        .getCloudLlmConfig()
        .then((cfg) => {
          setCloudCfg(cfg);
          setCloudForm((prev) => ({
            ...prev,
            provider: cfg.provider || 'deepseek',
            base_url: cfg.base_url || '',
            model_id: cfg.model_id || '',
            supports_vision: Boolean(cfg.supports_vision),
            temperature: typeof cfg.temperature === 'number' ? cfg.temperature : 0.45,
            max_tokens: typeof cfg.max_tokens === 'number' ? cfg.max_tokens : 320,
            timeout_s: typeof cfg.timeout_s === 'number' ? cfg.timeout_s : 45,
          }));
        })
        .catch(() => {});
    }
  }, [section]);

  useEffect(() => {
    setFluency((prev) => ({
      ...prev,
      allow_barge_in: status.allow_barge_in !== undefined ? Boolean(status.allow_barge_in) : prev.allow_barge_in,
      barge_in_min_rms: typeof status.barge_in_min_rms === 'number' ? status.barge_in_min_rms : prev.barge_in_min_rms,
      auto_speaking_gestures:
        status.auto_speaking_gestures !== undefined ? Boolean(status.auto_speaking_gestures) : prev.auto_speaking_gestures,
      tts_engine_mode:
        status.tts_engine_mode === 'cosyvoice_stream' ||
        status.tts_engine_mode === 'hybrid_fast' ||
        status.tts_engine_mode === 'onboard_tts'
          ? status.tts_engine_mode
          : prev.tts_engine_mode,
      unbounded_motion: status.unbounded_motion !== undefined ? Boolean(status.unbounded_motion) : prev.unbounded_motion,
      motion_max_dx_m: typeof status.motion_max_dx_m === 'number' ? status.motion_max_dx_m : prev.motion_max_dx_m,
      wake_word_required:
        status.voice_session?.wake_word_required !== undefined
          ? Boolean(status.voice_session.wake_word_required)
          : prev.wake_word_required,
      wake_word: status.voice_session?.wake_word || prev.wake_word,
    }));
  }, [
    status.allow_barge_in,
    status.barge_in_min_rms,
    status.auto_speaking_gestures,
    status.tts_engine_mode,
    status.unbounded_motion,
    status.motion_max_dx_m,
    status.voice_session?.wake_word_required,
    status.voice_session?.wake_word,
  ]);

  const handleUpdateFluency = async (patch: {
    allow_barge_in?: boolean;
    barge_in_min_rms?: number;
    auto_speaking_gestures?: boolean;
    tts_engine_mode?: TtsEngineMode;
    unbounded_motion?: boolean;
    wake_word_required?: boolean;
    wake_word?: string;
  }) => {
    setFluencyBusy(true);
    try {
      const res = await consoleApi.updateAudioFluency(patch);
      setFluency(res);
      if (res.status && onStatusUpdate) {
        onStatusUpdate(res.status);
      }
      onNotify(res.message || '已更新流畅交互策略', 'success');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '更新交互策略失败', 'error');
    } finally {
      setFluencyBusy(false);
    }
  };

  useEffect(() => {
    if (webSearchConfig?.default_city) setCityInput(webSearchConfig.default_city);
  }, [webSearchConfig?.default_city]);

  useEffect(() => {
    if (section === 'presets') {
      consoleApi.getActionPresets().then(setPresets).catch(() => {});
    } else if (section === 'scenes') {
      consoleApi.getScenes().then((r) => setScenes(r.scenes || [])).catch(() => {});
    }
  }, [section]);

  const handleTestPreset = async (kind: 'gesture' | 'expression', id: string, label: string) => {
    setBusyKey(`${kind}:${id}`);
    try {
      const res = await consoleApi.sendCommand({
        command: kind === 'gesture' ? 'play_gesture' : 'set_expression',
        poi_id: id,
      });
      onNotify(
        res.result.success ? `已触发${kind === 'gesture' ? '手势' : '表情'}：${label}` : res.result.message,
        res.result.success ? 'success' : 'warn'
      );
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '执行预设失败', 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleCreateScene = async () => {
    if (!newSceneId.trim() || !newSceneName.trim()) return;
    setBusyKey('create_scene');
    try {
      const res = await consoleApi.createScene({
        scene_id: newSceneId.trim(),
        floor_name: newSceneName.trim(),
        map_source: 'slam_grid',
        activate: true,
      });
      onNotify(res.message, 'success');
      setNewSceneId('');
      setNewSceneName('');
      const list = await consoleApi.getScenes();
      setScenes(list.scenes || []);
      onSceneChanged();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '创建场景失败', 'error');
    } finally {
      setBusyKey('');
    }
  };

  const handleActivateScene = async (sceneId: string) => {
    setBusyKey(`act:${sceneId}`);
    try {
      const res = await consoleApi.activateScene(sceneId);
      onNotify(res.message, 'success');
      const list = await consoleApi.getScenes();
      setScenes(list.scenes || []);
      onSceneChanged();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '切换场景失败', 'error');
    } finally {
      setBusyKey('');
    }
  };

  return (
    <div className="h-full min-h-0 flex flex-col gap-3">
      {/* Sub-section Tabs */}
      <div className="glass-panel rounded-2xl p-1.5 flex flex-wrap gap-1.5 shrink-0">
        {(
          [
            ['audio', '扬声器音量与语音', Volume2],
            ['brain', '5090 大脑与联网', Brain],
            ['prompt', '提示词管理', ShieldCheck],
            ['presets', '手势与表情库', Hand],
            ['scenes', '多场景迁移管理', FolderSync],
            ['history', '每日对话归档', CalendarDays],
          ] as const
        ).map(([id, label, Icon]) => (
          <button
            key={id}
            type="button"
            data-testid={`settings-tab-${id}`}
            onClick={() => setSection(id)}
            className={`h-8 px-3 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer transition ${
              section === id
                ? 'btn-accent-grad'
                : 'text-slate-600 dark:text-slate-300 hover:bg-white/60 dark:hover:bg-slate-800'
            }`}
          >
            <Icon className="w-3.5 h-3.5" />
            <span>{label}</span>
          </button>
        ))}
      </div>

      {/* Settings Content */}
      <div className="flex-1 min-h-0 overflow-y-auto console-scroll pr-0.5 space-y-3">
        {section === 'audio' && (
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
            {/* Speaker Volume Control Card */}
            <div className="glass-panel rounded-2xl p-5 space-y-4">
              <div className="flex items-start justify-between gap-4">
                <div className="min-w-0">
                  <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 inline-flex items-center gap-2">
                    <Volume2 className="w-4 h-4 text-cyan-600" />
                    <span>机器人本体扬声器音量</span>
                  </h2>
                  <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5 leading-relaxed">
                    直连机载 AimDK /aimdk_5Fmsgs/srv/SetVolume 服务，实时调节播报响度（也可语音说“声音大一点/音量调到60”）
                  </p>
                </div>
                <span
                  data-testid="settings-volume-value"
                  className="font-mono text-2xl font-bold text-cyan-600 dark:text-cyan-400 shrink-0 tabular-nums"
                >
                  {status.muted ? '静音' : `${speakerVolume}%`}
                </span>
              </div>

              <input
                data-testid="settings-volume-slider"
                type="range"
                min={0}
                max={100}
                step={5}
                value={speakerVolume}
                disabled={volumeBusy}
                onChange={(e) => onChangeVolume(Number(e.target.value))}
                className="w-full accent-cyan-600 cursor-pointer h-2"
              />

              <div className="grid grid-cols-5 gap-2">
                {[20, 40, 60, 80, 100].map((v) => (
                  <button
                    key={v}
                    type="button"
                    disabled={volumeBusy}
                    onClick={() => onChangeVolume(v)}
                    className={`h-8 rounded-xl font-mono text-xs font-semibold border cursor-pointer transition ${
                      speakerVolume === v
                        ? 'btn-accent-grad border-transparent'
                        : 'bg-white/75 dark:bg-slate-800 border-slate-200 dark:border-slate-700 hover:border-cyan-400'
                    }`}
                  >
                    {v}%
                  </button>
                ))}
              </div>

              <div className="pt-2 border-t border-slate-200/70 dark:border-slate-700/70 flex flex-wrap items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={onToggleMute}
                  className={`h-8 px-3 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 border cursor-pointer ${
                    status.muted
                      ? 'bg-emerald-600 text-white border-emerald-600'
                      : 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-400/50'
                  }`}
                >
                  <VolumeX className="w-3.5 h-3.5" />
                  <span>{status.muted ? '取消静音并恢复拾音' : '强制静音 + 断开麦克风'}</span>
                </button>

                {builtinVoice && (
                  <button
                    type="button"
                    disabled={builtinVoiceBusy}
                    onClick={() => onToggleBuiltinVoice(!builtinVoice.enabled)}
                    className="h-8 px-3 rounded-xl bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-medium hover:border-cyan-400 cursor-pointer"
                  >
                    原厂云端语音：{builtinVoice.enabled ? '已开启（点击关闭防抢答）' : '已设为 only_voice'}
                  </button>
                )}
              </div>

              {/* Onboard Audio Pickup / SSPE Diagnostics Badge */}
              <div
                data-testid="settings-audio-frontend-badge"
                className="p-2.5 rounded-xl bg-slate-50/85 dark:bg-slate-800/70 border border-slate-200/80 dark:border-slate-700/80 flex flex-wrap items-center justify-between gap-2 text-[11px]"
              >
                <span className="inline-flex items-center gap-1.5 font-semibold text-slate-700 dark:text-slate-200">
                  <Mic className="w-3.5 h-3.5 text-cyan-600" />
                  <span>机载拾音前端</span>
                </span>
                <div className="flex flex-wrap items-center gap-1.5 font-mono">
                  {status.audio_frontend_source === 'vqe_primary' ||
                  (!status.audio_frontend_source && status.local_vqe_active) ? (
                    <span className="px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/35 font-semibold">
                      官方 SSPE 降噪
                      {typeof status.audio_vqe_stream_id === 'number' && status.audio_vqe_stream_id > 0
                        ? ` · 流#${status.audio_vqe_stream_id}`
                        : ''}
                    </span>
                  ) : status.audio_frontend_source === 'capture_vad' ? (
                    <span className="px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/35 font-semibold">
                      原始单麦回退
                    </span>
                  ) : (
                    <span className="px-2 py-0.5 rounded-full bg-slate-200/80 dark:bg-slate-700 text-slate-600 dark:text-slate-300">
                      {status.bridge_mode === 'standalone' ? '仿真模式' : '等待拾音心跳'}
                    </span>
                  )}
                  {status.audio_capture_layout && (
                    <span className="text-slate-500 dark:text-slate-400">{status.audio_capture_layout}</span>
                  )}
                  {typeof status.audio_noise_floor === 'number' && status.audio_noise_floor > 0 && (
                    <span className="text-slate-500 dark:text-slate-400">
                      底噪 {status.audio_noise_floor.toFixed(0)}
                    </span>
                  )}
                </div>
              </div>
            </div>

            {/* TTS Style & Speed Card */}
            <div className="glass-panel rounded-2xl p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 inline-flex items-center gap-2">
                  <SlidersHorizontal className="w-4 h-4 text-cyan-600" />
                  <span>5090 CosyVoice2 音色与语速</span>
                </h2>
                <button
                  type="button"
                  onClick={() => {
                    onRefreshTtsConfig();
                    onRefreshBuiltinVoice();
                  }}
                  className="h-7 px-2 rounded-lg border border-slate-200 dark:border-slate-700 text-xs inline-flex items-center gap-1 cursor-pointer"
                >
                  <RefreshCw className="w-3 h-3" />
                  刷新
                </button>
              </div>
              {ttsConfig ? (
                <div className="space-y-3 text-xs">
                  <div className="space-y-1">
                    <div className="flex justify-between">
                      <span>语速倍率</span>
                      <span className="font-mono font-bold">{ttsConfig.speed.toFixed(2)}×</span>
                    </div>
                    <input
                      type="range"
                      min={0.75}
                      max={1.35}
                      step={0.05}
                      value={ttsConfig.speed}
                      disabled={ttsConfigSaving}
                      onChange={(e) => onUpdateTtsConfig({ speed: Number(e.target.value) })}
                      className="w-full accent-cyan-600 cursor-pointer"
                    />
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    {(ttsConfig.presets || []).map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        disabled={ttsConfigSaving}
                        onClick={() => onUpdateTtsConfig({ preset_id: p.id })}
                        className={`p-2.5 rounded-xl border text-left cursor-pointer transition ${
                          ttsConfig.preset_id === p.id
                            ? 'bg-cyan-500/12 border-cyan-500 font-semibold'
                            : 'bg-white/60 dark:bg-slate-800/70 border-slate-200 dark:border-slate-700'
                        }`}
                      >
                        <div className="text-xs">{p.label}</div>
                        {p.description && (
                          <div className="text-[10.5px] text-slate-500 mt-0.5 line-clamp-1">{p.description}</div>
                        )}
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="text-xs text-slate-400">正在等待 5090 Brain 服务返回音色配置...</div>
              )}
            </div>

            {/* Fluency Upgrades & Safe Motion Policy Card */}
            <div className="glass-panel rounded-2xl p-5 space-y-4 xl:col-span-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 inline-flex items-center gap-2">
                    <Zap className="w-4 h-4 text-cyan-600" />
                    <span>拟人流畅交互与安全运动策略</span>
                  </h2>
                  <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                    对标原厂实时交互体验：调节 TTS 延迟路由、说话伴随肢体动作、LocalVQE 随时打断以及单次移动限距（全程保留激光雷达避障）。
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 text-xs">
                {/* TTS Engine Mode Selector */}
                <div className="p-3.5 rounded-xl bg-white/65 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700 space-y-2 lg:col-span-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-slate-800 dark:text-slate-100">语音合成引擎与低延迟路由</span>
                    <span className="font-mono text-[11px] text-cyan-700 dark:text-cyan-300">
                      {fluency.tts_engine_mode}
                    </span>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
                    {(
                      [
                        ['cosyvoice_stream', '5090 CosyVoice2 流式', '自定义音色最佳，首句4字即推流（约0.6~0.9s）'],
                        ['hybrid_fast', '混合极速模式', '≤28字短句走机载 PlayTts（~150ms），长文走 CosyVoice2'],
                        ['onboard_tts', '机载直出（兼容项）', '宇树 G1 默认走 5090 CosyVoice2 推流至本体喇叭'],
                      ] as const
                    ).map(([modeId, title, desc]) => {
                      const active = fluency.tts_engine_mode === modeId;
                      return (
                        <button
                          key={modeId}
                          type="button"
                          data-testid={`tts-mode-${modeId}`}
                          disabled={fluencyBusy}
                          onClick={() => void handleUpdateFluency({ tts_engine_mode: modeId })}
                          className={`p-2.5 rounded-xl border text-left transition cursor-pointer disabled:opacity-50 ${
                            active
                              ? 'bg-cyan-500/12 border-cyan-500 text-slate-900 dark:text-slate-100'
                              : 'bg-white/70 dark:bg-slate-900/60 border-slate-200 dark:border-slate-700 hover:border-cyan-400'
                          }`}
                        >
                          <div className="font-semibold text-xs">{title}</div>
                          <div className="text-[10.5px] text-slate-500 dark:text-slate-400 mt-0.5 leading-snug">
                            {desc}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Speaking Accompanying Gestures */}
                <div className="p-3.5 rounded-xl bg-white/65 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700 flex items-center justify-between gap-3">
                  <div className="min-w-0">
                    <div className="font-semibold text-slate-800 dark:text-slate-100 inline-flex items-center gap-1.5">
                      <Hand className="w-3.5 h-3.5 text-cyan-600 shrink-0" />
                      <span>说话自动伴随动作与表情</span>
                    </div>
                    <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
                      播报时自动触发官方随机说话上肢动作（6001 · RM_speak21~48 / 点头），行走移动中自动避让，长段讲解节奏续接。
                    </p>
                  </div>
                  <button
                    type="button"
                    data-testid="toggle-speaking-gestures"
                    disabled={fluencyBusy}
                    onClick={() =>
                      void handleUpdateFluency({ auto_speaking_gestures: !fluency.auto_speaking_gestures })
                    }
                    className={`h-8 px-3.5 rounded-lg font-semibold shrink-0 cursor-pointer disabled:opacity-50 ${
                      fluency.auto_speaking_gestures
                        ? 'btn-accent-grad'
                        : 'bg-slate-200 dark:bg-slate-700 text-slate-700 dark:text-slate-200'
                    }`}
                  >
                    {fluency.auto_speaking_gestures ? '已开启' : '已关闭'}
                  </button>
                </div>

                {/* LocalVQE Barge-in */}
                <div className="p-3.5 rounded-xl bg-white/65 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700 flex items-center justify-between gap-3">
                  <div className="min-w-0">
                    <div className="font-semibold text-slate-800 dark:text-slate-100 inline-flex items-center gap-1.5">
                      <Mic className="w-3.5 h-3.5 text-cyan-600 shrink-0" />
                      <span>LocalVQE 随时插话打断 (Barge-in)</span>
                    </div>
                    <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
                      依托机载硬件回声消除，播报中访客直接开口（RMS &ge; {Math.round(fluency.barge_in_min_rms)}）即可秒停当前播报并响应新问题。
                    </p>
                  </div>
                  <button
                    type="button"
                    data-testid="toggle-barge-in"
                    disabled={fluencyBusy}
                    onClick={() => void handleUpdateFluency({ allow_barge_in: !fluency.allow_barge_in })}
                    className={`h-8 px-3.5 rounded-lg font-semibold shrink-0 cursor-pointer disabled:opacity-50 ${
                      fluency.allow_barge_in
                        ? 'btn-accent-grad'
                        : 'bg-slate-200 dark:bg-slate-700 text-slate-700 dark:text-slate-200'
                    }`}
                  >
                    {fluency.allow_barge_in ? '已开启' : '已关闭'}
                  </button>
                </div>

                {/* Onboard Wake Word Mode Toggle (Default Off = Free Direct Conversation) */}
                <div className="p-3.5 rounded-xl bg-white/65 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700 flex items-center justify-between gap-3 lg:col-span-2">
                  <div className="min-w-0">
                    <div className="font-semibold text-slate-800 dark:text-slate-100 inline-flex items-center gap-1.5">
                      <Mic className="w-3.5 h-3.5 text-cyan-600 shrink-0" />
                      <span>机载语音唤醒词防误触模式（{fluency.wake_word || '小宇'}）</span>
                    </div>
                    <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
                      关闭（默认推荐）：免唤醒直通对话，对着机器人说话直接识别响应；开启：人群嘈杂时须先喊「{fluency.wake_word || '小宇'}」唤醒后 30 秒内免重唤。
                    </p>
                  </div>
                  <button
                    type="button"
                    data-testid="settings-toggle-wake-word"
                    disabled={fluencyBusy}
                    onClick={() => void handleUpdateFluency({ wake_word_required: !fluency.wake_word_required })}
                    className={`h-8 px-3.5 rounded-lg font-semibold shrink-0 cursor-pointer disabled:opacity-50 ${
                      !fluency.wake_word_required
                        ? 'bg-emerald-600 hover:bg-emerald-500 text-white'
                        : 'bg-amber-500 hover:bg-amber-600 text-slate-950'
                    }`}
                  >
                    {!fluency.wake_word_required ? '免唤醒直通（开）' : '已开启唤醒词门控'}
                  </button>
                </div>

                {/* Safe Unbounded Motion Policy */}
                <div className="p-3.5 rounded-xl bg-white/65 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700 flex items-center justify-between gap-3 lg:col-span-2">
                  <div className="min-w-0">
                    <div className="font-semibold text-slate-800 dark:text-slate-100 inline-flex items-center gap-1.5">
                      <ShieldCheck
                        className={`w-3.5 h-3.5 shrink-0 ${
                          fluency.unbounded_motion ? 'text-amber-500' : 'text-emerald-600'
                        }`}
                      />
                      <span>单次自主移动距离限制</span>
                    </div>
                    <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
                      默认限制单次移动 &le;1.0m / &plusmn;90&deg;；解除限距后支持大范围移动（最高 15.0m / &plusmn;360&deg;），胸部雷达+头部俯视深度图前向 0.72m 急停、1.35m 减速、0.45m 侧障制动、站立姿态检查与急停接管始终强制生效。
                    </p>
                  </div>
                  <button
                    type="button"
                    data-testid="settings-toggle-unbounded-motion"
                    disabled={fluencyBusy}
                    onClick={() => void handleUpdateFluency({ unbounded_motion: !fluency.unbounded_motion })}
                    className={`h-8 px-3.5 rounded-lg font-semibold shrink-0 cursor-pointer disabled:opacity-50 ${
                      fluency.unbounded_motion
                        ? 'bg-amber-500 hover:bg-amber-600 text-slate-950'
                        : 'bg-emerald-600 hover:bg-emerald-500 text-white'
                    }`}
                  >
                    {fluency.unbounded_motion ? '已解除限距 (≤15m)' : '默认限距 (≤1.0m)'}
                  </button>
                </div>
              </div>
            </div>

            {/* ASR Debug WAV Capture Card */}
            <div data-testid="asr-debug-panel" className="glass-panel rounded-2xl p-5 space-y-3 xl:col-span-2 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="min-w-0">
                  <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 inline-flex items-center gap-2">
                    <Mic className="w-4 h-4 text-cyan-600" />
                    <span>ASR 原声听诊（5090 落盘 raw / proc WAV 对比）</span>
                  </h2>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
                    直听送入 5090 ASR 模型前的原始录音 (raw) 与预处理后音频 (proc)，10 秒定位模糊或误识根因
                    {asrDebug?.dir ? ` · 目录 ${asrDebug.dir}` : ''}
                    {asrDebug?.engine ? ` · 引擎 ${asrDebug.engine}` : ''}
                  </p>
                </div>
                <button
                  type="button"
                  disabled={asrDebugLoading}
                  onClick={loadAsrDebug}
                  className="h-7 px-2.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/80 dark:bg-slate-800 text-[11px] font-medium inline-flex items-center gap-1 hover:border-cyan-400 cursor-pointer disabled:opacity-50"
                >
                  <RefreshCw className={`w-3 h-3 ${asrDebugLoading ? 'animate-spin' : ''}`} />
                  <span>刷新录音列表</span>
                </button>
              </div>

              {!asrDebug || asrDebug.clips.length === 0 ? (
                <div className="p-3 rounded-xl border border-dashed border-slate-300 dark:border-slate-700 text-slate-500 dark:text-slate-400 text-[11px]">
                  {asrDebug?.enabled === false
                    ? '5090 语音服务暂未启用调试落盘或尚未连通（请确保 5090 speech_service 已更新并运行）。'
                    : '暂无落盘录音片段：请先在机器人前说几句话或发起一次语音交互后点击刷新。'}
                </div>
              ) : (
                <div className="space-y-2 max-h-[340px] overflow-y-auto console-scroll pr-1">
                  {asrDebug.clips.map((clip) => (
                    <div
                      key={clip.id}
                      className="p-3 rounded-xl bg-white/65 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700 space-y-2"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-mono text-[11px] font-semibold text-slate-700 dark:text-slate-200">
                          {clip.timestamp} · {clip.engine} · {(clip.duration_ms / 1000).toFixed(2)}s · {clip.asr_ms}ms
                        </span>
                        <span className="font-mono text-[10.5px] text-slate-500 dark:text-slate-400">
                          in={clip.audio_prep?.orig_rms_dbfs ?? '--'}dBFS / agc={clip.audio_prep?.gain_db ?? 0}dB / trim={clip.audio_prep?.trimmed_ms ?? 0}ms
                        </span>
                      </div>
                      <div className="text-xs font-medium text-slate-900 dark:text-slate-100 bg-slate-100/80 dark:bg-slate-900/70 rounded-lg px-2.5 py-1.5">
                        识别结果：{clip.text ? `「${clip.text}」` : <span className="text-slate-400">（空/静音过滤）</span>}
                      </div>
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                        <div className="space-y-1">
                          <div className="text-[10.5px] text-slate-500 font-medium">原始录音 (soc2/mic_bridge 上传):</div>
                          <audio
                            controls
                            preload="none"
                            src={`/api/asr/debug/file/${encodeURIComponent(clip.raw_wav)}`}
                            className="w-full h-8"
                          />
                        </div>
                        <div className="space-y-1">
                          <div className="text-[10.5px] text-slate-500 font-medium">预处理后 (进 ASR 模型):</div>
                          <audio
                            controls
                            preload="none"
                            src={`/api/asr/debug/file/${encodeURIComponent(clip.proc_wav)}`}
                            className="w-full h-8"
                          />
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {section === 'brain' && (
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
            <div className="glass-panel rounded-2xl p-5 space-y-3 text-xs">
              <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100">推理引擎路线切换</h2>
              <div className="grid grid-cols-1 gap-2">
                {(
                  [
                    ['local_omni', 'modular_bonsai_27b_nothink', 'Bonsai-27B 极速流式（RTX 5090 D v2 本地主力）'],
                    ['local_omni', 'modular_bonsai_27b_medium', 'Bonsai-27B 深度思考（RTX 5090 D v2 本地）'],
                    ['cloud_api', undefined, '云端大模型 API（OpenAI 兼容）'],
                    ['offline_fallback', undefined, '离线安全降级（仅本地知识库）'],
                  ] as const
                ).map(([backend, profile, label]) => {
                  const active =
                    status.active_backend === backend && (!profile || status.active_profile === profile);
                  return (
                    <button
                      key={`${backend}-${profile || 'none'}`}
                      type="button"
                      onClick={() => onSwitchBrain(backend, profile)}
                      className={`px-3 py-2.5 rounded-xl border text-left font-medium cursor-pointer ${
                        active
                          ? 'bg-cyan-500/12 border-cyan-500 text-cyan-800 dark:text-cyan-200 font-semibold'
                          : 'bg-white/65 dark:bg-slate-800/70 border-slate-200 dark:border-slate-700'
                      }`}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="glass-panel rounded-2xl p-5 space-y-3 text-xs">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100">云端大模型 API 接入（OpenAI 兼容）</h2>
                <span
                  className={`px-2 py-0.5 rounded-full font-mono text-[11px] border ${
                    cloudCfg?.configured
                      ? 'bg-emerald-500/12 border-emerald-500/35 text-emerald-700 dark:text-emerald-300'
                      : 'bg-slate-200/70 dark:bg-slate-800 border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-300'
                  }`}
                >
                  {cloudCfg?.configured ? `已配置 · ${cloudCfg.model_id}` : '未配置 Key'}
                </span>
              </div>
              <p className="text-slate-500 dark:text-slate-400">
                支持 DeepSeek、通义千问 DashScope、智谱 GLM、Moonshot Kimi、OpenAI 及任意兼容 OpenAI 接口；Key 仅存本地并脱敏。
              </p>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <label className="space-y-1">
                  <span className="text-slate-600 dark:text-slate-300">厂商预设</span>
                  <select
                    value={cloudForm.provider}
                    onChange={(e) => {
                      const pid = e.target.value;
                      const preset = (cloudCfg?.presets || []).find((p) => p.id === pid);
                      setCloudForm((prev) => ({
                        ...prev,
                        provider: pid,
                        base_url: preset && preset.base_url ? preset.base_url : prev.base_url,
                        model_id: preset && preset.default_model ? preset.default_model : prev.model_id,
                        supports_vision: preset ? Boolean(preset.supports_vision) : prev.supports_vision,
                      }));
                    }}
                    className="w-full h-8 px-2.5 rounded-lg bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
                  >
                    {(cloudCfg?.presets && cloudCfg.presets.length > 0
                      ? cloudCfg.presets
                      : [
                          { id: 'deepseek', label: 'DeepSeek', base_url: 'https://api.deepseek.com/v1', default_model: 'deepseek-chat', supports_vision: false },
                          { id: 'qwen_dashscope', label: '通义千问 DashScope', base_url: 'https://dashscope.aliyuncs.com/compatible-mode/v1', default_model: 'qwen-plus', supports_vision: true },
                          { id: 'zhipu_glm', label: '智谱 GLM', base_url: 'https://open.bigmodel.cn/api/paas/v4', default_model: 'glm-4-plus', supports_vision: true },
                          { id: 'moonshot_kimi', label: 'Moonshot Kimi', base_url: 'https://api.moonshot.cn/v1', default_model: 'moonshot-v1-8k', supports_vision: false },
                          { id: 'openai', label: 'OpenAI', base_url: 'https://api.openai.com/v1', default_model: 'gpt-4o-mini', supports_vision: true },
                          { id: 'custom', label: '自定义 OpenAI 兼容接口', base_url: '', default_model: '', supports_vision: false },
                        ]
                    ).map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="text-slate-600 dark:text-slate-300">Model ID</span>
                  <input
                    type="text"
                    value={cloudForm.model_id}
                    onChange={(e) => setCloudForm((prev) => ({ ...prev, model_id: e.target.value }))}
                    placeholder="如 deepseek-chat / qwen-plus"
                    className="w-full h-8 px-2.5 rounded-lg bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 font-mono"
                  />
                </label>
              </div>

              <label className="block space-y-1">
                <span className="text-slate-600 dark:text-slate-300">Base URL（含 /v1，无需写 /chat/completions）</span>
                <input
                  type="text"
                  value={cloudForm.base_url}
                  onChange={(e) => setCloudForm((prev) => ({ ...prev, base_url: e.target.value }))}
                  placeholder="https://api.deepseek.com/v1"
                  className="w-full h-8 px-2.5 rounded-lg bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 font-mono"
                />
              </label>

              <div className="flex flex-wrap items-end gap-2">
                <label className="flex-1 min-w-[200px] space-y-1">
                  <span className="text-slate-600 dark:text-slate-300">
                    API Key {cloudCfg?.has_api_key ? `（已保存: ${cloudCfg.api_key_masked}）` : ''}
                  </span>
                  <input
                    type="password"
                    value={cloudForm.api_key}
                    onChange={(e) => setCloudForm((prev) => ({ ...prev, api_key: e.target.value }))}
                    placeholder={cloudCfg?.has_api_key ? '留空保留原 Key，输入新 Key 则覆盖' : 'sk-...'}
                    className="w-full h-8 px-2.5 rounded-lg bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 font-mono"
                  />
                </label>
                {cloudCfg?.has_api_key && (
                  <button
                    type="button"
                    disabled={cloudBusy}
                    onClick={async () => {
                      setCloudBusy(true);
                      try {
                        const saved = await consoleApi.updateCloudLlmConfig({ clear_api_key: true });
                        setCloudCfg(saved);
                        setCloudForm((prev) => ({ ...prev, api_key: '' }));
                        onNotify?.('已清除云端 API Key');
                      } finally {
                        setCloudBusy(false);
                      }
                    }}
                    className="h-8 px-2.5 rounded-lg bg-slate-200 dark:bg-slate-700 font-medium cursor-pointer"
                  >
                    清除 Key
                  </button>
                )}
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 items-center">
                <label className="inline-flex items-center gap-1.5 cursor-pointer select-none col-span-2 sm:col-span-1">
                  <input
                    type="checkbox"
                    checked={cloudForm.supports_vision}
                    onChange={(e) => setCloudForm((prev) => ({ ...prev, supports_vision: e.target.checked }))}
                  />
                  <span>支持多模态看图</span>
                </label>
                <label className="space-y-0.5">
                  <span className="text-[11px] text-slate-500">温度</span>
                  <input
                    type="number"
                    step="0.05"
                    min={0}
                    max={2}
                    value={cloudForm.temperature}
                    onChange={(e) => setCloudForm((prev) => ({ ...prev, temperature: Number(e.target.value) || 0.45 }))}
                    className="w-full h-7 px-2 rounded bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 font-mono"
                  />
                </label>
                <label className="space-y-0.5">
                  <span className="text-[11px] text-slate-500">Max Tokens</span>
                  <input
                    type="number"
                    step="32"
                    min={64}
                    max={4096}
                    value={cloudForm.max_tokens}
                    onChange={(e) => setCloudForm((prev) => ({ ...prev, max_tokens: Number(e.target.value) || 320 }))}
                    className="w-full h-7 px-2 rounded bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 font-mono"
                  />
                </label>
                <label className="space-y-0.5">
                  <span className="text-[11px] text-slate-500">超时 (s)</span>
                  <input
                    type="number"
                    step="5"
                    min={5}
                    max={120}
                    value={cloudForm.timeout_s}
                    onChange={(e) => setCloudForm((prev) => ({ ...prev, timeout_s: Number(e.target.value) || 45 }))}
                    className="w-full h-7 px-2 rounded bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 font-mono"
                  />
                </label>
              </div>

              <div className="flex flex-wrap gap-2 pt-1">
                <button
                  type="button"
                  disabled={cloudBusy}
                  onClick={async () => {
                    setCloudBusy(true);
                    try {
                      const saved = await consoleApi.updateCloudLlmConfig({
                        provider: cloudForm.provider,
                        base_url: cloudForm.base_url.trim(),
                        model_id: cloudForm.model_id.trim(),
                        ...(cloudForm.api_key.trim() ? { api_key: cloudForm.api_key.trim() } : {}),
                        supports_vision: cloudForm.supports_vision,
                        temperature: cloudForm.temperature,
                        max_tokens: cloudForm.max_tokens,
                        timeout_s: cloudForm.timeout_s,
                      });
                      setCloudCfg(saved);
                      setCloudForm((prev) => ({ ...prev, api_key: '' }));
                      onNotify?.('云端大模型配置已保存');
                    } catch (err) {
                      onNotify?.(`保存失败：${err instanceof Error ? err.message : String(err)}`);
                    } finally {
                      setCloudBusy(false);
                    }
                  }}
                  className="h-8 px-3 rounded-lg bg-slate-200 dark:bg-slate-700 font-semibold cursor-pointer"
                >
                  保存配置
                </button>
                <button
                  type="button"
                  disabled={cloudBusy}
                  onClick={async () => {
                    setCloudBusy(true);
                    setCloudTestRes(null);
                    try {
                      const res = await consoleApi.testCloudLlmConfig({
                        base_url: cloudForm.base_url.trim(),
                        model_id: cloudForm.model_id.trim(),
                        ...(cloudForm.api_key.trim() ? { api_key: cloudForm.api_key.trim() } : {}),
                      });
                      setCloudTestRes(res);
                    } catch (err) {
                      setCloudTestRes({ ok: false, error: err instanceof Error ? err.message : String(err) });
                    } finally {
                      setCloudBusy(false);
                    }
                  }}
                  className="h-8 px-3 rounded-lg bg-cyan-500/15 border border-cyan-500/40 text-cyan-800 dark:text-cyan-200 font-semibold cursor-pointer"
                >
                  {cloudBusy ? '测试中...' : '测试连通性'}
                </button>
                <button
                  type="button"
                  disabled={cloudBusy}
                  onClick={async () => {
                    setCloudBusy(true);
                    try {
                      const saved = await consoleApi.updateCloudLlmConfig({
                        provider: cloudForm.provider,
                        base_url: cloudForm.base_url.trim(),
                        model_id: cloudForm.model_id.trim(),
                        ...(cloudForm.api_key.trim() ? { api_key: cloudForm.api_key.trim() } : {}),
                        supports_vision: cloudForm.supports_vision,
                        temperature: cloudForm.temperature,
                        max_tokens: cloudForm.max_tokens,
                        timeout_s: cloudForm.timeout_s,
                      });
                      setCloudCfg(saved);
                      setCloudForm((prev) => ({ ...prev, api_key: '' }));
                      if (saved.configured) {
                        onSwitchBrain('cloud_api');
                      } else {
                        onNotify?.('请先填写完整 Base URL、Model ID 和 API Key');
                      }
                    } catch (err) {
                      onNotify?.(`启用失败：${err instanceof Error ? err.message : String(err)}`);
                    } finally {
                      setCloudBusy(false);
                    }
                  }}
                  className="h-8 px-3 rounded-lg btn-accent-grad font-semibold cursor-pointer"
                >
                  保存并切换启用
                </button>
              </div>

              {cloudTestRes && (
                <div
                  className={`px-3 py-2 rounded-xl border text-[11px] font-mono ${
                    cloudTestRes.ok
                      ? 'bg-emerald-500/10 border-emerald-500/35 text-emerald-800 dark:text-emerald-200'
                      : 'bg-rose-500/10 border-rose-500/35 text-rose-800 dark:text-rose-200'
                  }`}
                >
                  {cloudTestRes.ok
                    ? `连通成功 (${cloudTestRes.latency_ms ?? 0}ms · ${cloudTestRes.model_id || cloudForm.model_id}): ${cloudTestRes.reply_preview || 'OK'}`
                    : `连通失败: ${cloudTestRes.error || '未知错误'}`}
                </div>
              )}
            </div>

            <div className="glass-panel rounded-2xl p-5 space-y-3 text-xs xl:col-span-2">
              <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100">公共轻量联网查询</h2>
              <p className="text-slate-500 dark:text-slate-400">
                仅允许用于天气与公共百科查询，严格隔离内部场景/实验室数据防幻觉。
              </p>
              <div className="flex items-center justify-between p-3 rounded-xl bg-white/65 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">
                <span>启用联网工具 (天气/公共搜索)</span>
                <button
                  type="button"
                  disabled={webSearchBusy}
                  onClick={() => onUpdateWebSearch({ enabled: !(webSearchConfig?.enabled ?? true) })}
                  className={`h-7 px-3 rounded-lg font-semibold cursor-pointer ${
                    webSearchConfig?.enabled !== false ? 'btn-accent-grad' : 'bg-slate-300 dark:bg-slate-700'
                  }`}
                >
                  {webSearchConfig?.enabled !== false ? '已开启' : '已关闭'}
                </button>
              </div>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={cityInput}
                  onChange={(e) => setCityInput(e.target.value)}
                  className="flex-1 h-8 px-2.5 rounded-lg bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
                  placeholder="默认天气城市"
                />
                <button
                  type="button"
                  disabled={webSearchBusy}
                  onClick={() => onUpdateWebSearch({ default_city: cityInput.trim() || '珠海' })}
                  className="h-8 px-3 rounded-lg btn-accent-grad font-semibold cursor-pointer"
                >
                  保存城市
                </button>
              </div>
            </div>
          </div>
        )}

        {section === 'prompt' && <SystemPromptPanel />}

        {section === 'presets' && (() => {
          const allGestures = presets?.gestures || [];
          const verifiedGestures = allGestures.filter((g) => g.verified !== false);
          const experimentalGestures = allGestures.filter((g) => g.verified === false);
          return (
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
              <div className="glass-panel rounded-2xl p-5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 inline-flex items-center gap-2">
                    <Hand className="w-4 h-4 text-cyan-600" />
                    <span>基础可用手势动作（站立态生效）</span>
                  </h2>
                  <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-emerald-500/12 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30">
                    已验证 {verifiedGestures.length} 项
                  </span>
                </div>
                {(status.last_gesture_rpc_status || status.last_gesture_reject_reason) && (
                  <div
                    data-testid="gesture-rpc-status"
                    className={`px-3 py-2 rounded-xl border text-[11px] font-mono flex flex-wrap items-center justify-between gap-2 ${
                      status.last_gesture_rpc_status?.ok && !status.last_gesture_reject_reason
                        ? 'bg-emerald-500/10 border-emerald-500/35 text-emerald-800 dark:text-emerald-200'
                        : 'bg-amber-500/12 border-amber-500/40 text-amber-900 dark:text-amber-200'
                    }`}
                  >
                    <span>
                      最近手势：
                      {status.last_gesture_rpc_status
                        ? `${status.last_gesture_rpc_status.gesture_id} (area=${status.last_gesture_rpc_status.area}, motion=${status.last_gesture_rpc_status.motion})`
                        : '执行受限'}
                    </span>
                    <span className="truncate max-w-full">
                      {status.last_gesture_reject_reason
                        ? `拒绝: ${status.last_gesture_reject_reason}`
                        : status.last_gesture_rpc_status?.ok
                          ? `已下发 (${status.last_gesture_rpc_status.detail || 'ok'})`
                          : `${status.last_gesture_rpc_status?.detail || 'firmware_error'}${status.last_gesture_rpc_status?.retrying ? ' · 自动回退中' : ''}`}
                    </span>
                  </div>
                )}
                <div className="mb-3 p-3 rounded-xl bg-cyan-500/8 border border-cyan-500/30 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-cyan-900 dark:text-cyan-200">
                      说话伴随手势 6001 · RM_speak21~48（实时触发验证）
                    </div>
                    <div className="text-[11px] text-slate-600 dark:text-slate-300">
                      讲解与长句回复时自动配合 6001 自然说话动作，可在下方或音量策略页随时开关。
                    </div>
                  </div>
                  <button
                    type="button"
                    data-testid="test-speaking-gesture-6001"
                    disabled={busyKey === 'gesture:present_right_open'}
                    onClick={() => void handleTestPreset('gesture', 'present_right_open', '说话伴随手势 (6001)')}
                    className="h-8 px-3 rounded-lg btn-accent-grad text-xs font-semibold cursor-pointer shrink-0"
                  >
                    触发说话手势测试
                  </button>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2" data-testid="verified-gestures-grid">
                  {verifiedGestures.map((g) => (
                    <button
                      key={g.id}
                      type="button"
                      disabled={busyKey === `gesture:${g.id}`}
                      onClick={() => void handleTestPreset('gesture', g.id, g.label)}
                      className="p-2.5 rounded-xl bg-white/75 dark:bg-slate-800/75 border border-slate-200 dark:border-slate-700 hover:border-cyan-400 text-left cursor-pointer"
                    >
                      <div className="text-xs font-semibold text-slate-800 dark:text-slate-100">{g.label}</div>
                      <div className="font-mono text-[10px] text-slate-400 mt-0.5">{g.id}</div>
                    </button>
                  ))}
                </div>

                {experimentalGestures.length > 0 && (
                  <div className="pt-2 border-t border-slate-200/70 dark:border-slate-700/70 space-y-2">
                    <button
                      type="button"
                      data-testid="toggle-experimental-gestures"
                      onClick={() => setShowExperimentalGestures((v) => !v)}
                      className="w-full flex items-center justify-between px-3 py-2 rounded-xl bg-amber-500/8 hover:bg-amber-500/14 border border-amber-500/25 text-xs font-medium text-amber-800 dark:text-amber-200 cursor-pointer transition"
                    >
                      <span className="inline-flex items-center gap-1.5">
                        {showExperimentalGestures ? (
                          <ChevronDown className="w-3.5 h-3.5" />
                        ) : (
                          <ChevronRight className="w-3.5 h-3.5" />
                        )}
                        <span>未验证实验动作（固件可能未实装 · {experimentalGestures.length} 项）</span>
                      </span>
                      <span className="text-[10.5px] opacity-80">
                        {showExperimentalGestures ? '点击收起' : '点击展开'}
                      </span>
                    </button>
                    {showExperimentalGestures && (
                      <div className="grid grid-cols-2 sm:grid-cols-3 gap-2" data-testid="experimental-gestures-grid">
                        {experimentalGestures.map((g) => (
                          <button
                            key={g.id}
                            type="button"
                            disabled={busyKey === `gesture:${g.id}`}
                            onClick={() => void handleTestPreset('gesture', g.id, g.label)}
                            className="p-2.5 rounded-xl bg-amber-50/60 dark:bg-slate-800/50 border border-dashed border-amber-400/50 hover:border-amber-500 text-left cursor-pointer"
                          >
                            <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">{g.label}</div>
                            <div className="font-mono text-[10px] text-amber-700/80 dark:text-amber-300/80 mt-0.5">
                              {g.id} · 未验证
                            </div>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                )}
                <p className="text-[11px] text-slate-500 dark:text-slate-400">
                  提示：已加载宇树 G1 实机内置 23 个手臂手势与 4 个表演动作清单（配置见 <code className="font-mono">config/robot_actions.yaml</code>）。
                </p>
              </div>

              {(presets?.expressions || []).length > 0 && (
              <div className="glass-panel rounded-2xl p-5 space-y-3">
                <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 inline-flex items-center gap-2">
                  <Sparkles className="w-4 h-4 text-cyan-600" />
                  <span>头部表情屏预设</span>
                </h2>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                  {(presets?.expressions || []).map((e) => (
                    <button
                      key={e.id}
                      type="button"
                      disabled={busyKey === `expression:${e.id}`}
                      onClick={() => void handleTestPreset('expression', e.id, e.label)}
                      className="p-2.5 rounded-xl bg-white/75 dark:bg-slate-800/75 border border-slate-200 dark:border-slate-700 hover:border-cyan-400 text-left cursor-pointer"
                    >
                      <div className="text-xs font-semibold text-slate-800 dark:text-slate-100">{e.label}</div>
                      <div className="font-mono text-[10px] text-slate-400 mt-0.5">{e.id}</div>
                    </button>
                  ))}
                </div>
              </div>
              )}
            </div>
          );
        })()}

        {section === 'scenes' && (
          <div className="glass-panel rounded-2xl p-5 space-y-4 text-xs">
            <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100">
              多场景管理（快速迁移到任意楼层 / 展厅 / 厂区巡检）
            </h2>
            <div className="flex flex-wrap gap-2">
              <input
                type="text"
                value={newSceneId}
                onChange={(e) => setNewSceneId(e.target.value)}
                placeholder="场景 ID（如 factory_b2）"
                className="h-8 px-2.5 rounded-lg font-mono bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
              />
              <input
                type="text"
                value={newSceneName}
                onChange={(e) => setNewSceneName(e.target.value)}
                placeholder="场景显示名称（如 B2 配电房巡检）"
                className="flex-1 min-w-[180px] h-8 px-2.5 rounded-lg bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
              />
              <button
                type="button"
                disabled={busyKey === 'create_scene' || !newSceneId.trim() || !newSceneName.trim()}
                onClick={() => void handleCreateScene()}
                className="h-8 px-4 rounded-lg btn-accent-grad font-semibold cursor-pointer disabled:opacity-45"
              >
                新建并切换场景
              </button>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
              {scenes.map((sc) => (
                <div
                  key={sc.scene_id}
                  className={`p-3 rounded-xl border flex items-center justify-between gap-2 ${
                    sc.is_active
                      ? 'bg-cyan-500/10 border-cyan-500'
                      : 'bg-white/65 dark:bg-slate-800/70 border-slate-200 dark:border-slate-700'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="font-bold text-slate-900 dark:text-slate-100 truncate">
                      {sc.floor_name}{' '}
                      <span className="font-mono font-normal text-slate-400">({sc.scene_id})</span>
                    </div>
                    <div className="text-[11px] text-slate-500 mt-0.5">
                      区域 {sc.room_count} · 点位 {sc.device_count} · 路线 {sc.route_count}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <a
                      href={consoleApi.exportSceneUrl(sc.scene_id)}
                      className="h-7 px-2.5 rounded-lg border border-slate-300 dark:border-slate-700 inline-flex items-center hover:border-cyan-400"
                    >
                      导出 ZIP
                    </a>
                    {!sc.is_active && (
                      <button
                        type="button"
                        onClick={() => void handleActivateScene(sc.scene_id)}
                        className="h-7 px-2.5 rounded-lg btn-accent-grad font-semibold cursor-pointer"
                      >
                        启用
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {section === 'history' && (
          <div className="glass-panel rounded-2xl p-5 space-y-3 text-xs">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100">按天归档的对话历史</h2>
              <button
                type="button"
                onClick={onDeleteAllDialogues}
                className="h-7 px-2.5 rounded-lg bg-red-500/12 border border-red-400/50 text-red-700 dark:text-red-300 font-medium inline-flex items-center gap-1 cursor-pointer"
              >
                <Trash2 className="w-3 h-3" />
                清空全部日期
              </button>
            </div>
            <div className="space-y-1.5">
              {dialogueDates.length === 0 ? (
                <div className="text-slate-400">暂无历史归档文件</div>
              ) : (
                dialogueDates.map((d) => (
                  <div
                    key={d.date}
                    className={`px-3 py-2 rounded-xl border flex items-center justify-between ${
                      d.date === (selectedDialogueDate || todayDate)
                        ? 'bg-cyan-500/10 border-cyan-500'
                        : 'bg-white/65 dark:bg-slate-800/70 border-slate-200 dark:border-slate-700'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => onSelectDialogueDate(d.date)}
                      className="font-mono font-semibold text-left flex-1 cursor-pointer"
                    >
                      {d.date} {d.date === todayDate ? '（今日）' : ''} · {d.count} 条记录
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeleteDialogueDate(d.date)}
                      className="text-slate-400 hover:text-red-500 cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
