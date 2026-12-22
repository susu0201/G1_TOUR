import { useCallback, useEffect, useRef, useState } from 'react';
import { Activity, Mic, Monitor, Settings as SettingsIcon, X } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import type {
  AgentPolicyState,
  AgentTaskState,
  AutonomyLevel,
  BrainBackend,
  BrainProfile,
  BuiltinVoiceStatus,
  ChatMessage,
  CommandRequest,
  ConsolePageId,
  CustomRouteItem,
  DeviceMode,
  DialogueDateSummary,
  DialogueItem,
  RobotPose,
  RobotStatus,
  RoomInfo,
  TaskMode,
  TtsVoiceConfig,
  TtsVoiceConfigUpdate,
  WebSearchConfig,
  WorldToMapCalibration,
} from './types/console';
import { LAB_ROOMS } from './domain/labData';
import { consoleApi } from './services/api';
import {
  getAutonomyOption,
  isAgentTaskActive,
  reduceAgentTraceEvent,
  shouldEnableAgentLoop,
} from './utils/agentTrace';
import { formatClockTime } from './utils/consoleHelpers';
import { StreamingWavPlayer } from './utils/streamAudioPlayer';
import { useSlamLiveData } from './hooks/useSlamLiveData';
import { SidebarNav } from './components/SidebarNav';
import { TopStatusHeader } from './components/TopStatusHeader';
import { BottomStatusBar } from './components/BottomStatusBar';
import { MultimodalChatPanel } from './components/MultimodalChatPanel';
import { MobileFieldView } from './components/MobileFieldView';
import { RouteEditorModal } from './components/RouteEditorModal';
import { ToastStack, type ToastItem } from './components/ToastStack';
import { TaskControlView } from './views/TaskControlView';
import { MappingView } from './views/MappingView';
import { NavigationView } from './views/NavigationView';
import { SpaceKnowledgeView } from './views/SpaceKnowledgeView';
import { MonitorView } from './views/MonitorView';
import { SettingsView, type SettingsSection } from './views/SettingsView';
import { AsrDiagnosticPanel } from './components/AsrDiagnosticPanel';

const INITIAL_STATUS: RobotStatus = {
  state: 'CONNECTING',
  current_room_id: '',
  current_poi_id: '',
  target_room_id: '',
  audience_level: 'standard',
  interrupt_mode: 'group_anti_false_trigger',
  brain_link_state: 'ONLINE',
  brain_rtt_ms: null,
  active_backend: 'local_omni',
  active_profile: 'modular_bonsai_27b_nothink',
  brain_mode: '',
  muted: false,
  paused: false,
  detail_message: '正在连接 18F 导览中控服务...',
  bridge_mode: 'standalone',
  robot_pose: null,
};

function getInitialDeviceMode(): DeviceMode {
  if (typeof window !== 'undefined') {
    if (typeof window.matchMedia === 'function') {
      return window.matchMedia('(max-width: 767px)').matches ? 'mobile' : 'desktop';
    }
    if (window.innerWidth < 768) {
      return 'mobile';
    }
  }
  return 'desktop';
}

function getInitialDarkMode(): boolean {
  if (typeof window !== 'undefined') {
    try {
      const saved = window.localStorage.getItem('agibot_console_theme');
      if (saved === 'light') return false;
      if (saved === 'dark') return true;
    } catch {
      // Ignore storage restrictions
    }
  }
  return false;
}

const VALID_PAGES: ConsolePageId[] = [
  'tasks',
  'mapping',
  'navigation',
  'space',
  'system',
];

function normalizeLegacyPage(raw: string | null | undefined): ConsolePageId | null {
  if (!raw) return null;
  if (raw === 'maps') return 'mapping';
  if (raw === 'monitor' || raw === 'settings') return 'system';
  return VALID_PAGES.includes(raw as ConsolePageId) ? (raw as ConsolePageId) : null;
}

function getInitialPage(): ConsolePageId {
  if (typeof window !== 'undefined') {
    try {
      const requested = normalizeLegacyPage(window.location.hash.slice(1));
      if (requested) return requested;
      const saved = normalizeLegacyPage(window.localStorage.getItem('agibot_console_page'));
      if (saved) return saved;
    } catch {
      // Ignore storage restrictions
    }
  }
  return 'tasks';
}

function getInitialSystemTab(): 'monitor' | 'settings' | 'asr' {
  if (typeof window !== 'undefined') {
    const h = window.location.hash.slice(1);
    if (h === 'monitor') return 'monitor';
    if (h === 'settings') return 'settings';
  }
  return 'monitor';
}

export default function App() {
  const [status, setStatus] = useState<RobotStatus>(INITIAL_STATUS);
  const [rooms, setRooms] = useState<RoomInfo[]>(LAB_ROOMS);
  const [customRoutes, setCustomRoutes] = useState<CustomRouteItem[]>([]);
  const [selectedRouteId, setSelectedRouteId] = useState<string>('');
  const [routeEditorOpen, setRouteEditorOpen] = useState(false);
  const [standbyPoint, setStandbyPoint] = useState<RobotPose | null>(null);
  const [mapCalibration, setMapCalibration] = useState<WorldToMapCalibration | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);

  const [darkMode, setDarkMode] = useState<boolean>(getInitialDarkMode);
  const [deviceMode, setDeviceMode] = useState<DeviceMode>(getInitialDeviceMode);
  const [activePage, setActivePage] = useState<ConsolePageId>(getInitialPage);
  const [systemTab, setSystemTab] = useState<'monitor' | 'settings' | 'asr'>(getInitialSystemTab);
  const [settingsSection, setSettingsSection] = useState<SettingsSection>('audio');
  const deviceModeManualRef = useRef(false);
  const [chatDrawerOpen, setChatDrawerOpen] = useState(false);
  const [chatDrawerTab, setChatDrawerTab] = useState<'chat' | 'trace'>('chat');
  const [agentPolicy, setAgentPolicy] = useState<AgentPolicyState | null>(null);
  const [autonomyBusy, setAutonomyBusy] = useState(false);
  const [activeAgentTask, setActiveAgentTask] = useState<AgentTaskState | null>(null);
  const [recentAgentTasks, setRecentAgentTasks] = useState<AgentTaskState[]>([]);
  const [cancellingAgentTask, setCancellingAgentTask] = useState(false);
  const [mobileSettingsOpen, setMobileSettingsOpen] = useState(false);
  const [mobileSettingsSection, setMobileSettingsSection] = useState<SettingsSection>('audio');
  const [speakerVolume, setSpeakerVolume] = useState<number>(70);
  const [volumeBusy, setVolumeBusy] = useState(false);

  const [busyCommand, setBusyCommand] = useState<string | null>(null);
  const [sendingChat, setSendingChat] = useState(false);
  const [autoTts, setAutoTts] = useState(false);
  const [ttsConfig, setTtsConfig] = useState<TtsVoiceConfig | null>(null);
  const [ttsConfigSaving, setTtsConfigSaving] = useState(false);
  const [builtinVoice, setBuiltinVoice] = useState<BuiltinVoiceStatus | null>(null);
  const [builtinVoiceBusy, setBuiltinVoiceBusy] = useState(false);
  const [webSearchConfig, setWebSearchConfig] = useState<WebSearchConfig | null>(null);
  const [webSearchBusy, setWebSearchBusy] = useState(false);
  const [retryingConnection, setRetryingConnection] = useState(false);
  const [playingMessageId, setPlayingMessageId] = useState<string | null>(null);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [dialogueDates, setDialogueDates] = useState<DialogueDateSummary[]>([]);
  const [todayDate, setTodayDate] = useState<string>('');
  const [selectedDialogueDate, setSelectedDialogueDate] = useState<string>('');
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const [consoleUpdateAvailable, setConsoleUpdateAvailable] = useState(false);

  const prevStateRef = useRef<string>(INITIAL_STATUS.state);
  const prevMotionStatusRef = useRef<string>('');
  const initialBuildIdRef = useRef<string>('');
  const pollCountRef = useRef(0);
  const lastSyncedSeqRef = useRef(0);
  const syncingDialogueRef = useRef(false);
  const chatInFlightRef = useRef(false);
  const initialDialogueSyncedRef = useRef(false);
  const synthesizingIdsRef = useRef<Set<string>>(new Set());
  const autoTtsRef = useRef(autoTts);
  autoTtsRef.current = autoTts;
  const autoTtsUserOverriddenRef = useRef(false);
  const mutedRef = useRef(status.muted);
  mutedRef.current = status.muted;
  const statusInFlightRef = useRef(false);
  const statusReqSeqRef = useRef(0);
  const interactAbortRef = useRef<AbortController | null>(null);
  const sessionIdRef = useRef<string>(
    `console-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
  );
  const activeAgentTaskRef = useRef<AgentTaskState | null>(activeAgentTask);
  activeAgentTaskRef.current = activeAgentTask;
  const agentPolicyRef = useRef<AgentPolicyState | null>(agentPolicy);
  agentPolicyRef.current = agentPolicy;
  const statusRef = useRef<RobotStatus>(status);
  statusRef.current = status;
  const mountedRef = useRef(true);
  const consecutivePollErrorsRef = useRef(0);
  const audioPlayerRef = useRef<StreamingWavPlayer | null>(null);

  const pruneAudioHistory = (list: ChatMessage[], maxKeep = 6): ChatMessage[] => {
    let kept = 0;
    const keepIds = new Set<string>();
    for (let i = list.length - 1; i >= 0; i -= 1) {
      const m = list[i];
      if (m.role === 'assistant' && (m.ttsAudioB64 || (m.ttsAudioChunks && m.ttsAudioChunks.length > 0))) {
        if (kept < maxKeep) {
          keepIds.add(m.id);
          kept += 1;
        }
      }
    }
    return list.map((m) =>
      m.role === 'assistant' && !keepIds.has(m.id) && (m.ttsAudioB64 || (m.ttsAudioChunks && m.ttsAudioChunks.length > 0))
        ? { ...m, ttsAudioB64: undefined, ttsAudioChunks: [] }
        : m
    );
  };

  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode);
    try {
      window.localStorage.setItem('agibot_console_theme', darkMode ? 'dark' : 'light');
    } catch {
      // Ignore storage errors
    }
  }, [darkMode]);

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const mq = window.matchMedia('(max-width: 767px)');
    const handleViewportChange = (ev: MediaQueryListEvent) => {
      if (!deviceModeManualRef.current) {
        setDeviceMode(ev.matches ? 'mobile' : 'desktop');
      }
    };
    mq.addEventListener('change', handleViewportChange);
    return () => mq.removeEventListener('change', handleViewportChange);
  }, []);

  const handleChangeDeviceMode = useCallback((mode: DeviceMode) => {
    deviceModeManualRef.current = true;
    setDeviceMode(mode);
  }, []);

  const handleOpenMobileSettings = useCallback((tab: SettingsSection = 'audio') => {
    setMobileSettingsSection(tab);
    setMobileSettingsOpen(true);
  }, []);

  const pushToast = useCallback(
    (message: string, level: ToastItem['level'] = 'info') => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      setToasts((prev) => [...prev.slice(-2), { id, message, level }]);
      window.setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 3600);
    },
    []
  );

  useEffect(() => {
    mountedRef.current = true;
    audioPlayerRef.current = new StreamingWavPlayer({
      onPlayingChange: (pid) => setPlayingMessageId(pid),
      onAutoplayBlocked: () => {
        pushToast('浏览器拦截了自动播报，请点击消息语音条播放', 'info');
      },
    });
    return () => {
      mountedRef.current = false;
      interactAbortRef.current?.abort();
      interactAbortRef.current = null;
      audioPlayerRef.current?.destroy();
      audioPlayerRef.current = null;
    };
  }, [pushToast]);

  useEffect(() => {
    if (status.muted) {
      audioPlayerRef.current?.stop();
    }
  }, [status.muted]);

  const handlePlayMessageAudio = useCallback((msg: ChatMessage) => {
    const chunks =
      msg.ttsAudioChunks && msg.ttsAudioChunks.length > 0
        ? msg.ttsAudioChunks
        : msg.ttsAudioB64
          ? [msg.ttsAudioB64]
          : [];
    if (chunks.length === 0) return;
    audioPlayerRef.current?.playAllChunks(msg.id, chunks);
  }, []);

  const handleStopAudio = useCallback(() => {
    audioPlayerRef.current?.stop();
  }, []);

  const synthesizeMessageTts = useCallback(
    async (msgId: string, text: string, forceBrowserPlay = false): Promise<string | null> => {
      const clean = text.trim();
      if (!clean || synthesizingIdsRef.current.has(msgId)) return null;
      synthesizingIdsRef.current.add(msgId);
      setMessages((prev) =>
        prev.map((m) =>
          m.id === msgId
            ? {
                ...m,
                ttsLoading: true,
                ttsStreaming: true,
                ttsError: undefined,
                ttsAudioChunks: [],
              }
            : m
        )
      );

      const collectedChunks: string[] = [];
      let firstTtfaMs: number | undefined;
      let startedPlayback = false;
      const shouldPlayLive = forceBrowserPlay || (autoTtsRef.current && !mutedRef.current);

      try {
        await consoleApi.streamTts(clean, {
          stream: true,
          speakOnRobot: false,
          onChunk: (ev) => {
            if (ev.type !== 'audio_chunk' || !ev.wav_b64) return;
            const b64 = ev.wav_b64;
            if (firstTtfaMs === undefined) {
              firstTtfaMs = ev.ttfa_ms ?? ev.elapsed_ms;
            }
            collectedChunks.push(b64);

            if (shouldPlayLive) {
              if (!startedPlayback) {
                startedPlayback = true;
                audioPlayerRef.current?.startSession(msgId);
              }
              audioPlayerRef.current?.enqueueWavB64(msgId, b64);
            }

            setMessages((prev) =>
              prev.map((m) =>
                m.id === msgId
                  ? {
                      ...m,
                      ttsLoading: false,
                      ttsStreaming: true,
                      ttsAudioChunks: [...collectedChunks],
                      ttsAudioB64: collectedChunks[0],
                      ttsTtfaMs: firstTtfaMs,
                      ttsError: undefined,
                    }
                  : m
              )
            );
          },
        });

        if (startedPlayback) {
          audioPlayerRef.current?.markStreamComplete();
        }
        setMessages((prev) =>
          prev.map((m) =>
            m.id === msgId
              ? {
                  ...m,
                  ttsLoading: false,
                  ttsStreaming: false,
                  ttsAudioChunks: collectedChunks.length > 0 ? collectedChunks : m.ttsAudioChunks,
                  ttsAudioB64: collectedChunks[0] || m.ttsAudioB64,
                  ttsTtfaMs: firstTtfaMs ?? m.ttsTtfaMs,
                  ttsError: collectedChunks.length > 0 ? undefined : '语音返回为空',
                }
              : m
          )
        );
        return collectedChunks[0] || null;
      } catch (err) {
        if (startedPlayback) {
          audioPlayerRef.current?.markStreamComplete();
        }
        const msg = err instanceof Error ? err.message : 'TTS 合成失败';
        setMessages((prev) =>
          prev.map((m) =>
            m.id === msgId
              ? { ...m, ttsLoading: false, ttsStreaming: false, ttsError: msg }
              : m
          )
        );
        return null;
      } finally {
        synthesizingIdsRef.current.delete(msgId);
      }
    },
    []
  );

  const mapDialogueItemToChat = useCallback((item: DialogueItem): ChatMessage => {
    return {
      id: `seq-${item.seq}`,
      seq: item.seq,
      role: item.role === 'user' ? 'visitor' : 'assistant',
      source: item.source,
      timestamp: formatClockTime(
        item.timestamp_s ? new Date(item.timestamp_s * 1000) : new Date()
      ),
      text: item.text,
      roomId: item.room_id,
      poiId: item.poi_id,
      isVoice: item.source === 'audio' && item.role === 'user',
      grounded: item.grounded,
      confidence: item.confidence,
      citations: item.citations,
      toolExecutions: item.tool_executions,
      latencyMs: item.latency_ms,
      ttftMs: item.ttft_ms,
      mockInference: item.mock_inference,
    };
  }, []);

  const refreshDialogueDates = useCallback(async () => {
    try {
      const data = await consoleApi.getDialogueDates();
      setTodayDate(data.today);
      setDialogueDates(data.dates);
      setSelectedDialogueDate((prev) => prev || data.today);
    } catch {
      // Ignore transient error
    }
  }, []);

  const syncDialogue = useCallback(
    async (allowAutoTts = true, dateOverride?: string) => {
      const targetDate = dateOverride ?? selectedDialogueDate;
      const isViewingPast = Boolean(todayDate && targetDate && targetDate !== todayDate);
      if (syncingDialogueRef.current || chatInFlightRef.current) return;
      if (isViewingPast && dateOverride === undefined) return;
      syncingDialogueRef.current = true;
      try {
        const since = dateOverride !== undefined ? 0 : lastSyncedSeqRef.current;
        const res = await consoleApi.getDialogue(since, targetDate);
        if (dateOverride !== undefined) {
          const mapped = res.items.map(mapDialogueItemToChat);
          setMessages(mapped);
          if (!todayDate || targetDate === todayDate) {
            lastSyncedSeqRef.current = res.latest_seq || 0;
          }
          return;
        }
        lastSyncedSeqRef.current = Math.max(lastSyncedSeqRef.current, res.latest_seq || 0);
        if (res.items.length === 0) return;

        const mapped = res.items.map(mapDialogueItemToChat);
        setMessages((prev) => {
          const seen = new Set(prev.map((m) => m.seq).filter((s): s is number => typeof s === 'number'));
          const fresh = mapped.filter((m) => m.seq === undefined || !seen.has(m.seq));
          if (fresh.length === 0) return prev;
          return [...prev, ...fresh];
        });
        void refreshDialogueDates();

        if (allowAutoTts && initialDialogueSyncedRef.current && autoTtsRef.current && !mutedRef.current) {
          const fsmSpoken = [...mapped]
            .reverse()
            .find((m) => m.role === 'assistant' && m.source === 'fsm' && m.text.trim().length > 0);
          if (fsmSpoken) {
            void synthesizeMessageTts(fsmSpoken.id, fsmSpoken.text);
          }
        }
      } catch {
        // Ignore transient dialogue sync error; status polling remains intact
      } finally {
        initialDialogueSyncedRef.current = true;
        syncingDialogueRef.current = false;
      }
    },
    [mapDialogueItemToChat, refreshDialogueDates, selectedDialogueDate, synthesizeMessageTts, todayDate]
  );

  const handleSelectDialogueDate = useCallback(
    (dateStr: string) => {
      setSelectedDialogueDate(dateStr);
      void syncDialogue(false, dateStr);
    },
    [syncDialogue]
  );

  const handleClearChat = useCallback(
    (dateStr = '', deleteAll = false) => {
      interactAbortRef.current?.abort();
      interactAbortRef.current = null;
      audioPlayerRef.current?.stop();
      setMessages([]);
      void consoleApi
        .clearDialogue(dateStr, deleteAll)
        .then(() => refreshDialogueDates())
        .catch(() => {
          // Ignore transient error when standalone offline
        });
      pushToast(deleteAll ? '已清空全部历史对话记录' : `已删除 ${dateStr || todayDate || '当天'} 对话记录`, 'info');
    },
    [pushToast, refreshDialogueDates, todayDate]
  );

  const applyStatusUpdate = useCallback(
    (nextStatus: RobotStatus) => {
      setStatus(nextStatus);
      setConnectionError(null);
      if (typeof nextStatus.speaker_volume === 'number') {
        setSpeakerVolume(Math.max(0, Math.min(100, Math.round(nextStatus.speaker_volume))));
      }
      if (!autoTtsUserOverriddenRef.current && typeof nextStatus.is_real_robot === 'boolean') {
        const wantBrowserTts = !nextStatus.is_real_robot;
        autoTtsRef.current = wantBrowserTts;
        setAutoTts(wantBrowserTts);
      }
      if (typeof nextStatus.builtin_voice_enabled === 'boolean') {
        const effMode =
          nextStatus.agent_effective_run_mode ||
          nextStatus.agent_run_mode ||
          (nextStatus.builtin_voice_enabled ? 'normal' : 'only_voice');
        setBuiltinVoice((prev) =>
          prev
            ? {
                ...prev,
                enabled: Boolean(nextStatus.builtin_voice_enabled),
                effective_mode: effMode,
                configured_mode: nextStatus.agent_run_mode || prev.configured_mode,
                agent_pid: nextStatus.agent_pid ?? prev.agent_pid,
              }
            : {
                supported: true,
                simulated: !nextStatus.is_real_robot,
                enabled: Boolean(nextStatus.builtin_voice_enabled),
                configured_mode: nextStatus.agent_run_mode || effMode,
                effective_mode: effMode,
                agent_pid: nextStatus.agent_pid ?? null,
              }
        );
      }
      const nextBuildId = String(nextStatus.console_build_id || '').trim();
      if (nextBuildId) {
        if (!initialBuildIdRef.current) {
          initialBuildIdRef.current = nextBuildId;
        } else if (nextBuildId !== initialBuildIdRef.current) {
          setConsoleUpdateAvailable(true);
        }
      }
      if (nextStatus.state !== prevStateRef.current) {
        prevStateRef.current = nextStatus.state;
      }
      const motionStatus = String(nextStatus.last_motion_status || '').trim();
      if (motionStatus !== prevMotionStatusRef.current) {
        prevMotionStatusRef.current = motionStatus;
        if (motionStatus.startsWith('aborted:') || motionStatus.startsWith('rejected:')) {
          pushToast(motionStatus, 'warn');
        }
      }
      if (
        nextStatus.autonomy_level ||
        typeof nextStatus.require_confirm_for_nav === 'boolean'
      ) {
        setAgentPolicy((prev) => ({
          ...(prev ?? {}),
          autonomy_level: nextStatus.autonomy_level ?? prev?.autonomy_level ?? 'L0_QA_ONLY',
          require_confirm_for_nav:
            nextStatus.require_confirm_for_nav ?? prev?.require_confirm_for_nav ?? true,
        }));
      }
      if (nextStatus.active_agent_task) {
        const partial = nextStatus.active_agent_task;
        setActiveAgentTask((prev) => {
          if (!prev || (partial.task_id && prev.task_id !== partial.task_id)) {
            return {
              task_id: partial.task_id || `task-${Date.now()}`,
              session_id: partial.session_id,
              goal: partial.goal || '自主任务',
              autonomy_level:
                partial.autonomy_level || nextStatus.autonomy_level || 'L0_QA_ONLY',
              status: partial.status || 'running',
              current_step: partial.current_step,
              max_steps: partial.max_steps,
              current_step_summary: partial.current_step_summary,
              subgoals: partial.subgoals ?? [],
              events: partial.events ?? [],
              started_at: partial.started_at,
              updated_at: partial.updated_at,
              finished_at: partial.finished_at,
              error: partial.error,
              summary: partial.summary,
            };
          }
          return {
            ...prev,
            ...partial,
            subgoals:
              Array.isArray(partial.subgoals) && partial.subgoals.length >= prev.subgoals.length
                ? partial.subgoals
                : prev.subgoals,
            events:
              Array.isArray(partial.events) && partial.events.length >= prev.events.length
                ? partial.events
                : prev.events,
          };
        });
      }
      if (
        typeof nextStatus.latest_dialogue_seq === 'number' &&
        nextStatus.latest_dialogue_seq > lastSyncedSeqRef.current
      ) {
        void syncDialogue(true);
      }
    },
    [pushToast, syncDialogue]
  );

  const fetchRooms = useCallback(async () => {
    try {
      const data = await consoleApi.getRooms();
      if (Array.isArray(data.rooms)) {
        setRooms(data.rooms);
      }
      if (Array.isArray(data.custom_routes)) {
        setCustomRoutes(data.custom_routes);
        setSelectedRouteId((prev) =>
          prev && data.custom_routes?.some((r) => r.route_id === prev) ? prev : ''
        );
      }
      if (data.standby_point) {
        setStandbyPoint(data.standby_point);
      }
      if (data.map_calibration) {
        setMapCalibration(data.map_calibration);
      }
    } catch {
      // Keep previous room list when backend is temporarily unreachable
    }
  }, []);

  const fetchStatus = useCallback(
    async (
      probeBrain = false,
      manualRetry = false
    ): Promise<
      | { ok: true; status: RobotStatus; clientRttMs: number }
      | { ok: false; error: string }
      | null
    > => {
      if (!manualRetry && statusInFlightRef.current) {
        return null;
      }
      if (!manualRetry) {
        statusInFlightRef.current = true;
      }
      const reqSeq = ++statusReqSeqRef.current;
      const t0 = performance.now();
      try {
        const nextStatus = await consoleApi.getStatus(probeBrain);
        if (!mountedRef.current || reqSeq < statusReqSeqRef.current) {
          return null;
        }
        const clientRttMs = Math.max(1, Math.round(performance.now() - t0));
        consecutivePollErrorsRef.current = 0;
        applyStatusUpdate(nextStatus);
        return { ok: true, status: nextStatus, clientRttMs };
      } catch (err) {
        consecutivePollErrorsRef.current += 1;
        const msg = err instanceof Error ? err.message : '无法连接后端服务';
        if (manualRetry || consecutivePollErrorsRef.current >= 2) {
          setConnectionError(msg);
        }
        return { ok: false, error: msg };
      } finally {
        if (!manualRetry) {
          statusInFlightRef.current = false;
        }
      }
    },
    [applyStatusUpdate]
  );

  const handleRetryConnection = useCallback(async () => {
    if (retryingConnection) return;
    setRetryingConnection(true);
    try {
      const res = await fetchStatus(true, true);
      if (res && res.ok) {
        const rtt =
          typeof res.status.brain_rtt_ms === 'number' && res.status.brain_rtt_ms > 0
            ? Math.round(res.status.brain_rtt_ms)
            : res.clientRttMs;
        const okMsg = `已恢复连接（延迟 ${rtt} ms）`;
        pushToast(okMsg, 'info');
      } else {
        const errMsg = res && !res.ok ? res.error : '连接超时或服务未响应';
        const failMsg = `重连失败：${errMsg}`;
        pushToast(failMsg, 'error');
      }
    } finally {
      setRetryingConnection(false);
    }
  }, [fetchStatus, pushToast, retryingConnection]);

  const fetchTtsConfig = useCallback(async () => {
    try {
      const cfg = await consoleApi.getTtsConfig();
      setTtsConfig(cfg);
    } catch {
      // Keep UI responsive even if backend TTS config is temporarily unreachable
    }
  }, []);

  const fetchBuiltinVoice = useCallback(async () => {
    try {
      const res = await consoleApi.getBuiltinVoice();
      setBuiltinVoice(res);
    } catch {
      // Keep UI responsive when soc2 is unreachable or in offline tests
    }
  }, []);

  const fetchWebSearchConfig = useCallback(async () => {
    try {
      const cfg = await consoleApi.getWebSearchConfig();
      setWebSearchConfig(cfg);
    } catch {
      // Keep UI responsive when brain server is unreachable
    }
  }, []);

  const fetchAgentPolicy = useCallback(async () => {
    try {
      const policy = await consoleApi.getAgentPolicy();
      setAgentPolicy(policy);
      if (policy.status) {
        applyStatusUpdate(policy.status);
      } else if (policy.autonomy_level) {
        setStatus((prev) => ({
          ...prev,
          autonomy_level: policy.autonomy_level,
          require_confirm_for_nav: policy.require_confirm_for_nav,
        }));
      }
    } catch {
      // Older backends without /api/agent/policy remain unaffected
    }
  }, [applyStatusUpdate]);

  const fetchRecentAgentTasks = useCallback(async () => {
    try {
      const res = await consoleApi.getRecentAgentTasks(10);
      const tasks = Array.isArray(res.tasks) ? res.tasks : [];
      setRecentAgentTasks(tasks);
      if (res.active_task) {
        setActiveAgentTask(res.active_task);
      } else if (!activeAgentTaskRef.current && tasks.length > 0) {
        setActiveAgentTask(tasks[0]);
      }
    } catch {
      // Older backends without /api/agent/tasks remain unaffected
    }
  }, []);

  const handleChangeAutonomyLevel = useCallback(
    async (level: AutonomyLevel) => {
      if (autonomyBusy) return;
      setAutonomyBusy(true);
      try {
        const res = await consoleApi.setAgentPolicy({ autonomy_level: level });
        setAgentPolicy(res);
        if (res.status) {
          applyStatusUpdate(res.status);
        } else {
          setStatus((prev) => ({
            ...prev,
            autonomy_level: res.autonomy_level ?? level,
            require_confirm_for_nav: res.require_confirm_for_nav,
          }));
        }
        const meta = getAutonomyOption(res.autonomy_level ?? level);
        pushToast(res.message || `已切换自主等级：${meta.badgeLabel}`, 'info');
      } catch (err) {
        pushToast(err instanceof Error ? err.message : '切换自主权限等级失败', 'error');
      } finally {
        setAutonomyBusy(false);
      }
    },
    [applyStatusUpdate, autonomyBusy, pushToast]
  );

  const handleCancelAgentTask = useCallback(
    async (taskId?: string) => {
      if (cancellingAgentTask) return;
      setCancellingAgentTask(true);
      const targetId = taskId || activeAgentTaskRef.current?.task_id;
      try {
        const res = await consoleApi.cancelAgentTask(targetId);
        if (res.status) {
          applyStatusUpdate(res.status);
        }
        if (res.task) {
          setActiveAgentTask(res.task);
        } else {
          setActiveAgentTask((prev) =>
            prev
              ? {
                  ...prev,
                  status: 'cancelled',
                  current_step_summary: '操作员已打断并接管',
                }
              : prev
          );
        }
        void fetchRecentAgentTasks();
        pushToast(res.message || '已打断当前 Agent 任务并接管控制权', 'warn');
      } catch (err) {
        pushToast(err instanceof Error ? err.message : '打断 Agent 任务失败', 'error');
      } finally {
        setCancellingAgentTask(false);
      }
    },
    [applyStatusUpdate, cancellingAgentTask, fetchRecentAgentTasks, pushToast]
  );

  const handleOpenAgentTrace = useCallback(() => {
    setChatDrawerTab('trace');
    setChatDrawerOpen(true);
  }, []);

  const handleUpdateWebSearch = useCallback(
    async (patch: { enabled?: boolean; default_city?: string }) => {
      if (webSearchBusy) return;
      setWebSearchBusy(true);
      try {
        const res = await consoleApi.updateWebSearchConfig(patch);
        setWebSearchConfig(res);
        if (res.status) {
          applyStatusUpdate(res.status);
        }
        const msg = res.enabled
          ? `已更新安全联网配置（默认城市：${res.default_city || '珠海'}）`
          : '已关闭联网查询（严格仅用本地知识库）';
        pushToast(msg, 'info');
      } catch (err) {
        const msg = err instanceof Error ? err.message : '更新联网配置失败';
        pushToast(msg, 'error');
      } finally {
        setWebSearchBusy(false);
      }
    },
    [applyStatusUpdate, pushToast, webSearchBusy]
  );

  const handleToggleWebSearch = useCallback(
    (enabled: boolean) => handleUpdateWebSearch({ enabled }),
    [handleUpdateWebSearch]
  );

  const handleChangeVolume = useCallback(
    async (vol: number) => {
      const clamped = Math.max(0, Math.min(100, Math.round(vol)));
      setSpeakerVolume(clamped);
      setVolumeBusy(true);
      try {
        const res = await consoleApi.setSpeakerVolume(clamped);
        if (typeof res.volume === 'number') {
          setSpeakerVolume(res.volume);
        }
        if (res.status) {
          applyStatusUpdate(res.status);
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : '调节扬声器音量失败';
        pushToast(msg, 'error');
      } finally {
        setVolumeBusy(false);
      }
    },
    [applyStatusUpdate, pushToast]
  );

  const handleToggleBuiltinVoice = useCallback(
    async (enabled: boolean) => {
      if (builtinVoiceBusy) return;
      setBuiltinVoiceBusy(true);
      try {
        const res = await consoleApi.setBuiltinVoice(enabled);
        setBuiltinVoice(res);
        if (res.status) {
          applyStatusUpdate(res.status);
        }
        const ok = res.success !== false;
        const msg =
          res.message ||
          (res.enabled
            ? '已开启机器人自带语音（normal · 原厂助手）'
            : '已关闭机器人自带语音（only_voice · 导览独占）');
        pushToast(msg, ok ? 'info' : 'warn');
      } catch (err) {
        const msg = err instanceof Error ? err.message : '切换机器人自带语音失败';
        pushToast(msg, 'error');
      } finally {
        setBuiltinVoiceBusy(false);
      }
    },
    [applyStatusUpdate, builtinVoiceBusy, pushToast]
  );

  const handleToggleAutoTts = useCallback(() => {
    autoTtsUserOverriddenRef.current = true;
    setAutoTts((v) => !v);
  }, []);

  const handleUpdateTtsConfig = useCallback(
    async (patch: TtsVoiceConfigUpdate) => {
      setTtsConfigSaving(true);
      try {
        const updated = await consoleApi.updateTtsConfig(patch);
        setTtsConfig(updated);
        const activePreset = updated.presets.find((p) => p.id === updated.preset_id);
        const presetLabel = activePreset?.label ?? (updated.preset_id === 'custom' ? '自定义语气' : updated.preset_id);
        const msg = `语音已更新：${presetLabel}（语速 ${updated.speed.toFixed(2)}x）`;
        pushToast(msg, 'info');
      } catch (err) {
        const msg = err instanceof Error ? err.message : '更新语音音色/语速失败';
        pushToast(msg, 'error');
      } finally {
        setTtsConfigSaving(false);
      }
    },
    [pushToast]
  );

  useEffect(() => {
    void fetchRooms();
    void fetchTtsConfig();
    void fetchBuiltinVoice();
    void fetchWebSearchConfig();
    void fetchAgentPolicy();
    void fetchRecentAgentTasks();
    void consoleApi.getSpeakerVolume().then((r) => {
      if (typeof r.volume === 'number') setSpeakerVolume(r.volume);
    }).catch(() => {});
    void refreshDialogueDates();
    void syncDialogue(false);
    void fetchStatus(true);

    const timer = window.setInterval(() => {
      pollCountRef.current += 1;
      const shouldProbe = pollCountRef.current % 4 === 0;
      void fetchStatus(shouldProbe);
    }, 1500);

    return () => window.clearInterval(timer);
  }, [fetchAgentPolicy, fetchBuiltinVoice, fetchRecentAgentTasks, fetchRooms, fetchTtsConfig, fetchWebSearchConfig, fetchStatus, refreshDialogueDates, syncDialogue]);

  const handleCommand = useCallback(
    async (cmd: CommandRequest) => {
      setBusyCommand(cmd.command);
      try {
        const res = await consoleApi.sendCommand(cmd);
        applyStatusUpdate(res.status);
        const msg = res.result?.message || `指令 ${cmd.command} 已执行`;
        if (cmd.command !== 'step') {
          pushToast(msg, res.result?.success === false ? 'warn' : 'info');
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : '指令执行失败';
        setConnectionError(msg);
        pushToast(msg, 'error');
      } finally {
        setBusyCommand(null);
      }
    },
    [applyStatusUpdate, pushToast]
  );

  const handleProbeBrain = async () => {
    await fetchStatus(true);
    pushToast('已完成 4090 链路探测', 'info');
  };

  const handleSwitchBrain = async (backend: BrainBackend, profile?: BrainProfile) => {
    try {
      const res = await consoleApi.switchBrain(backend, profile);
      if (res.status) {
        applyStatusUpdate(res.status);
      } else {
        await fetchStatus(true);
      }
      const msg = `大脑切换：${res.active_backend}${res.active_profile ? ` (${res.active_profile})` : ''}`;
      pushToast(msg, 'info');
    } catch (err) {
      const msg = err instanceof Error ? err.message : '模型档位切换失败';
      pushToast(msg, 'error');
    }
  };

  const handleSendText = async (params: {
    queryText: string;
    attachRecentFrames: boolean;
    imageB64?: string;
    imagePreviewUrl?: string;
    sessionId?: string;
    enableAgentLoop?: boolean;
  }) => {
    const visitorId = `v-${Date.now()}`;
    const tempAssistantId = `a-stream-${Date.now()}`;
    const shouldAutoTts = autoTtsRef.current && !mutedRef.current;
    const currentAutonomy: AutonomyLevel =
      statusRef.current.state === 'ESTOP'
        ? 'L0_QA_ONLY'
        : (statusRef.current.autonomy_level ?? agentPolicyRef.current?.autonomy_level ?? 'L0_QA_ONLY');
    const enableAgentLoop =
      params.enableAgentLoop ?? shouldEnableAgentLoop(params.queryText, currentAutonomy);
    const activeSessionId = params.sessionId || sessionIdRef.current;

    const visitorMsg: ChatMessage = {
      id: visitorId,
      role: 'visitor',
      source: 'chat',
      timestamp: formatClockTime(),
      text: params.queryText,
      imagePreviewUrl: params.imagePreviewUrl,
    };
    const placeholderAssistant: ChatMessage = {
      id: tempAssistantId,
      role: 'assistant',
      source: 'chat',
      timestamp: formatClockTime(),
      text: '',
      grounded: true,
      ttsLoading: shouldAutoTts,
      ttsStreaming: true,
      ttsAudioChunks: [],
    };
    setMessages((prev) => [...prev, visitorMsg, placeholderAssistant]);
    chatInFlightRef.current = true;
    setSendingChat(true);

    if (shouldAutoTts) {
      audioPlayerRef.current?.startSession(tempAssistantId);
    }

    const streamedChunks: string[] = [];
    let firstChunkMs: number | undefined;
    let receivedFinal = false;
    interactAbortRef.current?.abort();
    const streamController = new AbortController();
    interactAbortRef.current = streamController;

    try {
      await consoleApi.streamInteract(
        {
          query_text: params.queryText,
          attach_recent_frames: params.attachRecentFrames,
          image_b64: params.imageB64,
          enable_tts: shouldAutoTts,
          session_id: activeSessionId,
          enable_agent_loop: enableAgentLoop,
        },
        {
          signal: streamController.signal,
          onAgentEvent: (ev) => {
            setActiveAgentTask((prev) =>
              reduceAgentTraceEvent(prev, ev, params.queryText, currentAutonomy)
            );
          },
          onTextDelta: (ev) => {
            const rawDelta = ev.delta || '';
            const delta = rawDelta.replace(/\[\s*(?:EMOTION|GESTURE)\s*[:：]\s*[^\]]*?\]/gi, '');
            if (!delta) return;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId ? { ...m, text: `${m.text}${delta}` } : m
              )
            );
          },
          onAudioReset: () => {
            streamedChunks.length = 0;
            firstChunkMs = undefined;
            if (shouldAutoTts) {
              audioPlayerRef.current?.stop();
              audioPlayerRef.current?.startSession(tempAssistantId);
            }
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      ttsLoading: shouldAutoTts,
                      ttsAudioChunks: [],
                      ttsAudioB64: undefined,
                    }
                  : m
              )
            );
          },
          onAudioChunk: (ev) => {
            if (!ev.wav_b64) return;
            if (firstChunkMs === undefined) {
              firstChunkMs = Math.round(ev.elapsed_ms ?? ev.ttfa_ms ?? 0);
            }
            streamedChunks.push(ev.wav_b64);
            if (shouldAutoTts) {
              audioPlayerRef.current?.enqueueWavB64(tempAssistantId, ev.wav_b64);
            }
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      ttsLoading: false,
                      ttsStreaming: true,
                      ttsAudioChunks: [...streamedChunks],
                      ttsAudioB64: streamedChunks[0],
                      ttsTtfaMs: firstChunkMs,
                    }
                  : m
              )
            );
          },
          onFinal: (ev) => {
            if (!ev.brain || !ev.status) return;
            receivedFinal = true;
            const brain = ev.brain;
            if (ev.user_seq || ev.assistant_seq) {
              lastSyncedSeqRef.current = Math.max(
                lastSyncedSeqRef.current,
                ev.user_seq ?? 0,
                ev.assistant_seq ?? 0
              );
            }
            applyStatusUpdate(ev.status);
            if (!ev.status.active_agent_task) {
              setActiveAgentTask((prev) => {
                if (!prev || !isAgentTaskActive(prev)) return prev;
                return {
                  ...prev,
                  status: 'done',
                  summary: brain.reply_text || prev.summary,
                  finished_at: Date.now() / 1000,
                };
              });
            }
            if (enableAgentLoop) {
              void fetchRecentAgentTasks();
            }

            const finalAssistantId = ev.assistant_seq ? `seq-${ev.assistant_seq}` : tempAssistantId;
            if (shouldAutoTts) {
              audioPlayerRef.current?.renameSession(tempAssistantId, finalAssistantId);
              if (streamedChunks.length > 0) {
                audioPlayerRef.current?.markStreamComplete();
              } else if (!brain.tts_audio_b64) {
                audioPlayerRef.current?.stop();
              }
            }

            const finalMsg: ChatMessage = {
              id: finalAssistantId,
              seq: ev.assistant_seq,
              role: 'assistant',
              source: 'chat',
              timestamp: formatClockTime(),
              text: brain.reply_text,
              grounded: brain.grounded,
              confidence: brain.confidence,
              citations: brain.citations,
              toolExecutions: ev.tool_executions ?? [],
              latencyMs: brain.latency_ms,
              ttftMs: brain.metadata?.ttft_answer_ms,
              profile: brain.metadata?.profile,
              mockInference: brain.metadata?.mock_inference,
              framesAttached: brain.metadata?.frames_attached,
              ttsAudioB64: streamedChunks[0] || brain.tts_audio_b64,
              ttsAudioChunks:
                streamedChunks.length > 0
                  ? streamedChunks
                  : brain.tts_audio_b64
                    ? [brain.tts_audio_b64]
                    : [],
              ttsTtfaMs: firstChunkMs ?? brain.tts_ttfa_ms,
              ttsLoading: false,
              ttsStreaming: false,
              e2eAudioMs: brain.e2e_audio_ms,
            };

            setMessages((prev) => {
              const filtered = prev.filter(
                (m) =>
                  m.id !== tempAssistantId &&
                  !(ev.user_seq && m.seq === ev.user_seq && m.id !== visitorId) &&
                  !(ev.assistant_seq && m.seq === ev.assistant_seq)
              );
              return pruneAudioHistory([
                ...filtered.map((m) =>
                  m.id === visitorId && ev.user_seq ? { ...m, seq: ev.user_seq } : m
                ),
                finalMsg,
              ]);
            });

            if (shouldAutoTts && streamedChunks.length === 0 && !brain.tts_audio_b64 && brain.reply_text?.trim()) {
              audioPlayerRef.current?.stop();
              void synthesizeMessageTts(finalAssistantId, brain.reply_text);
            } else if (shouldAutoTts && streamedChunks.length === 0 && brain.tts_audio_b64) {
              audioPlayerRef.current?.playAllChunks(finalAssistantId, [brain.tts_audio_b64]);
            }
          },
        }
      );

      if (!receivedFinal && shouldAutoTts) {
        audioPlayerRef.current?.markStreamComplete();
      }
    } catch (err) {
      if (shouldAutoTts) {
        audioPlayerRef.current?.stop();
      }
      if (streamController.signal.aborted) {
        return;
      }
      const msg = err instanceof Error ? err.message : '多模态对话请求失败';
      pushToast(msg, 'error');
      setMessages((prev) =>
        prev.map((m) =>
          m.id === tempAssistantId
            ? {
                ...m,
                text: `通信异常：${msg}。请检查 4090 大脑服务状态或切换离线保底模式。`,
                grounded: false,
                mockInference: true,
                ttsLoading: false,
                ttsStreaming: false,
              }
            : m
        )
      );
    } finally {
      if (interactAbortRef.current === streamController) {
        interactAbortRef.current = null;
      }
      chatInFlightRef.current = false;
      setSendingChat(false);
    }
  };

  const handleSendAudio = async (params: {
    audio: Blob;
    fileName?: string;
    attachRecentFrames: boolean;
    imageB64?: string;
    imagePreviewUrl?: string;
  }) => {
    const tempId = `v-audio-${Date.now()}`;
    setMessages((prev) => [
      ...prev,
      {
        id: tempId,
        role: 'visitor',
        source: 'audio',
        timestamp: formatClockTime(),
        text: '正在语音识别 (ASR)...',
        isVoice: true,
        imagePreviewUrl: params.imagePreviewUrl,
      },
    ]);
    chatInFlightRef.current = true;
    setSendingChat(true);

    try {
      const res = await consoleApi.interactAudio({
        audio: params.audio,
        fileName: params.fileName,
        attachRecentFrames: params.attachRecentFrames,
        imageB64: params.imageB64,
        enableTts: autoTtsRef.current && !mutedRef.current,
      });
      if (res.user_seq || res.assistant_seq) {
        lastSyncedSeqRef.current = Math.max(
          lastSyncedSeqRef.current,
          res.user_seq ?? 0,
          res.assistant_seq ?? 0
        );
      }
      applyStatusUpdate(res.status);

      const assistantId = res.assistant_seq ? `seq-${res.assistant_seq}` : `a-audio-${Date.now()}`;
      setMessages((prev) => {
        const filtered = prev.filter(
          (m) =>
            !(res.user_seq && m.seq === res.user_seq && m.id !== tempId) &&
            !(res.assistant_seq && m.seq === res.assistant_seq)
        );
        return pruneAudioHistory([
          ...filtered.map((m) =>
            m.id === tempId
              ? {
                  ...m,
                  seq: res.user_seq,
                  text: res.brain.transcript || '（语音输入）',
                  asrMs: res.brain.asr_ms,
                }
              : m
          ),
          {
            id: assistantId,
            seq: res.assistant_seq,
            role: 'assistant',
            source: 'audio',
            timestamp: formatClockTime(),
            text: res.brain.reply_text,
            grounded: res.brain.grounded,
            confidence: res.brain.confidence,
            citations: res.brain.citations,
            toolExecutions: res.tool_executions,
            latencyMs: res.brain.latency_ms,
            ttftMs: res.brain.metadata?.ttft_answer_ms,
            profile: res.brain.metadata?.profile,
            mockInference: res.brain.metadata?.mock_inference,
            framesAttached: res.brain.metadata?.frames_attached,
            ttsAudioB64: res.brain.tts_audio_b64,
            ttsTtfaMs: res.brain.tts_ttfa_ms,
            e2eAudioMs: res.brain.e2e_audio_ms,
          },
        ]);
      });
      if (autoTtsRef.current && !mutedRef.current && res.brain.tts_audio_b64) {
        audioPlayerRef.current?.playAllChunks(assistantId, [res.brain.tts_audio_b64]);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : '音频交互失败';
      pushToast(msg, 'error');
      setMessages((prev) =>
        prev.map((m) => (m.id === tempId ? { ...m, text: `语音发送失败：${msg}` } : m))
      );
    } finally {
      chatInFlightRef.current = false;
      setSendingChat(false);
    }
  };

  const handleQuickRoomExplain = (room: RoomInfo) => {
    setChatDrawerOpen(true);
    void handleSendText({
      queryText: `请简明介绍 ${room.name}（${room.room_id}）的定位与主要亮点。`,
      attachRecentFrames: false,
    });
  };

  const handleSelectPage = useCallback((page: ConsolePageId) => {
    setActivePage(page);
    setChatDrawerOpen(false);
    window.history.replaceState(null, '', `#${page}`);
    try {
      window.localStorage.setItem('agibot_console_page', page);
    } catch {
      // Ignore storage restrictions
    }
  }, []);

  const handleOpenSettingsSection = useCallback(
    (sec: SettingsSection) => {
      setSettingsSection(sec);
      setSystemTab('settings');
      handleSelectPage('system');
    },
    [handleSelectPage]
  );

  const handleTaskModeChanged = useCallback(
    (mode: TaskMode) => {
      setStatus((prev) => ({ ...prev, task_mode: mode }));
      void fetchStatus(false);
    },
    [fetchStatus]
  );

  const isDesktop = deviceMode === 'desktop';
  const slam = useSlamLiveData({
    pollMonitor:
      !isDesktop ||
      activePage === 'tasks' ||
      activePage === 'mapping' ||
      activePage === 'navigation' ||
      activePage === 'space' ||
      activePage === 'system',
    backgroundMonitorMs: isDesktop ? 5000 : 4000,
    pollGrid:
      !isDesktop ||
      routeEditorOpen ||
      activePage === 'tasks' ||
      activePage === 'mapping' ||
      activePage === 'navigation' ||
      activePage === 'space',
    pollCloud: isDesktop && (activePage === 'mapping' || activePage === 'navigation'),
    pollCostmaps: isDesktop && (activePage === 'tasks' || activePage === 'mapping' || activePage === 'navigation'),
  });

  const mapReady = Boolean(
    slam.activeMapName ||
      slam.savedMaps.length > 0 ||
      (slam.monitor && slam.monitor.map_point_count >= 500) ||
      Boolean(slam.monitor?.bag_playback?.playing)
  );
  const connected = !connectionError && status.state !== 'CONNECTING';

  if (deviceMode === 'mobile') {
    return (
      <div className="min-h-screen console-backdrop flex flex-col text-slate-900 dark:text-slate-100">
        <div className="glass-panel mx-2.5 mt-2.5 rounded-2xl px-3 py-2 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <span className="w-7 h-7 rounded-xl btn-accent-grad text-xs font-extrabold flex items-center justify-center shrink-0">
              X2
            </span>
            <span className="text-xs font-bold truncate">灵犀 X2 移动控制台</span>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => handleChangeDeviceMode('desktop')}
              className="h-7 px-2.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/80 dark:bg-slate-800 text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer"
            >
              <Monitor className="w-3.5 h-3.5" />
              <span>桌面端</span>
            </button>
            <button
              type="button"
              onClick={() => void handleCommand({ command: status.state === 'ESTOP' ? 'clear_estop' : 'estop' })}
              className={`h-7 px-2.5 rounded-lg text-[11px] font-bold cursor-pointer ${
                status.state === 'ESTOP' ? 'bg-amber-500 text-slate-950' : 'bg-red-600 text-white'
              }`}
            >
              {status.state === 'ESTOP' ? '解除急停' : '急停'}
            </button>
          </div>
        </div>
        <main className="flex-1 p-2.5">
          <MobileFieldView
            darkMode={darkMode}
            slam={slam}
            status={status}
            rooms={rooms}
            customRoutes={customRoutes}
            selectedRouteId={selectedRouteId}
            onSelectRouteId={setSelectedRouteId}
            onOpenRouteEditor={() => setRouteEditorOpen(true)}
            standbyPoint={standbyPoint}
            mapCalibration={mapCalibration}
            messages={messages}
            dialogueDates={dialogueDates}
            todayDate={todayDate}
            selectedDialogueDate={selectedDialogueDate}
            onSelectDialogueDate={handleSelectDialogueDate}
            busyCommand={busyCommand}
            sendingChat={sendingChat}
            autoTts={autoTts}
            playingMessageId={playingMessageId}
            onPlayMessageAudio={handlePlayMessageAudio}
            onStopAudio={handleStopAudio}
            builtinVoice={builtinVoice}
            builtinVoiceBusy={builtinVoiceBusy}
            onToggleBuiltinVoice={handleToggleBuiltinVoice}
            webSearchConfig={webSearchConfig}
            webSearchBusy={webSearchBusy}
            onToggleWebSearch={handleToggleWebSearch}
            onToggleAutoTts={handleToggleAutoTts}
            onClearChat={handleClearChat}
            onRequestTts={synthesizeMessageTts}
            onCommand={handleCommand}
            onSwitchBrain={handleSwitchBrain}
            onProbeBrain={handleProbeBrain}
            onOpenSettings={handleOpenMobileSettings}
            onQuickRoomExplain={handleQuickRoomExplain}
            onSendText={handleSendText}
            onSendAudio={handleSendAudio}
            onNotify={pushToast}
            sessionId={sessionIdRef.current}
            activeAgentTask={activeAgentTask}
            recentAgentTasks={recentAgentTasks}
            agentPolicy={agentPolicy}
            cancellingAgentTask={cancellingAgentTask}
            onCancelAgentTask={handleCancelAgentTask}
            onSelectAgentTask={setActiveAgentTask}
            onRefreshAgentTasks={() => void fetchRecentAgentTasks()}
          />
        </main>
        <RouteEditorModal
          open={routeEditorOpen}
          darkMode={darkMode}
          slam={slam}
          rooms={rooms}
          customRoutes={customRoutes}
          onClose={() => setRouteEditorOpen(false)}
          onRoutesChanged={(nextRoutes, selectId) => {
            setCustomRoutes(nextRoutes);
            if (selectId !== undefined) setSelectedRouteId(selectId);
          }}
          onNotify={pushToast}
        />
        {mobileSettingsOpen && (
          <div
            data-testid="mobile-settings-modal"
            className="fixed inset-0 z-50 bg-slate-950/55 backdrop-blur-xs p-2.5 flex flex-col"
          >
            <div className="glass-panel rounded-2xl flex-1 min-h-0 flex flex-col overflow-hidden bg-white/95 dark:bg-slate-950/95">
              <div className="px-3.5 py-2.5 border-b border-slate-200/80 dark:border-slate-800 flex items-center justify-between shrink-0">
                <span className="text-sm font-bold text-slate-900 dark:text-slate-100">系统设置与控制</span>
                <button
                  type="button"
                  onClick={() => setMobileSettingsOpen(false)}
                  aria-label="关闭设置"
                  className="h-8 w-8 rounded-lg border border-slate-200 dark:border-slate-700 inline-flex items-center justify-center text-slate-600 dark:text-slate-300 cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              <div className="flex-1 min-h-0 p-2.5">
                <SettingsView
                  initialSection={mobileSettingsSection}
                  status={status}
                  speakerVolume={speakerVolume}
                  volumeBusy={volumeBusy}
                  ttsConfig={ttsConfig}
                  ttsConfigSaving={ttsConfigSaving}
                  builtinVoice={builtinVoice}
                  builtinVoiceBusy={builtinVoiceBusy}
                  webSearchConfig={webSearchConfig}
                  webSearchBusy={webSearchBusy}
                  dialogueDates={dialogueDates}
                  todayDate={todayDate}
                  selectedDialogueDate={selectedDialogueDate}
                  onChangeVolume={(v) => void handleChangeVolume(v)}
                  onToggleMute={() => void handleCommand({ command: status.muted ? 'unmute' : 'mute' })}
                  onUpdateTtsConfig={handleUpdateTtsConfig}
                  onRefreshTtsConfig={() => void fetchTtsConfig()}
                  onToggleBuiltinVoice={handleToggleBuiltinVoice}
                  onRefreshBuiltinVoice={() => void fetchBuiltinVoice()}
                  onUpdateWebSearch={(patch) => void handleUpdateWebSearch(patch)}
                  onSwitchBrain={handleSwitchBrain}
                  onSelectDialogueDate={(dateStr) => {
                    handleSelectDialogueDate(dateStr);
                    setMobileSettingsOpen(false);
                  }}
                  onDeleteDialogueDate={(dateStr) => handleClearChat(dateStr, false)}
                  onDeleteAllDialogues={() => handleClearChat('', true)}
                  onSceneChanged={() => {
                    void fetchRooms();
                    void slam.refreshMaps();
                    void slam.refreshMonitor();
                  }}
                  onStatusUpdate={applyStatusUpdate}
                  onNotify={pushToast}
                />
              </div>
            </div>
          </div>
        )}
        <ToastStack
          toasts={toasts}
          onDismiss={(id) => setToasts((prev) => prev.filter((t) => t.id !== id))}
        />
      </div>
    );
  }

  return (
    <div className="min-h-screen md:h-screen md:overflow-hidden console-backdrop p-2.5 sm:p-3 flex gap-3 text-slate-900 dark:text-slate-100">
      {/* Left Navigation Rail (ported from slam-autonav-console App.vue) */}
      <SidebarNav
        activePage={activePage}
        connected={connected}
        darkMode={darkMode}
        mapReady={mapReady}
        onSelectPage={handleSelectPage}
        onSetDarkMode={setDarkMode}
        onSwitchMobile={() => handleChangeDeviceMode('mobile')}
      />

      {/* Main Content Shell */}
      <div className="flex-1 min-w-0 flex flex-col gap-2.5 min-h-0">
        <TopStatusHeader
          activePage={activePage}
          status={status}
          connectionError={connectionError}
          chatDrawerOpen={chatDrawerOpen}
          chatCount={messages.length}
          speakerVolume={speakerVolume}
          volumeBusy={volumeBusy}
          busyCommand={busyCommand}
          retryingConnection={retryingConnection}
          consoleUpdateAvailable={consoleUpdateAvailable}
          onChangeVolume={(v) => void handleChangeVolume(v)}
          onToggleMute={() => void handleCommand({ command: status.muted ? 'unmute' : 'mute' })}
          onToggleLocomotion={(en) => void handleCommand({ command: 'set_locomotion_enabled', enabled: en })}
          onToggleGestures={(en) => void handleCommand({ command: 'set_gestures_enabled', enabled: en })}
          onQuickGesture={(gid) => void handleCommand({ command: 'play_gesture', poi_id: gid })}
          onToggleMotionRange={(unb) => void handleCommand({ command: 'set_unbounded_motion', enabled: unb })}
          onStopMotion={() => void handleCommand({ command: 'stop_motion' })}
          onToggleWakeMode={(req) => {
            void consoleApi
              .updateVoiceWakeConfig({ wake_word_required: req })
              .then((r) => {
                if (r.status) applyStatusUpdate(r.status);
                pushToast(r.message, 'info');
              })
              .catch((e) => pushToast(e instanceof Error ? e.message : '切换唤醒模式失败', 'error'));
          }}
          autonomyLevel={agentPolicy?.autonomy_level ?? status.autonomy_level}
          autonomyBusy={autonomyBusy}
          onChangeAutonomyLevel={(lvl) => void handleChangeAutonomyLevel(lvl)}
          agentRunning={isAgentTaskActive(activeAgentTask ?? status.active_agent_task)}
          onToggleChatDrawer={() => setChatDrawerOpen((v) => !v)}
          onTriggerEstop={() => void handleCommand({ command: 'estop' })}
          onClearEstop={() => void handleCommand({ command: 'clear_estop' })}
          onRetryConnection={() => void handleRetryConnection()}
        />
        <main className={`relative flex-1 min-h-0 overflow-hidden ${chatDrawerOpen ? 'xl:pr-[422px]' : ''}`}>
          {activePage === 'tasks' && (
            <TaskControlView
              darkMode={darkMode}
              slam={slam}
              status={status}
              rooms={rooms}
              customRoutes={customRoutes}
              selectedRouteId={selectedRouteId}
              standbyPoint={standbyPoint}
              mapCalibration={mapCalibration}
              busyCommand={busyCommand}
              onSelectRoute={setSelectedRouteId}
              onOpenRouteEditor={() => setRouteEditorOpen(true)}
              onCommand={handleCommand}
              onQuickRoomExplain={handleQuickRoomExplain}
              onOpenSettingsPresets={() => handleOpenSettingsSection('presets')}
              onJumpToNav={() => handleSelectPage('navigation')}
              onTaskModeChanged={handleTaskModeChanged}
              onNotify={pushToast}
              activeAgentTask={activeAgentTask}
              cancellingAgentTask={cancellingAgentTask}
              onCancelAgentTask={(tid) => void handleCancelAgentTask(tid)}
              onOpenAgentTrace={handleOpenAgentTrace}
            />
          )}

          {activePage === 'mapping' && (
            <MappingView
              darkMode={darkMode}
              status={status}
              slam={slam}
              onUnlockLocomotion={() => void handleCommand({ command: 'set_locomotion_enabled', enabled: true })}
              onLockLocomotion={() => void handleCommand({ command: 'set_locomotion_enabled', enabled: false })}
              onTriggerEstop={() => void handleCommand({ command: 'estop' })}
              onStatusUpdate={applyStatusUpdate}
              onRefreshRooms={fetchRooms}
              onGoToMaps={() => handleSelectPage('navigation')}
              onJumpToNav={() => handleSelectPage('navigation')}
              onCalibrationChanged={fetchRooms}
              onNotify={pushToast}
            />
          )}

          {activePage === 'navigation' && (
            <NavigationView
              darkMode={darkMode}
              status={status}
              rooms={rooms}
              mapCalibration={mapCalibration}
              slam={slam}
              onUnlockLocomotion={() => void handleCommand({ command: 'set_locomotion_enabled', enabled: true })}
              onLockLocomotion={() => void handleCommand({ command: 'set_locomotion_enabled', enabled: false })}
              onTriggerEstop={() => void handleCommand({ command: 'estop' })}
              onStatusUpdate={applyStatusUpdate}
              onNotify={pushToast}
            />
          )}

          {activePage === 'space' && (
            <SpaceKnowledgeView
              darkMode={darkMode}
              status={status}
              rooms={rooms}
              standbyPoint={standbyPoint}
              mapCalibration={mapCalibration}
              slam={slam}
              onRefreshRooms={fetchRooms}
              onOpenRouteEditor={() => setRouteEditorOpen(true)}
              onGoToMapping={() => handleSelectPage('mapping')}
              onNotify={pushToast}
            />
          )}

          {activePage === 'system' && (
            <div className="h-full min-h-0 flex flex-col gap-2.5">
              <div className="flex items-center gap-2 shrink-0">
                <div className="inline-flex p-1 rounded-xl glass-panel gap-1">
                  <button
                    type="button"
                    data-testid="system-tab-monitor"
                    onClick={() => setSystemTab('monitor')}
                    className={`px-3 py-1 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer transition ${
                      systemTab === 'monitor'
                        ? 'bg-cyan-600 text-white shadow-xs'
                        : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                    }`}
                  >
                    <Activity className="w-3.5 h-3.5" />
                    <span>系统监控</span>
                  </button>
                  <button
                    type="button"
                    data-testid="system-tab-settings"
                    onClick={() => setSystemTab('settings')}
                    className={`px-3 py-1 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer transition ${
                      systemTab === 'settings'
                        ? 'bg-cyan-600 text-white shadow-xs'
                        : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                    }`}
                  >
                    <SettingsIcon className="w-3.5 h-3.5" />
                    <span>系统设置</span>
                  </button>
                  <button
                    type="button"
                    data-testid="system-tab-asr"
                    onClick={() => setSystemTab('asr')}
                    className={`px-3 py-1 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer transition ${
                      systemTab === 'asr'
                        ? 'bg-cyan-600 text-white shadow-xs'
                        : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                    }`}
                  >
                    <Mic className="w-3.5 h-3.5" />
                    <span>语音诊断</span>
                  </button>
                </div>
              </div>

              <div className="flex-1 min-h-0">
                {systemTab === 'monitor' && (
                  <MonitorView
                    status={status}
                    monitor={slam.monitor}
                    onRefresh={() => void slam.refreshMonitor()}
                  />
                )}
                {systemTab === 'settings' && (
                  <SettingsView
                    initialSection={settingsSection}
                    status={status}
                    speakerVolume={speakerVolume}
                    volumeBusy={volumeBusy}
                    ttsConfig={ttsConfig}
                    ttsConfigSaving={ttsConfigSaving}
                    builtinVoice={builtinVoice}
                    builtinVoiceBusy={builtinVoiceBusy}
                    webSearchConfig={webSearchConfig}
                    webSearchBusy={webSearchBusy}
                    dialogueDates={dialogueDates}
                    todayDate={todayDate}
                    selectedDialogueDate={selectedDialogueDate}
                    onChangeVolume={(v) => void handleChangeVolume(v)}
                    onToggleMute={() => void handleCommand({ command: status.muted ? 'unmute' : 'mute' })}
                    onUpdateTtsConfig={handleUpdateTtsConfig}
                    onRefreshTtsConfig={() => void fetchTtsConfig()}
                    onToggleBuiltinVoice={handleToggleBuiltinVoice}
                    onRefreshBuiltinVoice={() => void fetchBuiltinVoice()}
                    onUpdateWebSearch={(patch) => void handleUpdateWebSearch(patch)}
                    onSwitchBrain={handleSwitchBrain}
                    onSelectDialogueDate={(dateStr) => {
                      handleSelectDialogueDate(dateStr);
                      setChatDrawerOpen(true);
                    }}
                    onDeleteDialogueDate={(dateStr) => handleClearChat(dateStr, false)}
                    onDeleteAllDialogues={() => handleClearChat('', true)}
                    onSceneChanged={() => {
                      void fetchRooms();
                      void slam.refreshMaps();
                      void slam.refreshMonitor();
                    }}
                    onStatusUpdate={applyStatusUpdate}
                    onNotify={pushToast}
                  />
                )}
                {systemTab === 'asr' && <AsrDiagnosticPanel />}
              </div>
            </div>
          )}

          {/* Right Floating Overlay Multimodal Chat Drawer */}
          <AnimatePresence>
            {chatDrawerOpen && (
              <motion.div
                data-testid="multimodal-chat-drawer"
                initial={{ opacity: 0, x: 28 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: 28 }}
                transition={{ duration: 0.18 }}
                className="fixed md:absolute right-0 top-0 bottom-0 z-30 w-[410px] max-w-[92vw] shadow-2xl rounded-2xl overflow-hidden bg-white/95 dark:bg-slate-950/95 ring-1 ring-slate-200/90 dark:ring-slate-700/80"
              >
                <div className="w-full h-full">
                  <MultimodalChatPanel
                    status={status}
                    messages={messages}
                    sending={sendingChat}
                    autoTts={autoTts}
                    playingMessageId={playingMessageId}
                    onPlayMessageAudio={handlePlayMessageAudio}
                    onStopAudio={handleStopAudio}
                    onToggleAutoTts={handleToggleAutoTts}
                    onClearChat={handleClearChat}
                    dialogueDates={dialogueDates}
                    todayDate={todayDate}
                    selectedDialogueDate={selectedDialogueDate}
                    onSelectDialogueDate={handleSelectDialogueDate}
                    onRequestTts={synthesizeMessageTts}
                    onSwitchBrain={handleSwitchBrain}
                    onSendText={handleSendText}
                    onSendAudio={handleSendAudio}
                    onNotify={pushToast}
                    compactDrawer
                    onCloseDrawer={() => setChatDrawerOpen(false)}
                    activeTab={chatDrawerTab}
                    onChangeTab={setChatDrawerTab}
                    sessionId={sessionIdRef.current}
                    activeAgentTask={activeAgentTask}
                    recentAgentTasks={recentAgentTasks}
                    agentPolicy={agentPolicy}
                    cancellingAgentTask={cancellingAgentTask}
                    onCancelAgentTask={handleCancelAgentTask}
                    onSelectAgentTask={setActiveAgentTask}
                    onRefreshAgentTasks={() => void fetchRecentAgentTasks()}
                  />
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </main>

        <BottomStatusBar
          status={status}
          monitor={slam.monitor}
          connected={connected}
          onStopMotion={() => {
            void consoleApi.cancelNav().catch(() => {});
            void handleCommand({ command: 'stop_motion' });
          }}
          activeAgentTask={activeAgentTask}
          cancellingAgentTask={cancellingAgentTask}
          onCancelAgentTask={(tid) => void handleCancelAgentTask(tid)}
          onOpenAgentTrace={handleOpenAgentTrace}
        />
      </div>

      <RouteEditorModal
        open={routeEditorOpen}
        darkMode={darkMode}
        slam={slam}
        rooms={rooms}
        customRoutes={customRoutes}
        onClose={() => setRouteEditorOpen(false)}
        onRoutesChanged={(nextRoutes, selectId) => {
          setCustomRoutes(nextRoutes);
          if (selectId !== undefined) setSelectedRouteId(selectId);
        }}
        onNotify={pushToast}
      />

      <ToastStack
        toasts={toasts}
        onDismiss={(id) => setToasts((prev) => prev.filter((t) => t.id !== id))}
      />
    </div>
  );
}
