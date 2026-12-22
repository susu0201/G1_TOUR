import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Bot,
  Calendar,
  Camera,
  CameraOff,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Eye,
  FileAudio,
  Image as ImageIcon,
  Loader2,
  MessageSquare,
  Mic,
  MicOff,
  Play,
  Send,
  ShieldAlert,
  Square,
  Trash2,
  User,
  Volume2,
  VolumeX,
  Wrench,
  X,
  Zap,
} from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import type {
  AgentPolicyState,
  AgentTaskState,
  BrainBackend,
  BrainProfile,
  ChatMessage,
  DialogueDateSummary,
  RobotStatus,
  VisionSamplerStats,
} from '../types/console';
import { PROFILE_OPTIONS } from '../domain/labData';
import {
  formatToolExecutionSummary,
  parseSafeMarkdown,
} from '../utils/consoleHelpers';
import { isAgentTaskActive, shouldEnableAgentLoop } from '../utils/agentTrace';
import { blobToWav16k } from '../utils/wavEncoder';
import { consoleApi } from '../services/api';
import { AgentTracePanel } from './AgentTracePanel';

interface MultimodalChatPanelProps {
  status: RobotStatus;
  messages: ChatMessage[];
  sending: boolean;
  autoTts: boolean;
  playingMessageId?: string | null;
  onPlayMessageAudio?: (msg: ChatMessage) => void;
  onStopAudio?: () => void;
  onToggleAutoTts: () => void;
  onClearChat: (dateStr?: string, deleteAll?: boolean) => void;
  dialogueDates?: DialogueDateSummary[];
  todayDate?: string;
  selectedDialogueDate?: string;
  onSelectDialogueDate?: (dateStr: string) => void;
  onRequestTts?: (msgId: string, text: string, forceBrowserPlay?: boolean) => Promise<string | null>;
  onSwitchBrain: (backend: BrainBackend, profile?: BrainProfile) => Promise<void>;
  onSendText: (params: {
    queryText: string;
    attachRecentFrames: boolean;
    imageB64?: string;
    imagePreviewUrl?: string;
    sessionId?: string;
    enableAgentLoop?: boolean;
  }) => Promise<void>;
  onSendAudio: (params: {
    audio: Blob;
    fileName?: string;
    attachRecentFrames: boolean;
    imageB64?: string;
    imagePreviewUrl?: string;
  }) => Promise<void>;
  onNotify: (message: string, level?: 'info' | 'warn' | 'error') => void;
  compactDrawer?: boolean;
  onCloseDrawer?: () => void;
  activeTab?: 'chat' | 'trace';
  onChangeTab?: (tab: 'chat' | 'trace') => void;
  sessionId?: string;
  activeAgentTask?: AgentTaskState | null;
  recentAgentTasks?: AgentTaskState[];
  agentPolicy?: AgentPolicyState | null;
  cancellingAgentTask?: boolean;
  onCancelAgentTask?: (taskId?: string) => Promise<void> | void;
  onSelectAgentTask?: (task: AgentTaskState) => void;
  onRefreshAgentTasks?: () => void;
}

const BACKEND_OPTIONS: { value: BrainBackend; label: string }[] = [
  { value: 'local_omni', label: 'local_omni (4090)' },
  { value: 'cloud_api', label: 'cloud_api (云端 API)' },
  { value: 'offline_fallback', label: 'offline_fallback' },
];

function SafeMarkdownContent({ text }: { text: string }) {
  const blocks = parseSafeMarkdown(text);
  return (
    <div className="space-y-1.5 text-[13.5px] leading-relaxed text-slate-800 dark:text-slate-100">
      {blocks.map((block, idx) => {
        const renderedSegments = block.segments.map((seg, sIdx) => {
          if (seg.type === 'bold') {
            return (
              <strong key={sIdx} className="font-semibold text-slate-950 dark:text-white">
                {seg.value}
              </strong>
            );
          }
          if (seg.type === 'code') {
            return (
              <code
                key={sIdx}
                className="px-1.5 py-0.5 mx-0.5 rounded bg-slate-200/80 dark:bg-slate-800 font-mono text-[12px] text-cyan-800 dark:text-cyan-300"
              >
                {seg.value}
              </code>
            );
          }
          return <span key={sIdx}>{seg.value}</span>;
        });

        if (block.type === 'list-item') {
          return (
            <div key={idx} className="flex items-start gap-2 pl-1">
              <span className="mt-2 w-1.5 h-1.5 rounded-full bg-cyan-500 shrink-0" />
              <div>{renderedSegments}</div>
            </div>
          );
        }
        return <p key={idx}>{renderedSegments}</p>;
      })}
    </div>
  );
}

export function MultimodalChatPanel({
  status,
  messages,
  sending,
  autoTts,
  playingMessageId: externalPlayingMessageId,
  onPlayMessageAudio,
  onStopAudio,
  onToggleAutoTts,
  onClearChat,
  dialogueDates,
  todayDate,
  selectedDialogueDate,
  onSelectDialogueDate,
  onRequestTts,
  onSwitchBrain,
  onSendText,
  onSendAudio,
  onNotify,
  compactDrawer = false,
  onCloseDrawer,
  activeTab: controlledTab,
  onChangeTab,
  sessionId,
  activeAgentTask = null,
  recentAgentTasks = [],
  agentPolicy = null,
  cancellingAgentTask = false,
  onCancelAgentTask,
  onSelectAgentTask,
  onRefreshAgentTasks,
}: MultimodalChatPanelProps) {
  const [internalTab, setInternalTab] = useState<'chat' | 'trace'>('chat');
  const currentTab = controlledTab ?? internalTab;
  const setCurrentTab = (next: 'chat' | 'trace') => {
    if (onChangeTab) onChangeTab(next);
    else setInternalTab(next);
  };
  const [localCancelling, setLocalCancelling] = useState(false);
  const localSessionIdRef = useRef<string>(
    sessionId || `console-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`
  );
  const effectiveSessionId = sessionId || localSessionIdRef.current;
  const effectiveAutonomy =
    status.state === 'ESTOP'
      ? 'L0_QA_ONLY'
      : (status.autonomy_level ?? agentPolicy?.autonomy_level ?? 'L0_QA_ONLY');
  const effectiveAgentTask: AgentTaskState | null =
    activeAgentTask ??
    (status.active_agent_task
      ? {
          task_id: status.active_agent_task.task_id || 'active-task',
          goal: status.active_agent_task.goal || '自主任务',
          autonomy_level: status.active_agent_task.autonomy_level || effectiveAutonomy,
          status: status.active_agent_task.status || 'running',
          current_step: status.active_agent_task.current_step,
          max_steps: status.active_agent_task.max_steps,
          current_step_summary: status.active_agent_task.current_step_summary,
          subgoals: status.active_agent_task.subgoals ?? [],
          events: status.active_agent_task.events ?? [],
        }
      : null);
  const isAgentStepActive = isAgentTaskActive(effectiveAgentTask);

  const [inputText, setInputText] = useState('');
  const [pendingImage, setPendingImage] = useState<{ b64: string; previewUrl: string } | null>(null);
  const [expandedCitations, setExpandedCitations] = useState<Record<string, boolean>>({});
  const [switchingBrain, setSwitchingBrain] = useState(false);

  const [isRecording, setIsRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const recordTimerRef = useRef<number | null>(null);
  const pendingCaptureOptsRef = useRef<{
    attachRecentFrames: boolean;
    imageB64?: string;
    imagePreviewUrl?: string;
  }>({ attachRecentFrames: false });

  const [cameraActive, setCameraActive] = useState(false);
  const [useRobotVision, setUseRobotVision] = useState(true);
  const [pipCollapsed, setPipCollapsed] = useState(false);
  const [confirmClearAll, setConfirmClearAll] = useState(false);
  const [cameraSimulated, setCameraSimulated] = useState(false);
  const [visionStats, setVisionStats] = useState<VisionSamplerStats>({
    accepted_frames: 0,
    dropped_frames: 0,
    ring_buffer_len: 0,
    current_target_fps: 0.5,
    boost_active: false,
  });
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const samplerTimerRef = useRef<number | null>(null);
  const mountedRef = useRef(true);
  const cameraSessionRef = useRef(0);
  const sendAudioRef = useRef(onSendAudio);
  sendAudioRef.current = onSendAudio;

  const playingMessageId = externalPlayingMessageId ?? null;

  const imageInputRef = useRef<HTMLInputElement | null>(null);
  const audioInputRef = useRef<HTMLInputElement | null>(null);
  const timelineContainerRef = useRef<HTMLDivElement | null>(null);

  const hasMediaDevices =
    typeof navigator !== 'undefined' &&
    Boolean(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);

  const currentProfile = (status.active_profile || 'modular_bonsai_27b_nothink') as BrainProfile;

  const isOfflineMode =
    status.active_backend === 'offline_fallback' || status.brain_link_state === 'OFFLINE_FALLBACK';
  const modeDisplay = isOfflineMode
    ? { label: '离线降级', dot: 'bg-amber-500', text: 'text-amber-700 dark:text-amber-400' }
    : status.brain_mode === 'live_gpu_inference'
      ? { label: 'Live GPU', dot: 'bg-emerald-500', text: 'text-emerald-700 dark:text-emerald-400' }
      : status.brain_mode === 'rag_dry_run'
        ? { label: 'Dry-Run 模拟', dot: 'bg-amber-500', text: 'text-amber-700 dark:text-amber-400' }
        : { label: '已连接', dot: 'bg-emerald-500', text: 'text-emerald-700 dark:text-emerald-400' };

  useEffect(() => {
    if (messages.length === 0 && !sending) return;
    const container = timelineContainerRef.current;
    if (container) {
      container.scrollTo({ top: container.scrollHeight, behavior: 'smooth' });
    }
  }, [messages.length, sending]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      cameraSessionRef.current += 1;
      stopCameraSampler();
      if (recordTimerRef.current) {
        window.clearInterval(recordTimerRef.current);
        recordTimerRef.current = null;
      }
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
        try {
          mediaRecorderRef.current.stop();
        } catch {
          // Ignore recorder stop errors on unmount
        }
      }
      if (micStreamRef.current) {
        micStreamRef.current.getTracks().forEach((t) => t.stop());
        micStreamRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (cameraActive && !pipCollapsed && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
    }
  }, [cameraActive, pipCollapsed]);

  const stopTtsAudio = () => {
    onStopAudio?.();
  };

  const handleReplayMessage = (msg: ChatMessage) => {
    onPlayMessageAudio?.(msg);
  };

  const pushSampleFrame = async (isHd = false, triggerBoost = false) => {
    if (!videoRef.current || !canvasRef.current || videoRef.current.readyState < 2) {
      return;
    }
    const canvas = canvasRef.current;
    canvas.width = isHd ? 640 : 320;
    canvas.height = isHd ? 360 : 180;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
    const frameB64 = canvas.toDataURL('image/jpeg', isHd ? 0.85 : 0.65).split(',')[1] || '';
    if (!frameB64) return;
    try {
      const res = await consoleApi.pushVisionFrame({
        image_b64: frameB64,
        is_hd: isHd,
        trigger_boost: triggerBoost,
        reason: triggerBoost ? 'manual_hd_boost' : 'periodic_sampler',
      });
      if (mountedRef.current) {
        setVisionStats(res.stats);
      }
    } catch {
      // Silent background sampler drop
    }
  };

  const startCameraSampler = async () => {
    const sessionId = ++cameraSessionRef.current;
    setCameraActive(true);
    setPipCollapsed(false);

    if (hasMediaDevices) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 640, height: 360, facingMode: 'environment' },
          audio: false,
        });
        if (!mountedRef.current || cameraSessionRef.current !== sessionId) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        setCameraSimulated(false);
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      } catch {
        if (!mountedRef.current || cameraSessionRef.current !== sessionId) return;
        setCameraSimulated(true);
        onNotify('未检测到可用摄像头权限，请检查浏览器权限或使用图片上传', 'info');
      }
    } else {
      setCameraSimulated(true);
      onNotify('当前非 HTTPS 局域网环境，无法开启本地浏览器摄像头，可使用真机视觉或图片上传', 'info');
    }

    if (!mountedRef.current || cameraSessionRef.current !== sessionId) return;
    void pushSampleFrame(false, false);
    if (samplerTimerRef.current) window.clearInterval(samplerTimerRef.current);
    samplerTimerRef.current = window.setInterval(() => {
      void pushSampleFrame(false, false);
    }, 1500);
  };

  const stopCameraSampler = () => {
    cameraSessionRef.current += 1;
    if (samplerTimerRef.current) {
      window.clearInterval(samplerTimerRef.current);
      samplerTimerRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
    setCameraSimulated(false);
  };

  const robotVisionReady = Boolean(status.is_real_robot || status.vision_frames_available);
  const effectiveAttachFrames = cameraActive || (robotVisionReady && useRobotVision);

  const handleToggleRecording = async () => {
    if (isRecording) {
      pendingCaptureOptsRef.current = {
        attachRecentFrames: effectiveAttachFrames,
        imageB64: pendingImage?.b64,
        imagePreviewUrl: pendingImage?.previewUrl,
      };
      mediaRecorderRef.current?.stop();
      setIsRecording(false);
      if (recordTimerRef.current) {
        window.clearInterval(recordTimerRef.current);
        recordTimerRef.current = null;
      }
      return;
    }

    if (!hasMediaDevices) {
      onNotify('非 HTTPS 环境无法直接调用麦克风，请点击上传 WAV 音频', 'warn');
      audioInputRef.current?.click();
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!mountedRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      micStreamRef.current = stream;
      const recorder = new MediaRecorder(stream);
      audioChunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) audioChunksRef.current.push(ev.data);
      };
      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        if (micStreamRef.current === stream) {
          micStreamRef.current = null;
        }
        if (!mountedRef.current) return;
        const rawBlob = new Blob(audioChunksRef.current, {
          type: recorder.mimeType || 'audio/webm',
        });
        if (rawBlob.size > 0) {
          const opts = pendingCaptureOptsRef.current;
          setPendingImage(null);
          void blobToWav16k(rawBlob).then((wavBlob) => {
            if (!mountedRef.current) return;
            return sendAudioRef.current({
              audio: wavBlob,
              fileName: wavBlob.type === 'audio/wav' ? 'voice_recording.wav' : 'voice_recording.webm',
              attachRecentFrames: opts.attachRecentFrames,
              imageB64: opts.imageB64,
              imagePreviewUrl: opts.imagePreviewUrl,
            });
          });
        }
      };
      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecordSeconds(0);
      setIsRecording(true);
      recordTimerRef.current = window.setInterval(() => {
        setRecordSeconds((s) => s + 1);
      }, 1000);
    } catch {
      onNotify('无法获取麦克风权限，可点击旁边的音频上传按钮提交 WAV', 'warn');
    }
  };

  const handleImageFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      onNotify('请选择有效的图片文件', 'warn');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = typeof reader.result === 'string' ? reader.result : '';
      const b64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : '';
      if (b64) {
        setPendingImage({ b64, previewUrl: dataUrl });
      }
    };
    reader.readAsDataURL(file);
  };

  const handleAudioFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    const imgToSend = pendingImage;
    setPendingImage(null);
    void onSendAudio({
      audio: file,
      fileName: file.name,
      attachRecentFrames: effectiveAttachFrames,
      imageB64: imgToSend?.b64,
      imagePreviewUrl: imgToSend?.previewUrl,
    });
  };

  const handleSubmitText = async (overrideQuery?: string) => {
    const text = (overrideQuery ?? inputText).trim();
    if ((!text && !pendingImage) || sending) return;
    if (!overrideQuery) {
      setInputText('');
    }
    const imgToSend = pendingImage;
    setPendingImage(null);
    const queryText = text || '请结合当前画面进行分析';
    const enableAgentLoop = shouldEnableAgentLoop(queryText, effectiveAutonomy);
    await onSendText({
      queryText,
      attachRecentFrames: effectiveAttachFrames,
      imageB64: imgToSend?.b64,
      imagePreviewUrl: imgToSend?.previewUrl,
      sessionId: effectiveSessionId,
      enableAgentLoop,
    });
  };

  const handleCancelAgent = async (taskId?: string) => {
    if (onCancelAgentTask) {
      await onCancelAgentTask(taskId);
      return;
    }
    setLocalCancelling(true);
    try {
      const res = await consoleApi.cancelAgentTask(taskId);
      onNotify(res.message || '已打断 Agent 任务并接管控制权', 'warn');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '打断任务失败', 'error');
    } finally {
      setLocalCancelling(false);
    }
  };

  const handleProfileChange = async (profile: BrainProfile) => {
    setSwitchingBrain(true);
    try {
      await onSwitchBrain(
        status.active_backend === 'offline_fallback' ? 'local_omni' : status.active_backend,
        profile
      );
    } finally {
      setSwitchingBrain(false);
    }
  };

  const handleBackendChange = async (backend: BrainBackend) => {
    setSwitchingBrain(true);
    try {
      await onSwitchBrain(backend, backend === 'local_omni' ? currentProfile : undefined);
    } finally {
      setSwitchingBrain(false);
    }
  };

  return (
    <section
      aria-label="多模态对话与音视频交互台"
      className="glass-panel rounded-2xl flex flex-col min-h-[540px] lg:min-h-0 lg:h-full overflow-hidden"
    >
      {/* 1. Panel Header: 2-Pill Tab Toggle + Model & Backend Switch Bar */}
      <div className="px-3.5 py-2 border-b border-slate-200/75 dark:border-slate-800/80 space-y-2 bg-white/40 dark:bg-slate-900/40 shrink-0">
        <div className="flex items-center justify-between gap-2">
          <div
            role="tablist"
            aria-label="交互面板视图切换"
            className="inline-flex items-center p-0.5 rounded-xl bg-slate-200/75 dark:bg-slate-800/85 border border-slate-300/60 dark:border-slate-700/80 shrink-0"
          >
            <button
              type="button"
              role="tab"
              aria-selected={currentTab === 'chat'}
              data-testid="chat-panel-tab-chat"
              onClick={() => setCurrentTab('chat')}
              className={`h-7 px-2.5 rounded-[9px] text-xs font-semibold inline-flex items-center gap-1.5 transition cursor-pointer ${
                currentTab === 'chat'
                  ? 'bg-white dark:bg-slate-900 text-cyan-700 dark:text-cyan-300 shadow-xs'
                  : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
              }`}
            >
              <MessageSquare className="w-3.5 h-3.5" />
              <span>对话</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={currentTab === 'trace'}
              data-testid="chat-panel-tab-trace"
              onClick={() => setCurrentTab('trace')}
              className={`h-7 px-2.5 rounded-[9px] text-xs font-semibold inline-flex items-center gap-1.5 transition cursor-pointer ${
                currentTab === 'trace'
                  ? 'bg-white dark:bg-slate-900 text-cyan-700 dark:text-cyan-300 shadow-xs'
                  : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
              }`}
            >
              <Activity className="w-3.5 h-3.5" />
              <span>Agent 轨迹</span>
              {isAgentStepActive && (
                <span
                  data-testid="agent-trace-live-badge"
                  className="relative flex h-2 w-2"
                  title="Agent 正在执行步骤"
                >
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-cyan-400 opacity-75" />
                  <span className="relative inline-flex rounded-full h-2 w-2 bg-cyan-500" />
                </span>
              )}
            </button>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {playingMessageId && (
              <button
                type="button"
                onClick={stopTtsAudio}
                className="min-h-[28px] px-2 rounded-lg bg-rose-500/15 border border-rose-500/40 text-rose-700 dark:text-rose-300 text-xs font-medium inline-flex items-center gap-1 cursor-pointer whitespace-nowrap"
              >
                <Square className="w-3 h-3 fill-current" />
                <span>停播</span>
              </button>
            )}

            <button
              type="button"
              onClick={onToggleAutoTts}
              aria-pressed={autoTts}
              title={
                status.is_real_robot
                  ? '真机模式默认仅机器人实体出声（网页静音防双播）；点击可同时在电脑/手机网页旁听'
                  : '切换是否在浏览器自动播报语音回复'
              }
              className={`min-h-[28px] px-2 rounded-lg border text-[11.5px] font-medium inline-flex items-center gap-1 transition-colors cursor-pointer whitespace-nowrap ${
                autoTts
                  ? 'bg-cyan-500/12 border-cyan-500/40 text-cyan-800 dark:text-cyan-300'
                  : 'bg-white/60 dark:bg-slate-900/60 border-slate-200 dark:border-slate-700 text-slate-500 dark:text-slate-400'
              }`}
            >
              {autoTts ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
              <span className="hidden sm:inline">
                {status.is_real_robot
                  ? autoTts
                    ? '双播'
                    : '真机出声'
                  : '自动播报'}
              </span>
            </button>

            {currentTab === 'chat' && (
              <button
                type="button"
                onClick={() => onClearChat(selectedDialogueDate || todayDate || '', false)}
                disabled={messages.length === 0}
                aria-label="删除当天对话记录"
                className="min-h-[28px] px-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/60 dark:bg-slate-900/60 text-slate-600 dark:text-slate-300 hover:text-rose-600 dark:hover:text-rose-400 text-[11.5px] inline-flex items-center gap-1 transition-colors cursor-pointer disabled:opacity-40 whitespace-nowrap"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">删当天</span>
              </button>
            )}

            {onCloseDrawer && (
              <button
                type="button"
                onClick={onCloseDrawer}
                aria-label="收起对话抽屉"
                title="收起右侧对话抽屉"
                className="min-h-[28px] px-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/75 dark:bg-slate-900/75 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 text-xs inline-flex items-center gap-1 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex flex-wrap items-center gap-1.5 min-w-0">
            <div className="flex items-center gap-1.5 min-w-0">
              <Cpu className="w-3.5 h-3.5 text-cyan-600 dark:text-cyan-400 shrink-0" />
              <label htmlFor="profile-select" className="sr-only">
                推理模型档位
              </label>
              <select
                id="profile-select"
                value={currentProfile}
                disabled={switchingBrain}
                onChange={(e) => void handleProfileChange(e.target.value as BrainProfile)}
                className={`min-h-[28px] ${compactDrawer ? 'max-w-[148px]' : 'max-w-[215px]'} pl-2 pr-5 py-0.5 rounded-lg text-[11.5px] font-medium bg-white/90 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-800 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-cyan-500/40 cursor-pointer truncate`}
              >
                {PROFILE_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <label htmlFor="backend-select" className="sr-only">
              大脑运行后端
            </label>
            <select
              id="backend-select"
              value={status.active_backend}
              disabled={switchingBrain}
              onChange={(e) => void handleBackendChange(e.target.value as BrainBackend)}
              className="min-h-[28px] pl-2 pr-4 py-0.5 rounded-lg text-[11.5px] font-mono bg-white/90 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 focus:outline-none focus:ring-2 focus:ring-cyan-500/40 cursor-pointer"
            >
              {BACKEND_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          <span className={`inline-flex items-center gap-1.5 text-[11px] font-medium whitespace-nowrap ${modeDisplay.text}`}>
            <span className={`w-1.5 h-1.5 rounded-full ${modeDisplay.dot}`} />
            {modeDisplay.label}
          </span>
        </div>
      </div>

      {currentTab === 'trace' ? (
        <AgentTracePanel
          task={effectiveAgentTask}
          recentTasks={recentAgentTasks}
          policy={agentPolicy}
          autonomyLevel={effectiveAutonomy}
          cancelling={cancellingAgentTask || localCancelling}
          onCancelTask={(tid) => void handleCancelAgent(tid)}
          onSelectTask={onSelectAgentTask}
          onRefresh={onRefreshAgentTasks}
        />
      ) : (
        <>

      {/* Daily Transcript History Selector Bar */}
      {onSelectDialogueDate && (
        <div className="px-3.5 py-1.5 border-b border-slate-200/70 dark:border-slate-800/80 bg-slate-50/75 dark:bg-slate-950/50 flex items-center justify-between gap-2 text-[11px] shrink-0">
          <div className="flex items-center gap-1.5 min-w-0">
            <Calendar className="w-3.5 h-3.5 text-cyan-600 dark:text-cyan-400 shrink-0" />
            <label htmlFor="dialogue-date-select" className="text-slate-500 dark:text-slate-400 whitespace-nowrap">
              按天存档
            </label>
            <select
              id="dialogue-date-select"
              value={selectedDialogueDate || todayDate || ''}
              onChange={(e) => onSelectDialogueDate(e.target.value)}
              className="px-2 py-0.5 rounded-md bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-800 dark:text-slate-100 font-mono text-[11px] cursor-pointer"
            >
              {todayDate && (!dialogueDates || !dialogueDates.some((d) => d.date === todayDate)) && (
                <option value={todayDate}>{todayDate} (今日)</option>
              )}
              {(dialogueDates ?? []).map((d) => (
                <option key={d.date} value={d.date}>
                  {d.date} {d.is_today ? '(今日' : '('}
                  {d.count} 条)
                </option>
              ))}
            </select>
            {selectedDialogueDate && todayDate && selectedDialogueDate !== todayDate && (
              <span className="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-700 dark:text-amber-300 font-medium whitespace-nowrap">
                历史只读
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            {!confirmClearAll ? (
              <button
                type="button"
                onClick={() => setConfirmClearAll(true)}
                className="px-2 py-0.5 rounded border border-slate-200 dark:border-slate-700 text-slate-500 hover:text-rose-600 dark:hover:text-rose-400 cursor-pointer"
              >
                清空全部历史
              </button>
            ) : (
              <>
                <button
                  type="button"
                  onClick={() => {
                    setConfirmClearAll(false);
                    onClearChat('', true);
                  }}
                  className="px-2 py-0.5 rounded bg-rose-600 text-white font-semibold cursor-pointer"
                >
                  确认清空全部
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmClearAll(false)}
                  className="px-1.5 py-0.5 rounded bg-slate-200 dark:bg-slate-800 text-slate-600 dark:text-slate-300 cursor-pointer"
                >
                  取消
                </button>
              </>
            )}
          </div>
        </div>
      )}

      {/* 2. Multi-Turn Chat Timeline */}
      <div
        ref={timelineContainerRef}
        data-testid="chat-timeline"
        className="flex-1 min-h-0 overflow-y-auto console-scroll p-4 space-y-4"
      >
        {messages.length === 0 ? (
          <div className="h-full min-h-[260px] flex flex-col items-center justify-center text-center px-4 py-8">
            <div className="w-12 h-12 rounded-2xl bg-cyan-500/12 border border-cyan-500/30 text-cyan-600 dark:text-cyan-400 flex items-center justify-center mb-3">
              <Bot className="w-6 h-6" />
            </div>
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              灵犀 X2 Ultra 多模态导览工作台已就绪
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 max-w-md mt-1.5 leading-relaxed">
              支持自然语言控制导航与讲解（Tool Calling 实时追踪）、防幻觉知识溯源、多视角视觉问答与按天对话记录存档。
            </p>
          </div>
        ) : (
          messages.map((msg) => {
            if (msg.role === 'visitor') {
              return (
                <div key={msg.id} className="flex justify-end">
                  <div className="max-w-[85%] sm:max-w-[78%] flex flex-col items-end gap-1">
                    <div className="flex items-center gap-1.5 text-[11px] text-slate-400 font-mono tabular-nums">
                      {msg.isVoice && (
                        <span className="text-cyan-600 dark:text-cyan-400 font-sans font-medium">
                          语音输入{msg.asrMs !== undefined ? ` · ASR ${msg.asrMs} ms` : ''}
                        </span>
                      )}
                      <span>{msg.timestamp}</span>
                      <User className="w-3 h-3" />
                    </div>
                    <div className="rounded-2xl rounded-tr-sm px-4 py-2.5 bg-cyan-600 text-white text-[13.5px] leading-relaxed shadow-xs">
                      {msg.imagePreviewUrl && (
                        <img
                          src={msg.imagePreviewUrl}
                          alt="访客附带的现场视觉帧"
                          className="mb-2 max-h-36 rounded-lg border border-white/25 object-cover"
                        />
                      )}
                      <p className="whitespace-pre-wrap">{msg.text}</p>
                    </div>
                  </div>
                </div>
              );
            }

            const citationsOpen = Boolean(expandedCitations[msg.id]);
            const isPlayingThis = playingMessageId === msg.id;
            const hasPlayableAudio = Boolean(
              msg.ttsAudioB64 || (msg.ttsAudioChunks && msg.ttsAudioChunks.length > 0)
            );
            const chunkCount = msg.ttsAudioChunks?.length ?? (msg.ttsAudioB64 ? 1 : 0);

            return (
              <div key={msg.id} className="flex justify-start">
                <div className="max-w-[92%] sm:max-w-[86%] flex flex-col items-start gap-1.5">
                  <div className="flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
                    <span className="font-semibold text-slate-700 dark:text-slate-200 inline-flex items-center gap-1">
                      <Bot className="w-3.5 h-3.5 text-cyan-600 dark:text-cyan-400" />
                      灵犀 X2 Ultra
                    </span>
                    {msg.source === 'fsm' && (
                      <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10px] font-medium bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 border border-cyan-500/30">
                        自主讲解播报{msg.roomId ? ` · ${msg.roomId}` : ''}
                      </span>
                    )}
                    <span className="font-mono tabular-nums">{msg.timestamp}</span>
                  </div>

                  <div className="w-full rounded-2xl rounded-tl-sm p-3.5 bg-white/85 dark:bg-slate-900/80 border border-slate-200/85 dark:border-slate-800 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-slate-100 dark:border-slate-800/80">
                      {msg.grounded !== false ? (
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedCitations((prev) => ({
                              ...prev,
                              [msg.id]: !prev[msg.id],
                            }))
                          }
                          className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-700 dark:text-emerald-400 hover:underline cursor-pointer"
                        >
                          <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                          <span>
                            已溯源
                            {msg.citations && msg.citations.length > 0
                              ? ` (${msg.citations.length} 条知识片段)`
                              : ''}
                          </span>
                          {msg.citations && msg.citations.length > 0 && (
                            citationsOpen ? (
                              <ChevronUp className="w-3.5 h-3.5" />
                            ) : (
                              <ChevronDown className="w-3.5 h-3.5" />
                            )
                          )}
                        </button>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-amber-700 dark:text-amber-400">
                          <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
                          <span>未收录 · 严格防幻觉拒答</span>
                        </span>
                      )}

                      {msg.confidence !== undefined && (
                        <span className="text-[11px] font-mono tabular-nums text-slate-400">
                          置信度 {(msg.confidence * 100).toFixed(0)}%
                        </span>
                      )}
                    </div>

                    {citationsOpen && msg.citations && msg.citations.length > 0 && (
                      <div className="rounded-lg bg-emerald-50/70 dark:bg-emerald-950/25 border border-emerald-200/70 dark:border-emerald-800/50 px-3 py-2 space-y-1">
                        <p className="text-[11px] font-medium text-emerald-800 dark:text-emerald-300">
                          知识库引用溯源：
                        </p>
                        {msg.citations.map((cite, cIdx) => (
                          <div
                            key={cIdx}
                            className="text-[11.5px] font-mono text-emerald-900/90 dark:text-emerald-200/90"
                          >
                            [{cIdx + 1}] {cite}
                          </div>
                        ))}
                      </div>
                    )}

                    <SafeMarkdownContent text={msg.text || (msg.ttsStreaming ? '正在生成回复...' : '')} />

                    {msg.toolExecutions && msg.toolExecutions.length > 0 && (
                      <div className="space-y-1.5 pt-1">
                        {msg.toolExecutions.map((exec, eIdx) => {
                          const parsed = formatToolExecutionSummary(exec);
                          return (
                            <div
                              key={eIdx}
                              data-testid="tool-execution-card"
                              className="rounded-xl bg-cyan-50/70 dark:bg-cyan-950/30 border border-cyan-200/80 dark:border-cyan-800/60 px-3 py-2 text-xs"
                            >
                              <div className="flex items-center gap-1.5 font-medium text-cyan-900 dark:text-cyan-200">
                                <Wrench className="w-3.5 h-3.5 text-cyan-600 dark:text-cyan-400 shrink-0" />
                                <span>指令执行：</span>
                                <code className="font-mono text-[11.5px] text-cyan-800 dark:text-cyan-300 break-all">
                                  {parsed.toolName}({parsed.argsJson})
                                </code>
                              </div>
                              <p className="mt-1 pl-5 text-[11.5px] text-slate-600 dark:text-slate-300">
                                → {parsed.outcome}
                              </p>
                            </div>
                          );
                        })}
                      </div>
                    )}

                    {hasPlayableAudio ? (
                      <div className="flex items-center justify-between gap-2 rounded-xl bg-slate-100/90 dark:bg-slate-950/70 border border-slate-200/80 dark:border-slate-800 px-3 py-2">
                        <div className="flex items-center gap-2 min-w-0">
                          <button
                            type="button"
                            onClick={() =>
                              isPlayingThis ? stopTtsAudio() : handleReplayMessage(msg)
                            }
                            aria-label={isPlayingThis ? '停止播报' : '播放回复语音'}
                            className="w-8 h-8 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white inline-flex items-center justify-center shrink-0 cursor-pointer"
                          >
                            {isPlayingThis ? (
                              <Square className="w-3.5 h-3.5 fill-current" />
                            ) : (
                              <Play className="w-3.5 h-3.5 fill-current ml-0.5" />
                            )}
                          </button>
                          <div className="min-w-0">
                            <p className="text-xs font-medium text-slate-800 dark:text-slate-200 truncate">
                              {isPlayingThis
                                ? msg.ttsStreaming
                                  ? '正在边生成边流式播报语音...'
                                  : '正在播放灵犀语音合成...'
                                : msg.ttsStreaming
                                  ? '正在流式接收语音分片...'
                                  : 'TTS 语音播报已生成'}
                            </p>
                            <p className="text-[10.5px] font-mono tabular-nums text-slate-500 dark:text-slate-400">
                              {msg.ttsTtfaMs ? `TTFA ${msg.ttsTtfaMs} ms` : 'WAV 音频'}
                              {chunkCount > 1 ? ` · ${chunkCount} 段流式接力` : ''}
                              {msg.e2eAudioMs ? ` · E2E ${msg.e2eAudioMs} ms` : ''}
                            </p>
                          </div>
                        </div>

                        {isPlayingThis && (
                          <button
                            type="button"
                            onClick={stopTtsAudio}
                            className="px-2.5 py-1 rounded-md text-[11px] font-medium bg-rose-500/15 text-rose-700 dark:text-rose-300 hover:bg-rose-500/25 cursor-pointer whitespace-nowrap"
                          >
                            打断停播
                          </button>
                        )}
                      </div>
                    ) : msg.ttsLoading || msg.ttsStreaming ? (
                      <div className="flex items-center gap-2 rounded-xl bg-cyan-50/70 dark:bg-cyan-950/25 border border-cyan-200/70 dark:border-cyan-800/50 px-3 py-2 text-xs text-cyan-800 dark:text-cyan-300">
                        <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                        <span>正在调用 CosyVoice2 流式合成首包...</span>
                      </div>
                    ) : msg.ttsError ? (
                      <div className="flex items-center justify-between gap-2 rounded-xl bg-amber-50/75 dark:bg-amber-950/25 border border-amber-200/70 dark:border-amber-800/50 px-3 py-1.5 text-[11.5px] text-amber-800 dark:text-amber-300">
                        <span className="truncate">语音合成失败：{msg.ttsError}</span>
                        {onRequestTts && (
                          <button
                            type="button"
                            onClick={() => {
                              void onRequestTts(msg.id, msg.text, true);
                            }}
                            className="px-2 py-0.5 rounded bg-amber-500/20 hover:bg-amber-500/30 font-medium cursor-pointer shrink-0"
                          >
                            重试合成
                          </button>
                        )}
                      </div>
                    ) : null}

                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 pt-1 text-[11px] font-mono tabular-nums text-slate-400 dark:text-slate-500">
                      {msg.ttftMs !== undefined && <span>TTFT {msg.ttftMs} ms</span>}
                      {msg.latencyMs !== undefined && <span>· 总耗时 {msg.latencyMs} ms</span>}
                      {msg.framesAttached ? <span>· 附带 {msg.framesAttached} 视觉帧</span> : null}
                      {msg.mockInference ? (
                        <span className="inline-flex items-center gap-1 text-amber-600 dark:text-amber-400 font-sans font-medium">
                          <AlertTriangle className="w-3 h-3" />
                          降级/离线推理 (mock_inference)
                        </span>
                      ) : (
                        <span className="text-emerald-600/90 dark:text-emerald-400/90">
                          · Live GPU
                        </span>
                      )}
                      {!hasPlayableAudio && !msg.ttsLoading && !msg.ttsStreaming && onRequestTts && msg.text && (
                        <button
                          type="button"
                          onClick={() => {
                            void onRequestTts(msg.id, msg.text, true);
                          }}
                          className="ml-auto inline-flex items-center gap-1 font-sans text-[11px] font-medium text-cyan-700 dark:text-cyan-400 hover:underline cursor-pointer"
                        >
                          <Volume2 className="w-3 h-3" />
                          语音朗读
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            );
          })
        )}

        {sending && (
          <div className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400 pl-2">
            <Loader2 className="w-4 h-4 animate-spin text-cyan-500" />
            <span>灵犀 X2 正在推理并检索 18F 知识库...</span>
          </div>
        )}
      </div>

      {/* 3. Quick Prompt Chips + Collapsible Camera PiP + Unified Multimodal Composer */}
      <div className="border-t border-slate-200/75 dark:border-slate-800/80 bg-white/55 dark:bg-slate-900/55 p-3 sm:p-4 space-y-2.5">
        <AnimatePresence>
          {cameraActive && (
            <motion.div
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 8 }}
              transition={{ duration: 0.16 }}
              className="rounded-xl border border-cyan-500/40 bg-slate-900/90 text-slate-100 p-2.5"
            >
              <div className="flex items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    className={`w-2 h-2 rounded-full shrink-0 ${
                      visionStats.boost_active ? 'bg-amber-400 animate-pulse' : 'bg-emerald-400'
                    }`}
                  />
                  <span className="font-mono tabular-nums truncate">
                    {visionStats.boost_active
                      ? `${visionStats.current_target_fps} FPS 提频中`
                      : `${visionStats.current_target_fps} FPS 基线`}
                    {' · '}缓存 {visionStats.ring_buffer_len} 帧
                    {' · '}收 {visionStats.accepted_frames} / 弃 {visionStats.dropped_frames}
                  </span>
                </div>
                <div className="flex items-center gap-1 shrink-0">
                  <button
                    type="button"
                    onClick={() => void pushSampleFrame(true, true)}
                    className="px-2 py-1 rounded-md bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-200 text-[11px] inline-flex items-center gap-1 cursor-pointer"
                  >
                    <Zap className="w-3 h-3" />
                    <span>HD 提频</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setPipCollapsed((v) => !v)}
                    aria-label={pipCollapsed ? '展开视频小窗' : '收起视频小窗'}
                    className="p-1 rounded-md hover:bg-slate-800 text-slate-300 cursor-pointer"
                  >
                    {pipCollapsed ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                  </button>
                  <button
                    type="button"
                    onClick={stopCameraSampler}
                    aria-label="关闭摄像头抽帧"
                    className="p-1 rounded-md hover:bg-slate-800 text-slate-300 cursor-pointer"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
              </div>

              {!pipCollapsed && (
                <div className="mt-2 flex items-center gap-3">
                  <div className="relative w-32 h-20 rounded-lg overflow-hidden bg-slate-950 border border-slate-700 shrink-0 flex items-center justify-center">
                    <video
                      ref={videoRef}
                      autoPlay
                      playsInline
                      muted
                      className={`w-full h-full object-cover ${cameraSimulated ? 'hidden' : ''}`}
                    />
                    {cameraSimulated && (
                      <div className="text-center px-2">
                        <Camera className="w-5 h-5 text-cyan-400 mx-auto mb-1" />
                        <span className="text-[10px] text-slate-400 block leading-tight">
                          HTTP 模拟抽帧流
                        </span>
                      </div>
                    )}
                  </div>
                  <div className="text-[11px] text-slate-300 space-y-1">
                    <p className="font-medium text-slate-100">DynamicVisionSampler 动态视觉采样已激活</p>
                    <p className="text-slate-400 leading-snug">
                      发送消息时将自动附带环形缓存中的最新视觉帧，辅助大模型识别展台细节。
                    </p>
                  </div>
                </div>
              )}
              <canvas ref={canvasRef} className="hidden" />
            </motion.div>
          )}
        </AnimatePresence>

        {pendingImage && (
          <div className="flex items-center gap-2.5 px-2.5 py-2 rounded-xl bg-slate-100/90 dark:bg-slate-800/80 border border-slate-200 dark:border-slate-700 w-fit">
            <img
              src={pendingImage.previewUrl}
              alt="待发送图片预览"
              className="w-12 h-12 rounded-lg object-cover border border-slate-300 dark:border-slate-600"
            />
            <div className="text-xs">
              <p className="font-medium text-slate-800 dark:text-slate-100">已附带视觉图片</p>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">随下一条消息一并发送</p>
            </div>
            <button
              type="button"
              onClick={() => setPendingImage(null)}
              aria-label="移除待发送图片"
              className="p-1.5 rounded-lg hover:bg-slate-200 dark:hover:bg-slate-700 text-slate-500 cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        )}

        <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
          {robotVisionReady && (
            <button
              type="button"
              onClick={() => setUseRobotVision((v) => !v)}
              aria-pressed={useRobotVision}
              title={
                useRobotVision
                  ? '提问时会自动挂载机器人多视角相机最近关键帧（默认 3 视角同步）'
                  : '已暂停挂载机器人相机关键帧，点击重新启用'
              }
              className={`min-h-[32px] px-2.5 py-1 rounded-lg border text-[11.5px] font-medium inline-flex items-center gap-1 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                useRobotVision
                  ? 'bg-emerald-500/12 border-emerald-500/40 text-emerald-700 dark:text-emerald-300'
                  : 'bg-slate-100/90 dark:bg-slate-800/80 border-slate-200 dark:border-slate-700 text-slate-500 dark:text-slate-400'
              }`}
            >
              <Eye className="w-3.5 h-3.5 shrink-0" />
              <span>
                {useRobotVision
                  ? `机载多视角视觉已挂载${typeof status.vision_ring_len === 'number' && status.vision_ring_len > 0 ? ` (${status.vision_ring_len})` : ''}`
                  : '机载视觉已暂停'}
              </span>
            </button>
          )}
        </div>

        <div className="space-y-2">
          {/* Row 1: Full-width spacious composer + Send button */}
          <div className="flex items-end gap-2">
            <div className="flex-1 min-w-0">
              <label htmlFor="multimodal-composer" className="sr-only">
                输入给灵犀 X2 的指令或问题
              </label>
              <textarea
                id="multimodal-composer"
                rows={2}
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    void handleSubmitText();
                  }
                }}
                placeholder="输入指令或提问（Enter 发送，Shift+Enter 换行）..."
                className="w-full min-h-[54px] max-h-32 px-3 py-2 rounded-xl bg-white/95 dark:bg-slate-950/85 border border-slate-200 dark:border-slate-700/90 text-sm leading-relaxed text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-cyan-500/40 resize-none"
              />
            </div>

            <button
              type="button"
              disabled={sending || (!inputText.trim() && !pendingImage)}
              onClick={() => void handleSubmitText()}
              aria-label="发送消息"
              className="min-h-[54px] px-3.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-45 disabled:cursor-not-allowed text-white font-semibold text-xs inline-flex items-center justify-center gap-1.5 transition-colors shrink-0 whitespace-nowrap cursor-pointer"
            >
              {sending ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
              <span>发送</span>
            </button>
          </div>

          {/* Row 2: Compact media action bar + HTTPS upload hint */}
          <div className="flex items-center justify-between gap-1.5 flex-wrap">
            <div className="flex items-center gap-1.5 flex-wrap">
              <button
                type="button"
                onClick={() => void handleToggleRecording()}
                disabled={sending}
                aria-label={isRecording ? '结束录音并发送' : '开始语音录音'}
                title={
                  hasMediaDevices
                    ? isRecording
                      ? '点击结束录音并发送'
                      : '点击语音对话（自动转 16k WAV）'
                    : '非 HTTPS 环境，点击上传音频'
                }
                className={`min-h-[32px] px-2.5 rounded-lg border inline-flex items-center justify-center gap-1 text-[11px] font-medium transition-all cursor-pointer ${
                  isRecording
                    ? 'bg-red-600 border-red-500 text-white'
                    : 'bg-white/85 dark:bg-slate-900/85 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-cyan-500/60'
                }`}
              >
                {isRecording ? (
                  <>
                    <MicOff className="w-3.5 h-3.5 shrink-0" />
                    <span className="font-mono tabular-nums">{recordSeconds}s</span>
                  </>
                ) : (
                  <>
                    <Mic className="w-3.5 h-3.5 shrink-0" />
                    <span>语音</span>
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={() => (cameraActive ? stopCameraSampler() : void startCameraSampler())}
                aria-label={cameraActive ? '关闭摄像头抽帧' : '开启摄像头抽帧'}
                title="开启/关闭 DynamicVisionSampler 抽帧小窗"
                className={`min-h-[32px] px-2.5 rounded-lg border inline-flex items-center justify-center gap-1 text-[11px] font-medium transition-colors cursor-pointer ${
                  cameraActive
                    ? 'bg-cyan-500/15 border-cyan-500 text-cyan-700 dark:text-cyan-300'
                    : 'bg-white/85 dark:bg-slate-900/85 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-cyan-500/60'
                }`}
              >
                {cameraActive ? <CameraOff className="w-3.5 h-3.5" /> : <Camera className="w-3.5 h-3.5" />}
                <span>抽帧</span>
              </button>

              <button
                type="button"
                onClick={() => imageInputRef.current?.click()}
                disabled={sending}
                aria-label="上传现场图片"
                title="上传图片随对话发送"
                className="min-h-[32px] px-2.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/85 dark:bg-slate-900/85 text-slate-700 dark:text-slate-200 hover:border-cyan-500/60 inline-flex items-center justify-center gap-1 text-[11px] font-medium transition-colors cursor-pointer"
              >
                <ImageIcon className="w-3.5 h-3.5" />
                <span>传图</span>
              </button>

              <button
                type="button"
                onClick={() => audioInputRef.current?.click()}
                disabled={sending}
                aria-label="上传 WAV 音频文件"
                title="上传 WAV/音频文件"
                className="min-h-[32px] px-2.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/85 dark:bg-slate-900/85 text-slate-700 dark:text-slate-200 hover:border-cyan-500/60 inline-flex items-center justify-center gap-1 text-[11px] font-medium transition-colors cursor-pointer"
              >
                <FileAudio className="w-3.5 h-3.5" />
                <span>传音频</span>
              </button>

              <input
                ref={imageInputRef}
                type="file"
                accept="image/*"
                onChange={handleImageFileChange}
                className="hidden"
              />
              <input
                ref={audioInputRef}
                type="file"
                accept="audio/*"
                onChange={handleAudioFileChange}
                className="hidden"
              />
            </div>

            {!hasMediaDevices && (
              <span
                title="非 HTTPS 局域网环境：浏览器限制直接调用麦/摄像头，可点「传音频 / 传图」上传 WAV 音频或现场图片。"
                className="text-[10.5px] text-amber-700 dark:text-amber-400/90 whitespace-nowrap"
              >
                HTTP模式·支持上传音/图
              </span>
            )}
          </div>
        </div>
      </div>
        </>
      )}
    </section>
  );
}
