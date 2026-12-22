/**
 * Clean top status bar: page breadcrumb + robot telemetry + inline speaker volume control + chat drawer + E-STOP.
 */

import { useEffect, useState } from 'react';
import {
  AlertOctagon,
  BatteryCharging,
  ChevronDown,
  Hand,
  Lock,
  MessageSquareText,
  Mic,
  OctagonX,
  RefreshCw,
  ShieldCheck,
  Thermometer,
  Unlock,
  Volume1,
  Volume2,
  VolumeX,
  WifiOff,
} from 'lucide-react';
import type { AutonomyLevel, ConsolePageId, RobotStatus } from '../types/console';
import { AUTONOMY_OPTIONS } from '../utils/agentTrace';
import { getBrainLinkDisplay, getRobotStateBadge } from '../utils/consoleHelpers';
import { CONSOLE_PAGES } from './SidebarNav';

const TOP_QUICK_GESTURES: Array<{ id: string; label: string }> = [
  { id: 'wave_welcome', label: '挥手迎宾' },
  { id: 'present_right_open', label: '请这边看' },
  { id: 'bow_farewell', label: '鞠躬致谢' },
  { id: 'like', label: '点赞好评' },
  { id: 'salute', label: '敬礼问候' },
  { id: 'neutral', label: '双臂归中' },
];

interface TopStatusHeaderProps {
  activePage: ConsolePageId;
  status: RobotStatus;
  connectionError: string | null;
  chatDrawerOpen: boolean;
  chatCount: number;
  speakerVolume: number;
  volumeBusy?: boolean;
  busyCommand: string | null;
  retryingConnection?: boolean;
  consoleUpdateAvailable?: boolean;
  onChangeVolume: (volume: number) => void;
  onToggleMute: () => void;
  onToggleLocomotion?: (enabled: boolean) => void;
  onToggleGestures?: (enabled: boolean) => void;
  onQuickGesture?: (gestureId: string) => void;
  onToggleMotionRange?: (unbounded: boolean) => void;
  onStopMotion?: () => void;
  onToggleWakeMode?: (wakeWordRequired: boolean) => void;
  autonomyLevel?: AutonomyLevel;
  autonomyBusy?: boolean;
  onChangeAutonomyLevel?: (level: AutonomyLevel) => void;
  agentRunning?: boolean;
  onToggleChatDrawer: () => void;
  onTriggerEstop: () => void;
  onClearEstop: () => void;
  onRetryConnection: () => void;
}

export function TopStatusHeader({
  activePage,
  status,
  connectionError,
  chatDrawerOpen,
  chatCount,
  speakerVolume,
  volumeBusy = false,
  busyCommand,
  retryingConnection = false,
  consoleUpdateAvailable = false,
  onChangeVolume,
  onToggleMute,
  onToggleLocomotion,
  onToggleGestures,
  onQuickGesture,
  onToggleMotionRange,
  onStopMotion,
  onToggleWakeMode,
  autonomyLevel,
  autonomyBusy = false,
  onChangeAutonomyLevel,
  agentRunning = false,
  onToggleChatDrawer,
  onTriggerEstop,
  onClearEstop,
  onRetryConnection,
}: TopStatusHeaderProps) {
  const [confirmClearEstop, setConfirmClearEstop] = useState(false);
  const [volOpen, setVolOpen] = useState(false);
  const [draftVol, setDraftVol] = useState<number>(speakerVolume);
  const [draggingVol, setDraggingVol] = useState(false);
  const [gestMenuOpen, setGestMenuOpen] = useState(false);

  useEffect(() => {
    if (!draggingVol) setDraftVol(speakerVolume);
  }, [speakerVolume, draggingVol]);

  const pageMeta = CONSOLE_PAGES.find((p) => p.id === activePage) ?? CONSOLE_PAGES[0];
  const stateBadge = getRobotStateBadge(status.state);
  const linkDisplay = getBrainLinkDisplay(status.brain_link_state, status.brain_rtt_ms);
  const isEstop = status.state === 'ESTOP';
  const batteryText = typeof status.battery_pct === 'number' ? `${status.battery_pct}%` : '--%';
  const tempText = typeof status.chassis_temp_c === 'number' ? `${status.chassis_temp_c.toFixed(1)}°C` : '--°C';
  const postureReady = status.motion_posture_ready !== false;
  const locomotionEnabled = Boolean(status.enable_locomotion);
  const gesturesEnabled = Boolean(status.enable_gestures);
  const unboundedMotion = Boolean(status.unbounded_motion);
  const motionMoving = Boolean(status.motion_active || status.teleop_active);
  const wakeRequired = Boolean(status.voice_session?.wake_word_required);
  const wakeListening = Boolean(status.voice_session?.listening ?? !wakeRequired);
  const effectiveAutonomy: AutonomyLevel = isEstop
    ? 'L0_QA_ONLY'
    : (autonomyLevel ?? status.autonomy_level ?? 'L0_QA_ONLY');

  const VolumeIcon = status.muted || speakerVolume <= 0 ? VolumeX : speakerVolume < 50 ? Volume1 : Volume2;

  return (
    <div className="shrink-0 space-y-1.5">
      <header className="glass-header relative z-30 rounded-[16px] px-3 py-1.5 flex flex-nowrap items-center justify-between gap-2 min-h-[48px]">
        {/* Left: Current Page Crumb + Robot FSM State */}
        <div className="flex flex-nowrap items-center gap-2 min-w-0">
          <div className="flex items-center gap-1.5 min-w-0">
            {pageMeta.no && (
              <span className="font-mono text-xs font-bold text-cyan-600 dark:text-cyan-400 shrink-0">
                {pageMeta.no}
              </span>
            )}
            <h1 className="text-[14px] font-bold tracking-tight text-slate-900 dark:text-slate-100 whitespace-nowrap">
              {pageMeta.label}
            </h1>
          </div>

          <span className="h-4 w-px bg-slate-300/80 dark:bg-slate-700 shrink-0" aria-hidden="true" />

          <div
            data-testid="robot-state-badge"
            className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full border text-[11px] font-medium whitespace-nowrap shrink-0 ${stateBadge.className}`}
            title={`状态机：${stateBadge.label} (${stateBadge.zhLabel})`}
          >
            {stateBadge.breathing && (
              <span className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-pulse" />
            )}
            <span className="font-mono font-semibold">{stateBadge.label}</span>
          </div>

          {status.gateway && (
            <span
              data-testid="gateway-robot-badge"
              className={`hidden md:inline-flex items-center gap-1 px-2 py-0.5 rounded-full border text-[11px] font-medium whitespace-nowrap shrink-0 ${
                status.gateway.robot_online
                  ? 'bg-emerald-500/12 border-emerald-500/40 text-emerald-700 dark:text-emerald-300'
                  : 'bg-amber-500/12 border-amber-500/45 text-amber-800 dark:text-amber-300'
              }`}
              title={
                status.gateway.robot_online
                  ? `4090 代理网关在线 -> ${status.gateway.robot_url || '机器人'}`
                  : `4090 代理网关运行中（机器人离线：${status.gateway.offline_reason || '未连接'}）`
              }
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  status.gateway.robot_online ? 'bg-emerald-500' : 'bg-amber-500'
                }`}
              />
              <span>{status.gateway.robot_online ? '4090 · 在线' : '4090 · 离线'}</span>
            </span>
          )}

          {(status.active_scene_name || status.active_scene_id) && (
            <span
              className="hidden 2xl:inline-flex items-center px-2 py-0.5 rounded-md bg-slate-900/5 dark:bg-slate-800 border border-slate-900/8 dark:border-slate-700 text-[11px] font-medium text-slate-700 dark:text-slate-200 truncate max-w-[120px]"
              title={`当前场景：${status.active_scene_name || status.active_scene_id}`}
            >
              {status.active_scene_name || status.active_scene_id}
            </span>
          )}
        </div>

        {/* Center: Compact Telemetry Strip (Battery, Temp, Posture, 4090 RTT) */}
        <div className="hidden xl:flex items-center gap-2 px-2.5 py-1 rounded-xl bg-white/60 dark:bg-slate-900/65 border border-slate-200/80 dark:border-slate-700/70 text-[11px] text-slate-600 dark:text-slate-300 shrink-0">
          <span className="inline-flex items-center gap-1 font-mono whitespace-nowrap" title="电池电量">
            <BatteryCharging className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
            <strong className="text-slate-800 dark:text-slate-100">{batteryText}</strong>
          </span>
          <span className="h-3.5 w-px bg-slate-300/80 dark:bg-slate-700" />
          <span className="inline-flex items-center gap-1 font-mono whitespace-nowrap" title="本体温度">
            <Thermometer className="w-3.5 h-3.5 text-amber-500" />
            <span>{tempText}</span>
          </span>
          <span className="h-3.5 w-px bg-slate-300/80 dark:bg-slate-700" />
          <span
            className={`inline-flex items-center gap-1 whitespace-nowrap font-medium ${
              postureReady
                ? 'text-emerald-700 dark:text-emerald-300'
                : 'text-amber-700 dark:text-amber-300'
            }`}
            title={postureReady ? '运控处于站立可移动态' : status.motion_block_reason || '非站立态，运动锁定'}
          >
            <span className={`w-1.5 h-1.5 rounded-full ${postureReady ? 'bg-emerald-500' : 'bg-amber-500'}`} />
            <span>{status.mc_action || (postureReady ? 'STAND' : 'LOCKED')}</span>
          </span>
          <span className="h-3.5 w-px bg-slate-300/80 dark:bg-slate-700" />
          <div
            data-testid="brain-link-status"
            className={`inline-flex items-center gap-1.5 font-mono whitespace-nowrap ${linkDisplay.textClass}`}
            title="4090 多模态大脑链路"
          >
            <span className={`w-2 h-2 rounded-full ${linkDisplay.dotClass}`} />
            <span>4090 {status.brain_link_state || 'ONLINE'}</span>
            {status.brain_rtt_ms !== null && (
              <span className="hidden xl:inline text-slate-400">{Math.round(status.brain_rtt_ms)}ms</span>
            )}
          </div>
        </div>

        {/* Global Chassis Lock, Gesture Lock & Voice Mode Quick Controls */}
        <div className="flex flex-nowrap items-center gap-1.5 shrink-0">
          {onToggleLocomotion && (
            <div className="inline-flex items-center gap-1">
              <button
                type="button"
                data-testid="top-chassis-lock-toggle"
                disabled={isEstop || busyCommand === 'set_locomotion_enabled' || (!locomotionEnabled && !postureReady)}
                onClick={() => onToggleLocomotion(!locomotionEnabled)}
                title={
                  !postureReady && !locomotionEnabled
                    ? status.motion_block_reason || '需先进入 STAND_DEFAULT 站立态'
                    : locomotionEnabled
                      ? '点击锁定底盘（禁止行走）'
                      : '点击解锁底盘微动（开启激光/RGB-D避障保护）'
                }
                className={`h-8 px-2 rounded-xl border text-[11.5px] font-semibold inline-flex items-center gap-1 transition cursor-pointer disabled:opacity-45 whitespace-nowrap ${
                  locomotionEnabled
                    ? 'bg-emerald-500/15 border-emerald-500/50 text-emerald-800 dark:text-emerald-200 hover:bg-emerald-500/25'
                    : 'bg-amber-500/15 border-amber-400/60 text-amber-800 dark:text-amber-200 hover:bg-amber-500/25'
                }`}
              >
                {locomotionEnabled ? <Unlock className="w-3.5 h-3.5" /> : <Lock className="w-3.5 h-3.5" />}
                <span>{locomotionEnabled ? '底盘解锁' : postureReady ? '底盘锁定' : '未站立'}</span>
              </button>

              {locomotionEnabled && onToggleMotionRange && (
                <button
                  type="button"
                  data-testid="top-motion-range-toggle"
                  disabled={busyCommand === 'set_unbounded_motion'}
                  onClick={() => onToggleMotionRange(!unboundedMotion)}
                  title={unboundedMotion ? '当前允许单次最高 15m 场地直行（点击切回 1m 微动）' : '当前限制单次 1m 安全微动（点击解除限距至 15m）'}
                  className={`h-8 px-2 rounded-xl border text-[11px] font-mono font-semibold cursor-pointer whitespace-nowrap ${
                    unboundedMotion
                      ? 'bg-amber-500/18 border-amber-500/60 text-amber-800 dark:text-amber-200'
                      : 'bg-white/75 dark:bg-slate-800/80 border-slate-200/80 dark:border-slate-700 text-slate-600 dark:text-slate-300'
                  }`}
                >
                  {unboundedMotion ? '15m' : '1m'}
                </button>
              )}

              {motionMoving && onStopMotion && (
                <button
                  type="button"
                  data-testid="top-stop-motion-btn"
                  onClick={onStopMotion}
                  className="h-8 px-2.5 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-xs font-bold inline-flex items-center gap-1 cursor-pointer animate-pulse"
                >
                  <OctagonX className="w-3.5 h-3.5" />
                  <span>停步</span>
                </button>
              )}
            </div>
          )}

          {onToggleGestures && (
            <div className="relative inline-flex items-center">
              <button
                type="button"
                data-testid="top-gesture-lock-toggle"
                disabled={isEstop || busyCommand === 'set_gestures_enabled'}
                onClick={() => onToggleGestures(!gesturesEnabled)}
                title={gesturesEnabled ? '手势已开启（点击锁定手臂动作）' : '手势已锁定（点击解锁手臂动作）'}
                className={`h-8 px-2 rounded-l-xl border text-[11.5px] font-semibold inline-flex items-center gap-1 transition cursor-pointer disabled:opacity-45 whitespace-nowrap ${
                  gesturesEnabled
                    ? 'bg-cyan-500/15 border-cyan-500/50 text-cyan-800 dark:text-cyan-200'
                    : 'bg-white/75 dark:bg-slate-800/80 border-slate-200/80 dark:border-slate-700 text-slate-600 dark:text-slate-300'
                }`}
              >
                <Hand className="w-3.5 h-3.5" />
                <span>{gesturesEnabled ? '手势开' : '手势锁'}</span>
              </button>
              {onQuickGesture && (
                <button
                  type="button"
                  data-testid="top-gesture-menu-btn"
                  disabled={!gesturesEnabled || isEstop}
                  onClick={() => setGestMenuOpen((v) => !v)}
                  title="快捷触发预设手势"
                  className="h-8 px-1.5 rounded-r-xl border border-l-0 border-slate-200/80 dark:border-slate-700 bg-white/75 dark:bg-slate-800/80 text-slate-600 dark:text-slate-300 hover:text-cyan-600 cursor-pointer disabled:opacity-40"
                >
                  <ChevronDown className="w-3.5 h-3.5" />
                </button>
              )}
              {gestMenuOpen && onQuickGesture && (
                <div className="absolute right-0 top-10 z-50 w-40 rounded-xl glass-panel p-1.5 shadow-xl space-y-1">
                  <div className="px-2 py-0.5 text-[10px] font-semibold text-slate-400">快捷手势</div>
                  {TOP_QUICK_GESTURES.map((g) => (
                    <button
                      key={g.id}
                      type="button"
                      onClick={() => {
                        setGestMenuOpen(false);
                        onQuickGesture(g.id);
                      }}
                      className="w-full text-left px-2.5 py-1.5 rounded-lg text-xs text-slate-700 dark:text-slate-200 hover:bg-cyan-500/15 hover:text-cyan-700 dark:hover:text-cyan-300 cursor-pointer"
                    >
                      {g.label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {onChangeAutonomyLevel && (
            <div
              data-testid="top-autonomy-selector"
              role="group"
              aria-label="自主权限等级选择"
              className={`h-8 p-0.5 rounded-xl border inline-flex items-center gap-0.5 shrink-0 ${
                isEstop
                  ? 'bg-red-500/10 border-red-400/50'
                  : !locomotionEnabled && effectiveAutonomy !== 'L0_QA_ONLY'
                    ? 'bg-amber-500/10 border-amber-400/55 dark:border-amber-500/45'
                    : 'bg-white/75 dark:bg-slate-800/80 border-slate-200/80 dark:border-slate-700'
              }`}
              title={
                isEstop
                  ? '急停已激活：自主等级强制锁定为 L0 仅问答'
                  : !locomotionEnabled
                    ? '底盘已锁定：L1/L2 移动类自主动作将被安全门拦截，需先解锁底盘'
                    : '切换 Agent 自主权限等级'
              }
            >
              {AUTONOMY_OPTIONS.map((opt) => {
                const isSelected = effectiveAutonomy === opt.value;
                const needsChassis = opt.value !== 'L0_QA_ONLY';
                const showChassisLock = !isEstop && needsChassis && !locomotionEnabled;
                const activeClass =
                  opt.value === 'L2_AUTONOMOUS_EXPLORE'
                    ? 'bg-violet-600 text-white shadow-xs'
                    : opt.value === 'L1_VISUAL_APPROACH'
                      ? 'bg-cyan-600 text-white shadow-xs'
                      : isEstop
                        ? 'bg-red-600 text-white shadow-xs'
                        : 'bg-slate-700 dark:bg-slate-600 text-white shadow-xs';
                return (
                  <button
                    key={opt.value}
                    type="button"
                    data-testid={`autonomy-option-${opt.shortLabel.toLowerCase()}`}
                    disabled={isEstop || autonomyBusy}
                    aria-pressed={isSelected}
                    onClick={() => onChangeAutonomyLevel(opt.value)}
                    title={
                      isEstop
                        ? '急停激活中，已强制锁定为 L0'
                        : showChassisLock
                          ? `${opt.description}（当前底盘已锁定，移动动作将被安全门拦截）`
                          : opt.description
                    }
                    className={`h-6.5 px-2 rounded-[9px] text-[11px] font-semibold inline-flex items-center gap-1 transition whitespace-nowrap cursor-pointer disabled:cursor-not-allowed ${
                      isSelected
                        ? activeClass
                        : 'text-slate-600 dark:text-slate-300 hover:bg-slate-900/5 dark:hover:bg-white/8 disabled:opacity-45'
                    }`}
                  >
                    {showChassisLock && <Lock className="w-2.5 h-2.5 shrink-0 opacity-85" />}
                    <span>{opt.label}</span>
                  </button>
                );
              })}
            </div>
          )}

          {onToggleWakeMode && (
            <button
              type="button"
              data-testid="top-voice-mode-toggle"
              onClick={() => onToggleWakeMode(!wakeRequired)}
              title={
                wakeRequired
                  ? `唤醒词模式（需说「${status.voice_session?.wake_word || '灵犀'}」，点击切为免唤醒直通）`
                  : '免唤醒直通模式（说话直接响应，点击开启唤醒词防误触）'
              }
              className={`h-8 px-2 rounded-xl border text-[11.5px] font-medium inline-flex items-center gap-1 transition cursor-pointer whitespace-nowrap ${
                !wakeRequired
                  ? 'bg-emerald-500/12 border-emerald-500/45 text-emerald-700 dark:text-emerald-300'
                  : wakeListening
                    ? 'bg-cyan-500/15 border-cyan-500/50 text-cyan-800 dark:text-cyan-200'
                    : 'bg-amber-500/12 border-amber-500/50 text-amber-800 dark:text-amber-200'
              }`}
            >
              <Mic className="w-3.5 h-3.5" />
              <span>
                {!wakeRequired
                  ? '免唤醒'
                  : wakeListening
                    ? '聆听中'
                    : `待唤醒`}
              </span>
            </button>
          )}
        </div>

        {/* Right: Speaker Volume Control + Chat Drawer + E-STOP */}
        <div className="flex items-center gap-2 shrink-0">
          {/* Speaker Volume Quick Control */}
          <div className="relative">
            <button
              type="button"
              data-testid="header-volume-btn"
              onClick={() => setVolOpen((v) => !v)}
              title={status.muted ? '当前已静音（点击调节扬声器音量）' : `扬声器音量 ${speakerVolume}%（点击调节）`}
              className={`h-8 px-2.5 rounded-xl border text-xs font-mono inline-flex items-center gap-1.5 transition cursor-pointer ${
                status.muted
                  ? 'bg-amber-500/15 border-amber-400/60 text-amber-800 dark:text-amber-200'
                  : 'bg-white/75 dark:bg-slate-800/80 border-slate-200/80 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-cyan-400'
              }`}
            >
              <VolumeIcon className="w-3.5 h-3.5 text-cyan-600 dark:text-cyan-400" />
              <span>{status.muted ? '静音' : `${speakerVolume}%`}</span>
            </button>

            {volOpen && (
              <div
                data-testid="header-volume-popover"
                className="absolute right-0 top-10 z-50 w-60 rounded-2xl glass-panel p-3.5 shadow-xl space-y-2.5"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-800 dark:text-slate-100">
                    机器人扬声器音量
                  </span>
                  <span className="font-mono text-xs font-bold text-cyan-600 dark:text-cyan-400">
                    {status.muted ? '已静音' : `${draftVol}%`}
                  </span>
                </div>
                <input
                  data-testid="header-volume-slider"
                  type="range"
                  min={0}
                  max={100}
                  step={5}
                  value={draftVol}
                  onChange={(e) => {
                    setDraggingVol(true);
                    setDraftVol(Number(e.target.value));
                  }}
                  onPointerUp={() => {
                    setDraggingVol(false);
                    onChangeVolume(draftVol);
                  }}
                  onKeyUp={() => {
                    setDraggingVol(false);
                    onChangeVolume(draftVol);
                  }}
                  className="w-full accent-cyan-600 cursor-pointer"
                />
                <div className="grid grid-cols-4 gap-1">
                  {[25, 50, 75, 100].map((v) => (
                    <button
                      key={v}
                      type="button"
                      disabled={volumeBusy}
                      onClick={() => {
                        setDraftVol(v);
                        onChangeVolume(v);
                      }}
                      className={`py-1 rounded-lg text-[11px] font-mono border cursor-pointer transition ${
                        speakerVolume === v
                          ? 'bg-cyan-600 text-white border-cyan-600'
                          : 'bg-white/70 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300'
                      }`}
                    >
                      {v}%
                    </button>
                  ))}
                </div>
                <div className="flex items-center justify-between pt-1 border-t border-slate-200/70 dark:border-slate-700/70">
                  <button
                    type="button"
                    onClick={onToggleMute}
                    className={`px-2.5 py-1 rounded-lg text-[11px] font-medium border cursor-pointer ${
                      status.muted
                        ? 'bg-emerald-600 text-white border-emerald-600'
                        : 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-400/50'
                    }`}
                  >
                    {status.muted ? '取消静音并恢复拾音' : '强制静音 + 断麦'}
                  </button>
                  <button
                    type="button"
                    onClick={() => setVolOpen(false)}
                    className="text-[11px] text-slate-500 hover:text-slate-800 dark:hover:text-slate-200 cursor-pointer"
                  >
                    收起
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Chat Drawer Toggle */}
          <button
            type="button"
            data-testid="toggle-chat-drawer-btn"
            onClick={onToggleChatDrawer}
            className={`h-8 px-3 rounded-xl border text-xs font-semibold inline-flex items-center gap-1.5 transition cursor-pointer ${
              chatDrawerOpen
                ? 'btn-accent-grad border-transparent'
                : 'bg-white/75 dark:bg-slate-800/80 border-slate-200/80 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-cyan-400'
            }`}
          >
            <MessageSquareText className="w-3.5 h-3.5" />
            <span>对话</span>
            {agentRunning && (
              <span
                className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse"
                title="Agent 任务执行中"
              />
            )}
            {chatCount > 0 && (
              <span
                className={`px-1.5 py-0.2 rounded-full text-[10px] font-mono ${
                  chatDrawerOpen ? 'bg-white/25 text-white' : 'bg-cyan-500/15 text-cyan-700 dark:text-cyan-300'
                }`}
              >
                {chatCount}
              </span>
            )}
          </button>

          {/* E-STOP */}
          {!isEstop ? (
            <button
              type="button"
              data-testid="header-estop-btn"
              disabled={busyCommand === 'estop'}
              onClick={onTriggerEstop}
              className="h-8 px-3.5 rounded-xl bg-gradient-to-r from-red-600 to-rose-600 hover:from-red-500 hover:to-rose-500 text-white text-xs font-bold inline-flex items-center gap-1.5 shadow-sm shadow-red-600/30 cursor-pointer"
            >
              <AlertOctagon className="w-3.5 h-3.5" />
              <span>急停</span>
            </button>
          ) : confirmClearEstop ? (
            <div className="inline-flex items-center gap-1">
              <button
                type="button"
                onClick={() => {
                  setConfirmClearEstop(false);
                  onClearEstop();
                }}
                className="h-8 px-2.5 rounded-xl bg-emerald-600 text-white text-xs font-semibold cursor-pointer"
              >
                确认解除
              </button>
              <button
                type="button"
                onClick={() => setConfirmClearEstop(false)}
                className="h-8 px-2 rounded-xl bg-slate-200 dark:bg-slate-700 text-xs cursor-pointer"
              >
                取消
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => setConfirmClearEstop(true)}
              className="h-8 px-3 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-bold inline-flex items-center gap-1.5 cursor-pointer"
            >
              <ShieldCheck className="w-3.5 h-3.5" />
              <span>解除急停</span>
            </button>
          )}
        </div>
      </header>

      {/* Console update available banner */}
      {consoleUpdateAvailable && (
        <div
          data-testid="console-update-banner"
          className="rounded-xl px-3 py-1.5 bg-amber-500/15 border border-amber-400/60 text-amber-800 dark:text-amber-200 text-xs flex items-center justify-between gap-2"
        >
          <span className="inline-flex items-center gap-1.5 truncate">
            <RefreshCw className="w-3.5 h-3.5 shrink-0 text-amber-600 dark:text-amber-300" />
            <span>检测到控制台前端已更新版本，建议立即刷新页面以同步最新界面与功能。</span>
          </span>
          <button
            type="button"
            data-testid="console-reload-btn"
            onClick={() => window.location.reload()}
            className="px-2.5 py-0.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 text-[11px] font-semibold inline-flex items-center gap-1 cursor-pointer shrink-0"
          >
            <RefreshCw className="w-3 h-3" />
            <span>立即刷新</span>
          </button>
        </div>
      )}

      {/* Connection error banner */}
      {connectionError && (
        <div className="rounded-xl px-3 py-1.5 bg-red-500/12 border border-red-400/50 text-red-700 dark:text-red-300 text-xs flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 truncate">
            <WifiOff className="w-3.5 h-3.5 shrink-0" />
            <span>后端连接异常：{connectionError}</span>
          </span>
          <button
            type="button"
            disabled={retryingConnection}
            onClick={onRetryConnection}
            className="px-2 py-0.5 rounded-lg bg-red-600 text-white text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer shrink-0"
          >
            <RefreshCw className={`w-3 h-3 ${retryingConnection ? 'animate-spin' : ''}`} />
            重连
          </button>
        </div>
      )}
    </div>
  );
}
