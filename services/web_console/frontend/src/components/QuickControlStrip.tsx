import { useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  Compass,
  Home,
  Navigation,
  OctagonX,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import type { AudienceLevel, CommandRequest, RobotStatus, TaskMode } from '../types/console';

interface QuickControlStripProps {
  status: RobotStatus;
  taskMode?: TaskMode;
  selectedRouteName?: string;
  hasSelectedRoute?: boolean;
  busyCommand: string | null;
  onCommand: (cmd: CommandRequest) => Promise<void>;
  onStartRouteTour?: () => void;
  onOpenPresets?: () => void;
}

const AUDIENCE_OPTIONS: { value: AudienceLevel; label: string }[] = [
  { value: 'brief', label: '简略' },
  { value: 'standard', label: '标准' },
  { value: 'expert', label: '专家' },
];

export function QuickControlStrip({
  status,
  taskMode,
  selectedRouteName = '',
  hasSelectedRoute = false,
  busyCommand,
  onCommand,
  onStartRouteTour,
  onOpenPresets,
}: QuickControlStripProps) {
  const [confirmStandby, setConfirmStandby] = useState(false);

  const effMode: TaskMode = taskMode || status.task_mode || 'tour';
  const isPaused = status.paused || status.state === 'PAUSED';
  const isEstop = status.state === 'ESTOP';
  const postureReady = status.motion_posture_ready !== false;
  const locomotionUnlocked = Boolean(status.enable_locomotion);
  const blockReason = status.motion_block_reason || '';

  return (
    <section
      aria-label="任务控制卡片"
      className="glass-panel rounded-2xl p-3.5 space-y-3 flex flex-col"
    >
      {/* Header + Live Telemetry Summary */}
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-xs font-semibold text-slate-900 dark:text-slate-100 whitespace-nowrap inline-flex items-center gap-1.5">
          {effMode === 'tour' ? (
            <>
              <Sparkles className="w-3.5 h-3.5 text-cyan-600" />
              <span>导览流程主控</span>
            </>
          ) : effMode === 'inspection' ? (
            <>
              <Compass className="w-3.5 h-3.5 text-cyan-600" />
              <span>巡检状态与安全遥测</span>
            </>
          ) : (
            <>
              <ShieldCheck className="w-3.5 h-3.5 text-cyan-600" />
              <span>快捷微动与自由交互</span>
            </>
          )}
        </h2>
        <span
          className="text-[11px] text-slate-500 dark:text-slate-400 truncate max-w-[200px]"
          title={status.detail_message}
        >
          {status.detail_message}
        </span>
      </div>

      {/* Mode 1: Guided Tour Controls (explicitly splits 原地迎宾问候 vs 启动路线导览) */}
      {effMode === 'tour' && (
        <>
          <div className="grid grid-cols-2 gap-2 relative">
            <button
              type="button"
              data-testid="tour-welcome-only-btn"
              disabled={isEstop || busyCommand === 'start_welcome'}
              onClick={() => void onCommand({ command: 'start_welcome', poi_id: '' })}
              title="仅在原地播报欢迎语、挥手微笑并进入语音互动问答待命（不会自行开走）"
              className={`min-h-[44px] px-2.5 py-1 rounded-xl text-xs font-semibold flex flex-col items-center justify-center border transition-all cursor-pointer disabled:opacity-45 whitespace-nowrap ${
                status.state === 'WELCOMING'
                  ? 'bg-cyan-500/18 border-cyan-500 text-cyan-800 dark:text-cyan-200'
                  : 'bg-white/80 dark:bg-slate-900/75 border-slate-200 dark:border-slate-700 text-slate-800 dark:text-slate-100 hover:border-cyan-400'
              }`}
            >
              <span className="inline-flex items-center gap-1">
                <Sparkles className="w-3.5 h-3.5 text-cyan-600 dark:text-cyan-400 shrink-0" />
                <span>迎宾问候</span>
              </span>
              <span className="text-[9.5px] font-normal opacity-75">原地欢迎 · 问答待命</span>
            </button>

            <button
              type="button"
              data-testid="tour-launch-route-btn"
              disabled={isEstop || busyCommand === 'start_welcome' || !onStartRouteTour}
              onClick={() => onStartRouteTour?.()}
              title={hasSelectedRoute ? `按路线「${selectedRouteName}」逐站导航讲解` : '请先选择导览路线'}
              className="min-h-[44px] px-2.5 py-1 rounded-xl text-xs font-semibold flex flex-col items-center justify-center btn-accent-grad transition-all cursor-pointer disabled:opacity-45 whitespace-nowrap"
            >
              <span className="inline-flex items-center gap-1">
                <Navigation className="w-3.5 h-3.5 shrink-0" />
                <span>启动路线导览</span>
              </span>
              <span className="text-[9.5px] font-normal opacity-85 truncate max-w-[120px]">
                {hasSelectedRoute ? selectedRouteName || '已选路线' : '按路线逐站讲解'}
              </span>
            </button>

            <button
              type="button"
              disabled={isEstop || busyCommand === 'pause' || busyCommand === 'resume'}
              onClick={() => void onCommand({ command: isPaused ? 'resume' : 'pause' })}
              className={`min-h-[40px] px-2.5 py-1 rounded-xl text-xs font-semibold inline-flex items-center justify-center gap-1.5 border transition-all cursor-pointer disabled:opacity-45 whitespace-nowrap ${
                isPaused
                  ? 'bg-amber-500/20 border-amber-500 text-amber-800 dark:text-amber-300'
                  : 'bg-white/75 dark:bg-slate-900/75 border-slate-200 dark:border-slate-700 text-slate-800 dark:text-slate-100 hover:bg-slate-100 dark:hover:bg-slate-800'
              }`}
            >
              {isPaused ? <Play className="w-3.5 h-3.5 shrink-0" /> : <Pause className="w-3.5 h-3.5 shrink-0" />}
              <span>{isPaused ? '继续导览' : '暂停导览'}</span>
            </button>

            <div className="relative">
              <button
                type="button"
                disabled={isEstop || busyCommand === 'return_standby'}
                onClick={() => setConfirmStandby((v) => !v)}
                className="w-full min-h-[40px] px-2.5 rounded-xl text-xs font-medium inline-flex items-center justify-center gap-1.5 border border-slate-200 dark:border-slate-700 bg-white/75 dark:bg-slate-900/75 text-slate-700 dark:text-slate-200 hover:border-rose-400/60 hover:text-rose-700 dark:hover:text-rose-300 transition-all cursor-pointer disabled:opacity-45 whitespace-nowrap"
              >
                <Home className="w-3.5 h-3.5 shrink-0" />
                <span>返航待机位</span>
              </button>

              {confirmStandby && (
                <div className="absolute right-0 top-[44px] z-30 w-56 p-3 rounded-xl bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 shadow-xl text-xs">
                  <p className="text-slate-800 dark:text-slate-100 font-medium mb-1">
                    确认中断导览并返航？
                  </p>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400 mb-2">
                    机器人将返回大厅待机充电位。
                  </p>
                  <div className="flex items-center justify-end gap-1.5">
                    <button
                      type="button"
                      onClick={() => setConfirmStandby(false)}
                      className="px-2.5 py-1 rounded-lg text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
                    >
                      取消
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setConfirmStandby(false);
                        void onCommand({ command: 'return_standby' });
                      }}
                      className="px-2.5 py-1 rounded-lg bg-rose-600 hover:bg-rose-700 text-white font-semibold cursor-pointer"
                    >
                      确认返航
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Audience Depth 3-Way Toggle (tour mode only) */}
          <div className="pt-2.5 border-t border-slate-200/70 dark:border-slate-800/80 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-[11.5px] font-medium text-slate-700 dark:text-slate-300">讲解深度</span>
              <span className="text-[10.5px] font-mono text-slate-400">{status.audience_level}</span>
            </div>
            <div
              role="radiogroup"
              aria-label="讲解深度选择"
              className="grid grid-cols-3 gap-1 p-1 rounded-xl bg-slate-100/90 dark:bg-slate-950/75 border border-slate-200/70 dark:border-slate-800"
            >
              {AUDIENCE_OPTIONS.map((opt) => {
                const active = status.audience_level === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    disabled={busyCommand === 'audience_level'}
                    onClick={() => void onCommand({ command: 'audience_level', audience_level: opt.value })}
                    className={`min-h-[32px] rounded-lg text-xs font-medium transition-all cursor-pointer whitespace-nowrap ${
                      active
                        ? 'bg-white dark:bg-cyan-500/20 text-cyan-700 dark:text-cyan-200 border border-cyan-500/40 font-semibold shadow-xs'
                        : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>
        </>
      )}

      {/* Mode 2: Autonomous Inspection Mode (no welcome / narration clutter) */}
      {effMode === 'inspection' && (
        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            disabled={isEstop || busyCommand === 'pause' || busyCommand === 'resume'}
            onClick={() => void onCommand({ command: isPaused ? 'resume' : 'pause' })}
            className={`min-h-[38px] px-2.5 rounded-xl text-xs font-semibold inline-flex items-center justify-center gap-1.5 border cursor-pointer disabled:opacity-45 ${
              isPaused
                ? 'bg-amber-500/20 border-amber-500 text-amber-800 dark:text-amber-300'
                : 'bg-white/75 dark:bg-slate-900/75 border-slate-200 dark:border-slate-700 text-slate-800 dark:text-slate-100'
            }`}
          >
            {isPaused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
            <span>{isPaused ? '恢复巡检' : '暂停巡检'}</span>
          </button>
          <button
            type="button"
            disabled={isEstop || busyCommand === 'return_standby'}
            onClick={() => void onCommand({ command: 'return_standby' })}
            className="min-h-[38px] px-2.5 rounded-xl text-xs font-medium inline-flex items-center justify-center gap-1.5 border border-slate-200 dark:border-slate-700 bg-white/75 dark:bg-slate-900/75 text-slate-700 dark:text-slate-200 hover:border-rose-400/60 cursor-pointer disabled:opacity-45"
          >
            <Home className="w-3.5 h-3.5" />
            <span>结束巡检返航</span>
          </button>
        </div>
      )}

      {/* Mode 3: General Agent Operation (quick micro-motion & safe step pad) */}
      {effMode === 'general' && (
        <div className="space-y-2">
          <div className="grid grid-cols-3 gap-1.5">
            <button
              type="button"
              disabled={isEstop || !locomotionUnlocked}
              onClick={() => void onCommand({ command: 'turn_body', poi_id: JSON.stringify({ angle_deg: 30 }) })}
              className="h-9 rounded-xl bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-medium inline-flex items-center justify-center gap-1 hover:border-cyan-400 cursor-pointer disabled:opacity-40"
            >
              <RotateCcw className="w-3.5 h-3.5 text-cyan-600" />
              <span>左转30°</span>
            </button>
            <button
              type="button"
              disabled={isEstop || !locomotionUnlocked}
              onClick={() => void onCommand({ command: 'move_relative', poi_id: JSON.stringify({ dx_m: 0.5, dy_m: 0 }) })}
              className="h-9 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold inline-flex items-center justify-center gap-1 cursor-pointer disabled:opacity-40"
            >
              <ArrowUp className="w-3.5 h-3.5" />
              <span>前0.5m</span>
            </button>
            <button
              type="button"
              disabled={isEstop || !locomotionUnlocked}
              onClick={() => void onCommand({ command: 'turn_body', poi_id: JSON.stringify({ angle_deg: -30 }) })}
              className="h-9 rounded-xl bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-medium inline-flex items-center justify-center gap-1 hover:border-cyan-400 cursor-pointer disabled:opacity-40"
            >
              <RotateCw className="w-3.5 h-3.5 text-cyan-600" />
              <span>右转30°</span>
            </button>
            <button
              type="button"
              disabled={isEstop || !locomotionUnlocked}
              onClick={() => void onCommand({ command: 'move_relative', poi_id: JSON.stringify({ dx_m: -0.35, dy_m: 0 }) })}
              className="h-9 rounded-xl bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-medium inline-flex items-center justify-center gap-1 hover:border-cyan-400 cursor-pointer disabled:opacity-40"
            >
              <ArrowDown className="w-3.5 h-3.5 text-slate-500" />
              <span>退0.35m</span>
            </button>
            <button
              type="button"
              disabled={busyCommand === 'stop_motion'}
              onClick={() => void onCommand({ command: 'stop_motion' })}
              className="col-span-2 h-9 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <OctagonX className="w-3.5 h-3.5" />
              <span>立即停步</span>
            </button>
          </div>
          {!locomotionUnlocked && (
            <p className="text-[10.5px] text-amber-700 dark:text-amber-300 bg-amber-500/10 border border-amber-400/30 rounded-lg px-2 py-1">
              底盘当前已锁定，可在页面顶部状态栏一键解锁后测试自主运动。
            </p>
          )}
        </div>
      )}

      {/* Obstacle & Posture Telemetry Strip (concise across all modes; locks now live in TopStatusHeader) */}
      <div className="pt-2 border-t border-slate-200/70 dark:border-slate-800/80 space-y-1.5">
        <div className="flex items-center justify-between gap-2 text-[11px]">
          <span className="text-slate-500 dark:text-slate-400">安全守卫实时感知</span>
          <span
            className={`font-mono px-1.5 py-0.5 rounded ${
              postureReady
                ? 'text-emerald-700 dark:text-emerald-300 bg-emerald-500/10'
                : 'text-rose-700 dark:text-rose-300 bg-rose-500/15 font-semibold'
            }`}
          >
            {status.mc_action || 'UNKNOWN'}
            {typeof status.front_obstacle_m === 'number' ? ` · 前${status.front_obstacle_m.toFixed(2)}m` : ''}
            {typeof status.left_obstacle_m === 'number' && status.left_obstacle_m < 1.2
              ? ` 左${status.left_obstacle_m.toFixed(2)}m`
              : ''}
            {typeof status.right_obstacle_m === 'number' && status.right_obstacle_m < 1.2
              ? ` 右${status.right_obstacle_m.toFixed(2)}m`
              : ''}
          </span>
        </div>

        {!postureReady && (
          <p className="text-[10.5px] leading-snug px-2 py-1 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-700 dark:text-rose-300">
            {blockReason || '当前处于非站立模式，禁止底盘移动，请先切至 STAND_DEFAULT。'}
          </p>
        )}

        {onOpenPresets && (
          <button
            type="button"
            onClick={onOpenPresets}
            className="w-full min-h-[30px] px-2.5 rounded-xl text-[11px] font-medium inline-flex items-center justify-center gap-1.5 border border-slate-200/80 dark:border-slate-700/80 bg-slate-50/80 dark:bg-slate-900/60 text-slate-600 dark:text-slate-300 hover:border-cyan-500/50 hover:text-cyan-700 dark:hover:text-cyan-300 transition-colors cursor-pointer"
          >
            <Sparkles className="w-3 h-3 shrink-0 text-cyan-600 dark:text-cyan-400" />
            <span>查看预设动作与表情库</span>
          </button>
        )}
      </div>
    </section>
  );
}
