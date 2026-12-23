/**
 * Slim bottom status bar ported from Leonhart999/slam-autonav-console (StatusBar.vue, MIT License).
 */

import { Activity, Hand, OctagonX, Radar } from 'lucide-react';
import type {
  AgentTaskState,
  AutonomyLevel,
  RobotStatus,
  SlamMonitorSnapshot,
} from '../types/console';
import {
  getAgentStepSummary,
  getAutonomyOption,
  isAgentTaskActive,
} from '../utils/agentTrace';

interface BottomStatusBarProps {
  status: RobotStatus;
  monitor: SlamMonitorSnapshot | null;
  connected: boolean;
  onStopMotion: () => void;
  activeAgentTask?: AgentTaskState | null;
  cancellingAgentTask?: boolean;
  onCancelAgentTask?: (taskId?: string) => void;
  onOpenAgentTrace?: () => void;
}

export function BottomStatusBar({
  status,
  monitor,
  connected,
  onStopMotion,
  activeAgentTask = null,
  cancellingAgentTask = false,
  onCancelAgentTask,
  onOpenAgentTrace,
}: BottomStatusBarProps) {
  const pose = monitor?.pose ?? status.robot_pose;
  const odomSrc = monitor?.odom_source || 'none';
  const activeEng = monitor?.slam_engine?.active;
  const mappingActive = Boolean(monitor?.mapping_active);
  const relocState = monitor?.relocalization?.state;
  const isGatewayOffline = status.gateway?.mode === 'server_proxy' && status.robot_online === false;
  const odomLabel = activeEng === 'conflict' ? '双引擎冲突' : monitor?.slam_engine?.external ? '外部托管' : mappingActive
    ? activeEng === 'official' || odomSrc === 'official' || odomSrc === 'slam'
      ? '建图中 (官方 SLAM)'
      : activeEng === 'lightweight' || odomSrc === 'imu_icp'
        ? '建图中 (轻量预览)'
        : '建图中 (FAST-LIO2)'
    : odomSrc === 'fast_lio' || odomSrc === 'prior_reloc' || activeEng === 'fast_lio'
      ? relocState === 'localized'
        ? '已定位 (FAST-LIO2)'
        : 'FAST-LIO2 · 定位未确认'
      : odomSrc === 'official' || odomSrc === 'slam' || activeEng === 'official'
        ? '官方 SLAM · 定位未确认'
        : odomSrc === 'imu_icp'
          ? '轻量预览里程计 (IMU+2D)'
          : isGatewayOffline
            ? '机器人离线'
            : status.bridge_mode === 'standalone'
              ? '本地仿真里程计'
              : '未启动定位';

  const healthyTopics = monitor ? monitor.topics.filter((t) => t.healthy).length : 0;
  const totalTopics = monitor ? monitor.topics.length : 0;
  const healthyTf = monitor ? monitor.tf_edges.filter((e) => e.present).length : 0;
  const totalTf = monitor ? monitor.tf_edges.length : 0;

  const isEstop = status.state === 'ESTOP';
  const task = activeAgentTask ?? status.active_agent_task ?? null;
  const effectiveAutonomy: AutonomyLevel = isEstop
    ? 'L0_QA_ONLY'
    : (status.autonomy_level ?? task?.autonomy_level ?? 'L0_QA_ONLY');
  const autonomyMeta = getAutonomyOption(effectiveAutonomy);
  const agentRunning = isAgentTaskActive(task);
  const stepSummary = getAgentStepSummary(task);

  return (
    <footer
      data-testid="bottom-status-bar"
      className="glass-panel rounded-[14px] px-3.5 py-1.5 flex items-center justify-between gap-3 text-[11.5px] text-slate-600 dark:text-slate-300 shrink-0"
    >
      <div className="flex items-center gap-3 min-w-0 overflow-x-auto">
        <span className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0">
          <span
            className={`w-2 h-2 rounded-full ${
              !connected ? 'bg-red-500 animate-pulse' : isGatewayOffline ? 'bg-amber-500' : 'bg-emerald-500'
            }`}
          />
          <strong className="text-slate-800 dark:text-slate-100">
            {!connected
              ? '后端离线'
              : status.bridge_mode === 'ros2'
                ? 'ROS 2 真机已连接'
                : isGatewayOffline
                  ? '5090 离线管理'
                  : '本地仿真已连接'}
          </strong>
        </span>

        <span className="h-3.5 w-px bg-slate-300/80 dark:bg-slate-700 shrink-0" />

        <span
          className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10.5px] font-medium whitespace-nowrap shrink-0 ${
            relocState === 'localized' && activeEng === 'fast_lio' && !monitor?.slam_engine?.external
              ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
              : odomSrc === 'imu_icp'
                ? 'bg-cyan-500/15 text-cyan-700 dark:text-cyan-300'
                : 'bg-slate-500/12 text-slate-600 dark:text-slate-400'
          }`}
          title="当前 3D 点云与定位所使用的里程计算法来源"
        >
          <Radar className="w-3 h-3" />
          <span>{odomLabel}</span>
        </span>
        {status.voice_session && status.bridge_mode === 'ros2' && <span className="whitespace-nowrap">
          {status.muted ? '已静音' : status.voice_session.speaking ? '播报中' : status.voice_session.listening
            ? `对话中 ${Math.ceil(status.voice_session.remaining_s)}s` : `等待唤醒 · ${status.voice_session.wake_word}`}
        </span>}

        <span
          data-testid="bottom-autonomy-pill"
          className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10.5px] font-semibold whitespace-nowrap shrink-0 border ${
            isEstop
              ? 'bg-red-500/15 border-red-500/40 text-red-700 dark:text-red-300'
              : effectiveAutonomy === 'L2_AUTONOMOUS_EXPLORE'
                ? 'bg-violet-500/15 border-violet-500/40 text-violet-700 dark:text-violet-300'
                : effectiveAutonomy === 'L1_VISUAL_APPROACH'
                  ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-700 dark:text-cyan-300'
                  : 'bg-slate-500/12 border-slate-400/35 text-slate-600 dark:text-slate-300'
          }`}
          title={autonomyMeta.description}
        >
          <span>{isEstop ? 'L0 急停锁定' : autonomyMeta.badgeLabel}</span>
        </span>

        {agentRunning && (
          <button
            type="button"
            data-testid="bottom-agent-step-summary"
            onClick={onOpenAgentTrace}
            title={stepSummary || '点击查看 Agent 实时执行轨迹'}
            className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-cyan-500/12 border border-cyan-500/40 text-cyan-800 dark:text-cyan-200 text-[10.5px] font-medium whitespace-nowrap shrink-0 max-w-[240px] ${
              onOpenAgentTrace ? 'cursor-pointer hover:bg-cyan-500/20' : ''
            }`}
          >
            <Activity className="w-3 h-3 text-cyan-500 animate-pulse shrink-0" />
            <span className="truncate">{stepSummary || 'Agent 执行中...'}</span>
          </button>
        )}

        {pose && (
          <>
            <span className="h-3.5 w-px bg-slate-300/80 dark:bg-slate-700 shrink-0 hidden sm:inline-block" />
            <span className="font-mono whitespace-nowrap shrink-0 hidden sm:inline">
              x {pose.x.toFixed(2)}m · y {pose.y.toFixed(2)}m · yaw {((pose.yaw * 180) / Math.PI).toFixed(0)}°
            </span>
          </>
        )}

        {monitor && (
          <>
            {monitor.costmaps?.global?.available && <span className="whitespace-nowrap" title={monitor.costmaps.global.source}>
              全局代价图 · {monitor.costmaps.global.source === 'ros_costmap' ? 'ROS' : '本地合成'}
            </span>}
            <span className="h-3.5 w-px bg-slate-300/80 dark:bg-slate-700 shrink-0 hidden md:inline-block" />
            <span className="font-mono whitespace-nowrap shrink-0 hidden md:inline text-slate-500 dark:text-slate-400">
              话题 {healthyTopics}/{totalTopics} · TF {healthyTf}/{totalTf} · 点云 {monitor.map_point_count.toLocaleString()}
            </span>
          </>
        )}
      </div>

      <div className="flex items-center gap-2 shrink-0">
        {status.detail_message && (
          <span className="hidden xl:inline text-[11px] text-slate-500 dark:text-slate-400 truncate max-w-[260px]">
            {status.detail_message}
          </span>
        )}
        {agentRunning && onCancelAgentTask && (
          <button
            type="button"
            data-testid="bottom-interrupt-agent-btn"
            disabled={cancellingAgentTask}
            onClick={() => onCancelAgentTask(task?.task_id)}
            title="立即打断当前 Agent 自主任务并接管控制权"
            className="h-7 px-2.5 rounded-lg bg-red-600 hover:bg-red-700 disabled:opacity-50 text-white text-[11px] font-bold inline-flex items-center gap-1 cursor-pointer transition shadow-sm shadow-red-600/25 whitespace-nowrap"
          >
            <Hand className="w-3.5 h-3.5" />
            <span>打断接管</span>
          </button>
        )}
        <button
          type="button"
          onClick={onStopMotion}
          title="立即停止机器人当前移动与导航"
          className="h-7 px-2.5 rounded-lg bg-slate-900/6 dark:bg-slate-800 hover:bg-red-500/15 hover:text-red-600 dark:hover:text-red-300 border border-slate-300/70 dark:border-slate-700 text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer transition"
        >
          <OctagonX className="w-3.5 h-3.5" />
          <span>停运动</span>
        </button>
      </div>
    </footer>
  );
}
