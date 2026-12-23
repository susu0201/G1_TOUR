/**
 * 01 Task Control View (任务主控):
 * Unified onto real SLAM 2D occupancy grid canvas (`OccupancyGrid2DCanvas`) with:
 * - Hierarchical Route selection, A* chained route preview & numbered station badges
 * - Live tour progress (done / active / pending), Pause/Resume, Skip Stop, Return to Standby
 * - Multi-purpose mode switching (导览讲解 / 自主巡检 / 通用作业)
 */

import { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  Bot,
  Compass,
  Hand,
  Home,
  Navigation,
  Pause,
  Play,
  Repeat,
  ShieldCheck,
  SkipForward,
  Square,
  Waypoints,
} from 'lucide-react';
import type {
  AgentTaskState,
  AutonomyLevel,
  CommandRequest,
  CustomRouteItem,
  RobotPose,
  RobotStatus,
  RoomInfo,
  RoutePreviewResponse,
  RouteStopStatusItem,
  TaskMode,
  WorldToMapCalibration,
} from '../types/console';
import {
  getAgentStepSummary,
  getAutonomyOption,
  isAgentTaskActive,
} from '../utils/agentTrace';
import type { SlamLiveData } from '../hooks/useSlamLiveData';
import { consoleApi } from '../services/api';
import { OccupancyGrid2DCanvas } from '../components/OccupancyGrid2DCanvas';
import { FloorPlanMap18F } from '../components/FloorPlanMap18F';
import { RobotCameraCard } from '../components/RobotCameraCard';
import { QuickControlStrip } from '../components/QuickControlStrip';
import { DEFAULT_RVIZ_LAYERS } from '../utils/slamPrefs';

interface TaskControlViewProps {
  darkMode: boolean;
  slam: SlamLiveData;
  status: RobotStatus;
  rooms: RoomInfo[];
  customRoutes: CustomRouteItem[];
  selectedRouteId: string;
  standbyPoint?: RobotPose | null;
  mapCalibration?: WorldToMapCalibration | null;
  busyCommand: string | null;
  onSelectRoute: (routeId: string) => void;
  onOpenRouteEditor: () => void;
  onCommand: (cmd: CommandRequest) => Promise<void>;
  onQuickRoomExplain: (room: RoomInfo) => void;
  onOpenSettingsPresets: () => void;
  onJumpToNav: () => void;
  onTaskModeChanged: (mode: TaskMode) => void;
  onNotify: (msg: string, level?: 'info' | 'success' | 'warn' | 'error') => void;
  activeAgentTask?: AgentTaskState | null;
  cancellingAgentTask?: boolean;
  onCancelAgentTask?: (taskId?: string) => void;
  onOpenAgentTrace?: () => void;
}

export function TaskControlView({
  darkMode,
  slam,
  status,
  rooms,
  customRoutes,
  selectedRouteId,
  standbyPoint = null,
  mapCalibration = null,
  busyCommand,
  onSelectRoute,
  onOpenRouteEditor,
  onCommand,
  onQuickRoomExplain,
  onOpenSettingsPresets,
  onJumpToNav,
  onTaskModeChanged,
  onNotify,
  activeAgentTask = null,
  cancellingAgentTask = false,
  onCancelAgentTask,
  onOpenAgentTrace,
}: TaskControlViewProps) {
  const taskMode: TaskMode = status.task_mode || 'tour';
  const [modeBusy, setModeBusy] = useState(false);
  const [patrolLoop, setPatrolLoop] = useState(true);
  const [patrolBusy, setPatrolBusy] = useState(false);
  const [preview, setPreview] = useState<RoutePreviewResponse | null>(null);

  const is18fScene = (status.map_source || 'svg_18f') !== 'slam_grid';
  const [mapViewMode, setMapViewMode] = useState<'svg_18f' | 'slam_2d'>('slam_2d');
  const [showFloorOverlay, setShowFloorOverlay] = useState(true);
  useEffect(() => {
    setMapViewMode('slam_2d');
  }, [status.active_scene_id, status.map_source]);
  const show18fSvg = is18fScene && mapViewMode === 'svg_18f';
  const selectedRoute = customRoutes.find((r) => r.route_id === selectedRouteId) ?? customRoutes[0] ?? null;
  const effectiveRouteId = selectedRoute?.route_id || '';
  const isMoving = status.state === 'NAVIGATING' || status.state === 'RETURNING';
  const tourProg = status.tour_progress;
  const tourActive = Boolean(tourProg?.active && (tourProg.total_stops || 0) > 0);
  const isPaused = status.state === 'PAUSED' || Boolean(status.paused);
  const agentTask = activeAgentTask ?? status.active_agent_task ?? null;
  const agentRunning = isAgentTaskActive(agentTask);
  const autonomyLevel: AutonomyLevel =
    status.state === 'ESTOP'
      ? 'L0_QA_ONLY'
      : (status.autonomy_level ?? agentTask?.autonomy_level ?? 'L0_QA_ONLY');
  const autonomyMeta = getAutonomyOption(autonomyLevel);
  const agentStepSummary = getAgentStepSummary(agentTask);
  const showAgentStatusBar = Boolean(agentTask) || autonomyLevel !== 'L0_QA_ONLY';

  useEffect(() => {
    let cancelled = false;
    if (!effectiveRouteId) {
      setPreview(null);
      return;
    }
    consoleApi
      .previewRoutePath(effectiveRouteId)
      .then((res) => {
        if (!cancelled) setPreview(res);
      })
      .catch(() => {
        if (!cancelled) setPreview(null);
      });
    return () => {
      cancelled = true;
    };
  }, [effectiveRouteId, customRoutes, rooms]);

  // Merge live FSM stop status (done/active/skipped) into selected route stops when active
  const mergedStops: RouteStopStatusItem[] = useMemo(() => {
    if (tourProg && tourProg.stops.length > 0 && (!effectiveRouteId || tourProg.route_id === effectiveRouteId)) {
      return tourProg.stops;
    }
    return preview?.stops || [];
  }, [tourProg, effectiveRouteId, preview]);

  const handleSwitchMode = async (next: TaskMode) => {
    if (next === taskMode) return;
    setModeBusy(true);
    try {
      const res = await consoleApi.setTaskMode(next);
      onTaskModeChanged(res.task_mode);
      onNotify(res.message, 'success');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '切换模式失败', 'error');
    } finally {
      setModeBusy(false);
    }
  };

  const handleStartTour = async () => {
    if (!selectedRoute) {
      onNotify('请先编排一条导览路线', 'warn');
      onOpenRouteEditor();
      return;
    }
    await onCommand({ command: 'start_welcome', poi_id: selectedRoute.route_id });
  };

  const handleStartInspection = async () => {
    if (!selectedRoute || selectedRoute.room_ids.length === 0) {
      onNotify('请先在“自定义路线”中创建并勾选至少 1 个巡检点位', 'warn');
      onOpenRouteEditor();
      return;
    }
    setPatrolBusy(true);
    try {
      const wps = selectedRoute.room_ids.map((rid) => {
        const rm = rooms.find((r) => r.room_id === rid);
        return {
          room_id: rid,
          x: rm?.entry_anchor?.x,
          y: rm?.entry_anchor?.y,
          yaw: rm?.entry_anchor?.yaw,
          label: `${rid} ${rm?.name || ''}`.trim(),
        };
      });
      const seq = patrolLoop ? [...wps, ...wps] : wps;
      const res = await consoleApi.sendWaypoints(seq, 'start');
      onNotify(
        res.result.success
          ? `已启动${patrolLoop ? '循环' : '单次'}巡检任务（${selectedRoute.name} · ${wps.length} 站）`
          : res.result.message,
        res.result.success ? 'success' : 'warn'
      );
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '巡检任务启动失败', 'error');
    } finally {
      setPatrolBusy(false);
    }
  };

  const handleStopInspection = async () => {
    setPatrolBusy(true);
    try {
      await consoleApi.cancelNav();
      onNotify('已停止当前巡检导航任务', 'info');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '停止任务失败', 'error');
    } finally {
      setPatrolBusy(false);
    }
  };

  return (
    <div className="h-full min-h-0 flex flex-col gap-3">
      {/* Task Mode Switcher Bar */}
      <div className="glass-panel rounded-2xl px-3.5 py-2 flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-1.5">
          {(
            [
              ['tour', '导览讲解', Bot, '迎宾、讲解路线、深度问答'],
              ['inspection', '自主巡检', Compass, '按路线多点巡检、站点核查'],
              ['general', '通用作业', ShieldCheck, '自由交互、微动控制、D435i 视觉观察'],
            ] as const
          ).map(([id, label, Icon, tip]) => (
            <button
              key={id}
              type="button"
              data-testid={`task-mode-${id}`}
              disabled={modeBusy}
              onClick={() => void handleSwitchMode(id)}
              title={tip}
              className={`h-8 px-3 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 border transition cursor-pointer ${
                taskMode === id
                  ? 'btn-accent-grad border-transparent'
                  : 'bg-white/70 dark:bg-slate-800/80 border-slate-200/80 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-cyan-400'
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              <span>{label}</span>
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2 text-xs">
          {tourActive && tourProg && (
            <span
              data-testid="tour-progress-pill"
              className="h-7 px-2.5 rounded-lg bg-amber-500/15 border border-amber-500/40 text-amber-800 dark:text-amber-200 font-semibold inline-flex items-center gap-1.5"
            >
              <span>
                导览进度 {Math.min(tourProg.stop_index + 1, tourProg.total_stops)}/{tourProg.total_stops}
              </span>
              {tourProg.stops[tourProg.stop_index]?.label && (
                <span className="truncate max-w-[140px]">· {tourProg.stops[tourProg.stop_index].label}</span>
              )}
            </span>
          )}
          <button
            type="button"
            onClick={onJumpToNav}
            className="h-7 px-2.5 rounded-lg bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-cyan-700 dark:text-cyan-300 font-medium inline-flex items-center gap-1 hover:border-cyan-400 cursor-pointer"
          >
            <Navigation className="w-3.5 h-3.5" />
            <span>打开 2D/3D 自主导航</span>
          </button>
        </div>
      </div>

      {/* Slim 1-Row Active Agent Task Status Bar */}
      {showAgentStatusBar && (
        <div
          data-testid="task-agent-status-bar"
          className={`glass-panel rounded-xl px-3.5 py-1.5 flex items-center justify-between gap-2.5 text-xs shrink-0 ${
            agentRunning
              ? 'border-cyan-500/45 bg-cyan-500/8'
              : 'border-slate-200/75 dark:border-slate-700/75'
          }`}
        >
          <div className="flex items-center gap-2 min-w-0 flex-1">
            <span
              className={`w-2 h-2 rounded-full shrink-0 ${
                agentRunning
                  ? 'bg-cyan-500 animate-pulse'
                  : agentTask?.status === 'failed' || agentTask?.status === 'cancelled'
                    ? 'bg-rose-500'
                    : agentTask
                      ? 'bg-emerald-500'
                      : 'bg-cyan-500/70'
              }`}
            />
            <span className="px-1.5 py-0.5 rounded bg-slate-900/6 dark:bg-slate-800 border border-slate-300/60 dark:border-slate-700 font-mono text-[10.5px] font-semibold text-slate-700 dark:text-slate-200 shrink-0">
              {autonomyMeta.badgeLabel}
            </span>
            <span className="font-semibold text-slate-900 dark:text-slate-100 truncate max-w-[260px]">
              {agentTask?.goal || '自主探索/视觉趋近已就绪（待下达目标）'}
            </span>
            {agentStepSummary && agentTask && agentStepSummary !== agentTask.goal && (
              <>
                <span className="text-slate-300 dark:text-slate-600 shrink-0">·</span>
                <span className="text-[11px] text-slate-600 dark:text-slate-300 truncate">
                  {typeof agentTask.current_step === 'number' && agentTask.current_step > 0
                    ? `步骤 ${agentTask.current_step}: `
                    : ''}
                  {agentStepSummary}
                </span>
              </>
            )}
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {onOpenAgentTrace && (
              <button
                type="button"
                data-testid="task-view-agent-trace-btn"
                onClick={onOpenAgentTrace}
                className="h-6.5 px-2.5 rounded-lg bg-white/85 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-[11px] font-medium text-cyan-700 dark:text-cyan-300 hover:border-cyan-400 inline-flex items-center gap-1 cursor-pointer whitespace-nowrap"
              >
                <Activity className="w-3 h-3" />
                <span>查看轨迹</span>
              </button>
            )}
            {agentRunning && onCancelAgentTask && (
              <button
                type="button"
                data-testid="task-cancel-agent-btn"
                disabled={cancellingAgentTask}
                onClick={() => onCancelAgentTask(agentTask?.task_id)}
                className="h-6.5 px-2.5 rounded-lg bg-red-600 hover:bg-red-700 disabled:opacity-50 text-white text-[11px] font-bold inline-flex items-center gap-1 cursor-pointer whitespace-nowrap"
              >
                <Hand className="w-3 h-3" />
                <span>打断接管</span>
              </button>
            )}
          </div>
        </div>
      )}

      {/* Main 2-column spacious workspace */}
      <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-3">
        {/* Left: Unified Real SLAM 2D Tour Stage */}
        <section className="lg:col-span-7 xl:col-span-8 min-h-0 flex flex-col glass-panel rounded-2xl overflow-hidden">
          {/* Unified Route Toolbar */}
          <div className="px-3 py-2 border-b border-slate-200/70 dark:border-slate-700/70 bg-white/55 dark:bg-slate-900/55 flex flex-wrap items-center justify-between gap-2 shrink-0">
            <div className="flex flex-wrap items-center gap-1.5 min-w-0">
              <select
                data-testid="tour-route-select"
                value={effectiveRouteId}
                onChange={(e) => onSelectRoute(e.target.value)}
                className="h-8 px-2.5 rounded-lg text-xs font-medium bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 max-w-[220px]"
              >
                {customRoutes.length === 0 ? (
                  <option value="">暂无已编排路线（请先编排）</option>
                ) : (
                  customRoutes.map((rt) => (
                    <option key={rt.route_id} value={rt.route_id}>
                      {rt.name}（{rt.room_ids.length} 区域）
                    </option>
                  ))
                )}
              </select>
              <button
                type="button"
                data-testid="open-route-composer-btn"
                onClick={onOpenRouteEditor}
                className="h-8 px-2.5 rounded-lg bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-medium text-cyan-700 dark:text-cyan-300 inline-flex items-center gap-1 hover:border-cyan-400 cursor-pointer"
              >
                <Waypoints className="w-3.5 h-3.5" />
                <span>编排路线</span>
              </button>
              {preview && preview.polyline.length >= 2 && (
                <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400 px-1.5">
                  {mergedStops.length} 讲解站 · {preview.total_distance_m.toFixed(1)}m
                </span>
              )}
              {is18fScene && (
                <div className="inline-flex rounded-lg bg-slate-200/80 dark:bg-slate-800 p-0.5 border border-slate-300/60 dark:border-slate-700">
                  <button
                    type="button"
                    data-testid="map-view-toggle-svg"
                    onClick={() => setMapViewMode('svg_18f')}
                    className={`h-6 px-2 rounded-md text-[11px] font-semibold transition cursor-pointer ${
                      show18fSvg
                        ? 'bg-white dark:bg-slate-900 text-cyan-700 dark:text-cyan-300 shadow-xs'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    18F 布局图
                  </button>
                  <button
                    type="button"
                    data-testid="map-view-toggle-slam"
                    onClick={() => setMapViewMode('slam_2d')}
                    className={`h-6 px-2 rounded-md text-[11px] font-semibold transition cursor-pointer ${
                      !show18fSvg
                        ? 'bg-white dark:bg-slate-900 text-cyan-700 dark:text-cyan-300 shadow-xs'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    SLAM 2D 栅格
                  </button>
                </div>
              )}
              {!show18fSvg && mapCalibration?.calibrated && (
                <button
                  type="button"
                  data-testid="task-floorplan-overlay-toggle"
                  onClick={() => setShowFloorOverlay((v) => !v)}
                  className={`h-7 px-2 rounded-lg border text-[11px] font-medium transition cursor-pointer ${
                    showFloorOverlay
                      ? 'bg-cyan-500/15 border-cyan-500/50 text-cyan-700 dark:text-cyan-300'
                      : 'bg-white/80 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-500'
                  }`}
                >
                  18F 建筑叠图
                </button>
              )}
            </div>

            {taskMode === 'tour' && (
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  data-testid="start-welcome-only-toolbar-btn"
                  disabled={Boolean(busyCommand)}
                  onClick={() => void onCommand({ command: 'start_welcome', poi_id: '' })}
                  className="h-8 px-2.5 rounded-lg bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-medium text-cyan-700 dark:text-cyan-300 hover:border-cyan-400 inline-flex items-center gap-1 disabled:opacity-45 cursor-pointer"
                  title="仅原地致欢迎词并进入问答待命（不启动路线行走）"
                >
                  <span>迎宾问候</span>
                </button>
                <button
                  type="button"
                  data-testid="start-route-tour-btn"
                  disabled={Boolean(busyCommand)}
                  onClick={() => void handleStartTour()}
                  className="h-8 px-3 rounded-lg btn-accent-grad text-xs font-semibold inline-flex items-center gap-1.5 disabled:opacity-45 cursor-pointer"
                >
                  <Play className="w-3.5 h-3.5" />
                  <span>启动路线导览</span>
                </button>
                <button
                  type="button"
                  data-testid="pause-resume-tour-btn"
                  disabled={Boolean(busyCommand)}
                  onClick={() => void onCommand({ command: isPaused ? 'resume' : 'pause' })}
                  className="h-8 px-2.5 rounded-lg bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-45"
                >
                  {isPaused ? <Play className="w-3.5 h-3.5 text-emerald-600" /> : <Pause className="w-3.5 h-3.5 text-amber-500" />}
                  <span>{isPaused ? '继续' : '暂停'}</span>
                </button>
                <button
                  type="button"
                  data-testid="skip-stop-tour-btn"
                  disabled={Boolean(busyCommand) || !tourActive}
                  onClick={() => void onCommand({ command: 'skip_stop' })}
                  className="h-8 px-2.5 rounded-lg bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-40"
                  title="跳过当前站点前往下一站"
                >
                  <SkipForward className="w-3.5 h-3.5 text-cyan-600" />
                  <span>下一站</span>
                </button>
                <button
                  type="button"
                  data-testid="return-standby-btn"
                  disabled={Boolean(busyCommand)}
                  onClick={() => void onCommand({ command: 'return_standby' })}
                  className="h-8 px-2.5 rounded-lg bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-45"
                >
                  <Home className="w-3.5 h-3.5 text-amber-500" />
                  <span>待机位</span>
                </button>
              </div>
            )}
          </div>

          {/* Main Floor Map Canvas (18F Architectural Layout OR Live SLAM 2D Grid) */}
          <div className="flex-1 min-h-[320px] relative">
            {show18fSvg ? (
              <FloorPlanMap18F
                hideHeader
                relocalized={slam.monitor?.relocalization?.state === 'localized'}
                rooms={rooms}
                customRoutes={customRoutes}
                selectedRouteId={effectiveRouteId}
                onSelectRouteId={onSelectRoute}
                onOpenRouteEditor={onOpenRouteEditor}
                standbyPoint={standbyPoint}
                mapCalibration={mapCalibration ?? null}
                status={status}
                busyCommand={busyCommand}
                onCommand={onCommand}
                onQuickRoomExplain={onQuickRoomExplain}
              />
            ) : (
              <OccupancyGrid2DCanvas
                darkMode={darkMode}
                gridMeta={slam.gridMeta}
                gridBitmap={slam.gridBitmap}
                globalCostmapMeta={slam.globalCostmapMeta}
                globalCostmapBitmap={slam.globalCostmapBitmap}
                localCostmapMeta={slam.localCostmapMeta}
                localCostmapBitmap={slam.localCostmapBitmap}
                robotPose={slam.monitor?.pose ?? status.robot_pose ?? null}
                targetPose={status.target_pose ?? null}
                trajectory={slam.monitor?.trajectory || []}
                globalPath={slam.monitor?.global_path || []}
                localPath={slam.monitor?.local_path || []}
                liveScan2d={slam.monitor?.live_scan_2d || []}
                waypoints={[]}
                pois={slam.poiTargets}
                sceneOverlay={slam.monitor?.scene_overlay ?? null}
                discoveredObjects={slam.monitor?.discovered_objects || []}
                routePreviewPath={preview?.polyline || []}
                tourStops={mergedStops}
                mapCalibration={mapCalibration}
                layers={{
                  ...DEFAULT_RVIZ_LAYERS,
                  trail: true,
                  annotations: true,
                  globalPath: true,
                  localPath: true,
                  floorPlan18F: showFloorOverlay,
                }}
                pickTool="pan"
                onClickOverlayTarget={(tgt) => {
                  if (tgt.kind === 'device' && tgt.poi_id) {
                    void onCommand({ command: 'navigate_to_room', room_id: tgt.room_id, poi_id: tgt.poi_id });
                  } else {
                    void onCommand({ command: 'navigate_to_room', room_id: tgt.room_id });
                  }
                }}
              />
            )}
          </div>

          {/* Quick Room Navigation Strip */}
          {rooms.length > 0 && (
            <div className="px-3 py-2 border-t border-slate-200/70 dark:border-slate-700/70 bg-white/60 dark:bg-slate-900/60 flex items-center gap-1.5 overflow-x-auto console-scroll shrink-0">
              <span className="text-[11px] font-semibold text-slate-500 dark:text-slate-400 shrink-0 mr-1">
                快速直达:
              </span>
              {rooms.map((rm) => {
                const isCur = status.current_room_id === rm.room_id || status.target_room_id === rm.room_id;
                return (
                  <button
                    key={rm.room_id}
                    type="button"
                    disabled={Boolean(busyCommand)}
                    onClick={() => onQuickRoomExplain(rm)}
                    className={`h-7 px-2.5 rounded-lg text-[11px] font-medium border shrink-0 transition cursor-pointer ${
                      isCur
                        ? 'bg-cyan-600 text-white border-cyan-600'
                        : 'bg-white/85 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-cyan-400'
                    }`}
                  >
                    {rm.room_id} {rm.name}
                  </button>
                );
              })}
            </div>
          )}
        </section>

        {/* Right: Multi-View Camera + Task-Mode Specific Controls */}
        <section className="lg:col-span-5 xl:col-span-4 min-h-0 flex flex-col gap-3 overflow-y-auto console-scroll pr-0.5">
          <RobotCameraCard status={status} showSourceSelector />

          {taskMode === 'inspection' && (
            <div className="glass-panel rounded-2xl p-3.5 space-y-2.5 shrink-0">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-bold text-slate-900 dark:text-slate-100 inline-flex items-center gap-1.5">
                  <Waypoints className="w-4 h-4 text-cyan-600 dark:text-cyan-400" />
                  <span>自主巡检任务调度</span>
                </h3>
                <button
                  type="button"
                  onClick={onOpenRouteEditor}
                  className="text-[11px] font-medium text-cyan-700 dark:text-cyan-300 hover:underline cursor-pointer"
                >
                  配置巡检路线
                </button>
              </div>
              <div className="flex items-center gap-2">
                <select
                  value={effectiveRouteId}
                  onChange={(e) => onSelectRoute(e.target.value)}
                  className="flex-1 h-8 px-2.5 rounded-lg text-xs bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
                >
                  {customRoutes.length === 0 ? (
                    <option value="">暂无自定义巡检路线（请先新增）</option>
                  ) : (
                    customRoutes.map((rt) => (
                      <option key={rt.route_id} value={rt.route_id}>
                        {rt.name}（{rt.room_ids.length} 站）
                      </option>
                    ))
                  )}
                </select>
                <label className="inline-flex items-center gap-1 text-xs text-slate-600 dark:text-slate-300 cursor-pointer shrink-0">
                  <input
                    type="checkbox"
                    checked={patrolLoop}
                    onChange={(e) => setPatrolLoop(e.target.checked)}
                    className="accent-cyan-600"
                  />
                  <Repeat className="w-3.5 h-3.5" />
                  <span>循环</span>
                </label>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={patrolBusy || isMoving}
                  onClick={() => void handleStartInspection()}
                  className="h-9 rounded-xl btn-accent-grad text-xs font-semibold inline-flex items-center justify-center gap-1.5 disabled:opacity-45 cursor-pointer"
                >
                  <Play className="w-3.5 h-3.5" />
                  <span>{isMoving ? '巡检进行中' : '开始巡检'}</span>
                </button>
                <button
                  type="button"
                  disabled={patrolBusy || !isMoving}
                  onClick={() => void handleStopInspection()}
                  className="h-9 rounded-xl bg-red-500/12 border border-red-400/50 text-red-700 dark:text-red-300 text-xs font-semibold inline-flex items-center justify-center gap-1.5 disabled:opacity-40 cursor-pointer"
                >
                  <Square className="w-3.5 h-3.5" />
                  <span>停止巡检</span>
                </button>
              </div>
            </div>
          )}

          <QuickControlStrip
            status={status}
            taskMode={taskMode}
            selectedRouteName={selectedRoute?.name || ''}
            hasSelectedRoute={Boolean(selectedRoute)}
            busyCommand={busyCommand}
            onCommand={onCommand}
            onStartRouteTour={() => void handleStartTour()}
            onOpenPresets={onOpenSettingsPresets}
          />
        </section>
      </div>
    </div>
  );
}
