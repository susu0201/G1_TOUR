/**
 * 04 Autonomous Navigation View (自主导航) modeled directly on Leonhart999/slam-autonav-console
 * (NavigationView.vue, MIT License):
 * - Dual resizable 2D Grid (with vivid RViz Global & Local Costmaps, live laser scan, global/local paths)
 *   and 3D PointCloud view
 * - Right-hand numbered workflow cards: ① Map Selection ② Relocalization ③ Goal & Multi-Waypoint Mission ④ Teleop.
 */

import { useEffect, useRef, useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronUp,
  Crosshair,
  Gamepad2,
  MapPin,
  Navigation,
  Play,
  Plus,
  Radar,
  RotateCcw,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import type {
  RobotPose,
  RobotStatus,
  RoomInfo,
  RvizLayerFlags,
  SlamCameraMode,
  SlamToolMode,
  SlamViewMode,
  WaypointItem,
  WorldToMapCalibration,
} from '../types/console';
import type { SlamLiveData } from '../hooks/useSlamLiveData';
import { consoleApi } from '../services/api';
import { OccupancyGrid2DCanvas } from '../components/OccupancyGrid2DCanvas';
import { PointCloud3DCanvas } from '../components/PointCloud3DCanvas';
import { TeleopPad } from '../components/TeleopPad';
import { SceneGraphSearchBar } from '../components/SceneGraphSearchBar';
import { SceneNodePopover } from '../components/SceneNodePopover';
import { useSceneGraph3D } from '../hooks/useSceneGraph3D';

interface NavigationViewProps {
  darkMode: boolean;
  status: RobotStatus;
  rooms: RoomInfo[];
  mapCalibration?: WorldToMapCalibration | null;
  slam: SlamLiveData;
  onUnlockLocomotion: () => void;
  onLockLocomotion: () => void;
  onTriggerEstop: () => void;
  onStatusUpdate: (st: RobotStatus) => void;
  onNotify: (msg: string, level?: 'info' | 'success' | 'warn' | 'error') => void;
}

export function NavigationView({
  darkMode,
  status,
  rooms,
  mapCalibration = null,
  slam,
  onUnlockLocomotion,
  onLockLocomotion,
  onTriggerEstop,
  onStatusUpdate,
  onNotify,
}: NavigationViewProps) {
  const [viewMode, setViewMode] = useState<SlamViewMode>('split');
  const [splitPct, setSplitPct] = useState(54);
  const [cameraMode, setCameraMode] = useState<SlamCameraMode>('free');
  const [tool, setTool] = useState<SlamToolMode>('pan');
  const [nav3dDrag, setNav3dDrag] = useState<'rotate' | 'pan'>('rotate');
  const [zClipMax, setZClipMax] = useState(1.5);
  const [teleopOpen, setTeleopOpen] = useState(false);

  // Vivid RViz costmaps enabled by default so inflation halos are immediately clear
  const [layers, setLayers] = useState<RvizLayerFlags>({
    pointCloud: true,
    liveScan: true,
    grid2d: true,
    globalCostmap: true,
    localCostmap: true,
    globalPath: true,
    localPath: true,
    trail: true,
    axes: true,
    gridHelper: true,
    annotations: true,
    semanticLabels: false,
    tf: true,
    floorPlan18F: true,
  });

  const [navMode, setNavMode] = useState<'single' | 'multi'>('single');
  const [pendingSingleGoal, setPendingSingleGoal] = useState<RobotPose | null>(null);
  const [directSingleGo, setDirectSingleGo] = useState(false);
  const [waypoints, setWaypoints] = useState<WaypointItem[]>([]);
  const [selectedRoomId, setSelectedRoomId] = useState(rooms[0]?.room_id ?? '');
  const [navBusy, setNavBusy] = useState(false);
  const [relocBusy, setRelocBusy] = useState(false);
  const [mapActivating, setMapActivating] = useState(false);
  const sg3d = useSceneGraph3D({
    refreshKey: `${status.active_scene_id ?? ''}:${slam.activeMapName ?? ''}`,
    onNotify,
    onAfterMutate: async () => {
      await slam.refreshMonitor();
    },
  });

  const isNavigating = ['NAVIGATING', 'RETURNING', 'WAITING_DOOR', 'YIELDING_CROWD', 'ALIGNING'].includes(status.state);
  const mappingActive = Boolean(slam.monitor?.mapping_active);
  const engActive = slam.monitor?.slam_engine?.active ?? 'none';
  const [engine, setEngine] = useState<'fast_lio' | 'official'>('fast_lio');
  const external = slam.monitor?.slam_engine?.external;
  const locRunning = !mappingActive && (engActive === 'fast_lio' || engActive === 'official');
  const relocState = slam.monitor?.relocalization?.state;
  const relocMsg = String(slam.monitor?.relocalization?.message || '').trim();
  const prevRelocStateRef = useRef<string | undefined>(undefined);
  useEffect(() => {
    const prev = prevRelocStateRef.current;
    prevRelocStateRef.current = relocState;
    if (prev && prev !== 'localized' && relocState === 'localized') {
      onNotify(relocMsg || '重定位已收敛成功，可以开始导航', 'success');
    }
  }, [relocState, relocMsg, onNotify]);
  const locStatusText = engActive === 'conflict' ? '双引擎冲突' : external ? '外部托管' : mappingActive
    ? '建图中'
    : locRunning
      ? relocState === 'localized'
        ? '已收敛'
        : '运行中 · 定位未确认'
      : '未启动';

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setPendingSingleGoal(null);
        setTool('pan');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const handleActivateMap = async (name: string) => {
    setMapActivating(true);
    try {
      if (!name) {
        const res = await consoleApi.deactivateMap();
        onNotify(res.message || '已取消选择并卸载当前地图', 'info');
      } else {
        const res = await consoleApi.activateMap(name);
        onNotify(res.message || `已切换导航地图 ${name}`, 'success');
      }
      await Promise.all([slam.refreshMaps(), slam.refreshMonitor(), slam.refreshGridAndCostmaps()]);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : name ? '加载地图失败' : '取消选择地图失败', 'error');
    } finally {
      setMapActivating(false);
    }
  };

  const dispatchSingleGoal = async (pose: RobotPose) => {
    setNavBusy(true);
    try {
      const res = await consoleApi.sendNavGoal({
        x: pose.x,
        y: pose.y,
        yaw: pose.yaw,
        label: `地图目标 (${pose.x.toFixed(2)}, ${pose.y.toFixed(2)})`,
      });
      setPendingSingleGoal(null);
      onNotify(res.result.message, res.result.success ? 'success' : 'warn');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '下发单点导航失败', 'error');
    } finally {
      setNavBusy(false);
    }
  };

  const handleGoSelectedRoom = async () => {
    if (!selectedRoomId) return;
    setNavBusy(true);
    try {
      const res = await consoleApi.sendCommand({ command: 'navigate_to_room', room_id: selectedRoomId });
      onNotify(res.result.message || `已下发前往 ${selectedRoomId}`, res.result.success ? 'success' : 'warn');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '房间导航失败', 'error');
    } finally {
      setNavBusy(false);
    }
  };

  const handlePickPose = async (pickedTool: SlamToolMode, pose: RobotPose) => {
    if (pickedTool === 'waypoint') {
      const idx = waypoints.length + 1;
      setWaypoints((prev) => [
        ...prev,
        {
          id: `wp_${Date.now()}_${idx}`,
          x: pose.x,
          y: pose.y,
          yaw: pose.yaw,
          label: `航点 #${idx} (${pose.x.toFixed(1)}, ${pose.y.toFixed(1)})`,
        },
      ]);
      onNotify(`已添加航点 #${idx}（可继续点选，按「执行巡航」出发）`, 'info');
      return;
    }

    if (pickedTool === 'reloc_pose') {
      setTool('pan');
      setRelocBusy(true);
      try {
        const res = await consoleApi.relocalize({ mode: 'pose', x: pose.x, y: pose.y, yaw: pose.yaw });
        onNotify(res.message, res.success ? 'success' : 'warn');
        await slam.refreshMonitor();
      } catch (err) {
        onNotify(err instanceof Error ? err.message : '下发初始位姿失败', 'error');
      } finally {
        setRelocBusy(false);
      }
      return;
    }

    if (pickedTool === 'nav_goal') {
      setTool('pan');
      if (directSingleGo) {
        await dispatchSingleGoal(pose);
      } else {
        setPendingSingleGoal(pose);
      }
    }
  };

  const handleGlobalReloc = async () => {
    setRelocBusy(true);
    try {
      const res = await consoleApi.relocalize({ mode: 'global' });
      onNotify(res.message, res.success ? 'success' : 'warn');
      await slam.refreshMonitor();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '触发全局重定位失败', 'error');
    } finally {
      setRelocBusy(false);
    }
  };

  const handleToggleLocalization = async () => {
    setRelocBusy(true);
    try {
      const action = locRunning ? 'stop' : 'start';
      const res = await consoleApi.controlLocalization(
        action,
        action === 'start' && engine === 'fast_lio' ? slam.activeMapName || undefined : undefined,
        engine
      );
      onNotify(res.message || (action === 'start' ? '已启动纯定位' : '已停止定位'), res.success ? 'success' : 'error');
      await slam.refreshMonitor();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '切换定位状态失败', 'error');
    } finally {
      setRelocBusy(false);
    }
  };

  const handleAddRoomWaypoint = () => {
    const rm = rooms.find((r) => r.room_id === selectedRoomId);
    if (!rm) return;
    setWaypoints((prev) => [
      ...prev,
      {
        id: `rm_${Date.now()}_${rm.room_id}`,
        room_id: rm.room_id,
        x: rm.entry_anchor?.x,
        y: rm.entry_anchor?.y,
        yaw: rm.entry_anchor?.yaw,
        label: `${rm.room_id} ${rm.name}`,
      },
    ]);
  };

  const handleStartWaypoints = async () => {
    if (waypoints.length === 0) return;
    setNavBusy(true);
    try {
      const res = await consoleApi.sendWaypoints(
        waypoints.map(({ id: _id, ...rest }) => rest),
        'start'
      );
      onNotify(res.result.message, res.result.success ? 'success' : 'warn');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '启动多航点任务失败', 'error');
    } finally {
      setNavBusy(false);
    }
  };

  const handleCancelAndClear = async () => {
    setNavBusy(true);
    try {
      await consoleApi.cancelNav();
      setWaypoints([]);
      setTool('pan');
      onNotify('已取消当前导航并清空航点队列', 'info');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '停止导航失败', 'error');
    } finally {
      setNavBusy(false);
    }
  };

  const toggleLayer = (k: keyof RvizLayerFlags) => {
    setLayers((prev) => ({ ...prev, [k]: !prev[k] }));
  };

  return (
    <div className="h-full min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-3">
      {/* Left + Center: 2D RViz Costmap Grid & 3D PointCloud */}
      <div className="lg:col-span-8 xl:col-span-9 min-h-0 flex flex-col gap-2">
        {/* Compact Top View Switcher & Tool Hint Bar */}
        <div className="glass-panel rounded-xl px-3 py-1.5 flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-1.5">
            <div className="inline-flex p-0.5 rounded-lg bg-slate-900/6 dark:bg-slate-800 border border-slate-200/70 dark:border-slate-700">
              {(
                [
                  ['split', '2D + 3D 对照'],
                  ['2d', '仅 2D 代价图'],
                  ['3d', '仅 3D 点云'],
                ] as const
              ).map(([vm, label]) => (
                <button
                  key={vm}
                  type="button"
                  onClick={() => setViewMode(vm)}
                  className={`h-6 px-2.5 rounded-md text-[11px] font-medium cursor-pointer transition ${
                    viewMode === vm
                      ? 'bg-white dark:bg-slate-700 text-cyan-700 dark:text-cyan-300 shadow-xs'
                      : 'text-slate-500 hover:text-slate-800 dark:hover:text-slate-200'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
            {viewMode === 'split' && (
              <label className="hidden xl:inline-flex items-center gap-1.5 text-[11px] text-slate-500 ml-1">
                <span>比例</span>
                <input
                  type="range"
                  min={30}
                  max={72}
                  value={splitPct}
                  onChange={(e) => setSplitPct(Number(e.target.value))}
                  className="w-16 accent-cyan-600 cursor-pointer"
                />
              </label>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
            <button
              type="button"
              data-testid="nav-top-single-btn"
              onClick={() => {
                setNavMode('single');
                setPendingSingleGoal(null);
                setTool((t) => (t === 'nav_goal' ? 'pan' : 'nav_goal'));
              }}
              className={`h-7 px-3 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer transition ${
                tool === 'nav_goal'
                  ? 'bg-emerald-600 text-white shadow-xs'
                  : 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/40 hover:bg-emerald-500/25'
              }`}
            >
              <Navigation className="w-3.5 h-3.5" />
              <span>{tool === 'nav_goal' ? '点击地图中… (点此取消)' : '单点直达'}</span>
            </button>
            {isNavigating && (
              <button
                type="button"
                data-testid="nav-top-stop-btn"
                disabled={navBusy}
                onClick={() => void handleCancelAndClear()}
                className="h-7 px-2.5 rounded-lg bg-red-600 hover:bg-red-500 text-white text-xs font-semibold inline-flex items-center gap-1 cursor-pointer"
              >
                <Square className="w-3 h-3" />
                <span>一键停止</span>
              </button>
            )}
            <span className="text-slate-500 dark:text-slate-400 hidden sm:inline">
              {tool === 'pan' && '自由浏览（拖拽平移、滚轮缩放）'}
              {tool === 'nav_goal' && '点击地图可行区域选择目标（按住可调朝向）'}
              {tool === 'waypoint' && '连续点击地图追加多航点'}
              {tool === 'reloc_pose' && '点击机器人位置并拖动箭头设定初始朝向'}
            </span>
            {tool !== 'pan' && (
              <button
                type="button"
                onClick={() => {
                  setPendingSingleGoal(null);
                  setTool('pan');
                }}
                className="px-2 py-0.5 rounded bg-slate-200 dark:bg-slate-700 text-slate-700 dark:text-slate-200 font-medium cursor-pointer"
              >
                退出 (Esc)
              </button>
            )}
          </div>
        </div>

        {pendingSingleGoal && (
          <div
            data-testid="nav-single-confirm-bar"
            className="glass-panel rounded-xl px-3.5 py-2 border border-emerald-500/45 bg-emerald-500/10 flex flex-wrap items-center justify-between gap-2 shrink-0"
          >
            <div className="text-xs font-medium text-emerald-900 dark:text-emerald-100 flex items-center gap-2">
              <Navigation className="w-4 h-4 text-emerald-600 dark:text-emerald-400 shrink-0" />
              <span className="font-mono">
                已选单点目标: x={pendingSingleGoal.x.toFixed(2)}m, y={pendingSingleGoal.y.toFixed(2)}m, yaw=
                {Math.round((pendingSingleGoal.yaw * 180) / Math.PI)}°
              </span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                data-testid="nav-confirm-go-btn"
                disabled={navBusy}
                onClick={() => void dispatchSingleGoal(pendingSingleGoal)}
                className="h-7 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
              >
                <Check className="w-3.5 h-3.5" />
                <span>确认 A* 导航前往</span>
              </button>
              <button
                type="button"
                data-testid="nav-cancel-go-btn"
                onClick={() => setPendingSingleGoal(null)}
                className="h-7 px-2.5 rounded-lg border border-slate-300 dark:border-slate-600 text-xs text-slate-700 dark:text-slate-200 inline-flex items-center gap-1 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
                <span>取消</span>
              </button>
            </div>
          </div>
        )}

        <SceneGraphSearchBar
          query={sg3d.query}
          onQueryChange={sg3d.setQuery}
          onSearch={(q) => void sg3d.searchNodes(q)}
          onClear={sg3d.clearSearch}
          filter={sg3d.filter}
          onFilterChange={sg3d.setFilter}
          searching={sg3d.searching}
          hasActiveSearch={sg3d.hasActiveSearch}
          hitCount={sg3d.highlightedNodeIds.length}
          counts={sg3d.counts}
          clearing={sg3d.clearing}
          onClearOpenVocab={() => void sg3d.clearOpenVocabNodes()}
          className="shrink-0"
        />

        {/* Dual Canvases */}
        <div
          className="relative flex-1 min-h-[380px] grid gap-2.5"
          style={
            viewMode === 'split'
              ? { gridTemplateColumns: `minmax(0, ${splitPct}fr) minmax(0, ${100 - splitPct}fr)` }
              : { gridTemplateColumns: 'minmax(0, 1fr)' }
          }
        >
          {/* 2D Occupancy Grid + RViz Costmaps Card */}
          {viewMode !== '3d' && (
            <div className="glass-panel rounded-2xl overflow-hidden flex flex-col min-h-0">
              <div className="px-3 py-2 border-b border-slate-200/70 dark:border-slate-700/70 flex flex-wrap items-center justify-between gap-2 bg-white/55 dark:bg-slate-900/55">
                <span className="text-xs font-bold text-slate-800 dark:text-slate-100">
                  2D 占用栅格与 RViz 代价图
                </span>
                <div className="flex flex-wrap items-center gap-2 text-[11px]">
                  {(
                    [
                      ['globalCostmap', '全局代价图'],
                      ['localCostmap', '局部代价图'],
                      ['liveScan', '实时激光'],
                      ['globalPath', '规划路径'],
                      ['semanticLabels', '语义标'],
                      ['tf', 'TF坐标'],
                    ] as const
                  ).map(([k, label]) => (
                    <label
                      key={k}
                      data-testid={`rviz-layer-${k}`}
                      className="inline-flex items-center gap-1 text-slate-700 dark:text-slate-200 cursor-pointer select-none"
                    >
                      <input
                        type="checkbox"
                        checked={layers[k]}
                        onChange={() => toggleLayer(k)}
                        className="accent-cyan-600 cursor-pointer"
                      />
                      <span>{label}</span>
                    </label>
                  ))}
                  {mapCalibration?.calibrated && (
                    <label className="inline-flex items-center gap-1 cursor-pointer whitespace-nowrap text-cyan-700 dark:text-cyan-300 font-medium">
                      <input
                        type="checkbox"
                        data-testid="nav-floorplan-overlay-toggle"
                        checked={layers.floorPlan18F !== false}
                        onChange={() => toggleLayer('floorPlan18F')}
                        className="accent-cyan-600 cursor-pointer"
                      />
                      <span>18F建筑叠图</span>
                    </label>
                  )}
                </div>
              </div>
              <div className="flex-1 min-h-0 relative">
                <OccupancyGrid2DCanvas
                  darkMode={darkMode}
                  gridMeta={slam.gridMeta}
                  gridBitmap={slam.gridBitmap}
                  globalCostmapMeta={slam.globalCostmapMeta}
                  globalCostmapBitmap={slam.globalCostmapBitmap}
                  localCostmapMeta={slam.localCostmapMeta}
                  localCostmapBitmap={slam.localCostmapBitmap}
                  robotPose={slam.monitor?.pose ?? status.robot_pose ?? null}
                  targetPose={pendingSingleGoal ?? status.target_pose ?? null}
                  trajectory={slam.monitor?.trajectory || []}
                  globalPath={slam.monitor?.global_path || []}
                  localPath={slam.monitor?.local_path || []}
                  liveScan2d={slam.monitor?.live_scan_2d || []}
                  waypoints={navMode === 'multi' ? waypoints : []}
                  pois={slam.poiTargets}
                  sceneOverlay={slam.monitor?.scene_overlay ?? null}
                  mapCalibration={mapCalibration}
                  sceneNodes3d={sg3d.nodes}
                  sceneNodeFilter={sg3d.filter}
                  highlightedNodeIds={sg3d.highlightedNodeIds}
                  nodeScores={sg3d.nodeScores}
                  selectedNodeId={sg3d.selectedNode?.node_id}
                  onSelectSceneNode={sg3d.setSelectedNode}
                  layers={layers}
                  pickTool={tool}
                  onPickPose={handlePickPose}
                />
              </div>
            </div>
          )}

          {/* 3D PointCloud Model Card */}
          {viewMode !== '2d' && (
            <div className="glass-panel rounded-2xl overflow-hidden flex flex-col min-h-0">
              <div className="px-3 py-2 border-b border-slate-200/70 dark:border-slate-700/70 flex flex-wrap items-center justify-between gap-1.5 bg-white/55 dark:bg-slate-900/55">
                <span className="text-xs font-bold text-slate-800 dark:text-slate-100 whitespace-nowrap">3D 点云视图</span>
                <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                  <label className="inline-flex items-center gap-1 cursor-pointer whitespace-nowrap">
                    <input
                      type="checkbox"
                      checked={layers.pointCloud}
                      onChange={() => toggleLayer('pointCloud')}
                      className="accent-cyan-600"
                    />
                    <span>点云</span>
                  </label>
                  <label className="inline-flex items-center gap-1 cursor-pointer whitespace-nowrap">
                    <input
                      type="checkbox"
                      checked={layers.grid2d}
                      onChange={() => toggleLayer('grid2d')}
                      className="accent-cyan-600"
                    />
                    <span>2D底图</span>
                  </label>
                  <div className="inline-flex p-0.5 rounded-md bg-slate-900/6 dark:bg-slate-800 shrink-0">
                    {(['rotate', 'pan'] as const).map((dm) => (
                      <button
                        key={dm}
                        type="button"
                        onClick={() => setNav3dDrag(dm)}
                        className={`px-2 py-0.5 rounded text-[10.5px] whitespace-nowrap cursor-pointer ${
                          nav3dDrag === dm
                            ? 'bg-white dark:bg-slate-700 text-cyan-700 dark:text-cyan-300 font-semibold'
                            : 'text-slate-500'
                        }`}
                      >
                        {dm === 'rotate' ? '旋转' : '拖图'}
                      </button>
                    ))}
                  </div>
                  <div className="inline-flex p-0.5 rounded-md bg-slate-900/6 dark:bg-slate-800 shrink-0">
                    {(['follow', 'free', 'top'] as const).map((m) => (
                      <button
                        key={m}
                        type="button"
                        onClick={() => setCameraMode(m)}
                        className={`px-2 py-0.5 rounded text-[10.5px] whitespace-nowrap cursor-pointer ${
                          cameraMode === m
                            ? 'bg-white dark:bg-slate-700 text-cyan-700 dark:text-cyan-300 font-semibold'
                            : 'text-slate-500'
                        }`}
                      >
                        {m === 'follow' ? '跟随' : m === 'free' ? '自由' : '俯视'}
                      </button>
                    ))}
                  </div>
                  <label className="hidden xl:inline-flex items-center gap-1 text-[10.5px] text-slate-500 whitespace-nowrap">
                    <span className="font-mono">Z≤{zClipMax.toFixed(1)}m</span>
                    <input
                      type="range"
                      min={0.8}
                      max={4.0}
                      step={0.1}
                      value={zClipMax}
                      onChange={(e) => setZClipMax(Number(e.target.value))}
                      className="w-12 accent-cyan-600 cursor-pointer"
                    />
                  </label>
                </div>
              </div>
              <div className="flex-1 min-h-0 relative">
                <PointCloud3DCanvas
                  darkMode={darkMode}
                  mapBuffer={slam.mapBuf}
                  scanBuffer={slam.scanBuf}
                  trajectory={slam.monitor?.trajectory || []}
                  globalPath={slam.monitor?.global_path || []}
                  localPath={slam.monitor?.local_path || []}
                  robotPose={slam.monitor?.pose ?? status.robot_pose ?? null}
                  targetPose={pendingSingleGoal ?? status.target_pose ?? null}
                  waypoints={navMode === 'multi' ? waypoints : []}
                  pois={slam.poiTargets}
                  sceneOverlay={slam.monitor?.scene_overlay ?? null}
                  gridMeta={slam.gridMeta}
                  gridBitmap={slam.gridBitmap}
                  globalCostmapMeta={slam.globalCostmapMeta}
                  globalCostmapBitmap={slam.globalCostmapBitmap}
                  localCostmapMeta={slam.localCostmapMeta}
                  localCostmapBitmap={slam.localCostmapBitmap}
                  extent={slam.cloudExtent}
                  voxelSize={slam.cloudVoxelSize}
                  zClipMax={zClipMax}
                  viewMode={cameraMode}
                  pickTool={tool === 'pan' ? nav3dDrag : tool}
                  layers={
                    viewMode === 'split'
                      ? { ...layers, globalCostmap: false, localCostmap: false }
                      : layers
                  }
                  showMapCloud={layers.pointCloud}
                  showLiveScan={layers.liveScan}
                  showGridOverlay={viewMode === '3d' && layers.grid2d}
                  showTrajectory={layers.trail}
                  sceneNodes3d={sg3d.nodes}
                  highlightedNodeIds={sg3d.highlightedNodeIds}
                  sceneNodeFilter={sg3d.filter}
                  selectedNodeId={sg3d.selectedNode?.node_id}
                  onSelectSceneNode={sg3d.setSelectedNode}
                  onPickPose={handlePickPose}
                />
              </div>
            </div>
          )}
          {sg3d.selectedNode && (
            <SceneNodePopover
              node={sg3d.selectedNode}
              similarityScore={sg3d.nodeScores[sg3d.selectedNode.node_id]}
              promoting={sg3d.promoting}
              navigating={sg3d.navigating}
              deleting={sg3d.deleting}
              onPromote={(n) => void sg3d.promoteNode(n)}
              onNavigate={(n) => void sg3d.navigateToNode(n)}
              onDeleteNode={(n) => void sg3d.deleteNode(n)}
              onClose={() => sg3d.setSelectedNode(null)}
              className="absolute top-11 right-2.5 z-20"
            />
          )}
        </div>
      </div>

      {/* Right Step Cards (matching slam-autonav-console NavigationView.vue) */}
      <aside className="lg:col-span-4 xl:col-span-3 min-h-0 flex flex-col gap-2.5 overflow-y-auto console-scroll pr-0.5">
        {/* Step 1: Choose active map */}
        <div className="glass-panel rounded-2xl p-3 space-y-2 shrink-0">
          <div className="flex items-center justify-between gap-2">
            <div className="text-xs font-bold text-slate-900 dark:text-slate-100 flex items-center gap-1.5">
              <span className="w-5 h-5 rounded-full bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 font-mono text-[11px] flex items-center justify-center">
                1
              </span>
              <span>选择导航地图</span>
            </div>
            {slam.activeMapName && (
              <button
                type="button"
                data-testid="nav-deactivate-map-btn"
                disabled={mapActivating}
                onClick={() => void handleActivateMap('')}
                className="px-2 py-0.5 rounded-lg border border-amber-400/60 bg-amber-500/12 text-amber-800 dark:text-amber-300 text-[10.5px] font-semibold hover:bg-amber-500/20 cursor-pointer disabled:opacity-45"
              >
                取消选择
              </button>
            )}
          </div>
          <select
            data-testid="nav-map-select"
            value={slam.activeMapName}
            disabled={mapActivating}
            onChange={(e) => void handleActivateMap(e.target.value)}
            className="w-full h-8 px-2.5 rounded-lg text-xs font-mono bg-white/85 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
          >
            {slam.savedMaps.length === 0 ? (
              <option value="">当前使用实时投影底图（尚无保存地图）</option>
            ) : (
              <>
                <option value="">— 不加载地图（取消选择）—</option>
                {slam.savedMaps.map((m) => {
                  const eng = String(m.engine || '').trim();
                  const tag =
                    m.has_cloud && m.map_version
                      ? eng === 'fast_lio'
                        ? ' · FAST-LIO2可定位'
                        : ' · 3D可定位'
                      : eng === 'official'
                        ? ' · 官方SLAM'
                        : ' · 仅2D预览';
                  return (
                    <option key={m.name} value={m.name}>
                      {m.name}
                      {tag}
                    </option>
                  );
                })}
              </>
            )}
          </select>
          {slam.gridMeta && (
            <div className="flex justify-between text-[10.5px] font-mono text-slate-500 dark:text-slate-400">
              <span>分辨率 {slam.gridMeta.resolution} m/格</span>
              <span>
                {(slam.gridMeta.width * slam.gridMeta.resolution).toFixed(1)} ×{' '}
                {(slam.gridMeta.height * slam.gridMeta.resolution).toFixed(1)} m
              </span>
            </div>
          )}
        </div>

        {/* Step 2: Initial pose & relocalization */}
        <div className="glass-panel rounded-2xl p-3 space-y-2 shrink-0">
          <div className="flex items-center justify-between gap-2">
            <div className="text-xs font-bold text-slate-900 dark:text-slate-100 flex items-center gap-1.5">
              <span className="w-5 h-5 rounded-full bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 font-mono text-[11px] flex items-center justify-center">
                2
              </span>
              <span>初始位姿与纯定位</span>
            </div>
            <span
              data-testid="nav-localization-status"
              className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                mappingActive
                  ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300'
                  : locRunning && relocState === 'localized'
                    ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                    : 'bg-slate-200/80 dark:bg-slate-800 text-slate-500'
              }`}
            >
              {locStatusText}
            </span>
          </div>
          <div role="group" aria-label="定位引擎" className="grid grid-cols-2 gap-1 text-xs">
            {(['fast_lio', 'official'] as const).map(id => (
              <button key={id} type="button" aria-pressed={(locRunning || mappingActive ? engActive : engine) === id}
                disabled={locRunning || mappingActive || relocBusy || isNavigating || engActive === 'conflict'}
                className="h-8 rounded-md border border-slate-400/40 aria-pressed:bg-cyan-700 aria-pressed:text-white"
                onClick={() => setEngine(id)}>{id === 'official' ? '官方 SLAM' : 'FAST-LIO2'}</button>
            ))}
          </div>
          <button
            type="button"
            data-testid="nav-localization-toggle-btn"
            disabled={relocBusy || mappingActive || isNavigating || external || engActive === 'conflict'}
            onClick={() => void handleToggleLocalization()}
            className={`w-full h-8 rounded-lg border text-xs font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer transition disabled:opacity-50 ${
              locRunning
                ? 'border-rose-500/40 bg-rose-500/12 text-rose-700 dark:text-rose-300 hover:bg-rose-500/20'
                : 'border-cyan-500/40 bg-cyan-600 hover:bg-cyan-500 text-white'
            }`}
          >
            {locRunning ? <Square className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            <span>{mappingActive ? '建图进行中' : locRunning ? '停止定位' : '启动纯定位'}</span>
          </button>
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              disabled={relocBusy || !locRunning || external || isNavigating}
              onClick={() => void handleGlobalReloc()}
              className="h-8 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/80 dark:bg-slate-800 text-xs font-medium inline-flex items-center justify-center gap-1 hover:border-cyan-400 cursor-pointer"
            >
              <Radar className="w-3.5 h-3.5 text-cyan-600" />
              <span>全局重定位</span>
            </button>
            <button
              type="button"
              disabled={relocBusy || engActive !== 'fast_lio' || !locRunning || external || isNavigating}
              onClick={() => setTool((t) => (t === 'reloc_pose' ? 'pan' : 'reloc_pose'))}
              className={`h-8 rounded-lg border text-xs font-medium inline-flex items-center justify-center gap-1 cursor-pointer transition ${
                tool === 'reloc_pose'
                  ? 'bg-amber-500 text-slate-950 border-amber-500 font-semibold'
                  : 'border-slate-200 dark:border-slate-700 bg-white/80 dark:bg-slate-800 hover:border-amber-400'
              }`}
            >
              <Crosshair className="w-3.5 h-3.5" />
              <span>设定初始位姿</span>
            </button>
          </div>
          {relocMsg && locRunning && (
            <p
              data-testid="nav-reloc-message"
              className={`text-[10.5px] leading-snug break-words ${
                relocState === 'localized'
                  ? 'text-emerald-600 dark:text-emerald-400'
                  : 'text-amber-600 dark:text-amber-400'
              }`}
            >
              {relocMsg}
            </p>
          )}
          {slam.monitor?.slam_engine?.last_error && (
            <p className="text-[10.5px] text-red-600 dark:text-red-400 break-all leading-snug">
              {slam.monitor.slam_engine.last_error}
            </p>
          )}
        </div>

        {/* Step 3: Simplified Single-Point Navigation (Primary) + Secondary Multi-Waypoint Tab */}
        <div className="glass-panel rounded-2xl p-3 space-y-2.5 shrink-0">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-bold text-slate-900 dark:text-slate-100 inline-flex items-center gap-1.5">
              <span className="w-5 h-5 rounded-full bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 font-mono text-[11px] flex items-center justify-center">
                3
              </span>
              <span>导航目标控制</span>
            </span>
            <div className="inline-flex p-0.5 rounded-lg bg-slate-900/6 dark:bg-slate-800 border border-slate-200/70 dark:border-slate-700">
              <button
                type="button"
                data-testid="nav-mode-single"
                onClick={() => {
                  setNavMode('single');
                  setPendingSingleGoal(null);
                  setTool('pan');
                }}
                className={`px-2 py-0.5 rounded-md text-[11px] font-semibold cursor-pointer transition ${
                  navMode === 'single'
                    ? 'bg-white dark:bg-slate-700 text-emerald-700 dark:text-emerald-300 shadow-xs'
                    : 'text-slate-500'
                }`}
              >
                单点直达
              </button>
              <button
                type="button"
                data-testid="nav-mode-multi"
                onClick={() => {
                  setNavMode('multi');
                  setPendingSingleGoal(null);
                  setTool('pan');
                }}
                className={`px-2 py-0.5 rounded-md text-[11px] font-semibold cursor-pointer transition ${
                  navMode === 'multi'
                    ? 'bg-white dark:bg-slate-700 text-cyan-700 dark:text-cyan-300 shadow-xs'
                    : 'text-slate-500'
                }`}
              >
                多航点巡航{waypoints.length > 0 ? ` (${waypoints.length})` : ''}
              </button>
            </div>
          </div>

          {navMode === 'single' ? (
            <div className="space-y-2" data-testid="nav-single-panel">
              <button
                type="button"
                data-testid="nav-pick-goal-btn"
                disabled={navBusy}
                onClick={() => {
                  setPendingSingleGoal(null);
                  setTool((t) => (t === 'nav_goal' ? 'pan' : 'nav_goal'));
                }}
                className={`w-full h-9 rounded-xl border text-xs font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer transition ${
                  tool === 'nav_goal'
                    ? 'bg-emerald-600 text-white border-emerald-600 shadow-sm'
                    : 'bg-emerald-500/12 border-emerald-500/40 text-emerald-700 dark:text-emerald-300 hover:bg-emerald-500/20'
                }`}
              >
                <Navigation className="w-4 h-4" />
                <span>{tool === 'nav_goal' ? '请在左侧地图点击目标点… (点此退出)' : '点地图选目标前往'}</span>
              </button>

              <div className="flex items-center justify-between gap-2 text-[11px]">
                <label className="inline-flex items-center gap-1.5 text-slate-600 dark:text-slate-300 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    data-testid="nav-direct-go-toggle"
                    checked={directSingleGo}
                    onChange={(e) => setDirectSingleGo(e.target.checked)}
                    className="accent-emerald-600 cursor-pointer"
                  />
                  <span>点图即出发（免二次确认）</span>
                </label>
                <button
                  type="button"
                  data-testid="nav-stop-btn"
                  disabled={navBusy && !isNavigating}
                  onClick={() => {
                    setPendingSingleGoal(null);
                    void handleCancelAndClear();
                  }}
                  className="h-7 px-2.5 rounded-lg bg-red-500/12 border border-red-400/50 text-red-700 dark:text-red-300 text-[11px] font-semibold inline-flex items-center gap-1 cursor-pointer"
                >
                  <Square className="w-3 h-3" />
                  <span>停止导航</span>
                </button>
              </div>

              {rooms.length > 0 && (
                <div className="pt-1.5 border-t border-slate-200/70 dark:border-slate-700/70 flex gap-1.5">
                  <select
                    value={selectedRoomId}
                    onChange={(e) => setSelectedRoomId(e.target.value)}
                    className="flex-1 min-w-0 h-8 px-2 rounded-lg text-xs bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
                  >
                    {rooms.map((r) => (
                      <option key={r.room_id} value={r.room_id}>
                        {r.room_id} {r.name}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    data-testid="nav-room-direct-btn"
                    disabled={navBusy}
                    onClick={() => void handleGoSelectedRoom()}
                    className="h-8 px-3 rounded-lg btn-accent-grad text-xs font-semibold inline-flex items-center gap-1 cursor-pointer shrink-0 disabled:opacity-45"
                  >
                    <Navigation className="w-3 h-3" />
                    直达
                  </button>
                </div>
              )}
            </div>
          ) : (
            <div className="space-y-2" data-testid="nav-multi-panel">
              <button
                type="button"
                data-testid="nav-pick-waypoint-btn"
                onClick={() => setTool((t) => (t === 'waypoint' ? 'pan' : 'waypoint'))}
                className={`w-full h-8 rounded-lg border text-xs font-semibold inline-flex items-center justify-center gap-1 cursor-pointer transition ${
                  tool === 'waypoint'
                    ? 'btn-accent-grad border-transparent'
                    : 'bg-white/80 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-cyan-700 dark:text-cyan-300 hover:border-cyan-400'
                }`}
              >
                <MapPin className="w-3.5 h-3.5" />
                <span>{tool === 'waypoint' ? '连续点击地图追加中… (点此完成)' : '在地图上追加航点'}</span>
              </button>

              {rooms.length > 0 && (
                <div className="flex gap-1.5">
                  <select
                    value={selectedRoomId}
                    onChange={(e) => setSelectedRoomId(e.target.value)}
                    className="flex-1 min-w-0 h-8 px-2 rounded-lg text-xs bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
                  >
                    {rooms.map((r) => (
                      <option key={r.room_id} value={r.room_id}>
                        {r.room_id} {r.name}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    onClick={handleAddRoomWaypoint}
                    className="h-8 px-2.5 rounded-lg bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-medium inline-flex items-center gap-1 hover:border-cyan-400 cursor-pointer shrink-0"
                  >
                    <Plus className="w-3.5 h-3.5" />
                    加入
                  </button>
                </div>
              )}

              {waypoints.length > 0 && (
                <div className="max-h-28 overflow-y-auto console-scroll space-y-1 pr-0.5">
                  {waypoints.map((wp, idx) => (
                    <div
                      key={wp.id}
                      className="flex items-center justify-between gap-2 px-2 py-1 rounded-lg bg-slate-900/5 dark:bg-slate-800/70 text-[11px]"
                    >
                      <span className="truncate font-mono">
                        {idx + 1}. {wp.label}
                      </span>
                      <button
                        type="button"
                        onClick={() => setWaypoints((prev) => prev.filter((x) => x.id !== wp.id))}
                        className="text-slate-400 hover:text-red-500 cursor-pointer shrink-0"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                  ))}
                </div>
              )}

              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={navBusy || waypoints.length === 0}
                  onClick={() => void handleStartWaypoints()}
                  className="h-8 rounded-lg btn-accent-grad text-xs font-semibold inline-flex items-center justify-center gap-1 disabled:opacity-40 cursor-pointer"
                >
                  <Play className="w-3.5 h-3.5" />
                  <span>执行巡航 ({waypoints.length})</span>
                </button>
                <button
                  type="button"
                  disabled={navBusy && !isNavigating}
                  onClick={() => void handleCancelAndClear()}
                  className="h-8 rounded-lg bg-red-500/12 border border-red-400/50 text-red-700 dark:text-red-300 text-xs font-semibold inline-flex items-center justify-center gap-1 cursor-pointer"
                >
                  {isNavigating ? <Square className="w-3 h-3" /> : <RotateCcw className="w-3 h-3" />}
                  <span>{isNavigating ? '停止并清空' : '清除航点'}</span>
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Step 4: Collapsible Safe Teleop */}
        <div className="glass-panel rounded-2xl overflow-hidden shrink-0">
          <button
            type="button"
            data-testid="nav-teleop-collapse-toggle"
            onClick={() => setTeleopOpen((v) => !v)}
            className="w-full px-3 py-2 flex items-center justify-between text-xs font-semibold text-slate-800 dark:text-slate-100 hover:bg-white/40 dark:hover:bg-slate-800/40 cursor-pointer"
          >
            <span className="inline-flex items-center gap-1.5">
              <Gamepad2 className="w-3.5 h-3.5 text-cyan-600 dark:text-cyan-400" />
              <span>遥控微调 (WASD)</span>
            </span>
            {teleopOpen ? <ChevronUp className="w-3.5 h-3.5 text-slate-400" /> : <ChevronDown className="w-3.5 h-3.5 text-slate-400" />}
          </button>
          {teleopOpen && (
            <div className="p-2 pt-0 border-t border-slate-200/60 dark:border-slate-700/60">
              <TeleopPad
                status={status}
                onUnlockLocomotion={onUnlockLocomotion}
                onLockLocomotion={onLockLocomotion}
                onEmergencyStop={onTriggerEstop}
                onStatusUpdate={onStatusUpdate}
                onNotify={onNotify}
              />
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
