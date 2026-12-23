/**
 * 02 SLAM Mapping View (SLAM 建图) modeled directly on Leonhart999/slam-autonav-console (MappingView.vue):
 * Large 3D point cloud stage + floating layer/view pills + ceiling height-clip slider + KPI strip,
 * paired with right-hand step cards (Mapping/Bag Record/Bag Replay + Safe Teleop + Save Map).
 */

import { useState } from 'react';
import {
  Camera,
  ChevronDown,
  ChevronUp,
  Eraser,
  Eye,
  FolderKanban,
  Gamepad2,
  Layers,
  Radar,
} from 'lucide-react';
import type {
  RobotStatus,
  RvizLayerFlags,
  SlamCameraMode,
  SlamToolMode,
  SlamViewMode,
} from '../types/console';
import type { SlamLiveData } from '../hooks/useSlamLiveData';
import { consoleApi } from '../services/api';
import { OccupancyGrid2DCanvas } from '../components/OccupancyGrid2DCanvas';
import { PointCloud3DCanvas } from '../components/PointCloud3DCanvas';
import { MappingRelocPanel } from '../components/MappingRelocPanel';
import { TeleopPad } from '../components/TeleopPad';
import { RobotCameraCard } from '../components/RobotCameraCard';
import { MapsView } from './MapsView';

interface MappingViewProps {
  darkMode: boolean;
  status: RobotStatus;
  slam: SlamLiveData;
  onUnlockLocomotion: () => void;
  onLockLocomotion: () => void;
  onTriggerEstop: () => void;
  onStatusUpdate: (st: RobotStatus) => void;
  onRefreshRooms: () => Promise<void>;
  onGoToMaps: () => void;
  onJumpToNav?: () => void;
  onCalibrationChanged?: () => Promise<void> | void;
  onNotify: (msg: string, level?: 'info' | 'success' | 'warn' | 'error') => void;
}

export function MappingView({
  darkMode,
  status,
  slam,
  onUnlockLocomotion,
  onLockLocomotion,
  onTriggerEstop,
  onStatusUpdate,
  onRefreshRooms,
  onGoToMaps,
  onJumpToNav,
  onCalibrationChanged,
  onNotify,
}: MappingViewProps) {
  const [mappingTab, setMappingTab] = useState<'live' | 'maps'>('live');
  const [layersOpen, setLayersOpen] = useState(false);
  const [teleopOpen, setTeleopOpen] = useState(false);
  const [stageMode, setStageMode] = useState<SlamViewMode>('split');
  const [cameraMode, setCameraMode] = useState<SlamCameraMode>('free');
  const [toolMode, setToolMode] = useState<SlamToolMode>('rotate');
  const [zClipMax, setZClipMax] = useState(2.6);
  const [levelFloorZ, setLevelFloorZ] = useState(true);
  const [levelBusy, setLevelBusy] = useState(false);
  const [showCam, setShowCam] = useState(false);
  const [accBusy, setAccBusy] = useState(false);
  const [layers, setLayers] = useState<RvizLayerFlags>({
    pointCloud: true,
    liveScan: true,
    grid2d: true,
    globalCostmap: true,
    localCostmap: false,
    globalPath: false,
    localPath: false,
    trail: true,
    axes: true,
    gridHelper: true,
    annotations: true,
    semanticLabels: false,
    tf: true,
  });

  const accumulateOn = Boolean(slam.monitor?.accumulate_enabled);
  const lidarTopic = slam.monitor?.topics.find((t) => t.key === 'lidar');
  const activeEng = slam.monitor?.slam_engine?.active;
  const mappingActive = Boolean(slam.monitor?.mapping_active ?? slam.monitor?.mapping?.active);
  const hasAvailGrid = Boolean(
    slam.gridMeta && slam.gridMeta.available !== false && slam.gridMeta.source !== 'projected_empty'
  );
  const odomSrc = slam.monitor?.odom_source || 'none';
  const odomText =
    activeEng === 'fast_lio' || odomSrc === 'fast_lio'
      ? '自研 FAST-LIO2'
      : activeEng === 'official' || odomSrc === 'official' || odomSrc === 'slam'
        ? '官方 SLAM'
        : odomSrc === 'imu_icp'
          ? '轻量预览 (IMU+2D)'
          : status.bridge_mode === 'standalone'
            ? '仿真位姿'
            : '待启动 SLAM';

  const handleToggleAccumulate = async () => {
    setAccBusy(true);
    try {
      const res = await consoleApi.setSlamAccumulate(!accumulateOn);
      onNotify(res.message, 'info');
      await slam.refreshMonitor();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '切换累计模式失败', 'error');
    } finally {
      setAccBusy(false);
    }
  };

  const handleToggleLevelFloorZ = async () => {
    setLevelBusy(true);
    try {
      const next = !levelFloorZ;
      const res = await consoleApi.updateSlamCloudConfig({ level_single_floor_z: next });
      setLevelFloorZ(Boolean(res.cloud_config?.level_single_floor_z ?? next));
      onNotify(next ? '已开启单层地面 Z 轴归整（消除俯仰高度漂移）' : '已切换为原始 3D 世界坐标高度', 'info');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '切换地面归整失败', 'error');
    } finally {
      setLevelBusy(false);
    }
  };

  return (
    <div className="h-full min-h-0 flex flex-col gap-2.5">
      {/* Top Workspace Tabs: Live Mapping & Replay | Saved Maps Library & 2D Edit */}
      <div className="flex items-center justify-between gap-2 shrink-0">
        <div className="inline-flex p-1 rounded-xl glass-panel gap-1">
          <button
            type="button"
            data-testid="mapping-tab-live"
            onClick={() => setMappingTab('live')}
            className={`px-3 py-1 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer transition ${
              mappingTab === 'live'
                ? 'bg-cyan-600 text-white shadow-xs'
                : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
            }`}
          >
            <Radar className="w-3.5 h-3.5" />
            <span>实时建图与回放</span>
          </button>
          <button
            type="button"
            data-testid="mapping-tab-maps"
            onClick={() => setMappingTab('maps')}
            className={`px-3 py-1 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer transition ${
              mappingTab === 'maps'
                ? 'bg-cyan-600 text-white shadow-xs'
                : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
            }`}
          >
            <FolderKanban className="w-3.5 h-3.5" />
            <span>地图库与编辑 ({slam.savedMaps.length})</span>
          </button>
        </div>
      </div>

      {mappingTab === 'maps' ? (
        <div className="flex-1 min-h-0">
          <MapsView
            darkMode={darkMode}
            slam={slam}
            onJumpToNav={onJumpToNav ?? onGoToMaps}
            onCalibrationChanged={onCalibrationChanged}
            onNotify={onNotify}
          />
        </div>
      ) : (
        <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-3">
      {/* Left/Center: Large 3D Mapping Stage + Bottom KPI Strip */}
      <div className="lg:col-span-8 xl:col-span-9 min-h-0 flex flex-col gap-2.5">
        <div className="glass-panel rounded-2xl flex-1 min-h-[380px] flex flex-col overflow-hidden relative">
          {/* Simplified 4-group Top Controls + 图层 ▾ popover */}
          <div className="px-3 py-2 border-b border-slate-200/70 dark:border-slate-700/70 flex flex-wrap items-center justify-between gap-2 bg-white/55 dark:bg-slate-900/55">
            <div className="flex items-center gap-1.5 relative">
              <div className="inline-flex p-0.5 rounded-lg bg-slate-900/6 dark:bg-slate-800 border border-slate-200/70 dark:border-slate-700">
                {(
                  [
                    ['split', '3D+2D'],
                    ['3d', '纯3D'],
                    ['2d', '纯2D'],
                  ] as const
                ).map(([sm, label]) => (
                  <button
                    key={sm}
                    type="button"
                    data-testid={`mapping-stage-${sm}`}
                    onClick={() => setStageMode(sm)}
                    className={`h-6 px-2 rounded-md text-[11px] font-medium cursor-pointer transition ${
                      stageMode === sm
                        ? 'bg-white dark:bg-slate-700 text-cyan-700 dark:text-cyan-300 shadow-xs'
                        : 'text-slate-500 hover:text-slate-800 dark:hover:text-slate-200'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <div className="relative">
                <button
                  type="button"
                  data-testid="mapping-layers-popover-btn"
                  onClick={() => setLayersOpen((v) => !v)}
                  className={`h-7 px-2.5 rounded-lg text-[11px] font-medium border inline-flex items-center gap-1 cursor-pointer transition ${
                    layersOpen
                      ? 'bg-cyan-600 text-white border-cyan-600'
                      : 'bg-white/75 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200'
                  }`}
                >
                  <Layers className="w-3 h-3" />
                  <span>图层 ▾</span>
                </button>
                {layersOpen && (
                  <div className="absolute left-0 top-9 z-40 w-72 rounded-xl glass-panel p-2.5 shadow-xl space-y-2 border border-slate-200 dark:border-slate-700">
                    <div className="text-[10.5px] font-semibold text-slate-500">显示图层与建图调节</div>
                    <div className="flex flex-wrap gap-1">
                      {(
                        [
                          ['pointCloud', '累计点云'],
                          ['liveScan', '当前帧'],
                          ['grid2d', '2D底图'],
                          ['globalCostmap', '全局代价图'],
                          ['localCostmap', '局部代价图'],
                          ['trail', '轨迹'],
                          ['semanticLabels', '语义标'],
                          ['gridHelper', '网格'],
                        ] as const
                      ).map(([k, label]) => (
                        <button
                          key={k}
                          type="button"
                          data-testid={`mapping-layer-${k}`}
                          onClick={() => setLayers((prev) => ({ ...prev, [k]: !prev[k] }))}
                          className={`h-6 px-2 rounded-full text-[11px] font-medium border transition cursor-pointer ${
                            layers[k]
                              ? 'bg-cyan-500/15 border-cyan-500/50 text-cyan-800 dark:text-cyan-200'
                              : 'bg-white/60 dark:bg-slate-800/60 border-slate-200 dark:border-slate-700 text-slate-500'
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                    <div className="flex flex-wrap gap-1 pt-1 border-t border-slate-200/70 dark:border-slate-700/70">
                      <button
                        type="button"
                        disabled={accBusy}
                        onClick={() => void handleToggleAccumulate()}
                        className={`h-6 px-2 rounded-full text-[11px] font-semibold border transition cursor-pointer inline-flex items-center gap-1 ${
                          accumulateOn
                            ? 'bg-emerald-500/15 border-emerald-500/50 text-emerald-700 dark:text-emerald-300'
                            : 'bg-amber-500/15 border-amber-500/50 text-amber-700 dark:text-amber-300'
                        }`}
                      >
                        <Layers className="w-3 h-3" />
                        <span>{accumulateOn ? '历史积累: 开' : '仅单帧'}</span>
                      </button>
                      <button
                        type="button"
                        data-testid="mapping-level-z-toggle"
                        disabled={levelBusy}
                        onClick={() => void handleToggleLevelFloorZ()}
                        className={`h-6 px-2 rounded-full text-[11px] font-semibold border transition cursor-pointer ${
                          levelFloorZ
                            ? 'bg-emerald-500/15 border-emerald-500/50 text-emerald-700 dark:text-emerald-300'
                            : 'bg-white/60 dark:bg-slate-800/60 border-slate-200 dark:border-slate-700 text-slate-500'
                        }`}
                      >
                        {levelFloorZ ? '地面调平: 开' : '原始3D高度'}
                      </button>
                      <button
                        type="button"
                        onClick={() => setShowCam((v) => !v)}
                        className={`h-6 px-2 rounded-full text-[11px] border inline-flex items-center gap-1 cursor-pointer ${
                          showCam
                            ? 'bg-cyan-600 text-white border-cyan-600'
                            : 'bg-white/75 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300'
                        }`}
                      >
                        <Camera className="w-3 h-3" />
                        <span>画中画相机</span>
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {(slam.monitor?.open_vocab?.enabled || (slam.monitor?.discovered_objects?.length ?? 0) > 0) && (
                <span className="h-7 px-2 rounded-full text-[11px] font-semibold border bg-violet-500/15 border-violet-500/45 text-violet-700 dark:text-violet-300 inline-flex items-center gap-1">
                  <Eye className="w-3 h-3" />
                  <span>
                    开放词汇: {slam.monitor?.discovered_objects?.length ?? slam.monitor?.open_vocab?.count ?? 0}
                  </span>
                </span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <div className="inline-flex p-0.5 rounded-lg bg-slate-900/6 dark:bg-slate-800 border border-slate-200/70 dark:border-slate-700">
                {(
                  [
                    ['follow', '跟随'],
                    ['free', '自由3D'],
                    ['top', '俯视'],
                  ] as const
                ).map(([m, label]) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setCameraMode(m)}
                    className={`h-6 px-2.5 rounded-md text-[11px] font-medium cursor-pointer transition ${
                      cameraMode === m
                        ? 'bg-white dark:bg-slate-700 text-cyan-700 dark:text-cyan-300 shadow-xs'
                        : 'text-slate-500 hover:text-slate-800 dark:hover:text-slate-200'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <div
                className="inline-flex p-0.5 rounded-lg bg-slate-900/6 dark:bg-slate-800 border border-slate-200/70 dark:border-slate-700"
                title="切换左键交互模式；3D模式下右键/中键/Shift+左键均可大范围水平平移"
              >
                <button
                  type="button"
                  data-testid="tool-3d-rotate"
                  onClick={() => setToolMode('rotate')}
                  className={`h-6 px-2 rounded-md text-[11px] font-medium cursor-pointer transition ${
                    toolMode === 'rotate'
                      ? 'bg-white dark:bg-slate-700 text-cyan-700 dark:text-cyan-300 shadow-xs'
                      : 'text-slate-500 hover:text-slate-800 dark:hover:text-slate-200'
                  }`}
                >
                  旋转
                </button>
                <button
                  type="button"
                  data-testid="tool-3d-pan"
                  onClick={() => setToolMode('pan')}
                  className={`h-6 px-2 rounded-md text-[11px] font-medium cursor-pointer transition ${
                    toolMode === 'pan'
                      ? 'bg-cyan-600 text-white shadow-xs'
                      : 'text-slate-500 hover:text-slate-800 dark:hover:text-slate-200'
                  }`}
                >
                  拖图平移
                </button>
              </div>
              <label className="hidden xl:inline-flex items-center gap-1.5 text-[11px] text-slate-600 dark:text-slate-300 px-1.5">
                <span className="font-mono">Z≤{zClipMax.toFixed(1)}m</span>
                <input
                  type="range"
                  min={0.5}
                  max={4.5}
                  step={0.1}
                  value={zClipMax}
                  onChange={(e) => setZClipMax(Number(e.target.value))}
                  className="w-16 accent-cyan-600 cursor-pointer"
                  title="天花板高度裁剪，便于俯视观察房间轮廓"
                />
              </label>
              <button
                type="button"
                onClick={() => void slam.clearCloud().then(() => onNotify('已清空累计 3D 点云', 'info'))}
                className="h-7 px-2.5 rounded-lg text-[11px] border bg-white/75 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-red-400 inline-flex items-center gap-1 cursor-pointer"
              >
                <Eraser className="w-3 h-3" />
                清空
              </button>
            </div>
          </div>

          {/* 3D PointCloud + 2D Costmap Stage (OpenLoong dual-pane style) */}
          <div className="flex-1 min-h-0 relative flex">
            {stageMode !== '2d' && (
              <div
                className="relative min-h-0 h-full"
                style={{ width: stageMode === 'split' ? '52%' : '100%' }}
              >
                <PointCloud3DCanvas
                  darkMode={darkMode}
                  mapBuffer={slam.mapBuf}
                  scanBuffer={slam.scanBuf}
                  trajectory={slam.monitor?.trajectory || []}
                  robotPose={slam.monitor?.pose ?? status.robot_pose ?? null}
                  waypoints={[]}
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
                  pickTool={toolMode}
                  layers={
                    stageMode === 'split'
                      ? { ...layers, globalCostmap: false, localCostmap: false }
                      : layers
                  }
                  showMapCloud={layers.pointCloud}
                  showLiveScan={layers.liveScan}
                  showGridOverlay={stageMode === '3d' && layers.grid2d}
                  showTrajectory={layers.trail}
                />
                <div className="pointer-events-none absolute top-2.5 left-2.5 px-2.5 py-1 rounded-lg bg-slate-950/75 text-slate-100 text-[11px] font-mono border border-slate-700/70 backdrop-blur-xs">
                  3D 点云 · {slam.cloudPointTotal.toLocaleString()} 地图 / {slam.scanBuf.count.toLocaleString()} 实时
                </div>
              </div>
            )}

            {stageMode !== '3d' && (
              <div
                className={`relative min-h-0 h-full ${
                  stageMode === 'split' ? 'border-l border-slate-700/80' : ''
                }`}
                style={{ width: stageMode === 'split' ? '48%' : '100%' }}
              >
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
                  layers={layers}
                  pickTool="pan"
                />
                <div className="pointer-events-none absolute top-2.5 left-2.5 px-2.5 py-1 rounded-lg bg-slate-950/75 text-slate-100 text-[11px] font-mono border border-slate-700/70 backdrop-blur-xs">
                  2D 规划图 · {hasAvailGrid && slam.gridMeta ? `${slam.gridMeta.width}×${slam.gridMeta.height}` : '待建图'} · {mappingActive ? 'MAPPING' : 'IDLE'}
                </div>
              </div>
            )}

            {showCam && (
              <div className="absolute right-3 top-3 w-72 z-20 shadow-2xl rounded-2xl overflow-hidden">
                <RobotCameraCard status={status} showSourceSelector compact />
              </div>
            )}
          </div>
        </div>

        {/* Bottom Telemetry KPI Strip (matching MappingView.vue) */}
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 shrink-0">
          <div className="glass-panel rounded-xl px-3 py-2">
            <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
              累计体素点数 · {slam.cloudVoxelSize.toFixed(2)}m
            </div>
            <div className="font-mono text-sm font-bold text-slate-900 dark:text-slate-100 mt-0.5">
              {slam.cloudPointTotal.toLocaleString()}
              <span className="text-[10px] font-normal text-slate-400 ml-1">
                {slam.cloudSynthetic ? '仿真' : '实机'}
              </span>
            </div>
          </div>
          <div className="glass-panel rounded-xl px-3 py-2">
            <div className="text-[10.5px] text-slate-500 dark:text-slate-400">当前里程计算法</div>
            <div className="text-xs font-bold text-cyan-700 dark:text-cyan-300 mt-1 truncate" title={odomText}>
              {odomText}
            </div>
          </div>
          <div className="glass-panel rounded-xl px-3 py-2">
            <div className="text-[10.5px] text-slate-500 dark:text-slate-400">胸部雷达频率</div>
            <div className="font-mono text-sm font-bold text-slate-900 dark:text-slate-100 mt-0.5">
              {lidarTopic ? `${lidarTopic.hz.toFixed(1)} Hz` : '-- Hz'}
            </div>
          </div>
          <div className="glass-panel rounded-xl px-3 py-2">
            <div className="text-[10.5px] text-slate-500 dark:text-slate-400">雷达硬件规格</div>
            <div className="font-mono text-[11.5px] font-semibold text-slate-700 dark:text-slate-200 mt-1 truncate">
              MID-360 · 360°×59° · 40m
            </div>
          </div>
          <div className="glass-panel rounded-xl px-3 py-2 flex items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">下一步</div>
              <div className="text-xs font-semibold text-slate-800 dark:text-slate-100 truncate mt-0.5">
                保存后去修图
              </div>
            </div>
            <button
              type="button"
              onClick={() => setMappingTab('maps')}
              className="h-8 px-2.5 rounded-lg btn-accent-grad text-[11px] font-semibold inline-flex items-center gap-1 cursor-pointer shrink-0"
            >
              <FolderKanban className="w-3.5 h-3.5" />
              地图库与编辑
            </button>
          </div>
        </div>
      </div>

      {/* Right Step Cards Rail */}
      <aside className="lg:col-span-4 xl:col-span-3 min-h-0 flex flex-col gap-3 overflow-y-auto console-scroll pr-0.5">
        <div className="glass-panel rounded-2xl p-3 space-y-1.5 border-l-4 border-l-cyan-500 shrink-0">
          <div className="text-xs font-bold text-slate-900 dark:text-slate-100 inline-flex items-center gap-1.5">
            <Radar className="w-3.5 h-3.5 text-cyan-600" />
            <span>建图算法说明</span>
          </div>
          <p className="text-[11px] text-slate-600 dark:text-slate-300 leading-relaxed">
            默认推荐「自研 FAST-LIO2（openloong_final E1R 标定版 + 持久地形代价地图）」，可随时切换「官方 SLAM（独立进程组隔离）」或「轻量预览」，并可按需勾选「开放词汇检测」在建图途中自动记录设备位置供事后标定。
          </p>
        </div>

        <MappingRelocPanel
          monitor={slam.monitor}
          onRefreshMonitor={() => {
            void slam.refreshMonitor();
            void slam.refreshMaps();
            void slam.refreshGridAndCostmaps();
          }}
          onNotify={onNotify}
        />

        <div className="glass-panel rounded-2xl overflow-hidden shrink-0">
          <button
            type="button"
            data-testid="mapping-teleop-collapse-toggle"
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
      )}
    </div>
  );
}
