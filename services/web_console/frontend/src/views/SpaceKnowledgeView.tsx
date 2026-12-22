/**
 * 05 Space Annotation & AI Knowledge View (空间与资料):
 * Left: Interactive 2D occupancy grid synced with room polygon drawing, POI/inspection-point picking & anchors.
 * Right: Post-map-gated SceneAnnotationPanel + Custom Routes + AI Real-Material Knowledge Binder.
 */

import { useEffect, useState } from 'react';
import { BookOpen, CheckCircle2, Eye, Layers, Route, ScanSearch, Sparkles, Trash2, Upload, X, ZoomIn } from 'lucide-react';
import type {
  DiscoveredObjectItem,
  FootprintBounds,
  KbBindingDraft,
  KbSourceItem,
  RobotPose,
  RobotStatus,
  RoomInfo,
  SlamToolMode,
  WorldToMapCalibration,
} from '../types/console';
import type { SlamLiveData } from '../hooks/useSlamLiveData';
import { consoleApi } from '../services/api';
import { OccupancyGrid2DCanvas } from '../components/OccupancyGrid2DCanvas';
import { SceneAnnotationPanel } from '../components/SceneAnnotationPanel';
import { FloorPlanRegistrationModal } from '../components/FloorPlanRegistrationModal';
import { SceneGraphSearchBar } from '../components/SceneGraphSearchBar';
import { SceneNodePopover } from '../components/SceneNodePopover';
import { useSceneGraph3D } from '../hooks/useSceneGraph3D';

interface SpaceKnowledgeViewProps {
  darkMode: boolean;
  status: RobotStatus;
  rooms: RoomInfo[];
  standbyPoint: RobotPose | null;
  mapCalibration?: WorldToMapCalibration | null;
  slam: SlamLiveData;
  onRefreshRooms: () => Promise<void>;
  onOpenRouteEditor: () => void;
  onGoToMapping: () => void;
  onNotify: (msg: string, level?: 'info' | 'success' | 'warn' | 'error') => void;
}

export function SpaceKnowledgeView({
  darkMode,
  status,
  rooms,
  standbyPoint,
  mapCalibration = null,
  slam,
  onRefreshRooms,
  onOpenRouteEditor,
  onGoToMapping,
  onNotify,
}: SpaceKnowledgeViewProps) {
  const [rightTab, setRightTab] = useState<'annotate' | 'discovered' | 'kb'>('annotate');
  const [candidate, setCandidate] = useState<{name: string; room: string} | null>(null);
  const [tool, setTool] = useState<SlamToolMode>('pan');
  const [draftPolygon, setDraftPolygon] = useState<Array<[number, number]>>([]);
  const [pickedPose, setPickedPose] = useState<RobotPose | null>(null);

  const [footprint, setFootprint] = useState<FootprintBounds | null>(null);
  const [footprintPolygon, setFootprintPolygon] = useState<Array<[number, number]>>([]);
  const [tolerance, setTolerance] = useState(0.45);
  const sg3d = useSceneGraph3D({
    refreshKey: `${status.active_scene_id ?? ''}:${slam.activeMapName ?? ''}`,
    onNotify,
    onAfterPromote: async () => {
      await Promise.all([onRefreshRooms(), slam.refreshMonitor()]);
    },
    onAfterMutate: async () => {
      await slam.refreshMonitor();
    },
  });
  useEffect(() => {
    setFootprint(null);
    setFootprintPolygon([]);
    setCandidate(null);
    setPickedPose(null);
    setTolerance(0.45);
    setTool('pan');
  }, [status.active_scene_id, slam.activeMapName]);

  const boundsFromPolygon = (poly: Array<[number, number]>): FootprintBounds | null => {
    if (poly.length < 3) return null;
    const xs = poly.map((p) => p[0]);
    const ys = poly.map((p) => p[1]);
    const x0 = Math.min(...xs);
    const y0 = Math.min(...ys);
    const x1 = Math.max(...xs);
    const y1 = Math.max(...ys);
    if (x1 - x0 < 0.05 || y1 - y0 < 0.05) return null;
    return [x0, y0, x1, y1];
  };

  // Open-vocab discovered objects calibration state
  const [discoveredBusy, setDiscoveredBusy] = useState(false);
  const [editNames, setEditNames] = useState<Record<string, string>>({});
  const [editRooms, setEditRooms] = useState<Record<string, string>>({});
  const [previewObj, setPreviewObj] = useState<DiscoveredObjectItem | null>(null);
  const discoveredObjects: DiscoveredObjectItem[] = slam.monitor?.discovered_objects || [];

  useEffect(() => {
    if (!previewObj) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPreviewObj(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [previewObj]);

  // AI KB Binder state
  const [kbFiles, setKbFiles] = useState<KbSourceItem[]>([]);
  const [kbChunks, setKbChunks] = useState(0);
  const [rawMaterial, setRawMaterial] = useState('');
  const [sourceName, setSourceName] = useState('real_scene_material');
  const [draft, setDraft] = useState<KbBindingDraft | null>(null);
  const [kbBusy, setKbBusy] = useState(false);

  // 18F SVG <-> SLAM alignment calibration state
  const is18fScene = (status.map_source || 'svg_18f') !== 'slam_grid';
  const curCal = mapCalibration ?? null;
  const [calOpen, setCalOpen] = useState(false);
  const [regOpen, setRegOpen] = useState(false);
  const [showFloorPlan18F, setShowFloorPlan18F] = useState(true);
  const [calBusy, setCalBusy] = useState(false);
  const [calYawDeg, setCalYawDeg] = useState(() => String(curCal?.rotation_deg ?? 0));
  const [calScale, setCalScale] = useState(() => String(curCal?.scale_x ?? 18));
  const [slamP1, setSlamP1] = useState({ x: '0', y: '0' });
  const [svgP1, setSvgP1] = useState({ x: '520', y: '664' });
  const [slamP2, setSlamP2] = useState({ x: '0', y: '0' });
  const [svgP2, setSvgP2] = useState({ x: '562', y: '380' });

  const handleQuickAlignOrigin = async () => {
    setCalBusy(true);
    try {
      const rp = slam.monitor?.pose ?? status.robot_pose ?? { x: 0, y: 0 };
      const res = await consoleApi.calibrateMapTwoPoint({
        slam_p1: { x: Number(rp.x || 0), y: Number(rp.y || 0) },
        svg_p1: { x: 520, y: 664 },
        scale: Number(calScale || 18),
        rotation_deg: Number(calYawDeg || 0),
      });
      onNotify(res.message, 'success');
      await onRefreshRooms();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '对齐失败', 'error');
    } finally {
      setCalBusy(false);
    }
  };

  const handleApplyTwoPointCal = async () => {
    setCalBusy(true);
    try {
      const res = await consoleApi.calibrateMapTwoPoint({
        slam_p1: { x: Number(slamP1.x), y: Number(slamP1.y) },
        svg_p1: { x: Number(svgP1.x), y: Number(svgP1.y) },
        slam_p2: { x: Number(slamP2.x), y: Number(slamP2.y) },
        svg_p2: { x: Number(svgP2.x), y: Number(svgP2.y) },
      });
      onNotify(res.message, 'success');
      await onRefreshRooms();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '两点校准失败', 'error');
    } finally {
      setCalBusy(false);
    }
  };

  const mapReady = Boolean(
    slam.activeMapName ||
      slam.savedMaps.length > 0 ||
      (slam.monitor && slam.monitor.map_point_count >= 500) ||
      Boolean(slam.monitor?.bag_playback?.playing)
  );

  const refreshKb = async () => {
    try {
      const res = await consoleApi.getKbSources();
      setKbFiles(res.files || []);
      setKbChunks(res.total_chunks || 0);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    if (rightTab === 'kb') void refreshKb();
  }, [rightTab]);

  const handlePickPose = async (pickedTool: SlamToolMode, pose: RobotPose) => {
    if (pickedTool === 'draw_room') {
      setDraftPolygon((prev) => [...prev, [Number(pose.x.toFixed(3)), Number(pose.y.toFixed(3))]]);
      return;
    }
    if (pickedTool === 'draw_device_poly') {
      setFootprintPolygon((prev) => {
        const next: Array<[number, number]> = [...prev, [Number(pose.x.toFixed(3)), Number(pose.y.toFixed(3))]];
        setFootprint(boundsFromPolygon(next));
        return next;
      });
      return;
    }
    if (pickedTool === 'pick_standby' || pickedTool === 'pick_welcome') {
      const targetId = pickedTool === 'pick_standby' ? 'standby_point' : 'welcome_point';
      const label = pickedTool === 'pick_standby' ? '待机位' : '迎宾点';
      setTool('pan');
      try {
        await consoleApi.setSceneAnchor({
          target_id: targetId,
          use_live: false,
          x: pose.x,
          y: pose.y,
          yaw: pose.yaw,
        });
        await Promise.all([onRefreshRooms(), slam.refreshMonitor()]);
        onNotify(
          `已将地图位置 (${pose.x.toFixed(2)}, ${pose.y.toFixed(2)}, ${((pose.yaw * 180) / Math.PI).toFixed(0)}°) 设为${label}`,
          'success'
        );
      } catch (err) {
        onNotify(err instanceof Error ? err.message : `设置${label}失败`, 'error');
      }
      return;
    }
    if (pickedTool === 'pick_poi') {
      setPickedPose(pose);
      setTool('pan');
      onNotify(
        `已标定机器人讲解站位 (${pose.x.toFixed(2)}, ${pose.y.toFixed(2)}, ${((pose.yaw * 180) / Math.PI).toFixed(0)}°)，请确认保存`,
        'info'
      );
    }
  };

  const handleAiParse = async () => {
    if (!rawMaterial.trim()) return;
    setKbBusy(true);
    try {
      const res = await consoleApi.aiParseKbMaterial(rawMaterial);
      setDraft(res);
      onNotify(`AI 解析完成：识别 ${res.rooms.length} 个区域、${res.devices.length} 项设备/巡检目标`, 'success');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : 'AI 解析资料失败', 'error');
    } finally {
      setKbBusy(false);
    }
  };

  const handleApplyKb = async () => {
    if (!draft) return;
    setKbBusy(true);
    try {
      const res = await consoleApi.applyKbBinding({
        bindings: draft,
        source_name: sourceName.trim() || 'real_scene_material',
      });
      onNotify(res.message, 'success');
      setDraft(null);
      setRawMaterial('');
      setKbFiles(res.files || []);
      setKbChunks(res.total_chunks || 0);
      await onRefreshRooms();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '绑定写入失败', 'error');
    } finally {
      setKbBusy(false);
    }
  };

  const handleDeleteKb = async (filename: string) => {
    setKbBusy(true);
    try {
      const res = await consoleApi.deleteKbSource(filename);
      setKbFiles(res.files || []);
      setKbChunks(res.total_chunks || 0);
      onNotify(res.message, 'info');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '删除失败', 'error');
    } finally {
      setKbBusy(false);
    }
  };

  const startCalibration = (obj: DiscoveredObjectItem) => {
    setCandidate({ name: (editNames[obj.id] ?? obj.label).trim(), room: editRooms[obj.id] ?? rooms[0]?.room_id ?? '' });
    setFootprint(null);
    setFootprintPolygon([]);
    setPickedPose(null);
    setRightTab('annotate');
    setTool('draw_device');
  };

  const handleDeleteDiscovered = async (objId: string) => {
    setDiscoveredBusy(true);
    try {
      const res = await consoleApi.deleteDiscoveredObject(objId);
      onNotify(res.message, 'info');
      await slam.refreshMonitor();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '忽略候选失败', 'error');
    } finally {
      setDiscoveredBusy(false);
    }
  };

  const handleScanOpenVocabOnce = async () => {
    setDiscoveredBusy(true);
    try {
      const res = await consoleApi.configureOpenVocab({ scan_now: true });
      onNotify(`已触发 1 帧视觉检测，当前候选共 ${res.discovered_objects.length} 项`, 'info');
      await slam.refreshMonitor();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '视觉扫描失败', 'error');
    } finally {
      setDiscoveredBusy(false);
    }
  };

  const handleClearDiscovered = async () => {
    setDiscoveredBusy(true);
    try {
      const res = await consoleApi.clearDiscoveredObjects();
      onNotify(res.message, 'info');
      await slam.refreshMonitor();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '清空失败', 'error');
    } finally {
      setDiscoveredBusy(false);
    }
  };

  return (
    <div className="h-full min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-3">
      {/* Left: 2D Spatial Annotation Canvas */}
      <section className="lg:col-span-7 xl:col-span-8 glass-panel rounded-2xl overflow-hidden flex flex-col min-h-[380px]">
        <div className="px-3.5 py-2 border-b border-slate-200/70 dark:border-slate-700/70 flex flex-wrap items-center justify-between gap-2 bg-white/55 dark:bg-slate-900/55">
          <div className="text-xs font-bold text-slate-800 dark:text-slate-100 inline-flex items-center gap-2">
            <Layers className="w-4 h-4 text-cyan-600" />
            <span>空间区域分割、点位与待机位标定画布</span>
          </div>
          <div className="flex items-center gap-2">
            {slam.activeMapName && (
              <button
                type="button"
                data-testid="space-open-reg-btn"
                onClick={() => setRegOpen(true)}
                className="h-7 px-2.5 rounded-lg bg-cyan-500/12 border border-cyan-500/40 text-[11px] font-medium text-cyan-800 dark:text-cyan-200 inline-flex items-center gap-1 hover:border-cyan-400 cursor-pointer"
              >
                <Layers className="w-3.5 h-3.5" />
                <span>18F 布局图匹配</span>
              </button>
            )}
            <label className="h-7 px-2 rounded-lg bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-[11px] text-slate-600 dark:text-slate-300 inline-flex items-center gap-1 cursor-pointer">
              <input
                type="checkbox"
                checked={showFloorPlan18F}
                onChange={(e) => setShowFloorPlan18F(e.target.checked)}
                className="accent-cyan-500"
              />
              <span>18F 建筑叠图</span>
            </label>
            <button
              type="button"
              onClick={onOpenRouteEditor}
              className="h-7 px-2.5 rounded-lg bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-[11px] font-medium text-cyan-700 dark:text-cyan-300 inline-flex items-center gap-1 hover:border-cyan-400 cursor-pointer"
            >
              <Route className="w-3.5 h-3.5" />
              <span>自定义路线管理</span>
            </button>
          </div>
        </div>
        <div className="px-2.5 py-1.5 border-b border-slate-200/60 dark:border-slate-700/60 bg-white/40 dark:bg-slate-900/40 shrink-0">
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
            className="!bg-transparent !border-0 !shadow-none !p-0 !backdrop-blur-none"
          />
        </div>
        <div className="flex-1 min-h-0 relative">
          <OccupancyGrid2DCanvas
            darkMode={darkMode}
            gridMeta={slam.gridMeta}
            gridBitmap={slam.gridBitmap}
            robotPose={slam.monitor?.pose ?? status.robot_pose ?? null}
            trajectory={slam.monitor?.trajectory || []}
            waypoints={[]}
            pois={slam.poiTargets}
            sceneOverlay={slam.monitor?.scene_overlay ?? null}
            mapCalibration={curCal}
            discoveredObjects={discoveredObjects}
            sceneNodes3d={sg3d.nodes}
            sceneNodeFilter={sg3d.filter}
            highlightedNodeIds={sg3d.highlightedNodeIds}
            nodeScores={sg3d.nodeScores}
            selectedNodeId={sg3d.selectedNode?.node_id}
            onSelectSceneNode={sg3d.setSelectedNode}
            draftPolygon={draftPolygon}
            pickedPoiPose={pickedPose}
            draftFootprint={footprint}
            draftFootprintPolygon={footprintPolygon}
            poiTolerance={tolerance}
            onPickFootprint={(bounds) => {
              setFootprintPolygon([]);
              setFootprint(bounds);
              setPickedPose(null);
              setTool('pick_poi');
            }}
            layers={{
              pointCloud: false,
              liveScan: false,
              grid2d: true,
              floorPlan18F: showFloorPlan18F,
              globalCostmap: false,
              localCostmap: false,
              globalPath: false,
              localPath: false,
              trail: false,
              axes: true,
              gridHelper: true,
              annotations: true,
              semanticLabels: false,
              tf: true,
            }}
            pickTool={tool}
            onPickPose={(t, pose) => void handlePickPose(t, pose)}
          />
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
              className="absolute top-2.5 right-2.5 z-20"
            />
          )}
        </div>
      </section>

      {/* Right: Annotation Panel OR Discovered Calibration OR AI KB Binder */}
      <aside className="lg:col-span-5 xl:col-span-4 min-h-0 flex flex-col gap-2.5">
        <div className="glass-panel rounded-xl p-1 grid grid-cols-3 gap-1 shrink-0">
          <button
            type="button"
            onClick={() => setRightTab('annotate')}
            className={`h-8 rounded-lg text-[11px] font-semibold inline-flex items-center justify-center gap-1 cursor-pointer transition ${
              rightTab === 'annotate'
                ? 'btn-accent-grad'
                : 'text-slate-600 dark:text-slate-300 hover:bg-white/60 dark:hover:bg-slate-800'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            <span>区域标注</span>
          </button>
          <button
            type="button"
            data-testid="space-tab-discovered"
            onClick={() => setRightTab('discovered')}
            className={`h-8 rounded-lg text-[11px] font-semibold inline-flex items-center justify-center gap-1 cursor-pointer transition ${
              rightTab === 'discovered'
                ? 'btn-accent-grad'
                : 'text-slate-600 dark:text-slate-300 hover:bg-white/60 dark:hover:bg-slate-800'
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            <span>视觉标定{discoveredObjects.length > 0 ? ` (${discoveredObjects.length})` : ''}</span>
          </button>
          <button
            type="button"
            data-testid="space-tab-kb"
            onClick={() => setRightTab('kb')}
            className={`h-8 rounded-lg text-[11px] font-semibold inline-flex items-center justify-center gap-1 cursor-pointer transition ${
              rightTab === 'kb'
                ? 'btn-accent-grad'
                : 'text-slate-600 dark:text-slate-300 hover:bg-white/60 dark:hover:bg-slate-800'
            }`}
          >
            <BookOpen className="w-3.5 h-3.5" />
            <span>AI 资料</span>
          </button>
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto console-scroll pr-0.5">
          {rightTab === 'annotate' ? (
            <div className="space-y-2.5">
              {is18fScene && (
                <div className="glass-panel rounded-2xl p-3 text-xs space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-bold text-slate-900 dark:text-slate-100">
                      18F 布局图 ↔ SLAM 对齐标定
                    </span>
                    <div className="flex items-center gap-1.5">
                      <span
                        className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                          curCal?.calibrated
                            ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                            : 'bg-amber-500/15 text-amber-700 dark:text-amber-300'
                        }`}
                      >
                        {curCal?.calibrated ? '已对齐' : '待校准'}
                      </span>
                      <button
                        type="button"
                        data-testid="toggle-18f-cal-btn"
                        onClick={() => setCalOpen((v) => !v)}
                        className="text-[11px] font-medium text-cyan-700 dark:text-cyan-300 hover:underline cursor-pointer"
                      >
                        {calOpen ? '收起' : '展开'}
                      </button>
                    </div>
                  </div>
                  {calOpen && (
                    <div className="space-y-2 pt-1 border-t border-slate-200/70 dark:border-slate-700/70">
                      <div className="grid grid-cols-2 gap-1.5">
                        <label className="text-[10.5px] text-slate-500">
                          比例 (px/m)
                          <input
                            type="number"
                            step="0.5"
                            value={calScale}
                            onChange={(e) => setCalScale(e.target.value)}
                            className="mt-0.5 w-full h-7 px-2 rounded-lg bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-mono"
                          />
                        </label>
                        <label className="text-[10.5px] text-slate-500">
                          旋转角 (°)
                          <input
                            type="number"
                            step="1"
                            value={calYawDeg}
                            onChange={(e) => setCalYawDeg(e.target.value)}
                            className="mt-0.5 w-full h-7 px-2 rounded-lg bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-mono"
                          />
                        </label>
                      </div>
                      <button
                        type="button"
                        disabled={calBusy}
                        onClick={() => void handleQuickAlignOrigin()}
                        className="w-full h-7 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-[11px] font-semibold cursor-pointer disabled:opacity-50"
                      >
                        一键将当前机器位置对齐 18F 待机位 (520, 664)
                      </button>
                      <div className="pt-1 border-t border-slate-200/60 dark:border-slate-700/60 space-y-1">
                        <div className="text-[10.5px] font-semibold text-slate-600 dark:text-slate-300">
                          精确两点配准（自动求比例与旋转）：
                        </div>
                        <div className="grid grid-cols-4 gap-1 text-[10px] font-mono">
                          <input value={slamP1.x} onChange={(e) => setSlamP1((p) => ({ ...p, x: e.target.value }))} placeholder="S1.x" className="h-6 px-1 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800" />
                          <input value={slamP1.y} onChange={(e) => setSlamP1((p) => ({ ...p, y: e.target.value }))} placeholder="S1.y" className="h-6 px-1 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800" />
                          <input value={svgP1.x} onChange={(e) => setSvgP1((p) => ({ ...p, x: e.target.value }))} placeholder="V1.x" className="h-6 px-1 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800" />
                          <input value={svgP1.y} onChange={(e) => setSvgP1((p) => ({ ...p, y: e.target.value }))} placeholder="V1.y" className="h-6 px-1 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800" />
                          <input value={slamP2.x} onChange={(e) => setSlamP2((p) => ({ ...p, x: e.target.value }))} placeholder="S2.x" className="h-6 px-1 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800" />
                          <input value={slamP2.y} onChange={(e) => setSlamP2((p) => ({ ...p, y: e.target.value }))} placeholder="S2.y" className="h-6 px-1 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800" />
                          <input value={svgP2.x} onChange={(e) => setSvgP2((p) => ({ ...p, x: e.target.value }))} placeholder="V2.x" className="h-6 px-1 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800" />
                          <input value={svgP2.y} onChange={(e) => setSvgP2((p) => ({ ...p, y: e.target.value }))} placeholder="V2.y" className="h-6 px-1 rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800" />
                        </div>
                        <div className="flex gap-1">
                          <button
                            type="button"
                            onClick={() => {
                              const rp = slam.monitor?.pose ?? status.robot_pose;
                              if (rp) setSlamP1({ x: rp.x.toFixed(2), y: rp.y.toFixed(2) });
                            }}
                            className="flex-1 h-6 rounded border border-slate-200 dark:border-slate-700 text-[10px] hover:border-cyan-400 cursor-pointer"
                          >
                            填当前点→P1
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              const rp = slam.monitor?.pose ?? status.robot_pose;
                              if (rp) setSlamP2({ x: rp.x.toFixed(2), y: rp.y.toFixed(2) });
                            }}
                            className="flex-1 h-6 rounded border border-slate-200 dark:border-slate-700 text-[10px] hover:border-cyan-400 cursor-pointer"
                          >
                            填当前点→P2
                          </button>
                          <button
                            type="button"
                            disabled={calBusy}
                            onClick={() => void handleApplyTwoPointCal()}
                            className="flex-1 h-6 rounded bg-emerald-600 text-white text-[10px] font-semibold cursor-pointer disabled:opacity-50"
                          >
                            求解对齐
                          </button>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}
              <SceneAnnotationPanel
              initialCandidate={candidate}
              mapReady={mapReady}
              activeMapName={slam.activeMapName}
              rooms={rooms}
              robotPose={slam.monitor?.pose ?? status.robot_pose ?? null}
              standbyPoint={standbyPoint}
              welcomePoint={slam.monitor?.scene_overlay?.welcome_point ?? null}
              key={`${status.active_scene_id ?? ''}:${slam.activeMapName ?? ''}`}
              toolMode={tool}
              draftPolygon={draftPolygon}
              pickedPoiPose={pickedPose}
              footprint={footprint}
              footprintPolygon={footprintPolygon}
              tolerance={tolerance}
              onSetPoiDraft={(bounds, pose, radius, poly) => {
                setFootprint(bounds);
                if (poly !== undefined) setFootprintPolygon(poly);
                setPickedPose(pose);
                setTolerance(radius);
              }}
              onSelectToolMode={setTool}
              onClearPolygon={() => setDraftPolygon([])}
              onUndoPolygonPoint={() => setDraftPolygon((prev) => prev.slice(0, -1))}
              onClearFootprintPolygon={() => {
                setFootprintPolygon([]);
                setFootprint(null);
              }}
              onUndoFootprintPolygonPoint={() => {
                setFootprintPolygon((prev) => {
                  const next = prev.slice(0, -1);
                  setFootprint(boundsFromPolygon(next));
                  return next;
                });
              }}
              onGoToMapping={onGoToMapping}
              onRefreshRooms={async () => {
                setCandidate(null);
                await Promise.all([onRefreshRooms(), slam.refreshMonitor(), sg3d.refreshNodes()]);
              }}
              onNotify={onNotify}
            />
            </div>
          ) : rightTab === 'discovered' ? (
            <div className="glass-panel rounded-2xl p-3.5 space-y-3 text-xs">
              <div className="flex items-center justify-between gap-2">
                <span className="font-bold text-slate-900 dark:text-slate-100 inline-flex items-center gap-1.5">
                  <Eye className="w-4 h-4 text-violet-600 dark:text-violet-400" />
                  <span>建图开放词汇候选设备 ({discoveredObjects.length})</span>
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={discoveredBusy}
                    onClick={() => void handleScanOpenVocabOnce()}
                    className="h-7 px-2 rounded-lg bg-violet-600 hover:bg-violet-500 text-white text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-50"
                  >
                    <ScanSearch className="w-3 h-3" />
                    <span>扫一帧</span>
                  </button>
                  {discoveredObjects.length > 0 && (
                    <button
                      type="button"
                      disabled={discoveredBusy}
                      onClick={() => void handleClearDiscovered()}
                      className="h-7 px-2 rounded-lg border border-slate-200 dark:border-slate-700 text-[11px] text-slate-500 hover:text-rose-600 cursor-pointer"
                    >
                      清空
                    </button>
                  )}
                </div>
              </div>

              <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-relaxed">
                视觉候选 · 坐标仅为估计，未标定站位
              </p>

              {discoveredObjects.length === 0 ? (
                <div className="rounded-xl border border-dashed border-slate-300 dark:border-slate-700 p-4 text-center text-[11px] text-slate-500 dark:text-slate-400 space-y-2">
                  <div>当前暂无视觉发现的候选设备。</div>
                  <button
                    type="button"
                    onClick={onGoToMapping}
                    className="px-3 py-1 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-[11px] font-medium cursor-pointer"
                  >
                    前往 02 建图页开启开放词汇检测
                  </button>
                </div>
              ) : (
                <div className="space-y-2.5">
                  {discoveredObjects.map((obj) => {
                    const promoted = Boolean(obj.promoted_poi_id);
                    const nameVal = editNames[obj.id] ?? obj.label;
                    const roomVal = editRooms[obj.id] ?? obj.promoted_room_id ?? rooms[0]?.room_id ?? '';
                    return (
                      <div
                        key={obj.id}
                        data-testid={`discovered-card-${obj.id}`}
                        className={`rounded-xl p-2.5 border space-y-2 ${
                          promoted
                            ? 'bg-emerald-500/8 border-emerald-500/35'
                            : 'bg-white/75 dark:bg-slate-900/70 border-slate-200/80 dark:border-slate-700/80'
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-center gap-2 min-w-0">
                            {(obj.thumbnail_url || obj.thumbnail_b64) && (
                              <button
                                type="button"
                                data-testid={`discovered-thumb-${obj.id}`}
                                onClick={() => setPreviewObj(obj)}
                                title="点击放大查看高清截图与坐标框"
                                className="relative group w-12 h-9 rounded overflow-hidden border border-slate-200 dark:border-slate-700 shrink-0 cursor-pointer focus:outline-none focus:ring-2 focus:ring-cyan-500"
                              >
                                <img
                                  src={
                                    obj.thumbnail_url
                                      ? obj.thumbnail_url
                                      : `data:image/jpeg;base64,${obj.thumbnail_b64}`
                                  }
                                  alt={obj.label}
                                  loading="lazy"
                                  className="w-full h-full object-cover"
                                />
                                <span className="absolute inset-0 bg-slate-950/35 opacity-0 group-hover:opacity-100 transition flex items-center justify-center text-white">
                                  <ZoomIn className="w-3.5 h-3.5" />
                                </span>
                              </button>
                            )}
                            <div className="min-w-0">
                              <div className="font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-1.5 min-w-0">
                                <span className="truncate">{obj.label}</span>
                                {obj.color_cn && (
                                  <span className="px-1.5 py-0.2 rounded bg-amber-500/15 text-amber-700 dark:text-amber-300 text-[10px] font-medium shrink-0">
                                    {obj.color_cn}
                                  </span>
                                )}
                              </div>
                              <div className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                                ({obj.world_x.toFixed(2)}, {obj.world_y.toFixed(2)}) · {(obj.confidence * 100).toFixed(0)}% · 观测 {obj.seen_count} 次
                              </div>
                            </div>
                          </div>
                          <button
                            type="button"
                            disabled={discoveredBusy}
                            onClick={() => void handleDeleteDiscovered(obj.id)}
                            className="p-1 text-slate-400 hover:text-rose-500 cursor-pointer shrink-0"
                            title="忽略此候选"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>

                        {promoted ? (
                          <div className="inline-flex items-center gap-1 text-[11px] font-semibold text-emerald-700 dark:text-emerald-300">
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            <span>
                              已标定入库：{obj.promoted_poi_id} ({obj.promoted_room_id || '已关联'})
                            </span>
                          </div>
                        ) : (
                          <div className="space-y-1.5">
                            <div className="grid grid-cols-2 gap-1.5">
                              <input
                                type="text"
                                value={nameVal}
                                onChange={(e) => setEditNames((prev) => ({ ...prev, [obj.id]: e.target.value }))}
                                placeholder="正式设备名称"
                                className="h-7 px-2 rounded-lg bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-[11px]"
                              />
                              <select
                                value={roomVal}
                                onChange={(e) => setEditRooms((prev) => ({ ...prev, [obj.id]: e.target.value }))}
                                className="h-7 px-1.5 rounded-lg bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-[11px]"
                              >
                                {rooms.length === 0 ? (
                                  <option value="">请先新建房间</option>
                                ) : (
                                  rooms.map((rm) => (
                                    <option key={rm.room_id} value={rm.room_id}>
                                      {rm.room_id} {rm.name}
                                    </option>
                                  ))
                                )}
                              </select>
                            </div>
                            <button
                              type="button"
                              disabled={discoveredBusy || rooms.length === 0}
                              onClick={() => startCalibration(obj)}
                              className="w-full h-7 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-semibold cursor-pointer disabled:opacity-45"
                            >
                              转到设备标注
                            </button>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          ) : (
            <div className="glass-panel rounded-2xl p-3.5 space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-bold text-slate-900 dark:text-slate-100 inline-flex items-center gap-1.5">
                  <Sparkles className="w-4 h-4 text-cyan-600" />
                  <span>真实资料 AI 抽取与知识库绑定</span>
                </span>
                <span className="font-mono text-[11px] text-slate-500">已索引 {kbChunks} 片段</span>
              </div>

              <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-relaxed">
                将真实的实验室/展厅/巡检区介绍文档粘贴或上传到此处，AI 会自动归类各房间用途与设备说明，确认后一键写入场景图与 RAG 索引。
              </p>

              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={sourceName}
                  onChange={(e) => setSourceName(e.target.value)}
                  placeholder="资料源文件名"
                  className="flex-1 h-8 px-2.5 rounded-lg font-mono text-xs bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
                />
                <label className="h-8 px-2.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/80 dark:bg-slate-800 inline-flex items-center gap-1 cursor-pointer hover:border-cyan-400">
                  <Upload className="w-3.5 h-3.5 text-cyan-600" />
                  <span>读文件</span>
                  <input
                    type="file"
                    data-testid="kb-file-input"
                    accept=".md,.txt,.json,.yaml,.yml,.pdf,.docx,.pptx"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (!f) return;
                      setSourceName(f.name.replace(/\.[^.]+$/, ''));
                      const ext = f.name.split('.').pop()?.toLowerCase() || '';
                      if (['pdf', 'docx', 'pptx'].includes(ext)) {
                        setKbBusy(true);
                        consoleApi
                          .extractKbFile(f)
                          .then((res) => {
                            setRawMaterial(res.text);
                            onNotify(`已提取「${res.filename}」(${res.char_count} 字)`, 'success');
                          })
                          .catch((err) => {
                            onNotify(err instanceof Error ? err.message : '文档解析失败', 'error');
                          })
                          .finally(() => setKbBusy(false));
                      } else {
                        f.text().then((txt) => setRawMaterial(txt)).catch(() => {});
                      }
                    }}
                  />
                </label>
              </div>

              <textarea
                rows={6}
                value={rawMaterial}
                onChange={(e) => setRawMaterial(e.target.value)}
                placeholder="在此粘贴真实房间与设备资料（支持 Markdown / 纯文本）..."
                className="w-full p-2.5 rounded-xl text-xs bg-white/85 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 resize-y"
              />

              <button
                type="button"
                disabled={kbBusy || !rawMaterial.trim()}
                onClick={() => void handleAiParse()}
                className="w-full h-9 rounded-xl btn-accent-grad text-xs font-semibold inline-flex items-center justify-center gap-1.5 disabled:opacity-45 cursor-pointer"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>{kbBusy ? 'AI 解析中...' : 'AI 自动识别房间与设备'}</span>
              </button>

              {draft && (
                <div className="p-3 rounded-xl bg-cyan-500/8 border border-cyan-500/30 space-y-2.5">
                  <div className="font-semibold text-cyan-800 dark:text-cyan-200">
                    识别结果预览（可核对微调后写入）：{draft.rooms.length} 区域 · {draft.devices.length} 设备
                  </div>
                  <div className="max-h-56 overflow-y-auto console-scroll space-y-2">
                    {draft.rooms.map((rm, idx) => (
                      <div key={rm.room_id + idx} className="p-2 rounded-lg bg-white/85 dark:bg-slate-900/75 border border-slate-200/70 dark:border-slate-700/60">
                        <div className="font-mono font-bold text-[11px]">{rm.room_id} · {rm.name}</div>
                        <div className="text-[11px] text-slate-600 dark:text-slate-300 line-clamp-2">{rm.summary}</div>
                      </div>
                    ))}
                    {draft.devices.map((dv, idx) => (
                      <div key={dv.poi_id + idx} className="p-2 rounded-lg bg-emerald-500/8 dark:bg-emerald-950/30 border border-emerald-500/30 space-y-1">
                        <div className="flex items-center gap-1.5">
                          <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-emerald-600/15 text-emerald-700 dark:text-emerald-300 shrink-0">
                            {dv.room_id}
                          </span>
                          <input
                            type="text"
                            value={dv.name}
                            onChange={(e) => {
                              const val = e.target.value;
                              setDraft((prev) =>
                                prev
                                  ? {
                                      ...prev,
                                      devices: prev.devices.map((item, i) => (i === idx ? { ...item, name: val } : item)),
                                    }
                                  : prev
                              );
                            }}
                            className="flex-1 px-1.5 py-0.5 rounded bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-[11px] font-semibold"
                          />
                        </div>
                        <textarea
                          rows={2}
                          value={dv.standard}
                          onChange={(e) => {
                            const val = e.target.value;
                            setDraft((prev) =>
                              prev
                                ? {
                                    ...prev,
                                    devices: prev.devices.map((item, i) => (i === idx ? { ...item, standard: val } : item)),
                                  }
                                : prev
                            );
                          }}
                          className="w-full px-1.5 py-1 rounded bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-[10.5px] text-slate-700 dark:text-slate-200"
                        />
                      </div>
                    ))}
                  </div>
                  <button
                    type="button"
                    disabled={kbBusy}
                    onClick={() => void handleApplyKb()}
                    className="w-full h-8 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold cursor-pointer"
                  >
                    确认并写入场景图 + 重建 RAG 索引
                  </button>
                </div>
              )}

              {kbFiles.length > 0 && (
                <div className="pt-2 border-t border-slate-200/70 dark:border-slate-700/70 space-y-1.5">
                  <div className="text-[11px] font-semibold text-slate-600 dark:text-slate-300">
                    已录入资料文档 ({kbFiles.length})
                  </div>
                  {kbFiles.map((f) => (
                    <div
                      key={f.name}
                      className="flex items-center justify-between px-2.5 py-1.5 rounded-lg bg-white/65 dark:bg-slate-800/70 border border-slate-200/70 dark:border-slate-700/70"
                    >
                      <span className="font-mono text-[11px] truncate">{f.name}</span>
                      <button
                        type="button"
                        onClick={() => void handleDeleteKb(f.name)}
                        className="text-slate-400 hover:text-red-500 cursor-pointer"
                        title="删除并重建索引"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </aside>

      {previewObj && (
        <div
          data-testid="discovered-image-modal"
          onClick={() => setPreviewObj(null)}
          className="fixed inset-0 z-50 bg-slate-950/75 backdrop-blur-xs flex items-center justify-center p-4"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-4xl rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 shadow-2xl overflow-hidden flex flex-col"
          >
            <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-3">
              <div className="flex items-center gap-2 min-w-0">
                <Eye className="w-4 h-4 text-violet-600 dark:text-violet-400 shrink-0" />
                <span className="font-bold text-sm text-slate-900 dark:text-slate-100 truncate">
                  {previewObj.label}
                </span>
                {previewObj.color_cn && (
                  <span className="px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-700 dark:text-amber-300 text-xs font-medium">
                    {previewObj.color_cn}
                  </span>
                )}
                <span className="font-mono text-xs text-slate-500 dark:text-slate-400">
                  置信度 {(previewObj.confidence * 100).toFixed(0)}% · 观测 {previewObj.seen_count} 次
                </span>
              </div>
              <button
                type="button"
                data-testid="close-discovered-modal"
                onClick={() => setPreviewObj(null)}
                className="p-1.5 rounded-lg text-slate-500 hover:text-slate-900 dark:hover:text-white hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="relative bg-slate-950 flex items-center justify-center max-h-[72vh] overflow-hidden">
              <div className="relative inline-block max-w-full max-h-[72vh]">
                <img
                  src={
                    previewObj.thumbnail_url
                      ? previewObj.thumbnail_url
                      : `data:image/jpeg;base64,${previewObj.thumbnail_b64}`
                  }
                  alt={previewObj.label}
                  className="block max-w-full max-h-[72vh] object-contain"
                />
                {previewObj.bbox_xyxy && previewObj.bbox_xyxy.length >= 4 && (
                  <svg
                    viewBox={`0 0 ${previewObj.image_width || 640} ${previewObj.image_height || 480}`}
                    preserveAspectRatio="none"
                    className="absolute inset-0 w-full h-full pointer-events-none"
                  >
                    {(() => {
                      const [x1, y1, x2, y2] = previewObj.bbox_xyxy!;
                      const w = Math.max(2, x2 - x1);
                      const h = Math.max(2, y2 - y1);
                      const imgW = previewObj.image_width || 640;
                      const labelText = `${previewObj.color_cn ? previewObj.color_cn + ' ' : ''}${previewObj.label} ${(previewObj.confidence * 100).toFixed(0)}%`;
                      const tagY = y1 > 24 ? y1 - 22 : y1 + 4;
                      const tagW = Math.min(imgW - x1, Math.max(96, labelText.length * 10));
                      return (
                        <g>
                          <rect
                            x={x1}
                            y={y1}
                            width={w}
                            height={h}
                            fill="rgba(34, 211, 238, 0.12)"
                            stroke="#22d3ee"
                            strokeWidth="3"
                            rx="4"
                          />
                          <rect
                            x={x1}
                            y={tagY}
                            width={tagW}
                            height="20"
                            fill="rgba(15, 23, 42, 0.85)"
                            rx="4"
                          />
                          <text
                            x={x1 + 6}
                            y={tagY + 14}
                            fill="#67e8f9"
                            fontSize="12"
                            fontFamily="monospace"
                            fontWeight="bold"
                          >
                            {labelText}
                          </text>
                        </g>
                      );
                    })()}
                  </svg>
                )}
              </div>
            </div>
            <div className="px-4 py-2.5 bg-slate-50 dark:bg-slate-950/60 border-t border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-slate-600 dark:text-slate-300">
              <span>
                估算坐标: ({previewObj.world_x.toFixed(2)}, {previewObj.world_y.toFixed(2)},{' '}
                {(previewObj.world_z ?? 0.85).toFixed(2)}) m
                {typeof previewObj.distance_m === 'number' ? ` · 测距 ${previewObj.distance_m.toFixed(2)} m` : ''}
              </span>
              <span>
                来源相机: {previewObj.camera_id || 'rgb_front'} · ID: {previewObj.id}
              </span>
            </div>
          </div>
        </div>
      )}

      <FloorPlanRegistrationModal
        open={regOpen}
        darkMode={darkMode}
        mapName={slam.activeMapName || ''}
        initialCalibration={curCal}
        onClose={() => setRegOpen(false)}
        onSaved={() => {
          void onRefreshRooms();
          void slam.refreshMaps();
          void slam.refreshMonitor();
        }}
        onNotify={onNotify}
      />
    </div>
  );
}
