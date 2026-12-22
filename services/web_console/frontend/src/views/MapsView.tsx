/**
 * 03 Map Management View (地图管理) ported from Leonhart999/slam-autonav-console (MapsView.vue, MIT License):
 * - Left catalog of saved maps + one-click save of current mapping snapshot
 * - Center 2D occupancy grid + 3D point cloud side-by-side preview
 * - Full 2D Map Editor modal (MapEditModal: eraser/obstacle/unknown/undo/redo/compare/save new version)
 * - 3D->2D Regrid dialog (resolution, obs_min, obs_max, obstacle inflation -> new immutable map version)
 * - Set active navigation map & delete map.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  FolderKanban,
  Navigation,
  PenTool,
  Plus,
  RefreshCw,
  SlidersHorizontal,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type { SavedMapItem, SlamGridMeta } from '../types/console';
import type { SlamLiveData } from '../hooks/useSlamLiveData';
import { consoleApi } from '../services/api';
import { PointBuffer } from '../utils/pointCloudStream';
import { OccupancyGrid2DCanvas } from '../components/OccupancyGrid2DCanvas';
import { PointCloud3DCanvas } from '../components/PointCloud3DCanvas';
import { MapEditModal } from '../components/MapEditModal';
import { FloorPlanRegistrationModal } from '../components/FloorPlanRegistrationModal';

interface MapsViewProps {
  darkMode: boolean;
  slam: SlamLiveData;
  onJumpToNav: () => void;
  onCalibrationChanged?: () => Promise<void> | void;
  onNotify: (msg: string, level?: 'info' | 'success' | 'warn' | 'error') => void;
}

export function MapsView({ darkMode, slam, onJumpToNav, onCalibrationChanged, onNotify }: MapsViewProps) {
  const [selectedName, setSelectedName] = useState('');
  const [detail, setDetail] = useState<SavedMapItem | null>(null);
  const [mapGridMeta, setMapGridMeta] = useState<SlamGridMeta | null>(null);
  const [mapGridBmp, setMapGridBmp] = useState<ImageBitmap | null>(null);
  const gridBmpRef = useRef<ImageBitmap | null>(null);

  const cloudBufRef = useRef<PointBuffer>(new PointBuffer());
  const emptyScanRef = useRef<PointBuffer>(new PointBuffer());
  const [cloudCount, setCloudCount] = useState(0);
  const [cloudExtent, setCloudExtent] = useState<[number, number, number, number, number, number] | null>(null);
  const [loadingAssets, setLoadingAssets] = useState(false);

  const [editOpen, setEditOpen] = useState(false);
  const [regOpen, setRegOpen] = useState(false);
  const [regridOpen, setRegridOpen] = useState(false);
  const [regridBusy, setRegridBusy] = useState(false);
  const [regridName, setRegridName] = useState('');
  const [regridRes, setRegridRes] = useState(0.12);
  const [regridObsMin, setRegridObsMin] = useState(0.15);
  const [regridObsMax, setRegridObsMax] = useState(2.1);
  const [regridInflate, setRegridInflate] = useState(0.0);

  const [quickSaveName, setQuickSaveName] = useState('');
  const [savingSnapshot, setSavingSnapshot] = useState(false);
  const [importingArchive, setImportingArchive] = useState(false);
  const [humanoidRegrid, setHumanoidRegrid] = useState(true);
  const archiveInputRef = useRef<HTMLInputElement | null>(null);
  const [busyAction, setBusyAction] = useState('');

  // Auto-select active map or first map
  useEffect(() => {
    if (selectedName && slam.savedMaps.some((m) => m.name === selectedName)) return;
    if (slam.activeMapName && slam.savedMaps.some((m) => m.name === slam.activeMapName)) {
      setSelectedName(slam.activeMapName);
    } else if (slam.savedMaps.length > 0) {
      setSelectedName(slam.savedMaps[0].name);
    } else {
      setSelectedName('');
    }
  }, [slam.savedMaps, slam.activeMapName, selectedName]);

  const loadSelectedMap = useCallback(async (name: string) => {
    if (!name) {
      setDetail(null);
      setMapGridMeta(null);
      setMapGridBmp(null);
      cloudBufRef.current.clear();
      setCloudCount(0);
      return;
    }
    setLoadingAssets(true);
    try {
      const d = await consoleApi.getMapDetail(name);
      setDetail(d);
      setRegridName(`${name}_regrid`.slice(0, 44));
      setRegridRes(Number(d.resolution || 0.12));

      const imgRes = await fetch(`/api/maps/${encodeURIComponent(name)}/grid.png?t=${Date.now()}`, {
        cache: 'no-store',
      });
      if (imgRes.ok) {
        const w = Number(imgRes.headers.get('X-Grid-Width') || d.width || 0);
        const h = Number(imgRes.headers.get('X-Grid-Height') || d.height || 0);
        const res = Number(imgRes.headers.get('X-Grid-Resolution') || d.resolution || 0.15);
        const ori = (imgRes.headers.get('X-Grid-Origin') || '0,0,0').split(',').map(Number);
        const bmp = await createImageBitmap(await imgRes.blob());
        const prev = gridBmpRef.current;
        gridBmpRef.current = bmp;
        setMapGridBmp(bmp);
        setMapGridMeta({
          available: true,
          source: `saved:${name}`,
          resolution: res,
          width: w,
          height: h,
          origin: [ori[0] || 0, ori[1] || 0, ori[2] || 0],
        });
        if (prev && prev !== bmp) {
          try {
            prev.close();
          } catch {
            // ignore
          }
        }
      }

      if (d.has_cloud) {
        const frame = await consoleApi.getMapCloudBinary(name);
        cloudBufRef.current.replace(frame.points);
        setCloudExtent(frame.head.extent ?? null);
        setCloudCount(frame.points.length / 3);
      } else {
        cloudBufRef.current.clear();
        setCloudExtent(null);
        setCloudCount(0);
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '加载地图详情失败', 'warn');
    } finally {
      setLoadingAssets(false);
    }
  }, [onNotify]);

  useEffect(() => {
    void loadSelectedMap(selectedName);
  }, [selectedName, loadSelectedMap]);

  useEffect(() => {
    return () => {
      try {
        gridBmpRef.current?.close();
      } catch {
        // ignore
      }
    };
  }, []);

  const handleSaveCurrentSnapshot = async () => {
    const name = quickSaveName.trim() || `map_${new Date().toISOString().slice(5, 16).replace(/[-:T]/g, '')}`;
    setSavingSnapshot(true);
    try {
      const res = await consoleApi.saveMap(name);
      onNotify(res.message || `已保存地图 ${name}`, 'success');
      setQuickSaveName('');
      await slam.refreshMaps();
      setSelectedName(res.map_name || name);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '保存当前建图快照失败', 'error');
    } finally {
      setSavingSnapshot(false);
    }
  };

  const handleImportExternalArchive = async (file: File) => {
    setImportingArchive(true);
    try {
      const res = await consoleApi.importExternalMapArchive(file, {
        humanoid_regrid: humanoidRegrid,
        resolution: 0.1,
      });
      onNotify(res.message || `已导入外部地图 ${res.map_name}`, 'success');
      await slam.refreshMaps();
      setSelectedName(res.map_name || res.name);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '导入外部地图失败', 'error');
    } finally {
      setImportingArchive(false);
      if (archiveInputRef.current) archiveInputRef.current.value = '';
    }
  };

  const handleActivate = async (jumpAfter = false) => {
    if (!selectedName) return;
    setBusyAction('activate');
    try {
      const res = await consoleApi.activateMap(selectedName);
      onNotify(res.message || `已启用地图 ${selectedName}`, 'success');
      await slam.refreshMaps();
      await slam.refreshGridAndCostmaps();
      if (jumpAfter) onJumpToNav();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '加载地图失败', 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleDelete = async () => {
    if (!selectedName) return;
    if (!window.confirm(`确定删除已保存地图「${selectedName}」吗？此操作不可撤销。`)) return;
    setBusyAction('delete');
    try {
      const res = await consoleApi.deleteSavedMap(selectedName);
      onNotify(res.message, 'info');
      setSelectedName('');
      await slam.refreshMaps();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '删除地图失败', 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleDeactivateDefault = async () => {
    setBusyAction('deactivate');
    try {
      const res = await consoleApi.deactivateMap();
      onNotify(res.message, 'info');
      await slam.refreshMaps();
      await slam.refreshGridAndCostmaps();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '取消默认地图失败', 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleRunRegrid = async () => {
    if (!selectedName || !regridName.trim()) return;
    setRegridBusy(true);
    try {
      const res = await consoleApi.regridMap(selectedName, {
        new_name: regridName.trim(),
        res: regridRes,
        obs_min: regridObsMin,
        obs_max: regridObsMax,
        inflate_m: regridInflate,
      });
      onNotify(res.message, 'success');
      setRegridOpen(false);
      await slam.refreshMaps();
      setSelectedName(res.name);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '重新生成 2D 栅格失败', 'error');
    } finally {
      setRegridBusy(false);
    }
  };

  const previewLayers = {
    pointCloud: true,
    liveScan: false,
    grid2d: true,
    globalCostmap: false,
    localCostmap: false,
    globalPath: false,
    localPath: false,
    trail: false,
    axes: true,
    gridHelper: true,
    annotations: false,
    semanticLabels: false,
    tf: false,
  };

  return (
    <div className="h-full min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-3">
      {/* Left: Saved Maps Library */}
      <aside className="lg:col-span-3 glass-panel rounded-2xl p-3 flex flex-col min-h-0 gap-2.5">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-bold text-slate-900 dark:text-slate-100 inline-flex items-center gap-1.5">
            <FolderKanban className="w-4 h-4 text-cyan-600 dark:text-cyan-400" />
            <span>本地地图 ({slam.savedMaps.length})</span>
          </h2>
          <button
            type="button"
            onClick={() => void slam.refreshMaps()}
            className="w-7 h-7 rounded-lg flex items-center justify-center border border-slate-200 dark:border-slate-700 text-slate-500 hover:text-cyan-600 cursor-pointer"
            title="刷新地图列表"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Save current live SLAM snapshot directly */}
        <div className="p-2 rounded-xl bg-cyan-500/8 border border-cyan-500/25 space-y-1.5">
          <div className="text-[11px] font-medium text-cyan-800 dark:text-cyan-200">
            保存当前点云/栅格快照到地图库
          </div>
          <div className="flex gap-1.5">
            <input
              data-testid="maps-quick-save-input"
              type="text"
              value={quickSaveName}
              onChange={(e) => setQuickSaveName(e.target.value)}
              placeholder="如 floor18_v1"
              className="flex-1 min-w-0 h-7 px-2 rounded-lg text-xs font-mono bg-white/90 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
            />
            <button
              type="button"
              data-testid="maps-quick-save-btn"
              disabled={savingSnapshot}
              onClick={() => void handleSaveCurrentSnapshot()}
              className="h-7 px-2.5 rounded-lg btn-accent-grad text-[11px] font-semibold inline-flex items-center gap-1 cursor-pointer shrink-0"
            >
              <Plus className="w-3.5 h-3.5" />
              保存
            </button>
          </div>
        </div>

        {/* Import external .zip/.pcd map archive (e.g. quadruped LiDAR SLAM maps) */}
        <div className="p-2 rounded-xl bg-violet-500/8 border border-violet-500/25 space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-medium text-violet-800 dark:text-violet-200">
              导入外部地图（如机器狗 .zip / .pcd）
            </span>
            <input
              ref={archiveInputRef}
              type="file"
              accept=".zip,.pcd,.npy"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleImportExternalArchive(f);
              }}
            />
            <button
              type="button"
              data-testid="import-external-map-btn"
              disabled={importingArchive}
              onClick={() => archiveInputRef.current?.click()}
              className="h-7 px-2.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-white text-[11px] font-semibold inline-flex items-center gap-1 cursor-pointer shrink-0 disabled:opacity-50"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>{importingArchive ? '导入中...' : '上传导入'}</span>
            </button>
          </div>
          <label className="flex items-center gap-1.5 text-[10.5px] text-slate-600 dark:text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={humanoidRegrid}
              onChange={(e) => setHumanoidRegrid(e.target.checked)}
            />
            <span>无 2D 栅格时按人形身高 (0.15~1.85m) 自动投影</span>
          </label>
        </div>

        {/* Maps List */}
        {(slam.officialMaps.length > 0 || slam.officialDbError) && (
          <details className="text-xs max-h-32 overflow-auto">
            <summary className="cursor-pointer">官方地图库 · 只读 ({slam.officialMaps.length})</summary>
            {slam.officialDbError && <p className="text-amber-600">地图库读取失败</p>}
            {slam.officialMaps.map((m) => <div key={m.map_id} className="py-1 break-all">{m.name} · #{m.map_id} · v{m.map_version}</div>)}
          </details>
        )}
        <div className="flex-1 min-h-0 overflow-y-auto console-scroll space-y-1.5">
          {slam.savedMaps.length === 0 ? (
            <div className="p-4 text-center text-xs text-slate-500 dark:text-slate-400 rounded-xl border border-dashed border-slate-300 dark:border-slate-700">
              当前场景还没有保存的地图。<br />点击上方「保存」即可立刻归档并体验 2D 修图与重投影。
            </div>
          ) : (
            slam.savedMaps.map((m) => {
              const isSel = m.name === selectedName;
              const isActive = m.name === slam.activeMapName;
              return (
                <button
                  key={m.name}
                  type="button"
                  data-testid={`map-card-${m.name}`}
                  onClick={() => setSelectedName(m.name)}
                  className={`w-full text-left p-2.5 rounded-xl border transition cursor-pointer ${
                    isSel
                      ? 'bg-white/95 dark:bg-slate-800/95 border-cyan-500 shadow-xs'
                      : 'bg-white/50 dark:bg-slate-900/45 border-slate-200/80 dark:border-slate-700/70 hover:border-cyan-400/70'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="font-mono text-xs font-bold text-slate-900 dark:text-slate-100 truncate">
                      {m.name}
                    </span>
                    <div className="flex items-center gap-1 shrink-0">
                      {m.floor_plan_calibration?.calibrated && (
                        <span className="px-1.5 py-0.5 rounded-full text-[9.5px] font-semibold bg-cyan-500/15 text-cyan-700 dark:text-cyan-300">
                          已配准18F
                        </span>
                      )}
                      {isActive && (
                        <span className="px-1.5 py-0.5 rounded-full text-[9.5px] font-semibold bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
                          当前使用
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[10.5px] text-slate-500 dark:text-slate-400 font-mono">
                    {m.resolution && <span>{m.resolution}m/格</span>}
                    {typeof m.point_count === 'number' && m.point_count > 0 && (
                      <span>{m.point_count.toLocaleString()}点</span>
                    )}
                    {m.source && <span>· {m.source}</span>}
                  </div>
                </button>
              );
            })
          )}
        </div>
      </aside>

      {/* Right/Center: Selected Map Actions + 2D & 3D Side-by-Side Comparison */}
      <section className="lg:col-span-9 min-h-0 flex flex-col gap-3">
        {/* Action Header Bar */}
        <div className="glass-panel rounded-2xl px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="min-w-0">
            <div className="text-sm font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
              <span className="font-mono">{selectedName || '未选择地图'}</span>
              {detail && (
                <span className="text-[11px] font-mono font-normal text-slate-500 dark:text-slate-400">
                  {detail.size_m ? `${detail.size_m[0]} × ${detail.size_m[1]} m` : ''}
                  {detail.resolution ? ` · ${detail.resolution} m/格` : ''}
                  {detail.file_size_kb ? ` · ${detail.file_size_kb} KB` : ''}
                </span>
              )}
            </div>
            {detail?.edits && detail.edits.length > 0 && (
              <div className="text-[10.5px] text-cyan-700 dark:text-cyan-300 mt-0.5">
                已包含 {detail.edits.length} 次手动修图记录（最近源图：{detail.parent || '—'}）
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              data-testid="open-map-editor-btn"
              disabled={!selectedName || loadingAssets}
              onClick={() => setEditOpen(true)}
              className="h-8 px-3 rounded-xl btn-accent-grad text-xs font-semibold inline-flex items-center gap-1.5 disabled:opacity-40 cursor-pointer"
            >
              <PenTool className="w-3.5 h-3.5" />
              <span>编辑 2D 地图 (修图)</span>
            </button>

            <button
              type="button"
              data-testid="open-regrid-btn"
              disabled={!selectedName || !detail?.has_cloud || loadingAssets}
              onClick={() => setRegridOpen(true)}
              title={detail?.has_cloud ? '重新调整高度切片与分辨率生成新的 2D 栅格' : '该地图无 3D 点云'}
              className="h-8 px-3 rounded-xl bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-200 hover:border-cyan-400 disabled:opacity-40 inline-flex items-center gap-1.5 cursor-pointer"
            >
              <SlidersHorizontal className="w-3.5 h-3.5 text-cyan-600" />
              <span>3D 重新生成 2D</span>
            </button>

            <button
              type="button"
              data-testid="open-floorplan-reg-btn"
              disabled={!selectedName || !mapGridMeta || loadingAssets}
              onClick={() => setRegOpen(true)}
              title="将该建图 2D 栅格与 18F 建筑标准布局图做 1:1 等比配准"
              className="h-8 px-3 rounded-xl bg-white/80 dark:bg-slate-800 border border-cyan-500/40 text-xs font-medium text-cyan-800 dark:text-cyan-200 hover:border-cyan-400 disabled:opacity-40 inline-flex items-center gap-1.5 cursor-pointer"
            >
              <SlidersHorizontal className="w-3.5 h-3.5 text-cyan-500" />
              <span>18F 布局图匹配</span>
            </button>

            <button
              type="button"
              data-testid="activate-default-map-btn"
              disabled={!selectedName || busyAction === 'activate'}
              onClick={() => void handleActivate(true)}
              title="加载此地图并设为开机默认地图（启动时自动触发 360° 重定位）"
              className="h-8 px-3 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold disabled:opacity-40 inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Navigation className="w-3.5 h-3.5" />
              <span>加载并设为默认</span>
            </button>

            {slam.activeMapName && (
              <button
                type="button"
                data-testid="deactivate-default-map-btn"
                disabled={busyAction === 'deactivate'}
                onClick={() => void handleDeactivateDefault()}
                title="取消开机默认地图并卸载当前预加载地图"
                className="h-8 px-2.5 rounded-xl bg-amber-500/12 border border-amber-400/50 text-amber-800 dark:text-amber-300 text-xs font-medium disabled:opacity-40 inline-flex items-center gap-1 cursor-pointer"
              >
                <span>取消默认 ({slam.activeMapName})</span>
              </button>
            )}

            <button
              type="button"
              disabled={!selectedName || busyAction === 'delete'}
              onClick={() => void handleDelete()}
              className="h-8 px-2.5 rounded-xl bg-red-500/12 border border-red-400/50 text-red-700 dark:text-red-300 text-xs font-medium disabled:opacity-40 inline-flex items-center gap-1 cursor-pointer"
              title="删除此版本地图"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* 2D + 3D Side-by-Side Comparison */}
        <div className="flex-1 min-h-[360px] grid grid-cols-1 xl:grid-cols-2 gap-3">
          <div className="glass-panel rounded-2xl overflow-hidden flex flex-col min-h-0">
            <div className="px-3 py-2 border-b border-slate-200/70 dark:border-slate-700/70 flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-800 dark:text-slate-100">2D 占用栅格预览</span>
              <span className="font-mono text-[10.5px] text-slate-500">
                {mapGridMeta ? `${mapGridMeta.width}×${mapGridMeta.height}` : '等待选择地图'}
              </span>
            </div>
            <div className="flex-1 min-h-0 relative">
              {mapGridBmp ? (
                <OccupancyGrid2DCanvas
                  darkMode={darkMode}
                  gridMeta={mapGridMeta}
                  gridBitmap={mapGridBmp}
                  robotPose={null}
                  trajectory={[]}
                  waypoints={[]}
                  pois={[]}
                  mapCalibration={detail?.floor_plan_calibration ?? null}
                  layers={{ ...previewLayers, floorPlan18F: Boolean(detail?.floor_plan_calibration?.calibrated) }}
                  pickTool="pan"
                />
              ) : (
                <div className="h-full flex items-center justify-center text-xs text-slate-400">
                  {loadingAssets ? '加载 2D 栅格中...' : '请选择或保存一张地图'}
                </div>
              )}
            </div>
          </div>

          <div className="glass-panel rounded-2xl overflow-hidden flex flex-col min-h-0">
            <div className="px-3 py-2 border-b border-slate-200/70 dark:border-slate-700/70 flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-800 dark:text-slate-100">3D 点云模型对照</span>
              <span className="font-mono text-[10.5px] text-slate-500">
                {detail?.has_cloud ? `${(detail.point_count || cloudCount).toLocaleString()} 点` : '无 3D 点云'}
              </span>
            </div>
            <div className="flex-1 min-h-0 relative">
              <PointCloud3DCanvas
                darkMode={darkMode}
                mapBuffer={cloudBufRef.current}
                scanBuffer={emptyScanRef.current}
                trajectory={[]}
                robotPose={null}
                waypoints={[]}
                pois={[]}
                gridMeta={mapGridMeta}
                gridBitmap={mapGridBmp}
                extent={cloudExtent}
                voxelSize={0.08}
                viewMode="free"
                pickTool="rotate"
                layers={previewLayers}
                showMapCloud
                showLiveScan={false}
                showGridOverlay
                showTrajectory={false}
              />
            </div>
          </div>
        </div>
      </section>

      {/* 2D Map Editor Modal */}
      <MapEditModal
        open={editOpen}
        mapName={selectedName}
        darkMode={darkMode}
        onClose={() => setEditOpen(false)}
        onSaved={(newName, message) => {
          setEditOpen(false);
          onNotify(message, 'success');
          void slam.refreshMaps().then(() => setSelectedName(newName));
        }}
      />

      {/* 18F Architectural Floor Plan Registration Modal */}
      <FloorPlanRegistrationModal
        open={regOpen}
        darkMode={darkMode}
        mapName={selectedName}
        initialCalibration={detail?.floor_plan_calibration ?? null}
        onClose={() => setRegOpen(false)}
        onSaved={() => {
          void loadSelectedMap(selectedName);
          void slam.refreshMaps();
          void slam.refreshMonitor();
          if (onCalibrationChanged) void onCalibrationChanged();
        }}
        onNotify={onNotify}
      />

      {/* 3D->2D Regrid Parameter Dialog */}
      {regridOpen && (
        <div
          data-testid="map-regrid-modal"
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/55 backdrop-blur-xs p-4"
        >
          <div className="glass-panel rounded-2xl w-full max-w-md bg-white/95 dark:bg-slate-900/95 p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-900 dark:text-slate-100">
                3D 点云重新投影生成 2D 栅格
              </h3>
              <button
                type="button"
                onClick={() => setRegridOpen(false)}
                className="w-7 h-7 rounded-lg flex items-center justify-center text-slate-500 hover:bg-slate-200/70 dark:hover:bg-slate-800 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="space-y-3 text-xs">
              <label className="block space-y-1">
                <span className="font-medium text-slate-700 dark:text-slate-300">新版本地图名称</span>
                <input
                  type="text"
                  value={regridName}
                  onChange={(e) => setRegridName(e.target.value)}
                  className="w-full h-8 px-2.5 rounded-lg font-mono bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-700"
                />
              </label>
              <div className="grid grid-cols-2 gap-3">
                <label className="block space-y-1">
                  <span className="text-slate-600 dark:text-slate-300">栅格分辨率 (m/格)</span>
                  <input
                    type="number"
                    step={0.01}
                    min={0.05}
                    max={0.5}
                    value={regridRes}
                    onChange={(e) => setRegridRes(Number(e.target.value))}
                    className="w-full h-8 px-2 rounded-lg font-mono bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-700"
                  />
                </label>
                <label className="block space-y-1">
                  <span className="text-slate-600 dark:text-slate-300">障碍膨胀半径 (m)</span>
                  <input
                    type="number"
                    step={0.05}
                    min={0}
                    max={0.5}
                    value={regridInflate}
                    onChange={(e) => setRegridInflate(Number(e.target.value))}
                    className="w-full h-8 px-2 rounded-lg font-mono bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-700"
                  />
                </label>
                <label className="block space-y-1">
                  <span className="text-slate-600 dark:text-slate-300">障碍最低高度 (m)</span>
                  <input
                    type="number"
                    step={0.05}
                    min={0.05}
                    max={1.5}
                    value={regridObsMin}
                    onChange={(e) => setRegridObsMin(Number(e.target.value))}
                    className="w-full h-8 px-2 rounded-lg font-mono bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-700"
                  />
                </label>
                <label className="block space-y-1">
                  <span className="text-slate-600 dark:text-slate-300">障碍最高高度 (m)</span>
                  <input
                    type="number"
                    step={0.1}
                    min={0.5}
                    max={3.5}
                    value={regridObsMax}
                    onChange={(e) => setRegridObsMax(Number(e.target.value))}
                    className="w-full h-8 px-2 rounded-lg font-mono bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-700"
                  />
                </label>
              </div>
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setRegridOpen(false)}
                className="h-8 px-3 rounded-lg border border-slate-300 dark:border-slate-700 text-xs cursor-pointer"
              >
                取消
              </button>
              <button
                type="button"
                disabled={regridBusy || !regridName.trim()}
                onClick={() => void handleRunRegrid()}
                className="h-8 px-4 rounded-lg btn-accent-grad text-xs font-semibold inline-flex items-center gap-1.5 disabled:opacity-45 cursor-pointer"
              >
                <CheckCircle2 className="w-3.5 h-3.5" />
                <span>{regridBusy ? '生成中...' : '生成新版本'}</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
