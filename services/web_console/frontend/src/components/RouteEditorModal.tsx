import { useEffect, useMemo, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  GripVertical,
  Home,
  Plus,
  Route,
  Save,
  Trash2,
  X,
} from 'lucide-react';
import type { CustomRouteItem, RoomInfo, RoutePreviewResponse, RouteStopSpec } from '../types/console';
import type { SlamLiveData } from '../hooks/useSlamLiveData';
import { consoleApi } from '../services/api';
import { OccupancyGrid2DCanvas } from './OccupancyGrid2DCanvas';
import { DEFAULT_RVIZ_LAYERS } from '../utils/slamPrefs';

interface RouteEditorModalProps {
  open: boolean;
  darkMode: boolean;
  slam: SlamLiveData;
  rooms: RoomInfo[];
  customRoutes: CustomRouteItem[];
  onClose: () => void;
  onRoutesChanged: (routes: CustomRouteItem[], selectId?: string) => void;
  onNotify: (message: string, level?: 'info' | 'warn' | 'error') => void;
}

interface DraftLeg {
  id: string;
  kind: 'room' | 'device';
  room_id: string;
  poi_id: string;
  label: string;
}

function legsFromRoute(rt: CustomRouteItem, rooms: RoomInfo[]): DraftLeg[] {
  const roomMap = new Map(rooms.map((r) => [r.room_id, r]));
  const out: DraftLeg[] = [];
  if (rt.stops && rt.stops.length > 0) {
    rt.stops.forEach((st, idx) => {
      const rm = roomMap.get(st.room_id);
      const pids = st.poi_ids || [];
      const incIntro = st.include_room_intro !== undefined ? st.include_room_intro : pids.length === 0;
      if (incIntro || pids.length === 0) {
        out.push({
          id: `r-${st.room_id}-${idx}`,
          kind: 'room',
          room_id: st.room_id,
          poi_id: '',
          label: `${st.room_id} ${rm?.name || ''}（区域讲解）`.trim(),
        });
      }
      pids.forEach((pid, pIdx) => {
        const dv = rm?.devices.find((d) => d.poi_id === pid);
        out.push({
          id: `d-${pid}-${idx}-${pIdx}`,
          kind: 'device',
          room_id: st.room_id,
          poi_id: pid,
          label: `${st.room_id} · ${dv?.name || pid}`,
        });
      });
    });
    return out;
  }
  return rt.room_ids.map((rid, idx) => {
    const rm = roomMap.get(rid);
    return {
      id: `r-${rid}-${idx}`,
      kind: 'room',
      room_id: rid,
      poi_id: '',
      label: `${rid} ${rm?.name || ''}`.trim(),
    };
  });
}

function legsToRouteStops(legs: DraftLeg[]): RouteStopSpec[] {
  const stops: RouteStopSpec[] = [];
  for (const leg of legs) {
    const last = stops[stops.length - 1];
    if (leg.kind === 'device' && leg.poi_id) {
      if (last && last.room_id === leg.room_id) {
        last.poi_ids = [...(last.poi_ids || []), leg.poi_id];
      } else {
        stops.push({ room_id: leg.room_id, poi_ids: [leg.poi_id], include_room_intro: false });
      }
    } else {
      stops.push({ room_id: leg.room_id, poi_ids: [], include_room_intro: true });
    }
  }
  return stops;
}

export function RouteEditorModal({
  open,
  darkMode,
  slam,
  rooms,
  customRoutes,
  onClose,
  onRoutesChanged,
  onNotify,
}: RouteEditorModalProps) {
  const [editingId, setEditingId] = useState<string>('');
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [legs, setLegs] = useState<DraftLeg[]>([]);
  const [returnStandby, setReturnStandby] = useState(true);
  const [saving, setSaving] = useState(false);
  const [dragIdx, setDragIdx] = useState<number | null>(null);
  const [preview, setPreview] = useState<RoutePreviewResponse | null>(null);

  useEffect(() => {
    if (!open) return;
    if (customRoutes.length > 0 && !editingId) {
      const first = customRoutes[0];
      setEditingId(first.route_id);
      setName(first.name);
      setDescription(first.description || '');
      setLegs(legsFromRoute(first, rooms));
      setReturnStandby(first.return_to_standby !== false);
    } else if (customRoutes.length === 0) {
      setEditingId('');
      setName('');
      setDescription('');
      setLegs([]);
      setReturnStandby(true);
    }
  }, [open, customRoutes, editingId, rooms]);

  const draftStops = useMemo(() => legsToRouteStops(legs), [legs]);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    if (draftStops.length === 0) {
      setPreview(null);
      return;
    }
    consoleApi
      .previewDraftRoutePath({ stops: draftStops, return_to_standby: returnStandby })
      .then((res) => {
        if (!cancelled) setPreview(res);
      })
      .catch(() => {
        if (!cancelled) setPreview(null);
      });
    return () => {
      cancelled = true;
    };
  }, [open, draftStops, returnStandby]);

  if (!open) return null;

  const startNew = () => {
    setEditingId('');
    setName('');
    setDescription('');
    setLegs([]);
    setReturnStandby(true);
  };

  const selectExisting = (rt: CustomRouteItem) => {
    setEditingId(rt.route_id);
    setName(rt.name);
    setDescription(rt.description || '');
    setLegs(legsFromRoute(rt, rooms));
    setReturnStandby(rt.return_to_standby !== false);
  };

  const appendRoomLeg = (rm: RoomInfo) => {
    setLegs((prev) => [
      ...prev,
      {
        id: `r-${rm.room_id}-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`,
        kind: 'room',
        room_id: rm.room_id,
        poi_id: '',
        label: `${rm.room_id} ${rm.name}（区域讲解）`,
      },
    ]);
  };

  const appendDeviceLeg = (rm: RoomInfo, dev: RoomInfo['devices'][number]) => {
    setLegs((prev) => [
      ...prev,
      {
        id: `d-${dev.poi_id}-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`,
        kind: 'device',
        room_id: rm.room_id,
        poi_id: dev.poi_id,
        label: `${rm.room_id} · ${dev.name}`,
      },
    ]);
  };

  const moveLeg = (fromIdx: number, toIdx: number) => {
    setLegs((prev) => {
      if (fromIdx < 0 || fromIdx >= prev.length || toIdx < 0 || toIdx >= prev.length || fromIdx === toIdx) return prev;
      const next = [...prev];
      const [item] = next.splice(fromIdx, 1);
      next.splice(toIdx, 0, item);
      return next;
    });
  };

  const removeAt = (idx: number) => {
    setLegs((prev) => prev.filter((_, i) => i !== idx));
  };

  const handleSave = async () => {
    const cleanName = name.trim();
    if (!cleanName) {
      onNotify('请填写路线名称', 'warn');
      return;
    }
    if (draftStops.length === 0) {
      onNotify('请至少向路线中添加一个房间或设备点位', 'warn');
      return;
    }
    setSaving(true);
    try {
      const res = await consoleApi.saveCustomRoute({
        route_id: editingId,
        name: cleanName,
        description: description.trim(),
        stops: draftStops,
        return_to_standby: returnStandby,
      });
      onNotify(res.message, 'info');
      onRoutesChanged(res.custom_routes, res.route.route_id);
      setEditingId(res.route.route_id);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '保存路线失败', 'error');
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async (routeId: string) => {
    setSaving(true);
    try {
      const res = await consoleApi.deleteCustomRoute(routeId);
      onNotify(res.message, 'info');
      onRoutesChanged(res.custom_routes, '');
      if (editingId === routeId) {
        startNew();
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '删除路线失败', 'error');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="自定义导览路线可视化编排"
      className="fixed inset-0 z-50 flex items-center justify-center p-2.5 sm:p-4 bg-slate-950/65 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="w-full max-w-6xl max-h-[92vh] flex flex-col rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-5 py-3 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Route className="w-4 h-4 text-cyan-600 dark:text-cyan-400" />
            <div>
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                导览路线可视化编排（房间 → 多台设备顺序 + 实时 A* 路径预览）
              </h2>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                支持从地图直接点选房间/设备点位追加、拖拽排序，保存后即可在主控台一键启动自动导览
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭路线管理"
            className="p-1.5 rounded-lg text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto console-scroll p-4 grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* Left: Live 2D Map Route Preview */}
          <div className="lg:col-span-5 flex flex-col gap-2 min-h-[340px]">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-700 dark:text-slate-200">
                实时路径规划预览（点击地图房间/设备即可追加）
              </span>
              {preview && (
                <span className="font-mono text-[11px] text-cyan-700 dark:text-cyan-300">
                  {preview.stops.length} 站 · {preview.total_distance_m.toFixed(1)}m
                </span>
              )}
            </div>
            <div className="flex-1 min-h-[300px] rounded-xl overflow-hidden border border-slate-200 dark:border-slate-800">
              <OccupancyGrid2DCanvas
                darkMode={darkMode}
                gridMeta={slam.gridMeta}
                gridBitmap={slam.gridBitmap}
                robotPose={slam.monitor?.pose ?? null}
                trajectory={[]}
                waypoints={[]}
                pois={slam.poiTargets}
                sceneOverlay={slam.monitor?.scene_overlay ?? null}
                routePreviewPath={preview?.polyline || []}
                tourStops={preview?.stops || []}
                layers={{
                  ...DEFAULT_RVIZ_LAYERS,
                  trail: false,
                  liveScan: false,
                  globalCostmap: false,
                  localCostmap: false,
                  annotations: true,
                }}
                pickTool="pan"
                onClickOverlayTarget={(tgt) => {
                  const rm = rooms.find((r) => r.room_id === tgt.room_id);
                  if (!rm) return;
                  if (tgt.kind === 'device' && tgt.poi_id) {
                    const dv = rm.devices.find((d) => d.poi_id === tgt.poi_id);
                    if (dv) appendDeviceLeg(rm, dv);
                  } else {
                    appendRoomLeg(rm);
                  }
                }}
              />
            </div>

            {/* Saved Routes Compact Selector */}
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-2.5 space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold text-slate-700 dark:text-slate-300">
                  已保存路线 ({customRoutes.length})
                </span>
                <button
                  type="button"
                  onClick={startNew}
                  className="px-2 py-0.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer"
                >
                  <Plus className="w-3 h-3" />
                  <span>新建</span>
                </button>
              </div>
              <div className="max-h-28 overflow-y-auto console-scroll space-y-1">
                {customRoutes.map((rt) => (
                  <div
                    key={rt.route_id}
                    className={`px-2.5 py-1.5 rounded-lg border text-xs flex items-center justify-between gap-2 cursor-pointer ${
                      editingId === rt.route_id
                        ? 'bg-cyan-500/12 border-cyan-500/50 text-cyan-800 dark:text-cyan-200'
                        : 'bg-slate-50 dark:bg-slate-950/50 border-slate-200 dark:border-slate-800'
                    }`}
                    onClick={() => selectExisting(rt)}
                  >
                    <span className="truncate font-medium">
                      {rt.name} <span className="font-mono text-[10px] opacity-70">({rt.room_ids.length} 区域)</span>
                    </span>
                    <button
                      type="button"
                      disabled={saving}
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleDelete(rt.route_id);
                      }}
                      className="text-slate-400 hover:text-rose-500 cursor-pointer shrink-0"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Right: Metadata + Room/Device Picker + Reorderable Stop List */}
          <div className="lg:col-span-7 flex flex-col gap-3 min-h-0">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <div>
                <label className="text-[11px] font-medium text-slate-600 dark:text-slate-300 block mb-1">
                  路线名称
                </label>
                <input
                  type="text"
                  data-testid="route-name-input"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="例如：18F 灵巧手与具身智能深度线"
                  className="w-full px-2.5 py-1.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-xs"
                />
              </div>
              <div>
                <label className="text-[11px] font-medium text-slate-600 dark:text-slate-300 block mb-1">
                  说明备注（可选）
                </label>
                <input
                  type="text"
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  placeholder="例如：涵括同房间多台展品顺序讲解"
                  className="w-full px-2.5 py-1.5 rounded-lg bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-xs"
                />
              </div>
            </div>

            <div className="flex-1 min-h-[260px] grid grid-cols-1 sm:grid-cols-2 gap-3">
              {/* Hierarchical Room -> Devices Picker */}
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-2.5 flex flex-col gap-1.5">
                <div className="text-[11px] font-semibold text-slate-700 dark:text-slate-300">
                  点选房间或具体设备追加 ({rooms.length} 区域)
                </div>
                <div className="flex-1 max-h-64 overflow-y-auto console-scroll space-y-2 pr-0.5">
                  {rooms.map((rm) => (
                    <div key={rm.room_id} className="rounded-lg border border-slate-200/80 dark:border-slate-800 p-1.5 space-y-1 bg-slate-50/70 dark:bg-slate-950/50">
                      <button
                        type="button"
                        onClick={() => appendRoomLeg(rm)}
                        className="w-full text-left px-2 py-1 rounded bg-white dark:bg-slate-900 hover:bg-cyan-500/10 text-xs flex items-center justify-between gap-1 cursor-pointer"
                      >
                        <span className="truncate font-semibold">
                          <span className="font-mono text-cyan-700 dark:text-cyan-300 mr-1">{rm.room_id}</span>
                          {rm.name}
                        </span>
                        <span className="text-[10px] text-cyan-700 dark:text-cyan-300 shrink-0">+ 进门总览</span>
                      </button>
                      {rm.devices.length > 0 && (
                        <div className="pl-2 space-y-1">
                          {rm.devices.map((dv) => (
                            <button
                              key={dv.poi_id}
                              type="button"
                              onClick={() => appendDeviceLeg(rm, dv)}
                              className="w-full text-left px-2 py-1 rounded bg-emerald-500/8 hover:bg-emerald-500/18 text-[11px] flex items-center justify-between gap-1 cursor-pointer"
                            >
                              <span className="truncate text-slate-700 dark:text-slate-200">◆ {dv.name}</span>
                              <Plus className="w-3 h-3 text-emerald-600 shrink-0" />
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>

              {/* Drag-and-Drop Reorderable Sequence */}
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 p-2.5 flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-[11px] font-semibold text-slate-700 dark:text-slate-300">
                  <span>讲解先后顺序（可拖拽排序 · {legs.length} 站）</span>
                  {legs.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setLegs([])}
                      className="text-[10.5px] font-normal text-rose-600 hover:underline cursor-pointer"
                    >
                      清空
                    </button>
                  )}
                </div>
                <div className="flex-1 max-h-64 overflow-y-auto console-scroll space-y-1 pr-0.5">
                  {legs.length === 0 ? (
                    <p className="text-[11px] text-slate-500 py-8 text-center">
                      从左侧列表或 2D 地图点击添加房间/设备节点。
                    </p>
                  ) : (
                    legs.map((leg, idx) => (
                      <div
                        key={leg.id}
                        draggable
                        onDragStart={() => setDragIdx(idx)}
                        onDragOver={(e) => e.preventDefault()}
                        onDrop={() => {
                          if (dragIdx !== null) moveLeg(dragIdx, idx);
                          setDragIdx(null);
                        }}
                        className={`px-2 py-1.5 rounded-lg text-xs border flex items-center justify-between gap-1.5 cursor-grab active:cursor-grabbing ${
                          leg.kind === 'device'
                            ? 'bg-emerald-500/10 border-emerald-500/35'
                            : 'bg-cyan-50/70 dark:bg-cyan-950/30 border-cyan-500/30'
                        }`}
                      >
                        <span className="truncate flex items-center gap-1 min-w-0">
                          <GripVertical className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                          <span className="font-mono text-[10.5px] text-slate-500 shrink-0">{idx + 1}.</span>
                          <span className="truncate">{leg.label}</span>
                        </span>
                        <div className="flex items-center gap-0.5 shrink-0">
                          <button
                            type="button"
                            disabled={idx === 0}
                            onClick={() => moveLeg(idx, idx - 1)}
                            className="p-0.5 rounded hover:bg-white/60 disabled:opacity-30 cursor-pointer"
                            title="上移"
                          >
                            <ArrowUp className="w-3 h-3" />
                          </button>
                          <button
                            type="button"
                            disabled={idx === legs.length - 1}
                            onClick={() => moveLeg(idx, idx + 1)}
                            className="p-0.5 rounded hover:bg-white/60 disabled:opacity-30 cursor-pointer"
                            title="下移"
                          >
                            <ArrowDown className="w-3 h-3" />
                          </button>
                          <button
                            type="button"
                            onClick={() => removeAt(idx)}
                            className="p-0.5 rounded hover:bg-rose-500/15 text-rose-600 cursor-pointer"
                            title="移除"
                          >
                            <X className="w-3 h-3" />
                          </button>
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </div>

            <div className="pt-2 border-t border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2">
              <label className="inline-flex items-center gap-1.5 text-xs text-slate-700 dark:text-slate-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={returnStandby}
                  onChange={(e) => setReturnStandby(e.target.checked)}
                  className="accent-cyan-600"
                />
                <Home className="w-3.5 h-3.5 text-amber-500" />
                <span>全部站讲解完毕后自动返回待机位</span>
              </label>

              <button
                type="button"
                data-testid="save-route-btn"
                disabled={saving}
                onClick={() => void handleSave()}
                className="px-4 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer"
              >
                <Save className="w-3.5 h-3.5" />
                <span>{saving ? '保存中...' : '保存当前导览路线'}</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
