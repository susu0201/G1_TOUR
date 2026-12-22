import { useEffect, useRef, useState } from 'react';
import {
  Check,
  Compass,
  Home,
  Lock,
  MapPin,
  Package,
  Pencil,
  Shapes,
  Trash2,
  Undo2,
} from 'lucide-react';
import type { FootprintBounds, RobotPose, RoomInfo, SlamToolMode } from '../types/console';
import { consoleApi } from '../services/api';

interface SceneAnnotationPanelProps {
  initialCandidate?: {name: string; room: string} | null;
  mapReady?: boolean;
  activeMapName?: string;
  rooms: RoomInfo[];
  robotPose: RobotPose | null;
  standbyPoint?: RobotPose | null;
  welcomePoint?: RobotPose | null;
  toolMode: SlamToolMode;
  draftPolygon: Array<[number, number]>;
  pickedPoiPose: RobotPose | null;
  footprint: FootprintBounds | null;
  footprintPolygon?: Array<[number, number]>;
  tolerance: number;
  onSetPoiDraft: (
    bounds: FootprintBounds | null,
    pose: RobotPose | null,
    tolerance: number,
    poly?: Array<[number, number]>
  ) => void;
  onSelectToolMode: (tool: SlamToolMode) => void;
  onClearPolygon: () => void;
  onUndoPolygonPoint: () => void;
  onClearFootprintPolygon?: () => void;
  onUndoFootprintPolygonPoint?: () => void;
  onGoToMapping?: () => void;
  onRefreshRooms: () => Promise<void>;
  onNotify: (msg: string, level?: 'info' | 'warn' | 'error') => void;
}

function pointToSegmentDistance(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax;
  const dy = by - ay;
  const denom = dx * dx + dy * dy;
  if (denom <= 1e-12) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / denom));
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

function pointToPolygonDistance(px: number, py: number, poly: Array<[number, number]>): number {
  if (poly.length < 3) return Infinity;
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if ((yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / ((yj - yi) || 1e-12) + xi) {
      inside = !inside;
    }
  }
  if (inside) return 0;
  let best = Infinity;
  for (let i = 0; i < poly.length; i++) {
    const [ax, ay] = poly[i];
    const [bx, by] = poly[(i + 1) % poly.length];
    const d = pointToSegmentDistance(px, py, ax, ay, bx, by);
    if (d < best) best = d;
  }
  return best;
}

export function SceneAnnotationPanel({
  initialCandidate,
  mapReady = false,
  activeMapName = '',
  rooms,
  robotPose,
  standbyPoint,
  welcomePoint,
  toolMode,
  draftPolygon,
  pickedPoiPose,
  footprint,
  footprintPolygon = [],
  tolerance,
  onSetPoiDraft,
  onSelectToolMode,
  onClearPolygon,
  onUndoPolygonPoint,
  onClearFootprintPolygon,
  onUndoFootprintPolygonPoint,
  onGoToMapping,
  onRefreshRooms,
  onNotify,
}: SceneAnnotationPanelProps) {
  const [forceUnlockAnnotate, setForceUnlockAnnotate] = useState(false);
  const [savingAnchor, setSavingAnchor] = useState(false);

  // Room segmentation form
  const [roomId, setRoomId] = useState('');
  const [roomName, setRoomName] = useState('');
  const [roomSummary, setRoomSummary] = useState('');
  const [savingRoom, setSavingRoom] = useState(false);

  // Item POI form (supports adding multiple devices per room or editing an existing device POI)
  const [poiRoomId, setPoiRoomId] = useState(initialCandidate?.room || rooms[0]?.room_id || '');
  const [poiId, setPoiId] = useState('');
  const [poiName, setPoiName] = useState(initialCandidate?.name || '');
  const [aliases, setAliases] = useState('');
  const [visualDesc, setVisualDesc] = useState('');
  const [refImages, setRefImages] = useState<string[]>([]);
  const [photoBusy, setPhotoBusy] = useState(false);
  const [movable, setMovable] = useState(false);
  const [material, setMaterial] = useState('');
  const [confirmed, setConfirmed] = useState(false);
  const resetDetails = () => {
    setMaterial('');
    setConfirmed(false);
    setAliases('');
    setVisualDesc('');
    setRefImages([]);
    setMovable(false);
  };
  const poiPose = pickedPoiPose;
  const calibrated = !!footprint && !!poiPose;
  const clearPoiDraft = () => onSetPoiDraft(null, null, 0.45, []);
  const [poiStandoff, setPoiStandoff] = useState(1.1);
  const [poiGesture, setPoiGesture] = useState('present_right_open');
  const [poiExpression, setPoiExpression] = useState('smile_welcome');
  const [savingPoi, setSavingPoi] = useState(false);
  const [clearingPlaceholders, setClearingPlaceholders] = useState(false);
  const preferredRoomIdRef = useRef<string | null>(null);

  useEffect(() => {
    const pref = preferredRoomIdRef.current;
    if (pref && rooms.some((r) => r.room_id === pref)) {
      preferredRoomIdRef.current = null;
      setPoiRoomId(pref);
      return;
    }
    if (rooms.length > 0 && !rooms.some((r) => r.room_id === poiRoomId)) {
      setPoiRoomId(rooms[0].room_id);
    }
  }, [rooms, poiRoomId]);

  const handleSetLiveAnchor = async (targetId: 'standby_point' | 'welcome_point') => {
    setSavingAnchor(true);
    try {
      const res = await consoleApi.setSceneAnchor({ target_id: targetId, use_live: true });
      onNotify(res.message, 'info');
      await onRefreshRooms();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '设置位姿点失败', 'error');
    } finally {
      setSavingAnchor(false);
    }
  };

  const handleSaveRoom = async () => {
    const rid = roomId.trim();
    const rname = roomName.trim();
    if (!rid || !rname) {
      onNotify('请填写房间编号与名称', 'warn');
      return;
    }
    if (draftPolygon.length < 3) {
      onNotify('请在 2D 地图上点击至少 3 个顶点勾画房间多边形', 'warn');
      return;
    }
    const cx = draftPolygon.reduce((s, p) => s + p[0], 0) / draftPolygon.length;
    const cy = draftPolygon.reduce((s, p) => s + p[1], 0) / draftPolygon.length;
    setSavingRoom(true);
    try {
      const res = await consoleApi.upsertSceneRoom({
        room_id: rid,
        name: rname,
        summary: roomSummary.trim(),
        polygon: draftPolygon,
        door_waypoint: { x: Number(cx.toFixed(3)), y: Number(cy.toFixed(3)), yaw: 0 },
        entry_anchor: { x: Number(cx.toFixed(3)), y: Number(cy.toFixed(3)), yaw: 0 },
      });
      onNotify(res.message, 'info');
      preferredRoomIdRef.current = rid;
      setPoiRoomId(rid);
      setRoomId('');
      setRoomName('');
      setRoomSummary('');
      onClearPolygon();
      onSelectToolMode('rotate');
      await onRefreshRooms();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '保存房间标注失败', 'error');
    } finally {
      setSavingRoom(false);
    }
  };

  const placeholderRooms = rooms.filter(
    (rm) =>
      rm.name.includes('待录入') ||
      (!(rm.polygon && rm.polygon.length >= 3) && !allPois.some((d) => d.room.room_id === rm.room_id))
  );

  const handleClearPlaceholders = async () => {
    if (placeholderRooms.length === 0 || clearingPlaceholders) return;
    setClearingPlaceholders(true);
    try {
      for (const rm of placeholderRooms) {
        await consoleApi.deleteSceneRoom(rm.room_id);
      }
      onNotify(`已清空 ${placeholderRooms.length} 个占位/未标定房间`, 'info');
      await onRefreshRooms();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '清空占位房间失败', 'error');
    } finally {
      setClearingPlaceholders(false);
    }
  };

  const handleDeleteRoom = async (rid: string) => {
    try {
      const res = await consoleApi.deleteSceneRoom(rid);
      onNotify(res.message, 'info');
      await onRefreshRooms();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '删除房间失败', 'error');
    }
  };

  const handleSavePoi = async () => {
    const pid = poiId.trim() || `poi_${poiRoomId}_${Date.now().toString(36)}`;
    const pname = poiName.trim();
    if (!poiRoomId || !pname) {
      onNotify('请选择所属房间并填写物品/展位名称', 'warn');
      return;
    }
    if (!footprint || !poiPose) {
      onNotify('请先框选设备占地（矩形或自由多边形），再拖拽标定讲解站位。', 'warn');
      return;
    }
    const [x0, y0, x1, y1] = footprint;
    const distToFootprint =
      footprintPolygon.length >= 3
        ? pointToPolygonDistance(poiPose.x, poiPose.y, footprintPolygon)
        : Math.hypot(Math.max(x0 - poiPose.x, 0, poiPose.x - x1), Math.max(y0 - poiPose.y, 0, poiPose.y - y1));
    if (distToFootprint <= tolerance) {
      onNotify('站立位的到点容差圈不得与设备占地重叠。', 'warn');
      return;
    }
    if (material.trim() && !confirmed) {
      onNotify('请确认设备资料预览', 'warn');
      return;
    }
    setSavingPoi(true);
    try {
      const res = await consoleApi.upsertScenePoi({
        poi_id: pid,
        name: pname,
        room_id: poiRoomId,
        pose: poiPose,
        footprint_bounds: footprint,
        footprint_polygon: footprintPolygon.length >= 3 ? footprintPolygon : [],
        arrival_tolerance_m: tolerance,
        standoff_distance_m: poiStandoff,
        gesture_cue: poiGesture,
        expression_cue: poiExpression,
        movable,
        aliases: aliases.split(/[,，、]/).map(a => a.trim()).filter(Boolean),
        visual_desc: visualDesc.trim(),
      });
      if (!res.success) throw new Error(res.message);
      if (material.trim()) {
        setPoiId(pid);
        try {
          const binding = await consoleApi.applyKbBinding({
            source_name: `device_${pid}`,
            bindings: { rooms: [], general_notes: '', devices: [{
              poi_id: pid, room_id: poiRoomId, name: pname, brief: '', standard: material.trim(), expert: '',
            }] },
          });
          if (!binding.success || binding.devices_updated !== 1) throw new Error(binding.message);
        } catch (error) {
          throw new Error(`站位已保存，资料未确认入库：${error instanceof Error ? error.message : '请重试'}`);
        }
      }
      resetDetails();
      onNotify(res.message, 'info');
      setPoiId('');
      setPoiName('');
      setPoiStandoff(1.1);
      clearPoiDraft();
      onSelectToolMode('rotate');
      await onRefreshRooms();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '保存物品标注失败', 'error');
    } finally {
      setSavingPoi(false);
    }
  };

  const handleEditExistingPoi = (rid: string, dev: RoomInfo['devices'][number]) => {
    setPoiId(dev.poi_id);
    setPoiRoomId(rid);
    setPoiName(dev.name);
    setAliases((dev.aliases ?? []).join('，'));
    setVisualDesc(dev.visual_desc ?? '');
    setRefImages(dev.reference_images ?? []);
    setMovable(dev.movable);
    setMaterial('');
    setConfirmed(false);
    onSetPoiDraft(
      dev.footprint_bounds?.length === 4 ? dev.footprint_bounds : null,
      dev.pose ? { x: dev.pose.x, y: dev.pose.y, yaw: dev.pose.yaw || 0 } : null,
      dev.arrival_tolerance_m ?? 0.45,
      dev.footprint_polygon && dev.footprint_polygon.length >= 3 ? dev.footprint_polygon : []
    );
    setPoiStandoff(typeof dev.standoff_distance_m === 'number' ? dev.standoff_distance_m : 1.1);
    setPoiGesture(dev.gesture_cue || 'present_right_open');
    setPoiExpression(dev.expression_cue || 'smile_welcome');
    onNotify(`正在编辑设备「${dev.name}」，可重新框选设备占地或拖拽讲解站位`, 'info');
  };

  const handleDeletePoi = async (pid: string) => {
    try {
      const res = await consoleApi.deleteScenePoi(pid);
      onNotify(res.message, 'info');
      await onRefreshRooms();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '删除物品标注失败', 'error');
    }
  };

  const allPois = rooms.flatMap((r) => r.devices.map((d) => ({ room: r, device: d })));
  const annotationUnlocked = mapReady || forceUnlockAnnotate;

  if (!annotationUnlocked) {
    return (
      <section className="glass-panel rounded-2xl p-4 space-y-3 border border-amber-500/35 bg-amber-500/5">
        <div className="flex items-start gap-2.5">
          <Lock className="w-4 h-4 text-amber-600 dark:text-amber-400 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h3 className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              房间分割、物品与待机位标注需在建图后进行
            </h3>
            <p className="text-[11px] text-slate-600 dark:text-slate-300 leading-relaxed">
              当前场景尚未加载已保存地图或正式 SLAM 地图。建议先完成 <strong>建图并保存地图</strong>（或加载已有地图 / 回放已录数据包保存地图），再在真实 2D 栅格图上标注房间边界、展品 POI 与待机位，避免坐标系偏移。
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {onGoToMapping && (
            <button
              type="button"
              onClick={onGoToMapping}
              className="flex-1 py-1.5 px-3 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <Compass className="w-3.5 h-3.5" />
              <span>前往「建图与重定位」</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setForceUnlockAnnotate(true)}
            className="py-1.5 px-2.5 rounded-xl border border-slate-300 dark:border-slate-700 text-[11px] text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
          >
            仍以当前扫描试标
          </button>
        </div>
      </section>
    );
  }

  return (
    <div className="space-y-3">
      {activeMapName && (
        <div className="px-3 py-1.5 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-[11px] text-emerald-700 dark:text-emerald-300 font-mono">
          已基于地图「{activeMapName}」解锁空间标注
        </div>
      )}
      {/* 1. Standby & Welcome Anchors */}
      <section className="glass-panel rounded-2xl p-3 space-y-2">
        <div className="flex items-center gap-1.5">
          <Home className="w-3.5 h-3.5 text-amber-500" />
          <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
            待机位与迎宾点设置
          </span>
        </div>
        <div className="grid grid-cols-2 gap-1.5 text-[10.5px] font-mono text-slate-600 dark:text-slate-300 bg-slate-50 dark:bg-slate-950/60 p-2 rounded-lg border border-slate-200/70 dark:border-slate-800">
          <div>
            待机位: {standbyPoint ? `(${standbyPoint.x.toFixed(2)}, ${standbyPoint.y.toFixed(2)}, ${((standbyPoint.yaw * 180) / Math.PI).toFixed(0)}°)` : '未设'}
          </div>
          <div>
            迎宾点: {welcomePoint ? `(${welcomePoint.x.toFixed(2)}, ${welcomePoint.y.toFixed(2)}, ${((welcomePoint.yaw * 180) / Math.PI).toFixed(0)}°)` : '未设'}
          </div>
        </div>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            disabled={savingAnchor}
            onClick={() => void handleSetLiveAnchor('standby_point')}
            className="py-1.5 px-2 rounded-lg bg-amber-500/15 border border-amber-500/40 text-amber-800 dark:text-amber-200 text-[11px] font-medium cursor-pointer"
          >
            当前位姿设待机位
          </button>
          <button
            type="button"
            onClick={() =>
              onSelectToolMode(toolMode === 'pick_standby' ? 'rotate' : 'pick_standby')
            }
            className={`py-1.5 px-2 rounded-lg border text-[11px] font-medium inline-flex items-center justify-center gap-1 cursor-pointer ${
              toolMode === 'pick_standby'
                ? 'bg-amber-500 text-slate-950 border-amber-500 font-semibold'
                : 'bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200'
            }`}
          >
            <MapPin className="w-3 h-3" />
            <span>{toolMode === 'pick_standby' ? '地图点选中…' : '点图设待机位'}</span>
          </button>
          <button
            type="button"
            disabled={savingAnchor}
            onClick={() => void handleSetLiveAnchor('welcome_point')}
            className="py-1.5 px-2 rounded-lg bg-cyan-500/12 border border-cyan-500/35 text-cyan-800 dark:text-cyan-200 text-[11px] font-medium cursor-pointer"
          >
            当前位姿设迎宾点
          </button>
          <button
            type="button"
            onClick={() =>
              onSelectToolMode(toolMode === 'pick_welcome' ? 'rotate' : 'pick_welcome')
            }
            className={`py-1.5 px-2 rounded-lg border text-[11px] font-medium inline-flex items-center justify-center gap-1 cursor-pointer ${
              toolMode === 'pick_welcome'
                ? 'bg-cyan-600 text-white border-cyan-600 font-semibold'
                : 'bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200'
            }`}
          >
            <MapPin className="w-3 h-3" />
            <span>{toolMode === 'pick_welcome' ? '地图点选中…' : '点图设迎宾点'}</span>
          </button>
        </div>
      </section>

      {/* 2. Room Polygon Segmentation */}
      <section className="glass-panel rounded-2xl p-3 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Shapes className="w-3.5 h-3.5 text-cyan-600 dark:text-cyan-400" />
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              房间/区域分割标注 ({rooms.length})
            </span>
          </div>
          <button
            type="button"
            onClick={() => onSelectToolMode(toolMode === 'draw_room' ? 'rotate' : 'draw_room')}
            className={`px-2 py-0.5 rounded-lg text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer ${
              toolMode === 'draw_room'
                ? 'bg-cyan-600 text-white font-semibold'
                : 'bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-200'
            }`}
          >
            <Pencil className="w-3 h-3" />
            <span>{toolMode === 'draw_room' ? `勾画中(${draftPolygon.length}点)` : '点图勾画多边形'}</span>
          </button>
        </div>

        {draftPolygon.length > 0 && (
          <div className="flex items-center justify-between text-[11px] bg-cyan-500/10 border border-cyan-500/30 px-2.5 py-1.5 rounded-lg">
            <span className="font-mono text-cyan-800 dark:text-cyan-200">
              已采 {draftPolygon.length} 个边界顶点
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={onUndoPolygonPoint}
                className="px-1.5 py-0.5 rounded bg-white/80 dark:bg-slate-900 text-slate-700 dark:text-slate-200 inline-flex items-center gap-0.5 cursor-pointer"
              >
                <Undo2 className="w-3 h-3" /> 撤销
              </button>
              <button
                type="button"
                onClick={onClearPolygon}
                className="px-1.5 py-0.5 rounded bg-rose-500/15 text-rose-600 cursor-pointer"
              >
                重画
              </button>
            </div>
          </div>
        )}

        <div className="grid grid-cols-2 gap-1.5 text-xs">
          <input
            type="text"
            value={roomId}
            onChange={(e) => setRoomId(e.target.value)}
            placeholder="房间编号 (如 A01)"
            className="px-2 py-1.5 rounded-lg bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700 font-mono"
          />
          <input
            type="text"
            value={roomName}
            onChange={(e) => setRoomName(e.target.value)}
            placeholder="区域名称"
            className="px-2 py-1.5 rounded-lg bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700"
          />
        </div>
        <div className="flex items-center gap-1.5 text-xs">
          <input
            type="text"
            value={roomSummary}
            onChange={(e) => setRoomSummary(e.target.value)}
            placeholder="讲解简介（可选）"
            className="flex-1 px-2 py-1.5 rounded-lg bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700"
          />
          <button
            type="button"
            disabled={savingRoom || draftPolygon.length < 3}
            onClick={() => void handleSaveRoom()}
            className="px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-45 text-white font-semibold inline-flex items-center gap-1 cursor-pointer"
          >
            <Check className="w-3.5 h-3.5" />
            <span>保存区域</span>
          </button>
        </div>

        {rooms.length > 0 && (
          <div className="space-y-1">
            {placeholderRooms.length > 0 && (
              <div className="flex justify-end">
                <button
                  type="button"
                  data-testid="clear-placeholder-rooms-btn"
                  disabled={clearingPlaceholders}
                  onClick={() => void handleClearPlaceholders()}
                  className="text-[10.5px] px-2 py-0.5 rounded-lg bg-rose-500/12 text-rose-600 dark:text-rose-400 hover:bg-rose-500/20 disabled:opacity-50 cursor-pointer"
                >
                  {clearingPlaceholders ? '清空中...' : `清空占位房间 (${placeholderRooms.length})`}
                </button>
              </div>
            )}
            <div className="max-h-24 overflow-y-auto console-scroll space-y-1">
            {rooms.map((rm) => (
              <div
                key={rm.room_id}
                className="px-2 py-1 rounded-lg bg-slate-50 dark:bg-slate-950/60 border border-slate-200/70 dark:border-slate-800 text-[11px] flex items-center justify-between gap-2"
              >
                <span className="truncate">
                  <span className="font-mono font-semibold mr-1">{rm.room_id}</span>
                  {rm.name}
                  {rm.polygon && rm.polygon.length >= 3 ? ` (${rm.polygon.length}边)` : ''}
                </span>
                <button
                  type="button"
                  onClick={() => void handleDeleteRoom(rm.room_id)}
                  className="text-slate-400 hover:text-rose-500 cursor-pointer shrink-0"
                  title="删除区域"
                >
                  <Trash2 className="w-3 h-3" />
                </button>
              </div>
            ))}
            </div>
          </div>
        )}
      </section>

      {/* 3. Item / Exhibit POI Annotation */}
      <section className="glass-panel rounded-2xl p-3 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Package className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              物品 / 展位点标注 ({allPois.length})
            </span>
          </div>
        </div>
        <div className="flex flex-wrap gap-1.5 text-[11px]">
          <button type="button" data-testid="poi-draw-footprint"
            aria-pressed={toolMode === 'draw_device'}
            onClick={() => onSelectToolMode(toolMode === 'draw_device' ? 'pan' : 'draw_device')}
            className="px-2 py-1 rounded bg-amber-100 dark:bg-amber-900/60 cursor-pointer">
            ① {toolMode === 'draw_device' ? '拖拽矩形中…' : footprint && footprintPolygon.length < 3 ? '重画矩形占地' : '矩形框选占地'}
          </button>
          <button type="button" data-testid="poi-draw-footprint-poly"
            aria-pressed={toolMode === 'draw_device_poly'}
            onClick={() => onSelectToolMode(toolMode === 'draw_device_poly' ? 'pan' : 'draw_device_poly')}
            className={`px-2 py-1 rounded cursor-pointer ${
              toolMode === 'draw_device_poly'
                ? 'bg-amber-500 text-slate-950 font-semibold'
                : 'bg-amber-100 dark:bg-amber-900/60'
            }`}>
            ① {toolMode === 'draw_device_poly' ? `自由点选中(${footprintPolygon.length}点)` : footprintPolygon.length >= 3 ? `重画多边形(${footprintPolygon.length}点)` : '自由多边形框选'}
          </button>
          <button type="button" data-testid="poi-pick-stance" disabled={!footprint}
            aria-pressed={toolMode === 'pick_poi'}
            onClick={() => onSelectToolMode(toolMode === 'pick_poi' ? 'pan' : 'pick_poi')}
            className="px-2 py-1 rounded bg-emerald-100 dark:bg-emerald-900/60 disabled:opacity-40 cursor-pointer">
            ② {toolMode === 'pick_poi' ? '按下定站位，拖拽定朝向' : '拖拽标定讲解站位'}
          </button>
          <label className="inline-flex items-center gap-1">
            到点容差 (m)
            <input type="number" data-testid="poi-arrival-tolerance" min={0.10} max={0.75} step={0.05}
              value={tolerance} onChange={(e) => onSetPoiDraft(footprint, poiPose, e.target.value === '' ? 0 : Number(e.target.value))}
              className="w-16 rounded border border-slate-200 dark:border-slate-700 bg-transparent px-1" />
          </label>
        </div>
        {(footprintPolygon.length > 0 || toolMode === 'draw_device_poly') && (
          <div className="flex items-center justify-between text-[11px] bg-amber-500/10 border border-amber-500/30 px-2.5 py-1.5 rounded-lg">
            <span className="font-mono text-amber-800 dark:text-amber-200">
              {footprintPolygon.length > 0 ? `自由框选已采 ${footprintPolygon.length} 点` : '在 2D 地图依次点击至少 3 个顶点'}
            </span>
            <div className="flex items-center gap-1.5">
              {footprintPolygon.length > 0 && onUndoFootprintPolygonPoint && (
                <button
                  type="button"
                  onClick={onUndoFootprintPolygonPoint}
                  className="px-1.5 py-0.5 rounded bg-white/80 dark:bg-slate-900 text-slate-700 dark:text-slate-200 inline-flex items-center gap-0.5 cursor-pointer"
                >
                  <Undo2 className="w-3 h-3" /> 撤销
                </button>
              )}
              {footprintPolygon.length > 0 && onClearFootprintPolygon && (
                <button
                  type="button"
                  onClick={onClearFootprintPolygon}
                  className="px-1.5 py-0.5 rounded bg-rose-500/15 text-rose-600 cursor-pointer"
                >
                  重画
                </button>
              )}
              <button
                type="button"
                disabled={footprintPolygon.length < 3}
                onClick={() => onSelectToolMode('pick_poi')}
                className="px-2 py-0.5 rounded bg-amber-500 hover:bg-amber-400 disabled:opacity-40 text-slate-950 font-semibold cursor-pointer"
              >
                完成框选
              </button>
            </div>
          </div>
        )}
        <p className="text-[10px] text-slate-500">黄色框为设备占地，绿色箭头和虚线圈为讲解站位、朝向及到点容差。标注不触发运动；真机导航需在线避障规划。</p>
        {roomId.trim() && !rooms.some((r) => r.room_id === roomId.trim()) && (
          <div className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-amber-500/12 border border-amber-500/40 text-[11px] text-amber-800 dark:text-amber-200">
            <span>检测到未保存区域「{roomId.trim()}」，保存后可自动选中：</span>
            <button
              type="button"
              disabled={savingRoom || draftPolygon.length < 3}
              onClick={() => void handleSaveRoom()}
              className="px-2 py-0.5 rounded bg-amber-500 hover:bg-amber-400 disabled:opacity-45 text-slate-950 font-semibold shrink-0 cursor-pointer"
            >
              先保存「{roomId.trim()}」
            </button>
          </div>
        )}

        <div className="grid grid-cols-2 gap-1.5 text-xs">
          <select
            value={poiRoomId}
            onChange={(e) => { setPoiRoomId(e.target.value); setConfirmed(false); }}
            className="px-2 py-1.5 rounded-lg bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700"
          >
            {rooms.length === 0 && <option value="">请先创建房间</option>}
            {rooms.map((r) => (
              <option key={r.room_id} value={r.room_id}>
                {r.room_id} · {r.name}
              </option>
            ))}
          </select>
          <input
            type="text"
            value={poiName}
            onChange={(e) => { setPoiName(e.target.value); setConfirmed(false); }}
            placeholder="物品/展位名称"
            className="px-2 py-1.5 rounded-lg bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700"
          />
        </div>
        <div className="flex items-center gap-2 text-xs">
          <input type="text" aria-label="设备别名" placeholder="别名，用逗号分隔" value={aliases}
            onChange={e => setAliases(e.target.value)} className="min-w-0 flex-1 px-2 py-1.5 rounded border border-slate-400/30" />
          <label className="flex items-center gap-1"><input type="checkbox" checked={movable}
            onChange={e => setMovable(e.target.checked)} />可移动 · 到站复核</label>
        </div>
        <div className="space-y-1.5 text-xs rounded-lg border border-slate-200/70 dark:border-slate-700/70 p-2 bg-slate-50/60 dark:bg-slate-900/40">
          <input
            type="text"
            aria-label="设备外观描述"
            placeholder="外观特征（如：银灰四足机器狗），传照后可自动生成"
            value={visualDesc}
            onChange={e => setVisualDesc(e.target.value)}
            className="w-full px-2 py-1 rounded border border-slate-400/30 bg-white dark:bg-slate-950"
          />
          {poiId.trim() ? (
            <div className="space-y-1.5">
              <div className="flex items-center gap-2 flex-wrap">
                <label className={`px-2 py-1 rounded bg-cyan-600/15 text-cyan-700 dark:text-cyan-300 border border-cyan-500/30 cursor-pointer ${photoBusy ? 'opacity-50 pointer-events-none' : ''}`}>
                  <span>{photoBusy ? '处理中…' : '上传参考照'}</span>
                  <input
                    type="file"
                    accept="image/*"
                    className="hidden"
                    disabled={photoBusy}
                    onChange={async (e) => {
                      const file = e.target.files?.[0];
                      e.target.value = '';
                      if (!file) return;
                      setPhotoBusy(true);
                      try {
                        const r = await consoleApi.uploadPoiPhoto(poiId.trim(), file);
                        setRefImages(r.reference_images ?? []);
                        if (r.visual_desc && !visualDesc.trim()) setVisualDesc(r.visual_desc);
                        if (r.aliases?.length && !aliases.trim()) setAliases(r.aliases.join('，'));
                        await onRefreshRooms();
                        onNotify(r.embedding_ok ? '已上传参考照并建立视觉索引' : '已保存参考照（视觉服务离线，未建索引）', 'info');
                      } catch (err) {
                        onNotify(err instanceof Error ? err.message : '上传参考照失败', 'error');
                      } finally {
                        setPhotoBusy(false);
                      }
                    }}
                  />
                </label>
                <button
                  type="button"
                  disabled={photoBusy}
                  onClick={async () => {
                    setPhotoBusy(true);
                    try {
                      const r = await consoleApi.uploadPoiPhoto(poiId.trim(), { capture_live: true, auto_describe: true });
                      setRefImages(r.reference_images ?? []);
                      if (r.visual_desc && !visualDesc.trim()) setVisualDesc(r.visual_desc);
                      if (r.aliases?.length && !aliases.trim()) setAliases(r.aliases.join('，'));
                      await onRefreshRooms();
                      onNotify('已抓取当前相机画面作为设备参考照', 'info');
                    } catch (err) {
                      onNotify(err instanceof Error ? err.message : '抓取相机画面失败', 'error');
                    } finally {
                      setPhotoBusy(false);
                    }
                  }}
                  className="px-2 py-1 rounded bg-slate-200/80 dark:bg-slate-800 hover:bg-slate-300/80 disabled:opacity-50"
                >
                  拍当前画面
                </button>
                <span className="text-[11px] text-slate-500">最多 5 张</span>
              </div>
              {refImages.length > 0 && (
                <div className="flex items-center gap-1.5 flex-wrap">
                  {refImages.map((fn) => (
                    <div key={fn} className="relative group w-12 h-12 rounded overflow-hidden border border-slate-300 dark:border-slate-700 bg-slate-900">
                      <img src={consoleApi.poiPhotoUrl(poiId.trim(), fn)} alt={fn} className="w-full h-full object-cover" />
                      <button
                        type="button"
                        aria-label={`删除照片 ${fn}`}
                        onClick={async () => {
                          setPhotoBusy(true);
                          try {
                            const r = await consoleApi.deletePoiPhoto(poiId.trim(), fn);
                            setRefImages(r.reference_images ?? []);
                            await onRefreshRooms();
                          } catch (err) {
                            onNotify(err instanceof Error ? err.message : '删除照片失败', 'error');
                          } finally {
                            setPhotoBusy(false);
                          }
                        }}
                        className="absolute top-0 right-0 px-1 text-[10px] leading-tight bg-black/70 text-white opacity-85 hover:opacity-100"
                      >
                        ×
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <div className="text-[11px] text-slate-500">先保存设备点位，再从列表点编辑即可上传参考照片或拍当前画面。</div>
          )}
        </div>
        <details className="space-y-2 text-xs" open={!!material}>
          <summary className="cursor-pointer">讲解资料{material ? ` · ${material.length} 字` : ''}</summary>
          <input type="file" aria-label="导入设备资料" className="w-full" accept=".txt,.md" disabled={savingPoi}
            onChange={async e => {
              const file = e.target.files?.[0];
              e.target.value = '';
              if (!file) return;
              if (file.size > 128 * 1024 || !/\.(txt|md)$/i.test(file.name)) {
                onNotify('请选择不超过 128 KB 的 TXT 或 Markdown 文件', 'warn');
                return;
              }
              try { setMaterial(await file.text()); setConfirmed(false); }
              catch { onNotify('读取资料失败', 'error'); }
            }} />
          <textarea value={material} placeholder="标准讲解稿" aria-label="讲解资料预览" rows={4}
            className="w-full p-2 rounded border border-slate-400/30" onChange={e => { setMaterial(e.target.value); setConfirmed(false); }} />
          {material.trim() && <label className="flex gap-1 items-center"><input type="checkbox" checked={confirmed}
            onChange={e => setConfirmed(e.target.checked)} />确认更新「{poiName}」的讲解资料</label>}
        </details>
        <div className="grid grid-cols-3 gap-1.5 text-[11px]">
          <label className="space-y-0.5">
            <span className="text-[10px] text-slate-500">停靠距离(m)</span>
            <input
              type="number"
              step={0.1}
              min={0.5}
              max={2.5}
              value={poiStandoff}
              onChange={(e) => setPoiStandoff(Number(e.target.value) || 1.1)}
              className="w-full px-2 py-1 rounded-lg bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700 font-mono"
            />
          </label>
          <label className="space-y-0.5">
            <span className="text-[10px] text-slate-500">讲解手势</span>
            <select
              value={poiGesture}
              onChange={(e) => setPoiGesture(e.target.value)}
              className="w-full px-1.5 py-1 rounded-lg bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700"
            >
              <option value="present_right_open">右侧展演</option>
              <option value="present_left_open">左侧展演</option>
              <option value="wave_welcome">挥手欢迎</option>
              <option value="nod">点头致意</option>
              <option value="like">点赞认可</option>
              <option value="bow_farewell">鞠躬致谢</option>
            </select>
          </label>
          <label className="space-y-0.5">
            <span className="text-[10px] text-slate-500">联动表情</span>
            <select
              value={poiExpression}
              onChange={(e) => setPoiExpression(e.target.value)}
              className="w-full px-1.5 py-1 rounded-lg bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700"
            >
              <option value="smile_welcome">温和微笑</option>
              <option value="happy">开心喜悦</option>
              <option value="warm_smile">亲切致意</option>
              <option value="thinking">专注思考</option>
            </select>
          </label>
        </div>

        <div className="flex items-center justify-between gap-2 text-[11px]">
          <span className="font-mono text-slate-500">
            {poiPose ? `站位: (${poiPose.x.toFixed(2)}, ${poiPose.y.toFixed(2)}, ${((poiPose.yaw * 180) / Math.PI).toFixed(0)}°)` : '尚未标定站位'}
          </span>
          <div className="flex items-center gap-1.5">
            {poiId && (
              <button
                type="button"
                onClick={() => {
                  setPoiId('');
                  setPoiName('');
                  resetDetails();
                  clearPoiDraft();
                  onSelectToolMode('pan');
                }}
                className="px-2 py-1 rounded-lg border border-slate-200 dark:border-slate-700 text-slate-500 cursor-pointer"
              >
                取消编辑
              </button>
            )}
            <button
              type="button"
              data-testid="poi-save-calibration"
              disabled={savingPoi || !calibrated || !poiRoomId || !poiName.trim() || !(tolerance >= .10 && tolerance <= .75)}
              onClick={() => void handleSavePoi()}
              className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-45 text-white text-xs font-semibold cursor-pointer"
            >
              {poiId ? '更新设备点位' : '保存物品点'}
            </button>
          </div>
        </div>

        {allPois.length > 0 && (
          <div className="max-h-32 overflow-y-auto console-scroll space-y-1">
            {allPois.map(({ room, device }) => (
              <div
                key={device.poi_id}
                className="px-2 py-1 rounded-lg bg-slate-50 dark:bg-slate-950/60 border border-slate-200/70 dark:border-slate-800 text-[11px] flex items-center justify-between gap-2"
              >
                <span className="truncate">
                  <span className="font-mono text-emerald-700 dark:text-emerald-300 mr-1">
                    [{room.room_id}]
                  </span>
                  {device.name}
                  {device.pose && (
                    <span className="font-mono text-[10px] text-slate-400 ml-1.5">
                      ({device.pose.x.toFixed(1)}, {device.pose.y.toFixed(1)})
                    </span>
                  )}
                </span>
                <div className="flex items-center gap-1.5 shrink-0">
                  <button
                    type="button"
                    onClick={() => handleEditExistingPoi(room.room_id, device)}
                    className="text-slate-400 hover:text-cyan-600 cursor-pointer"
                    title="编辑重标位姿/停距"
                  >
                    <Pencil className="w-3 h-3" />
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleDeletePoi(device.poi_id)}
                    className="text-slate-400 hover:text-rose-500 cursor-pointer"
                    title="删除物品标注"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
