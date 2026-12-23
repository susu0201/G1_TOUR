import { useEffect, useMemo, useState } from 'react';
import {
  Compass,
  Home,
  MapPin,
  Navigation,
  Radio,
  Route,
  Sparkles,
  X,
} from 'lucide-react';
import type {
  CommandRequest,
  CustomRouteItem,
  RobotPose,
  RobotStatus,
  RoomInfo,
  WorldToMapCalibration,
} from '../types/console';
import {
  DEFAULT_WORLD_TO_MAP,
  FLOOR_18F_COLUMNS,
  FLOOR_18F_ROOMS,
  FLOOR_18F_ROOM_ORDER,
  FLOOR_18F_VIEWBOX,
  buildAnnularRoutePoints,
  worldToMapSvg,
} from '../domain/floorPlan18F';

interface FloorPlanMap18FProps {
  rooms: RoomInfo[];
  customRoutes?: CustomRouteItem[];
  selectedRouteId?: string;
  onSelectRouteId?: (routeId: string) => void;
  onOpenRouteEditor?: () => void;
  standbyPoint?: RobotPose | null;
  mapCalibration?: WorldToMapCalibration | null;
  status: RobotStatus;
  busyCommand?: string | null;
  onCommand: (cmd: CommandRequest) => Promise<void>;
  onQuickRoomExplain?: (room: RoomInfo) => void;
  compact?: boolean;
  hideHeader?: boolean;
  relocalized?: boolean;
}

export function FloorPlanMap18F({
  rooms,
  customRoutes = [],
  selectedRouteId = '',
  onSelectRouteId,
  onOpenRouteEditor,
  standbyPoint = null,
  mapCalibration,
  status,
  busyCommand = null,
  onCommand,
  onQuickRoomExplain,
  compact = false,
  hideHeader = false,
  relocalized = false,
}: FloorPlanMap18FProps) {
  const [selectedRoomId, setSelectedRoomId] = useState<string | null>(null);

  const isEstop = status.state === 'ESTOP';
  const isNavigating = status.state === 'NAVIGATING' || status.state === 'RETURNING';
  const activeTargetId = isNavigating ? status.target_room_id : null;
  const activeRouteObj = useMemo(
    () => customRoutes.find((r) => r.route_id === selectedRouteId) ?? null,
    [customRoutes, selectedRouteId]
  );
  const activeRouteIds = activeRouteObj?.room_ids ?? [];
  const routeSet = useMemo(() => new Set(activeRouteIds), [activeRouteIds]);
  const isGenericScene = (status.map_source || 'svg_18f') === 'slam_grid';
  const routePoints = useMemo(
    () => (isGenericScene ? '' : buildAnnularRoutePoints(activeRouteIds)),
    [activeRouteIds, isGenericScene]
  );
  const roomLookup = useMemo(() => new Map(rooms.map((r) => [r.room_id, r])), [rooms]);
  const selectedRoom = selectedRoomId ? roomLookup.get(selectedRoomId) ?? null : null;

  useEffect(() => {
    const handleKey = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        setSelectedRoomId(null);
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, []);

  const cal = mapCalibration || DEFAULT_WORLD_TO_MAP;
  const hasRealSlamPose = Boolean(
    cal.calibrated &&
      status.robot_pose &&
      (Math.abs(status.robot_pose.x) > 0.001 ||
        Math.abs(status.robot_pose.y) > 0.001 ||
        Math.abs(status.robot_pose.yaw) > 0.001)
  );

  const robotMarker = useMemo(() => {
    if (hasRealSlamPose && status.robot_pose) {
      return {
        ...worldToMapSvg(status.robot_pose, cal),
        modeLabel: relocalized ? '已重定位 · SLAM 实时对齐' : '18F 坐标已对齐 · 实时追踪',
      };
    }
    const anchorRoomId =
      (status.current_room_id && FLOOR_18F_ROOMS[status.current_room_id]
        ? status.current_room_id
        : null) ||
      (activeTargetId && FLOOR_18F_ROOMS[activeTargetId] ? activeTargetId : null) ||
      '1801';
    const anchor = FLOOR_18F_ROOMS[anchorRoomId]?.corridorAnchor ?? {
      x: 562,
      y: 415,
      yawDeg: 0,
    };
    const poseYawDeg = status.robot_pose?.yaw
      ? -(status.robot_pose.yaw * 180) / Math.PI
      : anchor.yawDeg;
    return {
      x: anchor.x,
      y: anchor.y,
      headingDeg: poseYawDeg,
      modeLabel: status.current_room_id ? `展位锚点 · ${anchorRoomId}` : '展位锚点 · 迎宾位',
    };
  }, [activeTargetId, cal, hasRealSlamPose, status.current_room_id, status.robot_pose]);

  const handleRoomNavigate = (roomId: string) => {
    setSelectedRoomId(null);
    void onCommand({ command: 'navigate_to_room', room_id: roomId });
  };

  const handleQuickExplain = (room: RoomInfo) => {
    setSelectedRoomId(null);
    if (room.devices.length > 0) {
      void onCommand({
        command: 'explain_device',
        poi_id: room.devices[0].poi_id,
        audience_level: status.audience_level,
      });
      return;
    }
    if (onQuickRoomExplain) {
      onQuickRoomExplain(room);
    } else {
      void onCommand({ command: 'navigate_to_room', room_id: room.room_id });
    }
  };

  const handleExplainPoi = (poiId: string) => {
    setSelectedRoomId(null);
    void onCommand({
      command: 'explain_device',
      poi_id: poiId,
      audience_level: status.audience_level,
    });
  };

  return (
    <section
      aria-label="交互式场景平面态势图"
      className="glass-panel rounded-2xl p-3 sm:p-4 flex flex-col h-full min-h-[420px] relative overflow-hidden"
    >
      {/* Top Map Header: Title + Calibration Pill + Custom Route Selector */}
      {!hideHeader && (
      <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-slate-200/70 dark:border-slate-800/80 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <Compass className="w-4 h-4 text-cyan-600 dark:text-cyan-400 shrink-0" />
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100 whitespace-nowrap truncate max-w-[200px]">
            {status.active_scene_name || '18F'} 交互式平面态势图
          </h2>
          <span
            className={`hidden sm:inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10.5px] font-medium border ${
              hasRealSlamPose || isGenericScene
                ? 'bg-emerald-500/12 border-emerald-500/40 text-emerald-700 dark:text-emerald-300'
                : 'bg-slate-100 dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-500 dark:text-slate-400'
            }`}
            title="可在建图与导航工作台设置待机位与空间区域标注"
          >
            <MapPin className="w-3 h-3 shrink-0" />
            <span>{isGenericScene ? 'SLAM 自定义场景' : robotMarker.modeLabel}</span>
          </span>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <select
            aria-label="选择自定义导览路线"
            value={selectedRouteId}
            onChange={(e) => onSelectRouteId?.(e.target.value)}
            className="min-h-[30px] max-w-[180px] pl-2 pr-6 py-1 rounded-lg text-[11px] font-medium bg-slate-100/90 dark:bg-slate-950/75 border border-slate-200/80 dark:border-slate-700 text-slate-700 dark:text-slate-200 cursor-pointer"
          >
            <option value="">自由单点（不设路线）</option>
            {customRoutes.map((rt) => (
              <option key={rt.route_id} value={rt.route_id}>
                {rt.name} ({rt.room_ids.length}站)
              </option>
            ))}
          </select>
          {onOpenRouteEditor && (
            <button
              type="button"
              onClick={onOpenRouteEditor}
              className="min-h-[30px] px-2.5 py-1 rounded-lg text-[11px] font-medium inline-flex items-center gap-1 border border-slate-200/80 dark:border-slate-700 bg-white/80 dark:bg-slate-900 text-slate-700 dark:text-slate-200 hover:border-cyan-500/60 cursor-pointer whitespace-nowrap"
            >
              <Route className="w-3 h-3 text-cyan-600 dark:text-cyan-400" />
              <span>管理路线</span>
            </button>
          )}
        </div>
      </div>
      )}

      {/* Main Architectural / SLAM Vector Canvas */}
      <div
        className={`relative flex-1 min-h-0 flex items-center justify-center pt-2 pb-1 ${
          compact ? 'min-h-[340px]' : ''
        }`}
        onClick={(e) => {
          if (e.target === e.currentTarget) {
            setSelectedRoomId(null);
          }
        }}
      >
        {isGenericScene ? (
          (() => {
            // Generic vector projection for newly created / imported SLAM scenes
            const pts: Array<{ x: number; y: number }> = [];
            if (standbyPoint) pts.push({ x: standbyPoint.x, y: standbyPoint.y });
            if (status.robot_pose) pts.push({ x: status.robot_pose.x, y: status.robot_pose.y });
            for (const rm of rooms) {
              if (rm.entry_anchor) pts.push({ x: rm.entry_anchor.x, y: rm.entry_anchor.y });
              for (const p of rm.polygon ?? []) pts.push({ x: p[0], y: p[1] });
              for (const dv of rm.devices) if (dv.pose) pts.push({ x: dv.pose.x, y: dv.pose.y });
            }
            const xs = pts.map((p) => p.x);
            const ys = pts.map((p) => p.y);
            const minX = xs.length ? Math.min(...xs) - 3 : -8;
            const maxX = xs.length ? Math.max(...xs) + 3 : 8;
            const minY = ys.length ? Math.min(...ys) - 3 : -8;
            const maxY = ys.length ? Math.max(...ys) + 3 : 8;
            const span = Math.max(8, maxX - minX, maxY - minY);
            const cx = (minX + maxX) / 2;
            const cy = (minY + maxY) / 2;
            const scale = 680 / span;
            const toSvg = (x: number, y: number) => ({
              sx: 410 + (x - cx) * scale,
              sy: 360 - (y - cy) * scale,
            });
            const rPose = status.robot_pose ? toSvg(status.robot_pose.x, status.robot_pose.y) : toSvg(0, 0);
            const sbPose = standbyPoint ? toSvg(standbyPoint.x, standbyPoint.y) : null;
            const genericRoutePts = activeRouteIds
              .map((rid) => roomLookup.get(rid))
              .filter((r): r is RoomInfo => Boolean(r))
              .map((r) => {
                const a = r.entry_anchor ?? { x: 0, y: 0, yaw: 0 };
                const sp = toSvg(a.x, a.y);
                return `${sp.sx.toFixed(1)},${sp.sy.toFixed(1)}`;
              })
              .join(' ');
            return (
              <svg
                viewBox="0 0 820 720"
                preserveAspectRatio="xMidYMid meet"
                className="w-full h-full max-h-full select-none rounded-xl bg-slate-100/80 dark:bg-slate-900/80 border border-slate-200 dark:border-slate-800"
                onClick={() => setSelectedRoomId(null)}
              >
                {genericRoutePts && (
                  <polyline
                    fill="none"
                    stroke="#06b6d4"
                    strokeWidth="3"
                    strokeDasharray="6 6"
                    points={genericRoutePts}
                  />
                )}
                {rooms.map((rm) => {
                  const isCurr = status.current_room_id === rm.room_id;
                  const isTgt = activeTargetId === rm.room_id;
                  const anchor = rm.entry_anchor ?? { x: 0, y: 0, yaw: 0 };
                  const center = toSvg(anchor.x, anchor.y);
                  const polyPts =
                    rm.polygon && rm.polygon.length >= 3
                      ? rm.polygon
                          .map((p) => {
                            const sp = toSvg(p[0], p[1]);
                            return `${sp.sx.toFixed(1)},${sp.sy.toFixed(1)}`;
                          })
                          .join(' ')
                      : '';
                  return (
                    <g
                      key={rm.room_id}
                      className="cursor-pointer"
                      onClick={(e) => {
                        e.stopPropagation();
                        setSelectedRoomId((prev) => (prev === rm.room_id ? null : rm.room_id));
                      }}
                    >
                      {polyPts ? (
                        <polygon
                          points={polyPts}
                          className={
                            isCurr
                              ? 'fill-emerald-500/25 stroke-emerald-500'
                              : isTgt
                                ? 'fill-blue-500/25 stroke-blue-500'
                                : 'fill-cyan-500/12 stroke-cyan-500/60 hover:fill-cyan-500/22'
                          }
                          strokeWidth="2"
                        />
                      ) : (
                        <circle
                          cx={center.sx}
                          cy={center.sy}
                          r="24"
                          className={
                            isCurr
                              ? 'fill-emerald-500/25 stroke-emerald-500'
                              : isTgt
                                ? 'fill-blue-500/25 stroke-blue-500'
                                : 'fill-cyan-500/15 stroke-cyan-500/70'
                          }
                          strokeWidth="2"
                        />
                      )}
                      <text
                        x={center.sx}
                        y={center.sy - 2}
                        textAnchor="middle"
                        className="fill-slate-800 dark:fill-slate-100 text-[12px] font-mono font-bold"
                      >
                        {rm.room_id}
                      </text>
                      <text
                        x={center.sx}
                        y={center.sy + 13}
                        textAnchor="middle"
                        className="fill-slate-500 dark:fill-slate-400 text-[10.5px]"
                      >
                        {rm.name}
                      </text>
                    </g>
                  );
                })}
                {sbPose && (
                  <g transform={`translate(${sbPose.sx}, ${sbPose.sy})`}>
                    <circle r="10" className="fill-amber-500/25 stroke-amber-500" strokeWidth="1.5" />
                    <text y="20" textAnchor="middle" className="fill-amber-700 dark:fill-amber-300 text-[10px] font-semibold">
                      待机位
                    </text>
                  </g>
                )}
                <g transform={`translate(${rPose.sx}, ${rPose.sy})`}>
                  <circle r="14" className="fill-rose-500/25 stroke-rose-500" strokeWidth="2" />
                  <circle r="5" className="fill-rose-600 stroke-white" strokeWidth="1.5" />
                </g>
                {rooms.length === 0 && (
                  <text x="410" y="360" textAnchor="middle" className="fill-slate-400 text-xs">
                    当前场景暂无标注房间，请前往「建图与导航(3D) → 空间标注」勾画房间与物品 POI
                  </text>
                )}
              </svg>
            );
          })()
        ) : (
        <svg
          viewBox={`0 0 ${FLOOR_18F_VIEWBOX.width} ${FLOOR_18F_VIEWBOX.height}`}
          preserveAspectRatio="xMidYMid meet"
          className="w-full h-full max-h-full select-none"
          role="img"
          aria-label="18层环形走廊科研实验室实时矢量平面图"
          onClick={(e) => {
            const targetEl = e.target as HTMLElement | SVGElement;
            if (targetEl.tagName === 'svg' || targetEl.dataset?.bg === '1') {
              setSelectedRoomId(null);
            }
          }}
        >
          <defs>
            <pattern id="grid18f" width="28" height="28" patternUnits="userSpaceOnUse">
              <path
                d="M 28 0 L 0 0 0 28"
                fill="none"
                stroke="currentColor"
                strokeWidth="0.6"
                className="text-slate-300/35 dark:text-slate-700/30"
              />
            </pattern>
            <filter id="robotGlow" x="-60%" y="-60%" width="220%" height="220%">
              <feDropShadow dx="0" dy="2" stdDeviation="4" floodColor="#f43f5e" floodOpacity="0.45" />
            </filter>
          </defs>

          {/* Outer Floor Shell & Annular Corridor Background */}
          <rect
            data-bg="1"
            x="42"
            y="32"
            width="736"
            height="856"
            rx="10"
            className="fill-slate-100/90 dark:fill-slate-900/90 stroke-slate-300 dark:stroke-slate-700"
            strokeWidth="2.5"
          />
          <rect
            data-bg="1"
            x="42"
            y="32"
            width="736"
            height="856"
            rx="10"
            fill="url(#grid18f)"
          />

          {/* Subtle Corridor Flow Labels */}
          <g className="fill-slate-400/80 dark:fill-slate-500/80 text-[11px] font-medium" style={{ pointerEvents: 'none' }}>
            <text x="410" y="268" textAnchor="middle">北侧通道</text>
            <text x="500" y="756" textAnchor="middle">南侧主展示通道</text>
            <text x="262" y="468" textAnchor="middle" transform="rotate(-90 262 468)">西翼通道</text>
            <text x="562" y="468" textAnchor="middle" transform="rotate(90 562 468)">东翼通道</text>
          </g>

          {/* Central Core Block: L-shaped silhouette (x=286..536, y=286..636 + SW utility annex 286..424, 636..706) */}
          <g data-bg="1">
            {/* Core outer housing leaving SE foyer visually open */}
            <path
              data-bg="1"
              d="M 286 286 H 536 V 636 H 424 V 706 H 286 Z"
              className="fill-slate-200/85 dark:fill-slate-800/85 stroke-slate-400/80 dark:stroke-slate-600/80"
              strokeWidth="1.5"
              strokeLinejoin="round"
            />

            {/* Top strip (y=286..346): 3 utility/shaft bays left + 2 passenger elevators right */}
            <rect
              x="292"
              y="292"
              width="38"
              height="48"
              rx="2"
              className="fill-slate-100/75 dark:fill-slate-900/65 stroke-slate-300 dark:stroke-slate-700"
              strokeWidth="1"
            />
            <rect
              x="333"
              y="292"
              width="38"
              height="48"
              rx="2"
              className="fill-slate-100/75 dark:fill-slate-900/65 stroke-slate-300 dark:stroke-slate-700"
              strokeWidth="1"
            />
            <rect
              x="374"
              y="292"
              width="38"
              height="48"
              rx="2"
              className="fill-slate-100/75 dark:fill-slate-900/65 stroke-slate-300 dark:stroke-slate-700"
              strokeWidth="1"
            />
            {[420, 478].map((ex) => (
              <g key={`el-n-${ex}`}>
                <rect
                  x={ex}
                  y="292"
                  width="50"
                  height="48"
                  rx="3"
                  className="fill-slate-300/70 dark:fill-slate-700/75 stroke-slate-400 dark:stroke-slate-600"
                  strokeWidth="1"
                />
                <line x1={ex + 7} y1="299" x2={ex + 43} y2="333" className="stroke-slate-400/70 dark:stroke-slate-500/70" strokeWidth="0.9" />
                <line x1={ex + 43} y1="299" x2={ex + 7} y2="333" className="stroke-slate-400/70 dark:stroke-slate-500/70" strokeWidth="0.9" />
              </g>
            ))}

            {/* Elevator Hall (y=348..408) with East & West corridor openings */}
            <rect
              data-bg="1"
              x="292"
              y="348"
              width="238"
              height="60"
              rx="3"
              className="fill-slate-100/90 dark:fill-slate-900/75 stroke-slate-300 dark:stroke-slate-700"
              strokeWidth="1"
            />
            {/* East elevator hall main opening */}
            <rect
              x="526"
              y="354"
              width="12"
              height="48"
              className="fill-slate-100/95 dark:fill-slate-900/95"
            />
            {/* West elevator hall access opening */}
            <rect
              x="284"
              y="362"
              width="10"
              height="32"
              className="fill-slate-100/95 dark:fill-slate-900/95"
            />
            <text
              x="440"
              y="384"
              textAnchor="middle"
              className="fill-slate-700 dark:fill-slate-200 text-[13px] font-semibold tracking-wider"
            >
              电梯厅
            </text>

            {/* Lower passenger elevator row (y=410..466): utility vestibule left + 3 passenger elevators right */}
            <rect
              x="292"
              y="412"
              width="70"
              height="52"
              rx="2"
              className="fill-slate-100/75 dark:fill-slate-900/65 stroke-slate-300 dark:stroke-slate-700"
              strokeWidth="1"
            />
            {[370, 424, 478].map((ex) => (
              <g key={`el-s-${ex}`}>
                <rect
                  x={ex}
                  y="414"
                  width="48"
                  height="46"
                  rx="3"
                  className="fill-slate-300/70 dark:fill-slate-700/75 stroke-slate-400 dark:stroke-slate-600"
                  strokeWidth="1"
                />
                <line x1={ex + 7} y1="421" x2={ex + 41} y2="453" className="stroke-slate-400/70 dark:stroke-slate-500/70" strokeWidth="0.9" />
                <line x1={ex + 41} y1="421" x2={ex + 7} y2="453" className="stroke-slate-400/70 dark:stroke-slate-500/70" strokeWidth="0.9" />
              </g>
            ))}

            {/* Symmetrical Scissor / U-Shaped Stairwells (y=470..526) */}
            <rect
              x="292"
              y="470"
              width="116"
              height="56"
              rx="18"
              className="fill-slate-100/75 dark:fill-slate-900/65 stroke-slate-300 dark:stroke-slate-700"
              strokeWidth="1"
            />
            <rect
              x="414"
              y="470"
              width="116"
              height="56"
              rx="18"
              className="fill-slate-100/75 dark:fill-slate-900/65 stroke-slate-300 dark:stroke-slate-700"
              strokeWidth="1"
            />
            <line x1="316" y1="498" x2="394" y2="498" className="stroke-slate-400/75 dark:stroke-slate-600/80" strokeWidth="1" />
            <line x1="428" y1="498" x2="506" y2="498" className="stroke-slate-400/75 dark:stroke-slate-600/80" strokeWidth="1" />
            {[0, 1, 2, 3, 4, 5].map((idx) => (
              <g key={`stair-${idx}`} className="stroke-slate-400/70 dark:stroke-slate-600/75" strokeWidth="0.9">
                <line x1={320 + idx * 12} y1="477" x2={320 + idx * 12} y2="519" />
                <line x1={434 + idx * 12} y1="477" x2={434 + idx * 12} y2="519" />
              </g>
            ))}
            <text x="350" y="502" textAnchor="middle" className="fill-slate-600 dark:fill-slate-300 text-[10.5px] font-medium">
              楼梯
            </text>
            <text x="472" y="502" textAnchor="middle" className="fill-slate-600 dark:fill-slate-300 text-[10.5px] font-medium">
              消防楼梯
            </text>

            {/* Lower Core (y=530..632): Restrooms left + Freight Elevator middle-right + East Vestibule */}
            <rect
              x="292"
              y="532"
              width="120"
              height="98"
              rx="3"
              className="fill-slate-100/75 dark:fill-slate-900/65 stroke-slate-300 dark:stroke-slate-700"
              strokeWidth="1"
            />
            {[0, 1, 2, 3].map((idx) => (
              <line
                key={`wc-${idx}`}
                x1={314 + idx * 24}
                y1="600"
                x2={314 + idx * 24}
                y2="628"
                className="stroke-slate-300/80 dark:stroke-slate-700/80"
                strokeWidth="0.9"
              />
            ))}
            <text x="352" y="576" textAnchor="middle" className="fill-slate-600 dark:fill-slate-300 text-[11px] font-medium">
              卫生间
            </text>

            {/* Freight / Fire Elevator */}
            <rect
              x="418"
              y="532"
              width="54"
              height="52"
              rx="3"
              className="fill-slate-300/70 dark:fill-slate-700/75 stroke-slate-400 dark:stroke-slate-600"
              strokeWidth="1"
            />
            <line x1="425" y1="539" x2="465" y2="577" className="stroke-slate-400/70 dark:stroke-slate-500/70" strokeWidth="0.9" />
            <line x1="465" y1="539" x2="425" y2="577" className="stroke-slate-400/70 dark:stroke-slate-500/70" strokeWidth="0.9" />
            <text x="445" y="562" textAnchor="middle" className="fill-slate-600 dark:fill-slate-300 text-[9.5px] font-medium">
              货梯
            </text>
            <rect
              x="418"
              y="590"
              width="54"
              height="40"
              rx="2"
              className="fill-slate-100/65 dark:fill-slate-900/55 stroke-slate-300 dark:stroke-slate-700"
              strokeWidth="1"
            />

            {/* East Vestibule / 前室 */}
            <rect
              x="476"
              y="532"
              width="54"
              height="98"
              rx="3"
              className="fill-slate-100/80 dark:fill-slate-900/65 stroke-slate-300 dark:stroke-slate-700"
              strokeWidth="1"
            />
            <rect
              x="526"
              y="552"
              width="12"
              height="36"
              className="fill-slate-100/95 dark:fill-slate-900/95"
            />
            <text x="503" y="585" textAnchor="middle" className="fill-slate-500 dark:fill-slate-400 text-[10px] font-medium">
              前室
            </text>

            {/* SW Core Annex (y=636..706, x=286..424) */}
            <rect
              x="292"
              y="636"
              width="126"
              height="64"
              rx="3"
              className="fill-slate-100/70 dark:fill-slate-900/55 stroke-slate-300 dark:stroke-slate-700"
              strokeWidth="1"
            />
            <text x="355" y="672" textAnchor="middle" className="fill-slate-500 dark:fill-slate-400 text-[10.5px] font-medium">
              设备间
            </text>
          </g>

          {/* Route Polyline Following the Annular Corridor */}
          {routePoints && (
            <polyline
              fill="none"
              stroke="currentColor"
              strokeWidth="3.2"
              strokeDasharray="7 6"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={routePoints}
              className="text-cyan-500/65 dark:text-cyan-400/55"
              style={{ pointerEvents: 'none' }}
            />
          )}

          {/* 14 Interactive Room Blocks (1801 - 1814) */}
          {FLOOR_18F_ROOM_ORDER.map((rid) => {
            const geom = FLOOR_18F_ROOMS[rid];
            const info = roomLookup.get(rid);
            const isCurrent = status.current_room_id === rid;
            const isTarget = Boolean(activeTargetId && !isCurrent && activeTargetId === rid);
            const isSelected = selectedRoomId === rid;
            const inRoute = routeSet.has(rid);
            const hasDevices = Boolean(info && info.devices.length > 0);
            const isSouthBay = geom.wing === 'south';

            let boxClass =
              'fill-white/95 dark:fill-slate-800/90 stroke-slate-300 dark:stroke-slate-600 hover:stroke-cyan-500 hover:fill-cyan-50/70 dark:hover:fill-cyan-950/35';
            let numClass = 'fill-slate-800 dark:fill-slate-100';
            if (isCurrent) {
              boxClass =
                'fill-emerald-500/20 dark:fill-emerald-500/22 stroke-emerald-500 dark:stroke-emerald-400';
              numClass = 'fill-emerald-700 dark:fill-emerald-300';
            } else if (isTarget) {
              boxClass =
                'fill-blue-500/22 dark:fill-blue-500/24 stroke-blue-500 dark:stroke-blue-400';
              numClass = 'fill-blue-700 dark:fill-blue-300';
            } else if (inRoute) {
              boxClass =
                'fill-cyan-50/90 dark:fill-cyan-950/30 stroke-cyan-500/55 dark:stroke-cyan-500/50 hover:stroke-cyan-400';
              numClass = 'fill-cyan-800 dark:fill-cyan-200';
            }

            const shortName = (info?.name || '').replace(/实验室|测试室|实验间|研究|单元/g, '');
            const maxChars = isSouthBay ? 4 : 7;
            const displayTag =
              shortName.length > maxChars ? `${shortName.slice(0, maxChars)}…` : shortName;

            return (
              <g
                key={rid}
                role="button"
                tabIndex={0}
                aria-label={`${rid} ${info?.name || ''}`}
                className="cursor-pointer group focus:outline-none"
                onClick={(e) => {
                  e.stopPropagation();
                  setSelectedRoomId((prev) => (prev === rid ? null : rid));
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    setSelectedRoomId((prev) => (prev === rid ? null : rid));
                  }
                }}
              >
                <rect
                  x={geom.x}
                  y={geom.y}
                  width={geom.w}
                  height={geom.h}
                  rx="6"
                  strokeWidth={isCurrent || isTarget || isSelected ? 2.6 : 1.5}
                  className={`transition-all ${boxClass}`}
                />
                {isSelected && (
                  <rect
                    x={geom.x - 3}
                    y={geom.y - 3}
                    width={geom.w + 6}
                    height={geom.h + 6}
                    rx="8"
                    fill="none"
                    strokeWidth="2"
                    className="stroke-amber-500 dark:stroke-amber-400"
                  />
                )}

                {/* Corridor doorway notches (supports double and single doors) */}
                {geom.doors.map((door, doorIdx) => {
                  const span = door.double ? 32 : 22;
                  return door.orient === 'h' ? (
                    <rect
                      key={`door-${rid}-${doorIdx}`}
                      x={door.x - span / 2}
                      y={door.y - 2}
                      width={span}
                      height="4"
                      rx="1"
                      className="fill-cyan-500/45 dark:fill-cyan-400/45"
                    />
                  ) : (
                    <rect
                      key={`door-${rid}-${doorIdx}`}
                      x={door.x - 2}
                      y={door.y - span / 2}
                      width="4"
                      height={span}
                      rx="1"
                      className="fill-cyan-500/45 dark:fill-cyan-400/45"
                    />
                  );
                })}

                {/* Target pulsing halo */}
                {isTarget && (
                  <rect
                    x={geom.x + 2}
                    y={geom.y + 2}
                    width={geom.w - 4}
                    height={geom.h - 4}
                    rx="5"
                    fill="none"
                    strokeWidth="2"
                    className="stroke-blue-400 animate-pulse"
                  />
                )}

                {/* Room ID */}
                <text
                  x={geom.labelX}
                  y={isSouthBay ? geom.labelY - 2 : geom.labelY - 4}
                  textAnchor="middle"
                  className={`font-mono font-bold transition-colors ${
                    isSouthBay ? 'text-[13px]' : 'text-[17px]'
                  } ${numClass}`}
                >
                  {rid}
                </text>

                {/* Short Room Title */}
                <text
                  x={geom.labelX}
                  y={isSouthBay ? geom.labelY + 16 : geom.labelY + 18}
                  textAnchor="middle"
                  className={`fill-slate-500 dark:fill-slate-400 ${
                    isSouthBay ? 'text-[9px]' : 'text-[11.5px]'
                  }`}
                >
                  {displayTag}
                </text>

                {/* Device POI indicator dot */}
                {hasDevices && (
                  <circle
                    cx={geom.x + geom.w - 11}
                    cy={geom.y + 11}
                    r="3.2"
                    className={
                      isCurrent
                        ? 'fill-emerald-500'
                        : 'fill-cyan-500/80 dark:fill-cyan-400/80'
                    }
                  />
                )}
              </g>
            );
          })}

          {/* Architectural Structural Columns */}
          <g className="fill-slate-400/75 dark:fill-slate-600/80" style={{ pointerEvents: 'none' }}>
            {FLOOR_18F_COLUMNS.map((col, idx) => (
              <rect key={`col-${idx}`} x={col.x - 4} y={col.y - 4} width="8" height="8" rx="1" />
            ))}
          </g>

          {/* Standby Point Marker on 18F SVG */}
          {(() => {
            const sbSvg =
              cal.calibrated && standbyPoint
                ? worldToMapSvg(standbyPoint, cal)
                : { x: 520, y: 664 };
            return (
              <g transform={`translate(${sbSvg.x}, ${sbSvg.y})`} style={{ pointerEvents: 'none' }}>
                <circle r="11" className="fill-amber-500/20 stroke-amber-500" strokeWidth="1.4" />
                <text y="20" textAnchor="middle" className="fill-amber-700 dark:fill-amber-300 text-[9.5px] font-semibold">
                  待机位
                </text>
              </g>
            );
          })()}

          {/* Live Robot Pose Marker (Arrow + Pulsing Radar Ring) */}
          <g
            transform={`translate(${robotMarker.x}, ${robotMarker.y})`}
            style={{ pointerEvents: 'none', transition: 'transform 300ms ease-out' }}
            filter="url(#robotGlow)"
          >
            <circle r="19" className="fill-rose-500/20 animate-ping" />
            <circle r="13" className="fill-rose-500/25 stroke-rose-400/80" strokeWidth="1.2" />
            <g transform={`rotate(${robotMarker.headingDeg})`}>
              {/* Heading Cone */}
              <path d="M 0,-2 L 24,-10 L 24,10 Z" className="fill-rose-500/25" />
              {/* Robot Directional Triangle */}
              <polygon
                points="12,0 -7,-8 -3,0 -7,8"
                className="fill-rose-600 dark:fill-rose-500 stroke-white"
                strokeWidth="1.8"
                strokeLinejoin="round"
              />
            </g>
            <circle r="3.2" className="fill-white" />
          </g>
        </svg>
        )}

        {/* Room Quick Action Popover Card when a Room is Clicked */}
        {selectedRoom && (
          <div
            role="dialog"
            aria-label={`${selectedRoom.room_id} 房间操作浮层`}
            className="absolute right-3 top-3 sm:right-4 sm:top-4 z-20 w-[290px] sm:w-[325px] max-w-[calc(100%-24px)] rounded-2xl bg-white/96 dark:bg-slate-900/96 backdrop-blur-md border border-slate-200 dark:border-slate-700 shadow-2xl p-3.5 space-y-2.5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="font-mono text-sm font-bold text-cyan-700 dark:text-cyan-300">
                    {selectedRoom.room_id}
                  </span>
                  {status.current_room_id === selectedRoom.room_id && (
                    <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 text-[10px] font-semibold">
                      当前所在
                    </span>
                  )}
                  {activeTargetId === selectedRoom.room_id && (
                    <span className="px-1.5 py-0.5 rounded bg-blue-500/15 text-blue-700 dark:text-blue-300 text-[10px] font-semibold">
                      导航目标
                    </span>
                  )}
                </div>
                <h3 className="text-xs sm:text-sm font-semibold text-slate-900 dark:text-slate-100 mt-0.5">
                  {selectedRoom.name}
                </h3>
              </div>
              <button
                type="button"
                aria-label="关闭房间详情浮层"
                onClick={() => setSelectedRoomId(null)}
                className="p-1 rounded-lg text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <p className="text-[11.5px] text-slate-600 dark:text-slate-300 leading-relaxed">
              {selectedRoom.summary}
            </p>

            {/* Two Primary Actions */}
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={isEstop || busyCommand === 'navigate_to_room'}
                onClick={() => handleRoomNavigate(selectedRoom.room_id)}
                className="min-h-[36px] px-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-45 whitespace-nowrap shadow-xs"
              >
                <Navigation className="w-3.5 h-3.5 shrink-0" />
                <span>导航前往</span>
              </button>

              <button
                type="button"
                disabled={isEstop || busyCommand === 'explain_device'}
                onClick={() => handleQuickExplain(selectedRoom)}
                className="min-h-[36px] px-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-45 whitespace-nowrap shadow-xs"
              >
                <Sparkles className="w-3.5 h-3.5 shrink-0" />
                <span>快速概览讲解</span>
              </button>
            </div>

            {/* Room Device POIs */}
            {selectedRoom.devices.length > 0 && (
              <div className="pt-2 border-t border-slate-200/80 dark:border-slate-800 space-y-1.5">
                <p className="text-[10.5px] font-medium text-slate-500 dark:text-slate-400">
                  展台设备 POI（点击直接讲解）
                </p>
                <div className="flex flex-col gap-1">
                  {selectedRoom.devices.map((dev) => {
                    const isExplainingPoi =
                      status.current_poi_id === dev.poi_id && status.state === 'EXPLAINING';
                    return (
                      <button
                        key={dev.poi_id}
                        type="button"
                        disabled={isEstop}
                        onClick={() => handleExplainPoi(dev.poi_id)}
                        className={`w-full text-left px-2.5 py-1.5 rounded-xl border text-[11.5px] flex items-center justify-between gap-2 transition-colors cursor-pointer disabled:opacity-45 ${
                          isExplainingPoi
                            ? 'bg-emerald-500/15 border-emerald-500/50 text-emerald-800 dark:text-emerald-200 font-semibold'
                            : 'bg-slate-50 dark:bg-slate-950/70 border-slate-200 dark:border-slate-800 text-slate-700 dark:text-slate-200 hover:border-cyan-500/60'
                        }`}
                      >
                        <span className="inline-flex items-center gap-1.5 min-w-0">
                          <Radio className="w-3 h-3 text-cyan-600 dark:text-cyan-400 shrink-0" />
                          <span className="truncate">{dev.name}</span>
                        </span>
                        {dev.movable && (
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-indigo-500/15 text-indigo-600 dark:text-indigo-300 shrink-0">
                            可微移
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {status.official_nav_active === false && (
              <p className="text-[10px] text-amber-700 dark:text-amber-300/90 bg-amber-500/10 border border-amber-500/25 rounded-lg px-2 py-1 leading-snug">
                当前未启动官方 PNC 建图导航，「导航前往」仅切换展位状态；实体位移请使用右侧安全微动。
              </p>
            )}
          </div>
        )}
      </div>

      {/* Bottom Compact Legend */}
      <div className="pt-2 border-t border-slate-200/65 dark:border-slate-800/75 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 dark:text-slate-400 shrink-0">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-sm bg-emerald-500/35 border border-emerald-500" />
            <span>当前位置</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-sm bg-blue-500/35 border border-blue-500" />
            <span>目标房间</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-sm bg-cyan-500/25 border border-cyan-500/60" />
            <span>路线涵盖</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-amber-500/70" />
            <span>待机位</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-rose-500" />
            <span>宇树 G1（点击任意房间可导航或讲解）</span>
          </span>
        </div>
        <span className="font-mono text-[10.5px] text-slate-400 dark:text-slate-500">
          {activeRouteIds.length > 0 ? `${activeRouteObj?.name || '路线'} · ${activeRouteIds.length} 站` : '自由单点模式'}
        </span>
      </div>
    </section>
  );
}
