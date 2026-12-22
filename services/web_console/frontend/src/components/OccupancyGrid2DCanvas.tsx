/**
 * 2D Occupancy Grid Interactive Canvas ported from Leonhart999/slam-autonav-console
 * (NavGrid2D.vue, MIT License) to React 19.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  CostmapLayerMeta,
  DiscoveredObjectItem,
  PoiCaptureTarget,
  RobotPose,
  RouteStopStatusItem,
  RvizLayerFlags,
  SceneNode3D,
  SceneNodeLayerFilter,
  SlamGridMeta,
  SlamSceneOverlay,
  FootprintBounds,
  SlamToolMode,
  WaypointItem,
  WorldToMapCalibration,
} from '../types/console';
import { FLOOR_18F_ROOMS, mapSvgToWorld } from '../domain/floorPlan18F';
import { DARK_SCENE, LIGHT_SCENE } from '../utils/pointCloudStream';
import { DEFAULT_RVIZ_LAYERS } from '../utils/slamPrefs';
import {
  filterSceneNodes3D,
  getSceneNodeCoords,
  getSceneNodeDisplayName,
  getSceneNodeKind,
  getSceneNodeSafeStandpoint,
} from '../utils/sceneGraph3d';

interface OccupancyGrid2DCanvasProps {
  darkMode: boolean;
  gridMeta: SlamGridMeta | null;
  gridBitmap: ImageBitmap | null;
  globalCostmapMeta?: CostmapLayerMeta | null;
  globalCostmapBitmap?: ImageBitmap | null;
  localCostmapMeta?: CostmapLayerMeta | null;
  localCostmapBitmap?: ImageBitmap | null;
  robotPose: RobotPose | null;
  targetPose?: RobotPose | null;
  trajectory: Array<[number, number, number]>;
  globalPath?: Array<[number, number, number]>;
  localPath?: Array<[number, number, number]>;
  liveScan2d?: Array<[number, number]>;
  waypoints: WaypointItem[];
  pois: PoiCaptureTarget[];
  sceneOverlay?: SlamSceneOverlay | null;
  mapCalibration?: WorldToMapCalibration | null;
  discoveredObjects?: DiscoveredObjectItem[];
  draftPolygon?: Array<[number, number]>;
  pickedPoiPose?: RobotPose | null;
  draftFootprint?: FootprintBounds | null;
  draftFootprintPolygon?: Array<[number, number]>;
  poiTolerance?: number;
  onPickFootprint?: (bounds: FootprintBounds) => void;
  routePreviewPath?: Array<[number, number]>;
  tourStops?: RouteStopStatusItem[];
  layers?: RvizLayerFlags;
  pickTool: SlamToolMode;
  sceneNodes3d?: SceneNode3D[];
  sceneNodeFilter?: SceneNodeLayerFilter;
  highlightedNodeIds?: string[];
  nodeScores?: Record<string, number>;
  selectedNodeId?: string;
  onSelectSceneNode?: (node: SceneNode3D) => void;
  onPickPose?: (tool: SlamToolMode, pose: RobotPose) => void;
  onClickOverlayTarget?: (target: { kind: 'room' | 'device'; room_id: string; poi_id?: string; label: string }) => void;
}

const TOOL_COLOR: Record<string, string> = {
  nav_goal: '#16a34a',
  waypoint: '#0891b2',
  reloc_pose: '#f59e0b',
  pick_standby: '#f59e0b',
  pick_welcome: '#06b6d4',
  pick_poi: '#10b981',
  pick_room_entry: '#0284c7',
  draw_room: '#38bdf8',
  draw_device_poly: '#f59e0b',
};

const INSTANT_CLICK_TOOLS = new Set<SlamToolMode>(['draw_room', 'draw_device_poly']);

export function OccupancyGrid2DCanvas({
  darkMode,
  gridMeta,
  gridBitmap,
  globalCostmapMeta = null,
  globalCostmapBitmap = null,
  localCostmapMeta = null,
  localCostmapBitmap = null,
  robotPose,
  targetPose,
  trajectory,
  globalPath = [],
  localPath = [],
  liveScan2d = [],
  waypoints,
  pois,
  sceneOverlay = null,
  mapCalibration = null,
  discoveredObjects = [],
  draftPolygon = [],
  pickedPoiPose = null,
  draftFootprint = null,
  draftFootprintPolygon = [],
  poiTolerance,
  onPickFootprint,
  routePreviewPath = [],
  tourStops = [],
  layers = DEFAULT_RVIZ_LAYERS,
  pickTool,
  sceneNodes3d = [],
  sceneNodeFilter = 'all',
  highlightedNodeIds = [],
  nodeScores = {},
  selectedNodeId,
  onSelectSceneNode,
  onPickPose,
  onClickOverlayTarget,
}: OccupancyGrid2DCanvasProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const cursorLabelRef = useRef<HTMLDivElement | null>(null);
  const cursorWorldRef = useRef<{ x: number; y: number } | null>(null);

  const viewRef = useRef({ cx: 0, cy: 0, scale: 22, angle: 0 });
  const [viewAngleDeg, setViewAngleDeg] = useState(0);
  const fittedRef = useRef('');
  const dragRef = useRef<{ x: number; y: number; cx: number; cy: number; angle: number; mode: 'pan' | 'rotate' } | null>(null);
  const boxRef = useRef<{ x: number; y: number } | null>(null);
  const placingRef = useRef<{ tool: SlamToolMode; x: number; y: number; yaw: number } | null>(null);
  const rafRef = useRef(0);
  const styledGridRef = useRef<{ src: ImageBitmap | null; canvas: HTMLCanvasElement | null }>({
    src: null,
    canvas: null,
  });

  const propsRef = useRef({
    darkMode,
    gridMeta,
    gridBitmap,
    globalCostmapMeta,
    globalCostmapBitmap,
    localCostmapMeta,
    localCostmapBitmap,
    robotPose,
    targetPose,
    trajectory,
    globalPath,
    localPath,
    liveScan2d,
    waypoints,
    pois,
    sceneOverlay,
    mapCalibration,
    discoveredObjects,
    draftPolygon,
    pickedPoiPose,
    draftFootprint,
    draftFootprintPolygon,
    poiTolerance,
    routePreviewPath,
    tourStops,
    layers,
    pickTool,
    sceneNodes3d,
    sceneNodeFilter,
    highlightedNodeIds,
    nodeScores,
    selectedNodeId,
  });
  propsRef.current = {
    darkMode,
    gridMeta,
    gridBitmap,
    globalCostmapMeta,
    globalCostmapBitmap,
    localCostmapMeta,
    localCostmapBitmap,
    robotPose,
    targetPose,
    trajectory,
    globalPath,
    localPath,
    liveScan2d,
    waypoints,
    pois,
    sceneOverlay,
    mapCalibration,
    discoveredObjects,
    draftPolygon,
    pickedPoiPose,
    draftFootprint,
    draftFootprintPolygon,
    poiTolerance,
    routePreviewPath,
    tourStops,
    layers,
    pickTool,
    sceneNodes3d,
    sceneNodeFilter,
    highlightedNodeIds,
    nodeScores,
    selectedNodeId,
  };

  const getSize = () => {
    const el = hostRef.current;
    return { w: Math.max(1, el?.clientWidth ?? 1), h: Math.max(1, el?.clientHeight ?? 1) };
  };

  const draw = useCallback(() => {
    rafRef.current = 0;
    const c = canvasRef.current;
    if (!c) return;
    const { w, h } = getSize();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
      c.width = Math.round(w * dpr);
      c.height = Math.round(h * dpr);
    }
    const ctx = c.getContext('2d');
    if (!ctx) return;

    const p = propsRef.current;
    const pal = p.darkMode ? DARK_SCENE : LIGHT_SCENE;
    const v = viewRef.current;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#070c16';
    ctx.fillRect(0, 0, w, h);

    const drawFootprint = ([x0, y0, x1, y1]: FootprintBounds) => {
      ctx.save();
      ctx.fillStyle = 'rgba(245,158,11,.19)';
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 1.7 / v.scale;
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.restore();
    };
    const drawFootprintPolygon = (poly: Array<[number, number]>, isDraft = false) => {
      if (poly.length === 0) return;
      const u = 1 / v.scale;
      if (poly.length >= 3) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(poly[0][0], poly[0][1]);
        for (let i = 1; i < poly.length; i++) {
          ctx.lineTo(poly[i][0], poly[i][1]);
        }
        ctx.closePath();
        ctx.fillStyle = 'rgba(245, 158, 11, 0.19)';
        ctx.fill();
        ctx.lineWidth = 1.7 * u;
        ctx.strokeStyle = '#f59e0b';
        if (isDraft) ctx.setLineDash([5 * u, 4 * u]);
        ctx.stroke();
        ctx.restore();
      } else {
        drawPolyline(poly, '#f59e0b', 1.8, [5, 4]);
      }
      if (isDraft) {
        if (p.pickTool === 'draw_device_poly' && cursorWorldRef.current) {
          const last = poly[poly.length - 1];
          drawPolyline([last, [cursorWorldRef.current.x, cursorWorldRef.current.y]], '#fbbf24', 1.5, [4, 4]);
        }
        for (const pt of poly) {
          ctx.save();
          ctx.translate(pt[0], pt[1]);
          ctx.beginPath();
          ctx.arc(0, 0, 4.5 * u, 0, Math.PI * 2);
          ctx.fillStyle = '#f59e0b';
          ctx.fill();
          ctx.restore();
        }
      }
    };
    const drawTolerance = (pose: RobotPose, radius = 0.45) => {
      if (!Number.isFinite(radius) || radius <= 0) return;
      ctx.save();
      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 1.6 / v.scale;
      ctx.setLineDash([5 / v.scale, 4 / v.scale]);
      ctx.beginPath();
      ctx.arc(pose.x, pose.y, radius, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.restore();
    };

    // World transform: meters, +y up, supporting viewport rotation around canvas center
    ctx.setTransform(dpr, 0, 0, dpr, (dpr * w) / 2, (dpr * h) / 2);
    ctx.rotate(v.angle);
    ctx.scale(v.scale, -v.scale);
    ctx.translate(-v.cx, -v.cy);

    // Always render subtle 1m metric reference grid & origin crosshair underneath map layers
    {
      const u = 1 / v.scale;
      const halfDiag = Math.hypot(w, h) / (2 * v.scale);
      const gx0 = Math.floor(v.cx - halfDiag);
      const gx1 = Math.ceil(v.cx + halfDiag);
      const gy0 = Math.floor(v.cy - halfDiag);
      const gy1 = Math.ceil(v.cy + halfDiag);
      ctx.save();
      ctx.lineWidth = 1 * u;
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.08)';
      ctx.beginPath();
      for (let x = gx0; x <= gx1; x += 1) {
        if (gx1 - gx0 > 120 && x % 5 !== 0) continue;
        ctx.moveTo(x, gy0);
        ctx.lineTo(x, gy1);
      }
      for (let y = gy0; y <= gy1; y += 1) {
        if (gy1 - gy0 > 120 && y % 5 !== 0) continue;
        ctx.moveTo(gx0, y);
        ctx.lineTo(gx1, y);
      }
      ctx.stroke();
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.30)';
      ctx.beginPath();
      ctx.moveTo(-0.35, 0);
      ctx.lineTo(0.35, 0);
      ctx.moveTo(0, -0.35);
      ctx.lineTo(0, 0.35);
      ctx.stroke();
      ctx.restore();
    }

    const getStyledGridSource = (bmp: ImageBitmap): CanvasImageSource => {
      const cached = styledGridRef.current;
      if (cached.src === bmp && cached.canvas) {
        return cached.canvas;
      }
      try {
        const off = document.createElement('canvas');
        off.width = bmp.width;
        off.height = bmp.height;
        const octx = off.getContext('2d');
        if (!octx) return bmp;
        octx.drawImage(bmp, 0, 0);
        const imgData = octx.getImageData(0, 0, bmp.width, bmp.height);
        const d = imgData.data;
        for (let i = 0; i < d.length; i += 4) {
          const r = d[i];
          const g = d[i + 1];
          const b = d[i + 2];
          if (Math.abs(r - g) <= 2 && Math.abs(g - b) <= 2) {
            if (r < 100) {
              // Occupied obstacle -> OpenLoong coral-red #f55c4c
              d[i] = 245;
              d[i + 1] = 92;
              d[i + 2] = 76;
              d[i + 3] = 255;
            } else if (r >= 225) {
              // Free navigable floor -> OpenLoong dark navy #1a2433
              d[i] = 26;
              d[i + 1] = 36;
              d[i + 2] = 51;
              d[i + 3] = 255;
            } else {
              // Unknown -> transparent so deep #070c16 background + metric grid show through
              d[i] = 0;
              d[i + 1] = 0;
              d[i + 2] = 0;
              d[i + 3] = 0;
            }
          }
        }
        octx.putImageData(imgData, 0, 0);
        styledGridRef.current = { src: bmp, canvas: off };
        return off;
      } catch {
        return bmp;
      }
    };

    const drawGridLayer = (
      meta: { resolution: number; width: number; height: number; origin: [number, number, number] } | null,
      bmp: ImageBitmap | null,
      alpha = 1.0,
      restyleDarkPlanning = false
    ) => {
      if (!meta || !bmp || bmp.width === 0 || bmp.height === 0) return;
      const res = meta.resolution;
      const [ox, oy, yaw] = meta.origin;
      const mw = meta.width * res;
      const mh = meta.height * res;
      ctx.save();
      try {
        ctx.globalAlpha = alpha;
        ctx.translate(ox, oy);
        ctx.rotate(yaw);
        ctx.translate(0, mh);
        ctx.scale(1, -1);
        ctx.imageSmoothingEnabled = false;
        const src = restyleDarkPlanning ? getStyledGridSource(bmp) : bmp;
        ctx.drawImage(src, 0, 0, mw, mh);
      } catch {
        // Ignore transiently detached ImageBitmap during refresh swap
      } finally {
        ctx.restore();
      }
    };

    const hasAvailableGrid = Boolean(
      p.gridBitmap && p.gridMeta && p.gridMeta.available !== false && p.gridMeta.source !== 'projected_empty'
    );
    if (p.layers.grid2d && hasAvailableGrid) {
      drawGridLayer(p.gridMeta, p.gridBitmap, 1.0, true);
    }

    // Optional registered 18F architectural floor-plan overlay (strictly uniform similarity)
    if (p.layers.floorPlan18F !== false && p.mapCalibration?.calibrated) {
      const cal = p.mapCalibration;
      const alpha = typeof cal.overlay_opacity === 'number' ? cal.overlay_opacity : 0.42;
      ctx.save();
      ctx.globalAlpha = Math.max(0.08, Math.min(0.92, alpha));
      for (const room of Object.values(FLOOR_18F_ROOMS)) {
        const p0 = mapSvgToWorld(room.x, room.y, cal);
        const p1 = mapSvgToWorld(room.x + room.w, room.y, cal);
        const p2 = mapSvgToWorld(room.x + room.w, room.y + room.h, cal);
        const p3 = mapSvgToWorld(room.x, room.y + room.h, cal);
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.lineTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.lineTo(p3.x, p3.y);
        ctx.closePath();
        ctx.fillStyle = p.darkMode ? 'rgba(6, 182, 212, 0.08)' : 'rgba(8, 145, 178, 0.08)';
        ctx.fill();
        ctx.lineWidth = 1.5 / v.scale;
        ctx.strokeStyle = p.darkMode ? 'rgba(34, 211, 238, 0.72)' : 'rgba(14, 116, 144, 0.68)';
        ctx.stroke();

        const lbl = mapSvgToWorld(room.labelX, room.labelY, cal);
        ctx.save();
        ctx.translate(lbl.x, lbl.y);
        ctx.scale(1 / v.scale, -1 / v.scale);
        ctx.rotate(-v.angle);
        ctx.font = '700 10px ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = p.darkMode ? 'rgba(103, 232, 249, 0.85)' : 'rgba(15, 23, 42, 0.78)';
        ctx.fillText(room.roomId, 0, 0);
        ctx.restore();
      }
      ctx.restore();
    }

    if (p.layers.globalCostmap) {
      drawGridLayer(p.globalCostmapMeta, p.globalCostmapBitmap, 0.92, false);
    }
    if (p.layers.localCostmap && p.localCostmapMeta && p.localCostmapBitmap) {
      drawGridLayer(p.localCostmapMeta, p.localCostmapBitmap, 0.9, false);
      // Draw crisp RViz rolling local costmap bounding frame
      const lm = p.localCostmapMeta;
      const [lox, loy, lyaw] = lm.origin;
      const lmw = lm.width * lm.resolution;
      const lmh = lm.height * lm.resolution;
      ctx.save();
      ctx.translate(lox, loy);
      ctx.rotate(lyaw);
      ctx.strokeStyle = 'rgba(6, 182, 212, 0.85)';
      ctx.lineWidth = 1.6 / v.scale;
      ctx.setLineDash([6 / v.scale, 4 / v.scale]);
      ctx.strokeRect(0, 0, lmw, lmh);
      ctx.setLineDash([]);
      ctx.restore();
    }

    // Map origin TF axes (map frame: red X, green Y)
    if (p.layers.tf || p.layers.axes) {
      const u = 1 / v.scale;
      ctx.save();
      ctx.lineWidth = 2 * u;
      ctx.strokeStyle = '#ef4444';
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(1.2, 0);
      ctx.stroke();
      ctx.strokeStyle = '#22c55e';
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(0, 1.2);
      ctx.stroke();
      ctx.scale(u, -u);
      ctx.rotate(-v.angle);
      ctx.font = '600 10px ui-monospace, monospace';
      ctx.fillStyle = p.darkMode ? '#cbd5e1' : '#334155';
      ctx.fillText('map', 4, -4);
      ctx.restore();
    }

    // Live 2D laser scan points (OpenLoong-style crisp sky-blue dots)
    if (p.layers.liveScan && p.liveScan2d.length > 0) {
      ctx.fillStyle = '#38bdf8';
      const r = 3.0 / v.scale;
      for (const sp of p.liveScan2d) {
        ctx.fillRect(sp[0] - r / 2, sp[1] - r / 2, r, r);
      }
    }

    const drawPolyline = (pts: number[][], color: string, px: number, dash: number[] = []) => {
      if (pts.length < 2) return;
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.strokeStyle = color;
      ctx.lineWidth = px / v.scale;
      ctx.setLineDash(dash.map((d) => d / v.scale));
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.stroke();
      ctx.setLineDash([]);
    };

    const drawArrow = (x: number, y: number, yaw: number, color: string) => {
      const u = 1 / v.scale;
      ctx.save();
      ctx.translate(x, y);
      ctx.beginPath();
      ctx.arc(0, 0, 7 * u, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
      ctx.lineWidth = 2.5 * u;
      ctx.strokeStyle = color;
      ctx.stroke();
      ctx.rotate(yaw);
      ctx.beginPath();
      ctx.moveTo(7 * u, 0);
      ctx.lineTo(28 * u, 0);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(34 * u, 0);
      ctx.lineTo(24 * u, 6 * u);
      ctx.lineTo(24 * u, -6 * u);
      ctx.closePath();
      ctx.fillStyle = color;
      ctx.fill();
      ctx.restore();
    };

    // Scene Room Polygons, Standby/Welcome Anchors & Device POIs
    if (p.layers.annotations && p.sceneOverlay) {
      const u = 1 / v.scale;
      for (const rm of p.sceneOverlay.rooms || []) {
        if (rm.polygon && rm.polygon.length >= 3) {
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(rm.polygon[0][0], rm.polygon[0][1]);
          for (let i = 1; i < rm.polygon.length; i++) {
            ctx.lineTo(rm.polygon[i][0], rm.polygon[i][1]);
          }
          ctx.closePath();
          ctx.fillStyle = 'rgba(6, 182, 212, 0.14)';
          ctx.fill();
          ctx.lineWidth = 1.6 * u;
          ctx.strokeStyle = 'rgba(6, 182, 212, 0.78)';
          ctx.stroke();
          ctx.restore();
        }
        const hasCalibPos =
          rm.entry_anchor &&
          (Math.abs(rm.entry_anchor.x) > 1e-3 ||
            Math.abs(rm.entry_anchor.y) > 1e-3 ||
            (rm.polygon && rm.polygon.length >= 3));
        if (hasCalibPos && rm.entry_anchor) {
          ctx.save();
          ctx.translate(rm.entry_anchor.x, rm.entry_anchor.y);
          ctx.scale(u, -u);
          ctx.rotate(-v.angle);
          ctx.font = '600 10px ui-sans-serif, system-ui';
          ctx.textAlign = 'center';
          ctx.fillStyle = '#bae6fd';
          ctx.fillText(`${rm.room_id} ${rm.name}`, 0, -4);
          ctx.restore();
        }
      }
      for (const dv of p.sceneOverlay.devices || []) {
        if (dv.footprint_polygon && dv.footprint_polygon.length >= 3) {
          drawFootprintPolygon(dv.footprint_polygon, false);
          if (dv.pose) drawTolerance(dv.pose, dv.arrival_tolerance_m);
        } else if (dv.footprint_bounds?.length === 4) {
          drawFootprint(dv.footprint_bounds);
          if (dv.pose) drawTolerance(dv.pose, dv.arrival_tolerance_m);
        }
        if (!dv.pose) continue;
        ctx.save();
        ctx.translate(dv.pose.x, dv.pose.y);
        ctx.beginPath();
        ctx.arc(0, 0, 4.8 * u, 0, Math.PI * 2);
        ctx.fillStyle = '#10b981';
        ctx.fill();
        ctx.lineWidth = 1.6 * u;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();
        ctx.save();
        ctx.rotate(dv.pose.yaw || 0);
        ctx.beginPath();
        ctx.moveTo(4.8 * u, 0);
        ctx.lineTo(13 * u, 0);
        ctx.lineWidth = 1.8 * u;
        ctx.strokeStyle = '#10b981';
        ctx.stroke();
        ctx.restore();
        ctx.scale(u, -u);
        ctx.rotate(-v.angle);
        ctx.font = '600 11px ui-sans-serif, system-ui';
        ctx.fillStyle = '#a7f3d0';
        ctx.fillText(dv.name, 9, 3);
        ctx.restore();
      }
      if (p.sceneOverlay.welcome_point) {
        const wp = p.sceneOverlay.welcome_point;
        ctx.save();
        ctx.translate(wp.x, wp.y);
        ctx.beginPath();
        ctx.arc(0, 0, 6.2 * u, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(6, 182, 212, 0.25)';
        ctx.fill();
        ctx.lineWidth = 2 * u;
        ctx.strokeStyle = '#06b6d4';
        ctx.stroke();
        ctx.save();
        ctx.rotate(wp.yaw || 0);
        ctx.beginPath();
        ctx.moveTo(6.2 * u, 0);
        ctx.lineTo(14 * u, 0);
        ctx.stroke();
        ctx.restore();
        ctx.scale(u, -u);
        ctx.rotate(-v.angle);
        ctx.font = '700 10px ui-sans-serif';
        ctx.fillStyle = '#06b6d4';
        ctx.fillText('迎宾点', 14, -5);
        ctx.restore();
      }
      if (p.sceneOverlay.standby_point) {
        const sb = p.sceneOverlay.standby_point;
        ctx.save();
        ctx.translate(sb.x, sb.y);
        ctx.beginPath();
        ctx.arc(0, 0, 6.5 * u, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(245, 158, 11, 0.25)';
        ctx.fill();
        ctx.lineWidth = 2 * u;
        ctx.strokeStyle = '#f59e0b';
        ctx.stroke();
        ctx.save();
        ctx.rotate(sb.yaw || 0);
        ctx.beginPath();
        ctx.moveTo(6.5 * u, 0);
        ctx.lineTo(15 * u, 0);
        ctx.stroke();
        ctx.restore();
        ctx.scale(u, -u);
        ctx.rotate(-v.angle);
        ctx.font = '700 10px ui-sans-serif';
        ctx.fillStyle = '#f59e0b';
        ctx.fillText('待机位', 14, 12);
        ctx.restore();
      }
    }

    // Open-vocabulary discovered object candidates (gated by explicit semanticLabels toggle so 2D map stays crisp)
    if (p.layers.semanticLabels && p.discoveredObjects.length > 0) {
      const u = 1 / v.scale;
      for (const obj of p.discoveredObjects) {
        const promoted = Boolean(obj.promoted_poi_id);
        ctx.save();
        ctx.translate(obj.world_x, obj.world_y);
        const s = 5.5 * u;
        ctx.beginPath();
        ctx.moveTo(0, s);
        ctx.lineTo(s, 0);
        ctx.lineTo(0, -s);
        ctx.lineTo(-s, 0);
        ctx.closePath();
        ctx.fillStyle = promoted ? 'rgba(16, 185, 129, 0.30)' : 'rgba(168, 85, 247, 0.32)';
        ctx.fill();
        ctx.lineWidth = 1.8 * u;
        ctx.strokeStyle = promoted ? '#10b981' : '#a855f7';
        ctx.stroke();
        ctx.scale(u, -u);
        ctx.rotate(-v.angle);
        ctx.font = '600 9.5px ui-sans-serif, system-ui';
        ctx.fillStyle = promoted
          ? p.darkMode
            ? '#6ee7b7'
            : '#047857'
          : p.darkMode
            ? '#e9d5ff'
            : '#6b21a8';
        ctx.fillText(
          `${promoted ? '✓' : '◆'} ${obj.label}`,
          8,
          3
        );
        ctx.restore();
      }
    }

    // M2 3D Scene Graph nodes (verified_poi + open_vocab_3d + semantic search highlights)
    if (p.sceneNodes3d.length > 0) {
      const u = 1 / v.scale;
      const visibleNodes = filterSceneNodes3D(p.sceneNodes3d, p.sceneNodeFilter);
      const highlightedSet = new Set(p.highlightedNodeIds);
      for (const node of visibleNodes) {
        const kind = getSceneNodeKind(node);
        const { x, y, yaw } = getSceneNodeCoords(node);
        const isHighlighted = highlightedSet.has(node.node_id);
        const isSelected = p.selectedNodeId === node.node_id;
        const score = p.nodeScores[node.node_id];
        const displayName = getSceneNodeDisplayName(node);

        if (kind === 'verified_poi') {
          // Optional footprint outline for verified POI
          if (node.footprint_polygon && node.footprint_polygon.length >= 3) {
            ctx.save();
            ctx.beginPath();
            ctx.moveTo(node.footprint_polygon[0][0], node.footprint_polygon[0][1]);
            for (let i = 1; i < node.footprint_polygon.length; i++) {
              ctx.lineTo(node.footprint_polygon[i][0], node.footprint_polygon[i][1]);
            }
            ctx.closePath();
            ctx.fillStyle = 'rgba(6, 182, 212, 0.14)';
            ctx.fill();
            ctx.lineWidth = 1.5 * u;
            ctx.strokeStyle = '#06b6d4';
            ctx.stroke();
            ctx.restore();
          } else if (node.footprint_bounds?.length === 4) {
            const [bx0, by0, bx1, by1] = node.footprint_bounds;
            ctx.save();
            ctx.fillStyle = 'rgba(6, 182, 212, 0.14)';
            ctx.strokeStyle = '#06b6d4';
            ctx.lineWidth = 1.5 * u;
            ctx.fillRect(bx0, by0, bx1 - bx0, by1 - by0);
            ctx.strokeRect(bx0, by0, bx1 - bx0, by1 - by0);
            ctx.restore();
          }

          if (isHighlighted || isSelected) {
            ctx.save();
            ctx.translate(x, y);
            ctx.beginPath();
            ctx.arc(0, 0, (isSelected ? 15 : 13.5) * u, 0, Math.PI * 2);
            ctx.fillStyle = isHighlighted ? 'rgba(34, 211, 238, 0.24)' : 'rgba(255, 255, 255, 0.16)';
            ctx.fill();
            ctx.lineWidth = 2.2 * u;
            ctx.strokeStyle = isSelected ? '#ffffff' : '#22d3ee';
            ctx.stroke();
            ctx.restore();
          }

          // Solid emerald/cyan marker with heading arrow
          ctx.save();
          ctx.translate(x, y);
          ctx.beginPath();
          ctx.arc(0, 0, 6 * u, 0, Math.PI * 2);
          ctx.fillStyle = '#06b6d4';
          ctx.fill();
          ctx.lineWidth = 1.8 * u;
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();

          ctx.save();
          ctx.rotate(yaw);
          ctx.beginPath();
          ctx.moveTo(6 * u, 0);
          ctx.lineTo(15 * u, 0);
          ctx.lineWidth = 2 * u;
          ctx.strokeStyle = '#10b981';
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(19 * u, 0);
          ctx.lineTo(13 * u, 3.5 * u);
          ctx.lineTo(13 * u, -3.5 * u);
          ctx.closePath();
          ctx.fillStyle = '#10b981';
          ctx.fill();
          ctx.restore();

          ctx.scale(u, -u);
          ctx.rotate(-v.angle);
          ctx.font = isHighlighted || isSelected ? '700 11px ui-sans-serif, system-ui' : '600 10.5px ui-sans-serif, system-ui';
          ctx.fillStyle = '#67e8f9';
          ctx.fillText(displayName, 11, -3);
          if (isHighlighted && typeof score === 'number' && Number.isFinite(score)) {
            const badge = `${Math.round(score * 100)}%`;
            const bw = Math.max(28, badge.length * 6.5 + 8);
            ctx.fillStyle = 'rgba(8, 145, 178, 0.92)';
            ctx.beginPath();
            ctx.roundRect(11, 2, bw, 14, 4);
            ctx.fill();
            ctx.font = '700 9.5px ui-monospace, monospace';
            ctx.fillStyle = '#ffffff';
            ctx.fillText(badge, 15, 12);
          }
          ctx.restore();
        } else {
          // open_vocab_3d: dashed amber circle/box + dashed line to safe_standpoint
          const standpoint = getSceneNodeSafeStandpoint(node);
          if (standpoint) {
            drawPolyline(
              [
                [x, y],
                [standpoint.x, standpoint.y],
              ],
              'rgba(245, 158, 11, 0.82)',
              1.6,
              [5, 4]
            );
            ctx.save();
            ctx.translate(standpoint.x, standpoint.y);
            ctx.beginPath();
            ctx.arc(0, 0, 4.5 * u, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(245, 158, 11, 0.28)';
            ctx.fill();
            ctx.lineWidth = 1.6 * u;
            ctx.strokeStyle = '#fbbf24';
            ctx.stroke();
            ctx.rotate(standpoint.yaw);
            ctx.beginPath();
            ctx.moveTo(4.5 * u, 0);
            ctx.lineTo(11 * u, 0);
            ctx.lineWidth = 1.6 * u;
            ctx.strokeStyle = '#fbbf24';
            ctx.stroke();
            ctx.restore();
          }

          if (isHighlighted || isSelected) {
            ctx.save();
            ctx.translate(x, y);
            ctx.beginPath();
            ctx.arc(0, 0, (isSelected ? 15.5 : 14) * u, 0, Math.PI * 2);
            ctx.fillStyle = isHighlighted ? 'rgba(250, 204, 21, 0.22)' : 'rgba(255, 255, 255, 0.16)';
            ctx.fill();
            ctx.lineWidth = 2.2 * u;
            ctx.strokeStyle = isSelected ? '#ffffff' : '#facc15';
            ctx.stroke();
            ctx.restore();
          }

          // Optional 3D bbox footprint in dashed amber
          const boxSize = node.bbox_3d?.size;
          if (boxSize && boxSize.length >= 2 && boxSize[0] > 0.08 && boxSize[1] > 0.08) {
            const bw = Math.min(4, Math.max(0.24, boxSize[0]));
            const bh = Math.min(4, Math.max(0.24, boxSize[1]));
            ctx.save();
            ctx.translate(x, y);
            ctx.rotate(yaw);
            ctx.fillStyle = 'rgba(245, 158, 11, 0.15)';
            ctx.strokeStyle = '#f59e0b';
            ctx.lineWidth = 1.6 * u;
            ctx.setLineDash([4 * u, 3 * u]);
            ctx.fillRect(-bw / 2, -bh / 2, bw, bh);
            ctx.strokeRect(-bw / 2, -bh / 2, bw, bh);
            ctx.restore();
          }

          // Dashed amber circle marker
          ctx.save();
          ctx.translate(x, y);
          ctx.beginPath();
          ctx.arc(0, 0, 7.5 * u, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(245, 158, 11, 0.22)';
          ctx.fill();
          ctx.lineWidth = 1.8 * u;
          ctx.strokeStyle = '#f59e0b';
          ctx.setLineDash([4 * u, 3 * u]);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.arc(0, 0, 2.4 * u, 0, Math.PI * 2);
          ctx.fillStyle = '#fbbf24';
          ctx.fill();

          ctx.scale(u, -u);
          ctx.rotate(-v.angle);
          ctx.font = isHighlighted || isSelected ? '700 11px ui-sans-serif, system-ui' : '600 10.5px ui-sans-serif, system-ui';
          ctx.fillStyle = '#fcd34d';
          ctx.fillText(displayName, 11, -3);
          if (isHighlighted && typeof score === 'number' && Number.isFinite(score)) {
            const badge = `${Math.round(score * 100)}%`;
            const bw = Math.max(28, badge.length * 6.5 + 8);
            ctx.fillStyle = 'rgba(217, 119, 6, 0.94)';
            ctx.beginPath();
            ctx.roundRect(11, 2, bw, 14, 4);
            ctx.fill();
            ctx.font = '700 9.5px ui-monospace, monospace';
            ctx.fillStyle = '#ffffff';
            ctx.fillText(badge, 15, 12);
          }
          ctx.restore();
        }
      }
    }

    // Active polygon being drawn
    if (p.draftPolygon.length > 0) {
      const u = 1 / v.scale;
      drawPolyline(p.draftPolygon, '#38bdf8', 2.2, [5, 4]);
      if (p.draftPolygon.length >= 3) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(p.draftPolygon[0][0], p.draftPolygon[0][1]);
        for (let i = 1; i < p.draftPolygon.length; i++) {
          ctx.lineTo(p.draftPolygon[i][0], p.draftPolygon[i][1]);
        }
        ctx.closePath();
        ctx.fillStyle = 'rgba(56, 189, 248, 0.16)';
        ctx.fill();
        ctx.restore();
      }
      for (const pt of p.draftPolygon) {
        ctx.save();
        ctx.translate(pt[0], pt[1]);
        ctx.beginPath();
        ctx.arc(0, 0, 4.5 * u, 0, Math.PI * 2);
        ctx.fillStyle = '#38bdf8';
        ctx.fill();
        ctx.restore();
      }
    }

    if (p.draftFootprintPolygon.length > 0) {
      drawFootprintPolygon(p.draftFootprintPolygon, p.pickTool === 'draw_device_poly');
    } else if (p.draftFootprint) {
      drawFootprint(p.draftFootprint);
    }
    if (boxRef.current && cursorWorldRef.current) {
      const a = boxRef.current;
      const b = cursorWorldRef.current;
      drawFootprint([Math.min(a.x, b.x), Math.min(a.y, b.y), Math.max(a.x, b.x), Math.max(a.y, b.y)]);
    }
    if (p.pickedPoiPose) {
      drawArrow(p.pickedPoiPose.x, p.pickedPoiPose.y, p.pickedPoiPose.yaw, '#10b981');
      if (p.draftFootprint || p.draftFootprintPolygon.length >= 3) drawTolerance(p.pickedPoiPose, p.poiTolerance);
    }

    // Trajectory + Global Plan + Local Plan
    if (p.layers.trail) {
      drawPolyline(
        p.trajectory.map((pt) => [pt[0], pt[1]]),
        p.darkMode ? '#60a5fa' : '#2563eb',
        2.5
      );
    }
    if (p.layers.globalPath && p.globalPath.length >= 2) {
      drawPolyline(
        p.globalPath.map((pt) => [pt[0], pt[1]]),
        '#2a78d6',
        3.0
      );
    }
    if (p.layers.localPath && p.localPath.length >= 2) {
      drawPolyline(
        p.localPath.map((pt) => [pt[0], pt[1]]),
        '#eb6834',
        2.8,
        [6, 4]
      );
    }

    // Fallback POIs
    if (p.layers.annotations && !p.sceneOverlay) {
      for (const poi of p.pois) {
        if (poi.kind === 'room_door') continue;
        const u = 1 / v.scale;
        ctx.save();
        ctx.translate(poi.pose.x, poi.pose.y);
        ctx.beginPath();
        ctx.arc(0, 0, 4.5 * u, 0, Math.PI * 2);
        ctx.fillStyle = poi.kind === 'device' ? '#f59e0b' : '#38bdf8';
        ctx.fill();
        ctx.restore();
      }
    }

    if (p.routePreviewPath.length >= 2) {
      drawPolyline(p.routePreviewPath, '#0ea5e9', 3.2, [8, 4]);
      const u = 1 / v.scale;
      const step = Math.max(1, Math.floor(p.routePreviewPath.length / 8));
      for (let i = 1; i < p.routePreviewPath.length; i += step) {
        const [x0, y0] = p.routePreviewPath[i - 1];
        const [x1, y1] = p.routePreviewPath[i];
        if (Math.hypot(x1 - x0, y1 - y0) * v.scale < 18) continue;
        const mx = (x0 + x1) * 0.5;
        const my = (y0 + y1) * 0.5;
        const ang = Math.atan2(y1 - y0, x1 - x0);
        ctx.save();
        ctx.translate(mx, my);
        ctx.rotate(ang);
        ctx.beginPath();
        ctx.moveTo(6 * u, 0);
        ctx.lineTo(-4 * u, 4 * u);
        ctx.lineTo(-4 * u, -4 * u);
        ctx.closePath();
        ctx.fillStyle = '#38bdf8';
        ctx.fill();
        ctx.restore();
      }
    }
    if (p.tourStops.length > 0) {
      const u = 1 / v.scale;
      p.tourStops.forEach((st, idx) => {
        const color =
          st.status === 'done'
            ? '#10b981'
            : st.status === 'active'
              ? '#f59e0b'
              : st.status === 'skipped'
                ? '#64748b'
                : '#0284c7';
        ctx.save();
        ctx.translate(st.x, st.y);
        if (st.status === 'active') {
          ctx.beginPath();
          ctx.arc(0, 0, 14 * u, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(245, 158, 11, 0.22)';
          ctx.fill();
        }
        ctx.beginPath();
        ctx.arc(0, 0, 9.5 * u, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.lineWidth = 2 * u;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();
        ctx.scale(u, -u);
        ctx.rotate(-v.angle);
        ctx.fillStyle = '#ffffff';
        ctx.font = '700 10px ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(st.status === 'done' ? '✓' : String(idx + 1), 0, 0.5);
        ctx.restore();
      });
    }

    // Waypoints
    const wps = p.waypoints.filter((wp) => typeof wp.x === 'number' && typeof wp.y === 'number');
    if (wps.length > 0) {
      drawPolyline(
        wps.map((wp) => [wp.x!, wp.y!]),
        'rgba(14, 165, 233, 0.75)',
        2,
        [6, 4]
      );
      wps.forEach((wp, idx) => {
        const u = 1 / v.scale;
        ctx.save();
        ctx.translate(wp.x!, wp.y!);
        ctx.beginPath();
        ctx.arc(0, 0, 9 * u, 0, Math.PI * 2);
        ctx.fillStyle = '#0891b2';
        ctx.fill();
        ctx.scale(u, -u);
        ctx.rotate(-v.angle);
        ctx.fillStyle = '#ffffff';
        ctx.font = '700 10px ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(idx + 1), 0, 0.5);
        ctx.restore();
      });
    }

    // Active target
    if (p.targetPose) {
      drawArrow(p.targetPose.x, p.targetPose.y, p.targetPose.yaw, TOOL_COLOR.nav_goal);
    }

    // Robot pose marker (subtle E1R forward FOV cone + white rounded rect + accent chevron)
    if (p.robotPose) {
      const { x, y, yaw } = p.robotPose;
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(yaw);
      ctx.fillStyle = 'rgba(56, 189, 248, 0.12)';
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.arc(0, 0, 2.0, -0.6, 0.6);
      ctx.closePath();
      ctx.fill();
      const k = Math.max(1, 14 / (0.5 * v.scale));
      ctx.scale(k, k);
      ctx.beginPath();
      ctx.roundRect(-0.28, -0.21, 0.56, 0.42, 0.08);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
      ctx.lineWidth = 2 / (v.scale * k);
      ctx.strokeStyle = pal.robotAccent;
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0.22, 0);
      ctx.lineTo(-0.06, 0.13);
      ctx.lineTo(0.02, 0);
      ctx.lineTo(-0.06, -0.13);
      ctx.closePath();
      ctx.fillStyle = pal.robotAccent;
      ctx.fill();
      if (p.layers.tf || p.layers.axes) {
        ctx.lineWidth = 2 / (v.scale * k);
        ctx.strokeStyle = '#ef4444';
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(0.65, 0);
        ctx.stroke();
        ctx.strokeStyle = '#22c55e';
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(0, 0.65);
        ctx.stroke();
      }
      ctx.restore();
    }

    if (placingRef.current) {
      if (placingRef.current.tool === 'pick_poi' && (p.draftFootprint || p.draftFootprintPolygon.length >= 3)) {
        drawTolerance(placingRef.current, p.poiTolerance);
      }
      drawArrow(
        placingRef.current.x,
        placingRef.current.y,
        placingRef.current.yaw,
        TOOL_COLOR[placingRef.current.tool] || '#16a34a'
      );
    }
  }, []);

  const requestDraw = useCallback(() => {
    if (!rafRef.current) {
      rafRef.current = requestAnimationFrame(draw);
    }
  }, [draw]);

  const fitView = useCallback(() => {
    const m = propsRef.current.gridMeta;
    const { w, h } = getSize();
    const hasAvail = Boolean(
      m && propsRef.current.gridBitmap && m.available !== false && m.source !== 'projected_empty'
    );
    if (hasAvail && m) {
      const [ox, oy] = m.origin;
      const mw = m.width * m.resolution;
      const mh = m.height * m.resolution;
      viewRef.current.cx = ox + mw / 2;
      viewRef.current.cy = oy + mh / 2;
      viewRef.current.scale = Math.max(4, Math.min(w / mw, h / mh) * 0.9);
      requestDraw();
      return;
    }
    const pts: Array<[number, number]> = [];
    for (const sp of propsRef.current.liveScan2d || []) pts.push([sp[0], sp[1]]);
    const ov = propsRef.current.sceneOverlay;
    if (ov?.standby_point) pts.push([ov.standby_point.x, ov.standby_point.y]);
    if (ov?.welcome_point) pts.push([ov.welcome_point.x, ov.welcome_point.y]);
    for (const rm of ov?.rooms || []) {
      if (rm.entry_anchor) pts.push([rm.entry_anchor.x, rm.entry_anchor.y]);
      for (const polyPt of rm.polygon || []) pts.push(polyPt);
    }
    for (const dv of ov?.devices || []) {
      if (dv.pose) pts.push([dv.pose.x, dv.pose.y]);
    }
    for (const st of propsRef.current.tourStops || []) pts.push([st.x, st.y]);
    for (const node of propsRef.current.sceneNodes3d || []) {
      const c = getSceneNodeCoords(node);
      pts.push([c.x, c.y]);
    }
    if (propsRef.current.robotPose) pts.push([propsRef.current.robotPose.x, propsRef.current.robotPose.y]);
    if (pts.length >= 2) {
      const xs = pts.map((p) => p[0]);
      const ys = pts.map((p) => p[1]);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);
      const spanX = Math.max(6, maxX - minX + 2.5);
      const spanY = Math.max(6, maxY - minY + 2.5);
      viewRef.current.cx = (minX + maxX) * 0.5;
      viewRef.current.cy = (minY + maxY) * 0.5;
      viewRef.current.scale = Math.max(4, Math.min(w / spanX, h / spanY) * 0.85);
    }
    requestDraw();
  }, [requestDraw]);

  useEffect(() => {
    const ovCount =
      (sceneOverlay?.rooms?.length || 0) +
      (sceneOverlay?.devices?.length || 0) +
      (tourStops?.length || 0) +
      sceneNodes3d.length;
    const hasAvail = Boolean(
      gridBitmap && gridMeta && gridMeta.available !== false && gridMeta.source !== 'projected_empty'
    );
    const key = hasAvail && gridMeta
      ? `${gridMeta.width}x${gridMeta.height}:${gridMeta.source}`
      : ovCount > 0
        ? `overlay:${ovCount}`
        : liveScan2d.length > 0
          ? 'live_scan'
          : '';
    if (key && key !== fittedRef.current) {
      fittedRef.current = key;
      fitView();
    } else {
      requestDraw();
    }
  }, [gridMeta, gridBitmap, sceneOverlay, tourStops, liveScan2d.length, fitView, requestDraw]);

  useEffect(() => {
    requestDraw();
  }, [
    darkMode,
    robotPose,
    targetPose,
    trajectory,
    globalPath,
    localPath,
    liveScan2d,
    globalCostmapMeta,
    globalCostmapBitmap,
    localCostmapMeta,
    localCostmapBitmap,
    sceneOverlay,
    discoveredObjects,
    draftPolygon,
    pickedPoiPose,
    draftFootprint,
    draftFootprintPolygon,
    poiTolerance,
    routePreviewPath,
    tourStops,
    layers,
    waypoints,
    pois,
    pickTool,
    sceneNodes3d,
    sceneNodeFilter,
    highlightedNodeIds,
    nodeScores,
    selectedNodeId,
    requestDraw,
  ]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const obs = new ResizeObserver(() => requestDraw());
    obs.observe(host);
    return () => {
      obs.disconnect();
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [requestDraw]);

  const updateCursorReadout = useCallback((pt: { x: number; y: number } | null) => {
    const el = cursorLabelRef.current;
    if (!el) return;
    const m = propsRef.current.gridMeta;
    const hasAvail = Boolean(m && m.available !== false && m.source !== 'projected_empty');
    const prefix = pt ? `x=${pt.x.toFixed(2)}m, y=${pt.y.toFixed(2)}m` : '2D 规划图';
    const suffix = hasAvail && m ? ` · ${m.width}×${m.height} (${m.resolution}m/格)` : ' · 待建图';
    el.textContent = `${prefix}${suffix}`;
  }, []);

  useEffect(() => {
    updateCursorReadout(cursorWorldRef.current);
  }, [gridMeta, updateCursorReadout]);

  const toWorld = (clientX: number, clientY: number) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return { x: 0, y: 0 };
    const { w, h } = getSize();
    const v = viewRef.current;
    const sx = clientX - rect.left - w / 2;
    const sy = clientY - rect.top - h / 2;
    const c = Math.cos(-v.angle);
    const s = Math.sin(-v.angle);
    const rx = sx * c - sy * s;
    const ry = sx * s + sy * c;
    return {
      x: v.cx + rx / v.scale,
      y: v.cy - ry / v.scale,
    };
  };

  const isNavPan = pickTool === 'rotate' || pickTool === 'pan';

  const zoomStep = (factor: number) => {
    viewRef.current.scale = Math.min(250, Math.max(2, viewRef.current.scale * factor));
    requestDraw();
  };

  const rotateByDeg = (deltaDeg: number) => {
    const next = viewRef.current.angle + (deltaDeg * Math.PI) / 180;
    viewRef.current.angle = next;
    const normalized = ((((next * 180) / Math.PI) % 360) + 360) % 360;
    setViewAngleDeg(Math.round(normalized));
    requestDraw();
  };

  const resetRotation = () => {
    viewRef.current.angle = 0;
    setViewAngleDeg(0);
    requestDraw();
  };

  return (
    <div ref={hostRef} className="relative w-full h-full min-h-[300px] select-none overflow-hidden">
      <canvas
        ref={canvasRef}
        onContextMenu={(e) => e.preventDefault()}
        className={`w-full h-full block ${isNavPan ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'}`}
        data-testid="occupancy-grid-canvas"
        style={{ touchAction: 'none' }}
        onPointerDown={(e) => {
          (e.currentTarget as Element).setPointerCapture(e.pointerId);
          if (e.button === 2 || (isNavPan && e.shiftKey)) {
            dragRef.current = {
              x: e.clientX,
              y: e.clientY,
              cx: viewRef.current.cx,
              cy: viewRef.current.cy,
              angle: viewRef.current.angle,
              mode: 'rotate',
            };
            return;
          }
          if (!isNavPan && e.button === 0) {
            const p = toWorld(e.clientX, e.clientY);
            if (pickTool === 'draw_device') {
              boxRef.current = p;
              cursorWorldRef.current = p;
              requestDraw();
              return;
            }
            if (INSTANT_CLICK_TOOLS.has(pickTool)) {
              onPickPose?.(pickTool, {
                x: Math.round(p.x * 1000) / 1000,
                y: Math.round(p.y * 1000) / 1000,
                yaw: robotPose?.yaw ?? 0,
              });
              return;
            }
            placingRef.current = { tool: pickTool, x: p.x, y: p.y, yaw: robotPose?.yaw ?? 0 };
            requestDraw();
            return;
          }
          dragRef.current = {
            x: e.clientX,
            y: e.clientY,
            cx: viewRef.current.cx,
            cy: viewRef.current.cy,
            angle: viewRef.current.angle,
            mode: 'pan',
          };
        }}
        onPointerMove={(e) => {
          const p = toWorld(e.clientX, e.clientY);
          cursorWorldRef.current = p;
          updateCursorReadout(p);
          if (boxRef.current) {
            requestDraw();
            return;
          }
          if (pickTool === 'draw_device_poly' && propsRef.current.draftFootprintPolygon.length > 0) {
            requestDraw();
          }
          if (placingRef.current) {
            if (Math.hypot(p.x - placingRef.current.x, p.y - placingRef.current.y) * viewRef.current.scale > 6) {
              placingRef.current.yaw = Math.atan2(p.y - placingRef.current.y, p.x - placingRef.current.x);
            }
            requestDraw();
            return;
          }
          if (!dragRef.current) return;
          if (dragRef.current.mode === 'rotate') {
            const next = dragRef.current.angle + (e.clientX - dragRef.current.x) * 0.008;
            viewRef.current.angle = next;
            const normalized = ((((next * 180) / Math.PI) % 360) + 360) % 360;
            setViewAngleDeg(Math.round(normalized));
            requestDraw();
            return;
          }
          const v = viewRef.current;
          const dx = e.clientX - dragRef.current.x;
          const dy = e.clientY - dragRef.current.y;
          const c = Math.cos(-v.angle);
          const s = Math.sin(-v.angle);
          v.cx = dragRef.current.cx - (dx * c - dy * s) / v.scale;
          v.cy = dragRef.current.cy + (dx * s + dy * c) / v.scale;
          requestDraw();
        }}
        onPointerUp={(e) => {
          if (boxRef.current) {
            const a = boxRef.current;
            const b = toWorld(e.clientX, e.clientY);
            boxRef.current = null;
            requestDraw();
            if (Math.abs(a.x - b.x) >= .05 && Math.abs(a.y - b.y) >= .05) {
              onPickFootprint?.([Math.min(a.x, b.x), Math.min(a.y, b.y), Math.max(a.x, b.x), Math.max(a.y, b.y)]);
            }
            return;
          }
          if (placingRef.current) {
            const pl = placingRef.current;
            placingRef.current = null;
            requestDraw();
            onPickPose?.(pl.tool, {
              x: Math.round(pl.x * 1000) / 1000,
              y: Math.round(pl.y * 1000) / 1000,
              yaw: Math.round(pl.yaw * 1000) / 1000,
            });
            return;
          }
          const dragStart = dragRef.current;
          dragRef.current = null;
          if (
            dragStart &&
            isNavPan &&
            (onClickOverlayTarget || onSelectSceneNode) &&
            Math.hypot(e.clientX - dragStart.x, e.clientY - dragStart.y) < 5
          ) {
            const wp = toWorld(e.clientX, e.clientY);
            const hitR = 16 / viewRef.current.scale;
            if (onSelectSceneNode && propsRef.current.sceneNodes3d.length > 0) {
              const visibleNodes = filterSceneNodes3D(
                propsRef.current.sceneNodes3d,
                propsRef.current.sceneNodeFilter
              );
              let bestNode: SceneNode3D | null = null;
              let bestDist = hitR;
              for (const node of visibleNodes) {
                const { x, y } = getSceneNodeCoords(node);
                const dNode = Math.hypot(wp.x - x, wp.y - y);
                if (dNode <= bestDist) {
                  bestDist = dNode;
                  bestNode = node;
                }
                const sp = getSceneNodeSafeStandpoint(node);
                if (sp) {
                  const dSp = Math.hypot(wp.x - sp.x, wp.y - sp.y);
                  if (dSp <= bestDist) {
                    bestDist = dSp;
                    bestNode = node;
                  }
                }
              }
              if (bestNode) {
                onSelectSceneNode(bestNode);
                return;
              }
            }
            const ov = propsRef.current.sceneOverlay;
            if (onClickOverlayTarget) {
              for (const dv of ov?.devices || []) {
                if (dv.pose && Math.hypot(wp.x - dv.pose.x, wp.y - dv.pose.y) <= hitR) {
                  onClickOverlayTarget({
                    kind: 'device',
                    room_id: dv.room_id,
                    poi_id: dv.poi_id,
                    label: dv.name,
                  });
                  return;
                }
              }
              for (const rm of ov?.rooms || []) {
                if (rm.entry_anchor && Math.hypot(wp.x - rm.entry_anchor.x, wp.y - rm.entry_anchor.y) <= hitR * 1.3) {
                  onClickOverlayTarget({
                    kind: 'room',
                    room_id: rm.room_id,
                    label: `${rm.room_id} ${rm.name}`.trim(),
                  });
                  return;
                }
              }
            }
          }
        }}
        onLostPointerCapture={() => {
          boxRef.current = null;
          placingRef.current = null;
          dragRef.current = null;
          requestDraw();
        }}
        onWheel={(e) => {
          const rect = canvasRef.current?.getBoundingClientRect();
          if (!rect) return;
          const { w, h } = getSize();
          const v = viewRef.current;
          const sx = e.clientX - rect.left - w / 2;
          const sy = e.clientY - rect.top - h / 2;
          const c = Math.cos(-v.angle);
          const s = Math.sin(-v.angle);
          const rx = sx * c - sy * s;
          const ry = sx * s + sy * c;
          const wx = v.cx + rx / v.scale;
          const wy = v.cy - ry / v.scale;
          v.scale = Math.min(250, Math.max(2, v.scale * Math.exp(-e.deltaY * 0.0015)));
          v.cx = wx - rx / v.scale;
          v.cy = wy + ry / v.scale;
          requestDraw();
        }}
        onDoubleClick={fitView}
      />

      <div className="pointer-events-none absolute left-2.5 bottom-2.5 flex flex-col gap-1 max-w-[calc(100%-180px)]">
        {!(gridBitmap && gridMeta && gridMeta.available !== false && gridMeta.source !== 'projected_empty') && (
          <div className="px-2.5 py-1 rounded-lg bg-slate-900/80 text-amber-200 text-[10.5px] border border-amber-500/35 w-fit">
            暂未生成 2D 规划图（点击「启动建图」开始实时 3D/2D 累积，当前显示实时激光与 1m 参考网格）
          </div>
        )}
        <div className="px-2.5 py-1 rounded-xl bg-slate-950/85 backdrop-blur-md text-slate-200 text-[10.5px] border border-slate-700/80 shadow-xs flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-[2px] border-2 border-cyan-500 bg-white inline-block" />机器人
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2 h-2 bg-sky-400 inline-block" />实时激光
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-3 h-0.5 bg-[#2a78d6] inline-block" />全局路径
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-3 h-0.5 border-t-2 border-dashed border-[#eb6834] inline-block" />局部路径
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-[2px] bg-[#f55c4c] inline-block" />障碍
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-[2px] bg-[#ac5c36] inline-block" />内切
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-[2px] bg-[#3b82f6]/80 inline-block" />膨胀
          </span>
        </div>
        <div
          ref={cursorLabelRef}
          className="px-2.5 py-0.5 rounded-lg bg-slate-950/80 text-slate-200 text-[10.5px] font-mono tabular-nums border border-slate-700/70 w-fit"
        >
          2D 规划图
          {gridMeta && gridMeta.available !== false && gridMeta.source !== 'projected_empty'
            ? ` · ${gridMeta.width}×${gridMeta.height} (${gridMeta.resolution}m/格)`
            : ' · 待建图'}
        </div>
      </div>
      <div className="absolute right-2.5 bottom-2.5 flex items-center gap-1">
        <button
          type="button"
          data-testid="grid2d-rotate-ccw"
          onClick={() => rotateByDeg(-15)}
          title="逆时针旋转 15°（也支持右键拖拽自由旋转）"
          className="px-2 py-1 rounded-lg bg-slate-900/80 hover:bg-slate-800 text-slate-100 text-xs font-mono border border-slate-700/80 cursor-pointer"
        >
          ↶15°
        </button>
        <button
          type="button"
          data-testid="grid2d-rotate-cw"
          onClick={() => rotateByDeg(15)}
          title="顺时针旋转 15°（也支持右键拖拽自由旋转）"
          className="px-2 py-1 rounded-lg bg-slate-900/80 hover:bg-slate-800 text-slate-100 text-xs font-mono border border-slate-700/80 cursor-pointer"
        >
          ↷15°
        </button>
        <button
          type="button"
          data-testid="grid2d-rotate-90"
          onClick={() => rotateByDeg(90)}
          title="顺时针旋转 90°"
          className="px-2 py-1 rounded-lg bg-slate-900/80 hover:bg-slate-800 text-slate-100 text-xs font-mono border border-slate-700/80 cursor-pointer"
        >
          ↻90°
        </button>
        {viewAngleDeg !== 0 && (
          <button
            type="button"
            data-testid="grid2d-rotate-reset"
            onClick={resetRotation}
            title="点击归零旋转角度"
            className="px-2 py-1 rounded-lg bg-cyan-900/85 hover:bg-cyan-800 text-cyan-200 text-[11px] font-mono border border-cyan-600/70 cursor-pointer"
          >
            {viewAngleDeg}°
          </button>
        )}
        <button
          type="button"
          onClick={() => zoomStep(1.25)}
          title="放大"
          className="px-2 py-1 rounded-lg bg-slate-900/80 hover:bg-slate-800 text-slate-100 text-xs font-mono border border-slate-700/80 cursor-pointer"
        >
          +
        </button>
        <button
          type="button"
          onClick={() => zoomStep(0.8)}
          title="缩小"
          className="px-2 py-1 rounded-lg bg-slate-900/80 hover:bg-slate-800 text-slate-100 text-xs font-mono border border-slate-700/80 cursor-pointer"
        >
          -
        </button>
        <button
          type="button"
          onClick={fitView}
          className="px-2.5 py-1 rounded-lg bg-slate-900/80 hover:bg-slate-800 text-slate-100 text-[11px] font-medium border border-slate-700/80 cursor-pointer"
        >
          适配全图
        </button>
      </div>
    </div>
  );
}
