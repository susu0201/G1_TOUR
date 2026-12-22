import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Check, Crosshair, RotateCcw, SlidersHorizontal, Wand2, X } from 'lucide-react';
import type { SlamGridMeta, WorldToMapCalibration } from '../types/console';
import { consoleApi } from '../services/api';
import {
  DEFAULT_WORLD_TO_MAP,
  FLOOR_18F_COLUMNS,
  FLOOR_18F_ROOMS,
  FLOOR_18F_VIEWBOX,
  mapSvgToWorld,
} from '../domain/floorPlan18F';

export interface FloorPlanRegistrationModalProps {
  open: boolean;
  darkMode: boolean;
  mapName: string;
  initialCalibration?: WorldToMapCalibration | null;
  onClose: () => void;
  onSaved: (cal: WorldToMapCalibration) => void;
  onNotify: (msg: string, level?: 'info' | 'success' | 'warn' | 'error') => void;
}

type PickStage = 'slam1' | 'svg1' | 'slam2' | 'svg2' | 'done';

interface Pt2 {
  x: number;
  y: number;
}

function solveUniformSimilarity(
  w1: Pt2,
  w2: Pt2,
  v1: Pt2,
  v2: Pt2,
  prev: WorldToMapCalibration
): WorldToMapCalibration | null {
  const dwx = w2.x - w1.x;
  const dwy = w2.y - w1.y;
  const dvx = v2.x - v1.x;
  const dvyRh = -(v2.y - v1.y);
  const wLen = Math.hypot(dwx, dwy);
  const vLen = Math.hypot(dvx, dvyRh);
  if (wLen < 0.25 || vLen < 12) return null;
  const scale = vLen / wLen;
  const rotRad = Math.atan2(dvyRh, dvx) - Math.atan2(dwy, dwx);
  const rotDeg = (rotRad * 180) / Math.PI;
  const normRot = ((((rotDeg + 180) % 360) + 360) % 360) - 180;
  return {
    ...prev,
    calibrated: true,
    origin_x: Number(w1.x.toFixed(4)),
    origin_y: Number(w1.y.toFixed(4)),
    svg_origin_x: Number(v1.x.toFixed(2)),
    svg_origin_y: Number(v1.y.toFixed(2)),
    scale_x: Number(scale.toFixed(4)),
    scale_y: Number((-scale).toFixed(4)),
    rotation_deg: Number(normRot.toFixed(2)),
  };
}

export function FloorPlanRegistrationModal({
  open,
  darkMode,
  mapName,
  initialCalibration,
  onClose,
  onSaved,
  onNotify,
}: FloorPlanRegistrationModalProps) {
  const [gridMeta, setGridMeta] = useState<SlamGridMeta | null>(null);
  const [gridBmp, setGridBmp] = useState<ImageBitmap | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);

  const [cal, setCal] = useState<WorldToMapCalibration>({ ...DEFAULT_WORLD_TO_MAP });
  const [opacity, setOpacity] = useState(0.55);
  const [pickStage, setPickStage] = useState<PickStage>('slam1');
  const [slamP1, setSlamP1] = useState<Pt2 | null>(null);
  const [slamP2, setSlamP2] = useState<Pt2 | null>(null);
  const [svgP1, setSvgP1] = useState<Pt2 | null>(null);
  const [svgP2, setSvgP2] = useState<Pt2 | null>(null);
  const [autoMatching, setAutoMatching] = useState(false);
  const [matchSummary, setMatchSummary] = useState<string>('');

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragStateRef = useRef<{
    mode: 'pan' | 'rotate';
    startX: number;
    startY: number;
    moved: boolean;
    baseCal: WorldToMapCalibration;
    pivotScreenX: number;
    pivotScreenY: number;
    startAngDeg: number;
  } | null>(null);
  const suppressNextClickRef = useRef(false);
  const viewRef = useRef<{ scale: number; ox: number; oy: number; mw: number; mh: number; gx: number; gy: number }>({
    scale: 15,
    ox: 0,
    oy: 0,
    mw: 20,
    mh: 20,
    gx: -10,
    gy: -10,
  });

  useEffect(() => {
    if (!open || !mapName) return;
    let cancelled = false;
    setLoading(true);
    setPickStage('slam1');
    setSlamP1(null);
    setSlamP2(null);
    setSvgP1(null);
    setSvgP2(null);

    const load = async () => {
      try {
        const [detailRes, imgRes] = await Promise.all([
          consoleApi.getMapDetail(mapName).catch(() => null),
          fetch(`/api/maps/${encodeURIComponent(mapName)}/grid.png?t=${Date.now()}`),
        ]);
        if (cancelled) return;
        const mapCal = detailRes?.floor_plan_calibration || initialCalibration;
        if (mapCal) {
          const sx = Math.abs(Number(mapCal.scale_x || DEFAULT_WORLD_TO_MAP.scale_x)) || 18;
          setCal({
            ...DEFAULT_WORLD_TO_MAP,
            ...mapCal,
            scale_x: sx,
            scale_y: -sx,
          });
          setOpacity(typeof mapCal.overlay_opacity === 'number' ? mapCal.overlay_opacity : 0.55);
        } else {
          setCal({ ...DEFAULT_WORLD_TO_MAP });
          setOpacity(0.55);
        }

        const metaFromDetail: SlamGridMeta | null =
          detailRes?.width && detailRes?.height && detailRes?.resolution
            ? {
                available: true,
                width: detailRes.width,
                height: detailRes.height,
                resolution: detailRes.resolution,
                origin: detailRes.origin || [0, 0, 0],
                source: detailRes.source || 'saved_map',
              }
            : null;
        if (imgRes.ok) {
          const blob = await imgRes.blob();
          const bmp = await createImageBitmap(blob);
          if (cancelled) {
            bmp.close();
            return;
          }
          setGridBmp((prev) => {
            prev?.close();
            return bmp;
          });
          const hw = Number(imgRes.headers.get('X-Grid-Width') || 0);
          const hh = Number(imgRes.headers.get('X-Grid-Height') || 0);
          const hres = Number(imgRes.headers.get('X-Grid-Resolution') || 0);
          let horigin: [number, number, number] = [0, 0, 0];
          const rawOrigin = (imgRes.headers.get('X-Grid-Origin') || '').trim();
          if (rawOrigin) {
            try {
              const parsed = rawOrigin.startsWith('[')
                ? JSON.parse(rawOrigin)
                : rawOrigin.split(',').map((part) => Number(part.trim()));
              if (Array.isArray(parsed) && parsed.length >= 2 && Number.isFinite(Number(parsed[0]))) {
                horigin = [Number(parsed[0] || 0), Number(parsed[1] || 0), Number(parsed[2] || 0)];
              }
            } catch {
              // Use detail fallback
            }
          }
          if (hw > 0 && hh > 0 && hres > 0) {
            setGridMeta({
              available: true,
              width: hw,
              height: hh,
              resolution: hres,
              origin: horigin,
              source: 'saved_map',
            });
          } else if (metaFromDetail) {
            setGridMeta(metaFromDetail);
          }
        } else if (metaFromDetail) {
          setGridMeta(metaFromDetail);
        }
      } catch (err) {
        if (!cancelled) {
          onNotify(err instanceof Error ? err.message : '加载地图栅格失败', 'error');
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    };

    void load();
    return () => {
      cancelled = true;
    };
  }, [open, mapName, initialCalibration, onNotify]);

  useEffect(() => {
    if (!open) {
      setGridBmp((prev) => {
        prev?.close();
        return null;
      });
    }
  }, [open]);

  const uniformScale = Math.max(4, Math.abs(cal.scale_x || 18));

  const worldCorners = useMemo(() => {
    return Object.values(FLOOR_18F_ROOMS).map((r) => {
      const pts = [
        mapSvgToWorld(r.x, r.y, cal),
        mapSvgToWorld(r.x + r.w, r.y, cal),
        mapSvgToWorld(r.x + r.w, r.y + r.h, cal),
        mapSvgToWorld(r.x, r.y + r.h, cal),
      ];
      const lbl = mapSvgToWorld(r.labelX, r.labelY, cal);
      return { roomId: r.roomId, pts, lbl };
    });
  }, [cal]);

  const drawCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const cw = Math.max(240, rect.width);
    const ch = Math.max(240, rect.height);
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = darkMode ? '#0b1120' : '#f1f5f9';
    ctx.fillRect(0, 0, cw, ch);

    const mw = gridMeta ? Math.max(4, gridMeta.width * gridMeta.resolution) : 28;
    const mh = gridMeta ? Math.max(4, gridMeta.height * gridMeta.resolution) : 28;
    const gx = gridMeta?.origin?.[0] ?? -mw / 2;
    const gy = gridMeta?.origin?.[1] ?? -mh / 2;
    const scale = Math.min((cw * 0.9) / mw, (ch * 0.9) / mh);
    const cxWorld = gx + mw / 2;
    const cyWorld = gy + mh / 2;
    viewRef.current = { scale, ox: cxWorld, oy: cyWorld, mw, mh, gx, gy };

    ctx.save();
    ctx.translate(cw / 2, ch / 2);
    ctx.scale(scale, -scale);
    ctx.translate(-cxWorld, -cyWorld);

    if (gridBmp && gridMeta) {
      ctx.save();
      ctx.translate(gx, gy);
      if (gridMeta.origin[2]) ctx.rotate(gridMeta.origin[2]);
      ctx.translate(0, mh);
      ctx.scale(1, -1);
      ctx.drawImage(gridBmp, 0, 0, mw, mh);
      ctx.restore();
    }

    // 18F floor plan overlay in SLAM world frame
    ctx.save();
    ctx.globalAlpha = Math.max(0.08, Math.min(0.95, opacity));
    for (const room of worldCorners) {
      ctx.beginPath();
      ctx.moveTo(room.pts[0].x, room.pts[0].y);
      for (let i = 1; i < room.pts.length; i += 1) {
        ctx.lineTo(room.pts[i].x, room.pts[i].y);
      }
      ctx.closePath();
      ctx.fillStyle = darkMode ? 'rgba(6, 182, 212, 0.14)' : 'rgba(8, 145, 178, 0.14)';
      ctx.fill();
      ctx.lineWidth = 1.6 / scale;
      ctx.strokeStyle = darkMode ? '#22d3ee' : '#0e7490';
      ctx.stroke();

      ctx.save();
      ctx.translate(room.lbl.x, room.lbl.y);
      ctx.scale(1 / scale, -1 / scale);
      ctx.font = '700 10px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = darkMode ? '#67e8f9' : '#0f172a';
      ctx.fillText(room.roomId, 0, 0);
      ctx.restore();
    }
    ctx.restore();

    const drawPin = (pt: Pt2 | null, label: string, color: string) => {
      if (!pt) return;
      ctx.save();
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 6 / scale, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.lineWidth = 2 / scale;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
      ctx.translate(pt.x, pt.y);
      ctx.scale(1 / scale, -1 / scale);
      ctx.font = '700 11px ui-sans-serif, sans-serif';
      ctx.fillStyle = color;
      ctx.fillText(label, 9, -6);
      ctx.restore();
    };
    drawPin(slamP1, 'S1', '#f97316');
    drawPin(slamP2, 'S2', '#ec4899');
    ctx.restore();
  }, [darkMode, gridBmp, gridMeta, opacity, slamP1, slamP2, worldCorners]);

  useEffect(() => {
    if (!open) return;
    drawCanvas();
  }, [open, drawCanvas]);

  const recenterPivotToCenter = useCallback((base: WorldToMapCalibration): WorldToMapCalibration => {
    const cxSvg = FLOOR_18F_VIEWBOX.width / 2;
    const cySvg = FLOOR_18F_VIEWBOX.height / 2;
    if (
      Math.abs((base.svg_origin_x ?? cxSvg) - cxSvg) < 0.2 &&
      Math.abs((base.svg_origin_y ?? cySvg) - cySvg) < 0.2
    ) {
      return base;
    }
    const wCenter = mapSvgToWorld(cxSvg, cySvg, base);
    return {
      ...base,
      origin_x: wCenter.x,
      origin_y: wCenter.y,
      svg_origin_x: cxSvg,
      svg_origin_y: cySvg,
    };
  }, []);

  const handleAutoAlign = async () => {
    if (!mapName || autoMatching) return;
    setAutoMatching(true);
    try {
      const res = await consoleApi.autoAlignFloorPlan(mapName, {
        initial_calibration: cal.calibrated ? cal : undefined,
        save: false,
      });
      const nextCal = res.floor_plan_calibration || res.world_to_map;
      setCal(nextCal);
      setSlamP1(null);
      setSlamP2(null);
      setSvgP1(null);
      setSvgP2(null);
      setPickStage('done');
      const summary = `内点率 ${Math.round((res.inlier_ratio || 0) * 100)}% · 平均偏差 ${(res.mean_err_m || 0).toFixed(2)}m`;
      setMatchSummary(summary);
      onNotify(res.message || `已完成 18F 墙体自动配准（${summary}）`, 'success');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '自动墙体配准失败', 'error');
    } finally {
      setAutoMatching(false);
    }
  };

  const handleSlamPointerDown = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (ev.button !== 0 && ev.button !== 2) return;
    const rect = canvas.getBoundingClientRect();
    const v = viewRef.current;
    const centered = recenterPivotToCenter(cal);
    const pivotWorld = mapSvgToWorld(centered.svg_origin_x, centered.svg_origin_y, centered);
    const pivotScreenX = rect.width / 2 + (pivotWorld.x - v.ox) * v.scale;
    const pivotScreenY = rect.height / 2 - (pivotWorld.y - v.oy) * v.scale;
    const lx = ev.clientX - rect.left;
    const ly = ev.clientY - rect.top;
    const isRotate = ev.button === 2 || ev.shiftKey;
    dragStateRef.current = {
      mode: isRotate ? 'rotate' : 'pan',
      startX: ev.clientX,
      startY: ev.clientY,
      moved: false,
      baseCal: centered,
      pivotScreenX,
      pivotScreenY,
      startAngDeg: (Math.atan2(ly - pivotScreenY, lx - pivotScreenX) * 180) / Math.PI,
    };
    canvas.setPointerCapture(ev.pointerId);
  };

  const handleSlamPointerMove = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    const drag = dragStateRef.current;
    const canvas = canvasRef.current;
    if (!drag || !canvas) return;
    const dxPx = ev.clientX - drag.startX;
    const dyPx = ev.clientY - drag.startY;
    if (Math.hypot(dxPx, dyPx) > 4) {
      drag.moved = true;
    }
    if (!drag.moved) return;
    const v = viewRef.current;
    if (drag.mode === 'pan') {
      const dWx = dxPx / Math.max(1e-3, v.scale);
      const dWy = -dyPx / Math.max(1e-3, v.scale);
      setCal({
        ...drag.baseCal,
        calibrated: true,
        origin_x: Number((drag.baseCal.origin_x + dWx).toFixed(3)),
        origin_y: Number((drag.baseCal.origin_y + dWy).toFixed(3)),
      });
    } else {
      const rect = canvas.getBoundingClientRect();
      const lx = ev.clientX - rect.left;
      const ly = ev.clientY - rect.top;
      const curAngDeg = (Math.atan2(ly - drag.pivotScreenY, lx - drag.pivotScreenX) * 180) / Math.PI;
      const deltaScreenDeg = curAngDeg - drag.startAngDeg;
      let nextRot = drag.baseCal.rotation_deg + deltaScreenDeg;
      nextRot = ((((nextRot + 180) % 360) + 360) % 360) - 180;
      setCal({
        ...drag.baseCal,
        calibrated: true,
        rotation_deg: Number(nextRot.toFixed(1)),
      });
    }
  };

  const handleSlamPointerUp = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    const drag = dragStateRef.current;
    dragStateRef.current = null;
    if (drag?.moved) {
      suppressNextClickRef.current = true;
      setPickStage('done');
    }
    try {
      canvasRef.current?.releasePointerCapture(ev.pointerId);
    } catch {
      // ignore if not captured
    }
  };

  const handleSlamWheel = (ev: React.WheelEvent<HTMLCanvasElement>) => {
    ev.preventDefault();
    const factor = ev.deltaY < 0 ? 1.04 : 1 / 1.04;
    setCal((prev) => {
      const centered = recenterPivotToCenter(prev);
      const curS = Math.max(6, Math.min(45, Math.abs(centered.scale_x || 18)));
      const nextS = Math.max(6, Math.min(45, Number((curS * factor).toFixed(2))));
      return {
        ...centered,
        calibrated: true,
        scale_x: nextS,
        scale_y: -nextS,
      };
    });
  };

  const handleSlamCanvasClick = (ev: React.MouseEvent<HTMLCanvasElement>) => {
    if (suppressNextClickRef.current) {
      suppressNextClickRef.current = false;
      return;
    }
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = ev.clientX - rect.left;
    const py = ev.clientY - rect.top;
    const v = viewRef.current;
    const wx = (px - rect.width / 2) / v.scale + v.ox;
    const wy = -(py - rect.height / 2) / v.scale + v.oy;
    const pt = { x: Number(wx.toFixed(3)), y: Number(wy.toFixed(3)) };

    if (pickStage === 'slam2' || (slamP1 && svgP1 && !slamP2)) {
      setSlamP2(pt);
      setPickStage(svgP2 ? 'done' : 'svg2');
      if (slamP1 && svgP1 && svgP2) {
        const solved = solveUniformSimilarity(slamP1, pt, svgP1, svgP2, cal);
        if (solved) setCal(solved);
      }
    } else {
      setSlamP1(pt);
      setPickStage(svgP1 ? (slamP2 ? (svgP2 ? 'done' : 'svg2') : 'slam2') : 'svg1');
    }
  };

  const handleSvgClick = (ev: React.MouseEvent<SVGSVGElement>) => {
    const svg = ev.currentTarget;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const sx = ((ev.clientX - rect.left) / rect.width) * FLOOR_18F_VIEWBOX.width;
    const sy = ((ev.clientY - rect.top) / rect.height) * FLOOR_18F_VIEWBOX.height;
    const pt = { x: Number(sx.toFixed(1)), y: Number(sy.toFixed(1)) };

    if (pickStage === 'svg2' || (svgP1 && slamP1 && !svgP2)) {
      setSvgP2(pt);
      setPickStage('done');
      if (slamP1 && slamP2 && svgP1) {
        const solved = solveUniformSimilarity(slamP1, slamP2, svgP1, pt, cal);
        if (solved) {
          setCal(solved);
          onNotify('已完成 2 点等比自动求解配准，可继续微调或保存', 'success');
        } else {
          onNotify('两点间距过近，请重新选取更分散的特征点', 'warn');
        }
      }
    } else {
      setSvgP1(pt);
      setPickStage(slamP1 ? 'slam2' : 'slam1');
    }
  };

  const handleSave = async () => {
    if (!mapName) return;
    setSaving(true);
    try {
      const payload: WorldToMapCalibration = {
        ...cal,
        calibrated: true,
        scale_x: uniformScale,
        scale_y: -uniformScale,
        overlay_opacity: opacity,
        overlay_enabled: true,
      };
      const res = await consoleApi.saveMapFloorPlanCalibration(
        mapName,
        payload as unknown as Record<string, unknown>
      );
      onNotify(res.message || `已保存地图 ${mapName} 的 18F 布局配准`, 'success');
      onSaved(res.floor_plan_calibration ?? res.world_to_map);
      onClose();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '保存 18F 配准失败', 'error');
    } finally {
      setSaving(false);
    }
  };

  if (!open) return null;

  const stagePrompt: Record<PickStage, string> = {
    slam1: '第 1 步：在左侧 SLAM 2D 栅格点击特征点 S1（例如拐角/立柱）',
    svg1: '第 2 步：在右侧 18F 布局图点击对应的 S1 建筑位置 V1',
    slam2: '第 3 步：在左侧 SLAM 2D 栅格点击第二个较远特征点 S2',
    svg2: '第 4 步：在右侧 18F 布局图点击对应的 V2，自动求解比例与旋转',
    done: '已求解等比配准，可用下方滑块微调并点击「保存配准」',
  };

  return (
    <div
      data-testid="floor-plan-reg-modal"
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 backdrop-blur-xs p-3 sm:p-5"
    >
      <div className="glass-panel rounded-2xl w-full max-w-6xl max-h-[92vh] bg-white/95 dark:bg-slate-900/95 border border-slate-200 dark:border-slate-700 shadow-2xl flex flex-col overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-200/70 dark:border-slate-700/70 flex items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-bold text-slate-900 dark:text-slate-100">
              18F 建筑布局图配准 · <span className="font-mono text-cyan-600 dark:text-cyan-400">{mapName}</span>
            </h3>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5 flex items-center gap-1.5">
              <Crosshair className="w-3.5 h-3.5 text-cyan-500 shrink-0" />
              <span>{stagePrompt[pickStage]}</span>
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              data-testid="reg-auto-align-btn"
              onClick={() => void handleAutoAlign()}
              disabled={autoMatching || loading}
              className="h-8 px-3 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-60 text-white text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer shadow-xs"
            >
              <Wand2 className="w-3.5 h-3.5" />
              <span>{autoMatching ? '自动匹配中...' : '程序自动匹配'}</span>
            </button>
            <button
              type="button"
              data-testid="reg-rotate-90-btn"
              onClick={() => {
                setCal((prev) => {
                  const centered = recenterPivotToCenter(prev);
                  let nextRot = centered.rotation_deg + 90;
                  nextRot = ((((nextRot + 180) % 360) + 360) % 360) - 180;
                  return { ...centered, calibrated: true, rotation_deg: Number(nextRot.toFixed(1)) };
                });
                setPickStage('done');
              }}
              disabled={loading}
              className="h-8 px-2.5 rounded-xl bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 text-xs text-slate-700 dark:text-slate-200 inline-flex items-center gap-1 cursor-pointer"
              title="围绕中心顺时针旋转 90°"
            >
              <span>旋转 90°</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setSlamP1(null);
                setSlamP2(null);
                setSvgP1(null);
                setSvgP2(null);
                setMatchSummary('');
                setPickStage('slam1');
              }}
              className="h-8 px-2.5 rounded-xl bg-slate-100 dark:bg-slate-800 text-xs text-slate-700 dark:text-slate-200 inline-flex items-center gap-1 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>重选 2 点</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              className="h-8 w-8 rounded-xl bg-slate-100 dark:bg-slate-800 inline-flex items-center justify-center text-slate-600 dark:text-slate-300 cursor-pointer"
              aria-label="关闭"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-3 p-3 overflow-y-auto">
          <div className="lg:col-span-7 flex flex-col gap-2 min-h-[340px]">
            <div className="flex items-center justify-between text-[11px] text-slate-600 dark:text-slate-300">
              <span className="font-semibold">
                SLAM 2D 栅格叠加（左键平移 · 右键/Shift旋转 · 滚轮缩放 · 单击选点）
              </span>
              <span className="font-mono text-[10.5px]">
                比例 {uniformScale.toFixed(2)} px/m · 旋转 {cal.rotation_deg.toFixed(1)}°
                {matchSummary ? ` · ${matchSummary}` : ''}
              </span>
            </div>
            <div className="flex-1 min-h-[320px] rounded-xl overflow-hidden border border-slate-200 dark:border-slate-700 relative">
              <canvas
                ref={canvasRef}
                data-testid="reg-slam-canvas"
                onPointerDown={handleSlamPointerDown}
                onPointerMove={handleSlamPointerMove}
                onPointerUp={handleSlamPointerUp}
                onPointerCancel={handleSlamPointerUp}
                onWheel={handleSlamWheel}
                onContextMenu={(e) => e.preventDefault()}
                onClick={handleSlamCanvasClick}
                className="w-full h-full block cursor-grab active:cursor-grabbing touch-none"
              />
              {loading && (
                <div className="absolute inset-0 flex items-center justify-center bg-slate-950/35 text-xs text-white">
                  正在读取地图栅格...
                </div>
              )}
            </div>
          </div>

          <div className="lg:col-span-5 flex flex-col gap-2 min-h-[340px]">
            <div className="flex items-center justify-between text-[11px] text-slate-600 dark:text-slate-300">
              <span className="font-semibold">18F 标准平面图（点击选择对应点 V1 / V2）</span>
              <span className="font-mono text-[10.5px] text-slate-400">
                V1:{svgP1 ? `${svgP1.x},${svgP1.y}` : '-'} · V2:{svgP2 ? `${svgP2.x},${svgP2.y}` : '-'}
              </span>
            </div>
            <div className="flex-1 min-h-[320px] rounded-xl overflow-hidden border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 flex items-center justify-center p-2">
              <svg
                data-testid="reg-svg-floorplan"
                viewBox={`0 0 ${FLOOR_18F_VIEWBOX.width} ${FLOOR_18F_VIEWBOX.height}`}
                onClick={handleSvgClick}
                className="w-full h-full max-h-[360px] cursor-crosshair select-none"
              >
                <rect
                  x={46}
                  y={36}
                  width={728}
                  height={848}
                  fill="none"
                  stroke={darkMode ? '#334155' : '#94a3b8'}
                  strokeWidth={2}
                />
                {Object.values(FLOOR_18F_ROOMS).map((r) => (
                  <g key={r.roomId}>
                    <rect
                      x={r.x}
                      y={r.y}
                      width={r.w}
                      height={r.h}
                      fill={darkMode ? 'rgba(6, 182, 212, 0.08)' : 'rgba(8, 145, 178, 0.08)'}
                      stroke={darkMode ? '#22d3ee' : '#0e7490'}
                      strokeWidth={2}
                    />
                    <text
                      x={r.labelX}
                      y={r.labelY}
                      textAnchor="middle"
                      dominantBaseline="middle"
                      fontSize={22}
                      fontWeight={700}
                      fill={darkMode ? '#e2e8f0' : '#0f172a'}
                    >
                      {r.roomId}
                    </text>
                  </g>
                ))}
                {FLOOR_18F_COLUMNS.map((c, idx) => (
                  <rect
                    key={idx}
                    x={c.x - 6}
                    y={c.y - 6}
                    width={12}
                    height={12}
                    fill={darkMode ? '#64748b' : '#475569'}
                  />
                ))}
                {svgP1 && (
                  <g>
                    <circle cx={svgP1.x} cy={svgP1.y} r={10} fill="#f97316" stroke="#ffffff" strokeWidth={3} />
                    <text x={svgP1.x + 14} y={svgP1.y - 10} fontSize={22} fontWeight={700} fill="#f97316">
                      V1
                    </text>
                  </g>
                )}
                {svgP2 && (
                  <g>
                    <circle cx={svgP2.x} cy={svgP2.y} r={10} fill="#ec4899" stroke="#ffffff" strokeWidth={3} />
                    <text x={svgP2.x + 14} y={svgP2.y - 10} fontSize={22} fontWeight={700} fill="#ec4899">
                      V2
                    </text>
                  </g>
                )}
              </svg>
            </div>
          </div>
        </div>

        {/* Fine-tune Sliders + Actions */}
        <div className="px-4 py-3 border-t border-slate-200/70 dark:border-slate-700/70 bg-slate-50/70 dark:bg-slate-900/70 space-y-2.5">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-600 dark:text-slate-300">
            <SlidersHorizontal className="w-3.5 h-3.5 text-cyan-500" />
            <span>手动微调（均匀缩放、旋转、平移、叠图透明度）</span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-[11px]">
            <label className="space-y-1">
              <div className="flex justify-between">
                <span>X 偏移 (m)</span>
                <span className="font-mono">{cal.origin_x.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={-30}
                max={30}
                step={0.05}
                value={cal.origin_x}
                onChange={(e) => setCal((p) => ({ ...p, calibrated: true, origin_x: Number(e.target.value) }))}
                className="w-full accent-cyan-500"
              />
            </label>
            <label className="space-y-1">
              <div className="flex justify-between">
                <span>Y 偏移 (m)</span>
                <span className="font-mono">{cal.origin_y.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={-30}
                max={30}
                step={0.05}
                value={cal.origin_y}
                onChange={(e) => setCal((p) => ({ ...p, calibrated: true, origin_y: Number(e.target.value) }))}
                className="w-full accent-cyan-500"
              />
            </label>
            <label className="space-y-1">
              <div className="flex justify-between">
                <span>旋转角 (°)</span>
                <span className="font-mono">{cal.rotation_deg.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={-180}
                max={180}
                step={0.5}
                value={cal.rotation_deg}
                onChange={(e) => setCal((p) => ({ ...p, calibrated: true, rotation_deg: Number(e.target.value) }))}
                className="w-full accent-cyan-500"
              />
            </label>
            <label className="space-y-1">
              <div className="flex justify-between">
                <span>等比缩放 (px/m)</span>
                <span className="font-mono">{uniformScale.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={6}
                max={45}
                step={0.1}
                value={uniformScale}
                onChange={(e) => {
                  const s = Number(e.target.value);
                  setCal((p) => ({ ...p, calibrated: true, scale_x: s, scale_y: -s }));
                }}
                className="w-full accent-cyan-500"
              />
            </label>
            <label className="space-y-1">
              <div className="flex justify-between">
                <span>叠图透明度</span>
                <span className="font-mono">{Math.round(opacity * 100)}%</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.95}
                step={0.05}
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
                className="w-full accent-cyan-500"
              />
            </label>
          </div>

          <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
            {slamP1 && slamP2 && svgP1 && svgP2 && (
              <button
                type="button"
                data-testid="reg-solve-btn"
                onClick={() => {
                  const solved = solveUniformSimilarity(slamP1, slamP2, svgP1, svgP2, cal);
                  if (solved) {
                    setCal(solved);
                    onNotify('已按两点等比重新求解配准', 'success');
                  } else {
                    onNotify('两点间距过近，请重新选点', 'warn');
                  }
                }}
                className="h-8 px-3 rounded-xl bg-cyan-500/15 border border-cyan-400/50 text-cyan-800 dark:text-cyan-200 text-xs font-semibold cursor-pointer"
              >
                2 点自动求解
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              className="h-8 px-3 rounded-xl bg-slate-200/80 dark:bg-slate-800 text-xs font-medium text-slate-700 dark:text-slate-200 cursor-pointer"
            >
              取消
            </button>
            <button
              type="button"
              data-testid="reg-save-btn"
              disabled={saving}
              onClick={() => void handleSave()}
              className="h-8 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              <Check className="w-3.5 h-3.5" />
              <span>{saving ? '保存中...' : '保存配准并绑定当前地图'}</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
