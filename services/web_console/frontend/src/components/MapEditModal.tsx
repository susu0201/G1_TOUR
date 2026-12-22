/**
 * 2D Occupancy Grid Editor ported directly from Leonhart999/slam-autonav-console
 * (MapEditDialog.vue, MIT License) to React 19:
 * - Eraser (free=254), Obstacle pen (occupied=0), Unknown pen (205), Pan
 * - Adjustable brush (1..41 cells, [ / ] keys), Ctrl+Z undo / Ctrl+Y redo
 * - Show Original compare toggle, Mark Changes highlight overlay
 * - Always saves as a brand-new immutable map version (never corrupts source map).
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Eraser,
  Eye,
  Hand,
  HelpCircle,
  Maximize2,
  Minus,
  PenTool,
  Redo2,
  RotateCcw,
  Save,
  Square,
  Undo2,
  X,
} from 'lucide-react';
import type { MapEditGridData } from '../types/console';
import { consoleApi } from '../services/api';

const OCCUPIED = 0;
const UNKNOWN = 205;
const FREE = 254;

type EditMode = 'free' | 'rect_free' | 'occupied' | 'line_occupied' | 'unknown' | 'restore' | 'pan';

const VALUE_OF: Record<'free' | 'occupied' | 'unknown', number> = {
  free: FREE,
  occupied: OCCUPIED,
  unknown: UNKNOWN,
};

const COLOR: Record<number, [number, number, number]> = {
  [FREE]: [255, 255, 255],
  [OCCUPIED]: [30, 41, 59],
  [UNKNOWN]: [203, 213, 225],
};

const MARK: Record<number, [number, number, number]> = {
  [FREE]: [165, 243, 252],
  [OCCUPIED]: [79, 70, 229],
  [UNKNOWN]: [253, 186, 116],
};

interface Stroke {
  value: number;
  newVal?: number[];
  idx: number[];
  old: number[];
}

interface MapEditModalProps {
  open: boolean;
  mapName: string;
  darkMode: boolean;
  onClose: () => void;
  onSaved: (newName: string, message: string) => void;
}

export function MapEditModal({ open, mapName, darkMode, onClose, onSaved }: MapEditModalProps) {
  const [grid, setGrid] = useState<MapEditGridData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);

  const [mode, setMode] = useState<EditMode>('free');
  const [brush, setBrush] = useState(3);
  const [showOriginal, setShowOriginal] = useState(false);
  const [markChanges, setMarkChanges] = useState(true);
  const [newName, setNewName] = useState('');
  const [undoLen, setUndoLen] = useState(0);
  const [redoLen, setRedoLen] = useState(0);
  const [counts, setCounts] = useState({ free: 0, occupied: 0, unknown: 0 });

  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offRef = useRef<HTMLCanvasElement | null>(null);
  const imgDataRef = useRef<ImageData | null>(null);
  const origRef = useRef<Uint8Array | null>(null);
  const cellsRef = useRef<Uint8Array | null>(null);
  const gridRef = useRef<MapEditGridData | null>(null);
  const undoRef = useRef<Stroke[]>([]);
  const redoRef = useRef<Stroke[]>([]);
  const viewRef = useRef({ s: 1, x: 0, y: 0 });
  const hoverRef = useRef<{ cx: number; cy: number } | null>(null);
  const strokeRef = useRef<Stroke | null>(null);
  const touchedRef = useRef<Set<number> | null>(null);
  const lastRef = useRef<{ cx: number; cy: number } | null>(null);
  const shapeStartRef = useRef<{ cx: number; cy: number } | null>(null);
  const panningRef = useRef<{ px: number; py: number; vx: number; vy: number } | null>(null);
  const spaceRef = useRef(false);
  const rafRef = useRef(0);

  const modeRef = useRef(mode);
  modeRef.current = mode;
  const brushRef = useRef(brush);
  brushRef.current = brush;
  const showOrigRef = useRef(showOriginal);
  showOrigRef.current = showOriginal;
  const markRef = useRef(markChanges);
  markRef.current = markChanges;
  const darkRef = useRef(darkMode);
  darkRef.current = darkMode;

  const dirty = counts.free + counts.occupied + counts.unknown > 0;

  const paintCell = useCallback((i: number) => {
    const img = imgDataRef.current;
    const cells = cellsRef.current;
    const orig = origRef.current;
    if (!img || !cells || !orig) return;
    const v = showOrigRef.current ? orig[i] : cells[i];
    const changed = !showOrigRef.current && markRef.current && cells[i] !== orig[i];
    const c = (changed ? MARK : COLOR)[v] ?? COLOR[UNKNOWN];
    const k = i * 4;
    img.data[k] = c[0];
    img.data[k + 1] = c[1];
    img.data[k + 2] = c[2];
    img.data[k + 3] = 255;
  }, []);

  const drawNow = useCallback(() => {
    rafRef.current = 0;
    const c = canvasRef.current;
    const g = gridRef.current;
    const off = offRef.current;
    if (!c || !g || !off) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const v = viewRef.current;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = darkRef.current ? '#0d1424' : '#eef2f8';
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, v.x, v.y, g.width * v.s, g.height * v.s);
    ctx.strokeStyle = darkRef.current ? 'rgba(148,163,184,0.35)' : 'rgba(15,23,42,0.22)';
    ctx.lineWidth = 1;
    ctx.strokeRect(v.x - 0.5, v.y - 0.5, g.width * v.s + 1, g.height * v.s + 1);

    const hv = hoverRef.current;
    const ss = shapeStartRef.current;
    const dpr = window.devicePixelRatio || 1;
    if (ss && hv && !panningRef.current && !spaceRef.current) {
      if (modeRef.current === 'rect_free') {
        const rx0 = Math.max(0, Math.min(ss.cx, hv.cx));
        const ry0 = Math.max(0, Math.min(ss.cy, hv.cy));
        const rx1 = Math.min(g.width - 1, Math.max(ss.cx, hv.cx));
        const ry1 = Math.min(g.height - 1, Math.max(ss.cy, hv.cy));
        ctx.save();
        ctx.fillStyle = 'rgba(6, 182, 212, 0.20)';
        ctx.fillRect(v.x + rx0 * v.s, v.y + ry0 * v.s, (rx1 - rx0 + 1) * v.s, (ry1 - ry0 + 1) * v.s);
        ctx.strokeStyle = '#06b6d4';
        ctx.lineWidth = 2 * dpr;
        ctx.setLineDash([6 * dpr, 4 * dpr]);
        ctx.strokeRect(v.x + rx0 * v.s, v.y + ry0 * v.s, (rx1 - rx0 + 1) * v.s, (ry1 - ry0 + 1) * v.s);
        ctx.restore();
      } else if (modeRef.current === 'line_occupied') {
        ctx.save();
        ctx.strokeStyle = '#4f46e5';
        ctx.lineWidth = Math.max(2 * dpr, brushRef.current * v.s);
        ctx.lineCap = 'round';
        ctx.globalAlpha = 0.65;
        ctx.beginPath();
        ctx.moveTo(v.x + (ss.cx + 0.5) * v.s, v.y + (ss.cy + 0.5) * v.s);
        ctx.lineTo(v.x + (hv.cx + 0.5) * v.s, v.y + (hv.cy + 0.5) * v.s);
        ctx.stroke();
        ctx.restore();
      }
    } else if (
      hv &&
      modeRef.current !== 'pan' &&
      modeRef.current !== 'rect_free' &&
      !panningRef.current &&
      !spaceRef.current
    ) {
      const n = brushRef.current;
      const x0 = hv.cx - Math.floor((n - 1) / 2);
      const y0 = hv.cy - Math.floor((n - 1) / 2);
      ctx.strokeStyle = modeRef.current === 'restore' ? '#f59e0b' : '#0891b2';
      ctx.lineWidth = 1.5 * dpr;
      ctx.strokeRect(v.x + x0 * v.s, v.y + y0 * v.s, n * v.s, n * v.s);
    }
  }, []);

  const scheduleDraw = useCallback(() => {
    if (!rafRef.current) {
      rafRef.current = requestAnimationFrame(drawNow);
    }
  }, [drawNow]);

  const flushOffscreen = useCallback(() => {
    const off = offRef.current;
    const img = imgDataRef.current;
    if (off && img) {
      off.getContext('2d')?.putImageData(img, 0, 0);
    }
    scheduleDraw();
  }, [scheduleDraw]);

  const repaintAll = useCallback(() => {
    const cells = cellsRef.current;
    if (!cells) return;
    for (let i = 0; i < cells.length; i++) paintCell(i);
    flushOffscreen();
  }, [paintCell, flushOffscreen]);

  const fitView = useCallback(() => {
    const c = canvasRef.current;
    const g = gridRef.current;
    if (!c || !g) return;
    const s = Math.min(c.width / g.width, c.height / g.height) * 0.94;
    viewRef.current = { s, x: (c.width - g.width * s) / 2, y: (c.height - g.height * s) / 2 };
    scheduleDraw();
  }, [scheduleDraw]);

  const sizeCanvas = useCallback(() => {
    const c = canvasRef.current;
    const w = wrapRef.current;
    if (!c || !w) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.max(1, Math.round(w.clientWidth * dpr));
    c.height = Math.max(1, Math.round(w.clientHeight * dpr));
  }, []);

  const recount = useCallback(() => {
    const cells = cellsRef.current;
    const orig = origRef.current;
    if (!cells || !orig) return;
    const c = { free: 0, occupied: 0, unknown: 0 };
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === orig[i]) continue;
      if (cells[i] === FREE) c.free++;
      else if (cells[i] === OCCUPIED) c.occupied++;
      else c.unknown++;
    }
    setCounts(c);
  }, []);

  // Load grid on open
  useEffect(() => {
    if (!open || !mapName) return;
    const ctrl = new AbortController();
    setLoading(true);
    setError('');
    setNewName(`${mapName}_edit`.slice(0, 44));
    setShowOriginal(false);
    setMarkChanges(true);
    setMode('free');
    undoRef.current = [];
    redoRef.current = [];
    setUndoLen(0);
    setRedoLen(0);
    setCounts({ free: 0, occupied: 0, unknown: 0 });

    consoleApi
      .getMapEditGrid(mapName, ctrl.signal)
      .then((g) => {
        if (ctrl.signal.aborted) return;
        gridRef.current = g;
        setGrid(g);
        origRef.current = g.cells.slice();
        cellsRef.current = g.cells.slice();
        const off = document.createElement('canvas');
        off.width = g.width;
        off.height = g.height;
        offRef.current = off;
        imgDataRef.current = new ImageData(g.width, g.height);
        for (let i = 0; i < g.cells.length; i++) paintCell(i);
        off.getContext('2d')?.putImageData(imgDataRef.current, 0, 0);
        requestAnimationFrame(() => {
          sizeCanvas();
          fitView();
        });
      })
      .catch((err) => {
        if (!ctrl.signal.aborted) {
          setError(err instanceof Error ? err.message : String(err));
        }
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });

    return () => {
      ctrl.abort();
      cancelAnimationFrame(rafRef.current);
    };
  }, [open, mapName, paintCell, sizeCanvas, fitView]);

  useEffect(() => {
    if (!open) return;
    const w = wrapRef.current;
    if (!w) return;
    const obs = new ResizeObserver(() => {
      sizeCanvas();
      scheduleDraw();
    });
    obs.observe(w);
    return () => obs.disconnect();
  }, [open, grid, sizeCanvas, scheduleDraw]);

  useEffect(() => {
    if (open && grid) repaintAll();
  }, [open, grid, showOriginal, markChanges, darkMode, repaintAll]);

  useEffect(() => {
    if (open) scheduleDraw();
  }, [open, brush, mode, scheduleDraw]);

  const applyStroke = useCallback(
    (st: Stroke, isUndo: boolean) => {
      const cells = cellsRef.current;
      if (!cells) return;
      for (let k = 0; k < st.idx.length; k++) {
        const i = st.idx[k];
        cells[i] = isUndo ? st.old[k] : st.newVal ? st.newVal[k] : st.value;
        paintCell(i);
      }
      flushOffscreen();
      recount();
    },
    [paintCell, flushOffscreen, recount]
  );

  const handleUndo = useCallback(() => {
    const st = undoRef.current.pop();
    if (!st) return;
    redoRef.current.push(st);
    setUndoLen(undoRef.current.length);
    setRedoLen(redoRef.current.length);
    applyStroke(st, true);
  }, [applyStroke]);

  const handleRedo = useCallback(() => {
    const st = redoRef.current.pop();
    if (!st) return;
    undoRef.current.push(st);
    setUndoLen(undoRef.current.length);
    setRedoLen(redoRef.current.length);
    applyStroke(st, false);
  }, [applyStroke]);

  useEffect(() => {
    if (!open) return;
    const onKey = (ev: KeyboardEvent) => {
      if ((ev.target as HTMLElement)?.tagName === 'INPUT') return;
      if (ev.code === 'Space') {
        spaceRef.current = ev.type === 'keydown';
        ev.preventDefault();
        return;
      }
      if (ev.type !== 'keydown') return;
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'z') {
        ev.preventDefault();
        if (ev.shiftKey) handleRedo();
        else handleUndo();
      } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'y') {
        ev.preventDefault();
        handleRedo();
      } else if (ev.key === '[') {
        setBrush((b) => Math.max(1, b - 1));
      } else if (ev.key === ']') {
        setBrush((b) => Math.min(41, b + 1));
      } else if (ev.key === 'Escape' && !saving) {
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    window.addEventListener('keyup', onKey);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('keyup', onKey);
    };
  }, [open, saving, handleUndo, handleRedo, onClose]);

  const toCell = (ev: React.PointerEvent<HTMLCanvasElement> | React.WheelEvent<HTMLCanvasElement>) => {
    const c = canvasRef.current!;
    const r = c.getBoundingClientRect();
    const dpr = c.width / Math.max(1, r.width);
    const sx = (ev.clientX - r.left) * dpr;
    const sy = (ev.clientY - r.top) * dpr;
    const v = viewRef.current;
    return { sx, sy, cx: Math.floor((sx - v.x) / v.s), cy: Math.floor((sy - v.y) / v.s) };
  };

  const stamp = (cx: number, cy: number) => {
    const g = gridRef.current;
    const cells = cellsRef.current;
    const orig = origRef.current;
    const st = strokeRef.current;
    const touched = touchedRef.current;
    if (!g || !cells || !st || !touched) return;
    const isRestore = modeRef.current === 'restore';
    const n = brushRef.current;
    const x0 = Math.max(0, cx - Math.floor((n - 1) / 2));
    const y0 = Math.max(0, cy - Math.floor((n - 1) / 2));
    const x1 = Math.min(g.width - 1, x0 + n - 1);
    const y1 = Math.min(g.height - 1, y0 + n - 1);
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const i = y * g.width + x;
        const targetVal = isRestore && orig ? orig[i] : st.value;
        if (touched.has(i) || cells[i] === targetVal) continue;
        touched.add(i);
        st.idx.push(i);
        st.old.push(cells[i]);
        if (st.newVal) st.newVal.push(targetVal);
        cells[i] = targetVal;
        paintCell(i);
      }
    }
  };

  const drawLine = (a: { cx: number; cy: number }, b: { cx: number; cy: number }) => {
    const steps = Math.max(Math.abs(b.cx - a.cx), Math.abs(b.cy - a.cy), 1);
    for (let k = 1; k <= steps; k++) {
      stamp(Math.round(a.cx + ((b.cx - a.cx) * k) / steps), Math.round(a.cy + ((b.cy - a.cy) * k) / steps));
    }
  };

  const handleSave = async (overwrite = false) => {
    const cells = cellsRef.current;
    const target = overwrite ? mapName : newName.trim();
    if (!cells || !target || !dirty) return;
    setSaving(true);
    setError('');
    try {
      const res = await consoleApi.saveEditedMap(mapName, target, cells, overwrite);
      onSaved(res.name, res.message);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  if (!open) return null;

  const metersBrush = grid ? (brush * grid.resolution).toFixed(2) : '0.00';

  return (
    <div
      data-testid="map-edit-modal"
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/55 backdrop-blur-xs p-3 sm:p-5"
    >
      <div className="glass-panel rounded-2xl w-full max-w-[1160px] h-[88vh] flex flex-col overflow-hidden bg-white/95 dark:bg-slate-900/95">
        {/* Header */}
        <div className="px-4 py-3 border-b border-slate-200/80 dark:border-slate-700/80 flex items-center justify-between gap-3">
          <div className="min-w-0">
            <h2 className="text-sm font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
              <span>编辑 2D 栅格地图 · {mapName}</span>
              {grid && (
                <span className="font-mono text-[11px] font-normal text-slate-500 dark:text-slate-400">
                  {grid.width} × {grid.height} 格 · {grid.resolution} m/格
                </span>
              )}
            </h2>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
              擦除噪点、补全未扫到的墙面或恢复未知区。保存时另存为新版本，原地图与 3D 点云完全保留。
            </p>
          </div>
          <button
            type="button"
            disabled={saving}
            onClick={onClose}
            className="w-8 h-8 rounded-lg flex items-center justify-center text-slate-500 hover:bg-slate-200/70 dark:hover:bg-slate-800 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Toolbar */}
        <div className="px-4 py-2 border-b border-slate-200/70 dark:border-slate-700/70 flex flex-wrap items-center justify-between gap-2 bg-slate-50/75 dark:bg-slate-950/40">
          <div className="flex flex-wrap items-center gap-1.5">
            {(
              [
                ['free', '橡皮擦(空闲)', Eraser],
                ['rect_free', '框选擦除', Square],
                ['occupied', '画障碍墙', PenTool],
                ['line_occupied', '直线画墙', Minus],
                ['unknown', '设为未知', HelpCircle],
                ['restore', '还原原图', RotateCcw],
                ['pan', '平移画布', Hand],
              ] as const
            ).map(([id, label, Icon]) => (
              <button
                key={id}
                type="button"
                data-testid={`map-edit-mode-${id}`}
                onClick={() => setMode(id)}
                className={`h-8 px-2.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 border cursor-pointer transition ${
                  mode === id
                    ? 'btn-accent-grad border-transparent'
                    : 'bg-white dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-cyan-400'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{label}</span>
              </button>
            ))}

            <span className="h-5 w-px bg-slate-300 dark:bg-slate-700 mx-1" />

            <label className="inline-flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
              <span>笔刷</span>
              <input
                type="range"
                min={1}
                max={25}
                value={brush}
                onChange={(e) => setBrush(Number(e.target.value))}
                className="w-24 accent-cyan-600 cursor-pointer"
              />
              <span className="font-mono text-[11px] text-slate-700 dark:text-slate-200 w-24">
                {brush} 格 (≈{metersBrush}m)
              </span>
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              disabled={undoLen === 0}
              onClick={handleUndo}
              title="撤销 (Ctrl+Z)"
              className="h-8 px-2.5 rounded-lg text-xs border bg-white dark:bg-slate-800 border-slate-200 dark:border-slate-700 disabled:opacity-40 inline-flex items-center gap-1 cursor-pointer"
            >
              <Undo2 className="w-3.5 h-3.5" />
              撤销
            </button>
            <button
              type="button"
              disabled={redoLen === 0}
              onClick={handleRedo}
              title="重做 (Ctrl+Y)"
              className="h-8 px-2.5 rounded-lg text-xs border bg-white dark:bg-slate-800 border-slate-200 dark:border-slate-700 disabled:opacity-40 inline-flex items-center gap-1 cursor-pointer"
            >
              <Redo2 className="w-3.5 h-3.5" />
              重做
            </button>
            <button
              type="button"
              onClick={fitView}
              className="h-8 px-2.5 rounded-lg text-xs border bg-white dark:bg-slate-800 border-slate-200 dark:border-slate-700 inline-flex items-center gap-1 cursor-pointer"
            >
              <Maximize2 className="w-3.5 h-3.5" />
              适配窗口
            </button>
            <button
              type="button"
              onClick={() => setShowOriginal((v) => !v)}
              className={`h-8 px-2.5 rounded-lg text-xs border inline-flex items-center gap-1 cursor-pointer ${
                showOriginal
                  ? 'bg-amber-500 text-slate-950 border-amber-500 font-semibold'
                  : 'bg-white dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200'
              }`}
            >
              <Eye className="w-3.5 h-3.5" />
              {showOriginal ? '正查看原图' : '对比原图'}
            </button>
            <label className="inline-flex items-center gap-1 text-xs text-slate-600 dark:text-slate-300 px-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={markChanges}
                onChange={(e) => setMarkChanges(e.target.checked)}
                className="accent-cyan-600"
              />
              <span>标出改动</span>
            </label>
          </div>
        </div>

        {/* Canvas workspace */}
        <div ref={wrapRef} className="relative flex-1 min-h-0 overflow-hidden select-none">
          {loading && (
            <div className="absolute inset-0 flex items-center justify-center text-xs text-slate-500">
              正在加载栅格数据...
            </div>
          )}
          {error && (
            <div className="absolute top-3 left-3 right-3 z-10 px-3 py-2 rounded-xl bg-red-500/15 border border-red-400/60 text-xs text-red-700 dark:text-red-300">
              {error}
            </div>
          )}
          <canvas
            ref={canvasRef}
            className={`w-full h-full block touch-none ${
              mode === 'pan' ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'
            }`}
            onContextMenu={(e) => e.preventDefault()}
            onPointerDown={(ev) => {
              if (!gridRef.current) return;
              if (showOrigRef.current && ev.button === 0 && modeRef.current !== 'pan' && !spaceRef.current) return;
              ev.currentTarget.setPointerCapture(ev.pointerId);
              const p = toCell(ev);
              if (ev.button !== 0 || modeRef.current === 'pan' || spaceRef.current) {
                panningRef.current = { px: p.sx, py: p.sy, vx: viewRef.current.x, vy: viewRef.current.y };
                return;
              }
              const m = modeRef.current;
              if (m === 'rect_free' || m === 'line_occupied') {
                shapeStartRef.current = { cx: p.cx, cy: p.cy };
                hoverRef.current = { cx: p.cx, cy: p.cy };
                scheduleDraw();
                return;
              }
              if (m === 'restore') {
                strokeRef.current = { value: FREE, newVal: [], idx: [], old: [] };
              } else {
                strokeRef.current = { value: VALUE_OF[m as 'free' | 'occupied' | 'unknown'], idx: [], old: [] };
              }
              touchedRef.current = new Set();
              lastRef.current = { cx: p.cx, cy: p.cy };
              stamp(p.cx, p.cy);
              flushOffscreen();
            }}
            onPointerMove={(ev) => {
              if (!gridRef.current) return;
              const p = toCell(ev);
              hoverRef.current = { cx: p.cx, cy: p.cy };
              if (panningRef.current) {
                viewRef.current.x = panningRef.current.vx + p.sx - panningRef.current.px;
                viewRef.current.y = panningRef.current.vy + p.sy - panningRef.current.py;
              } else if (shapeStartRef.current) {
                scheduleDraw();
                return;
              } else if (strokeRef.current && lastRef.current) {
                drawLine(lastRef.current, p);
                lastRef.current = { cx: p.cx, cy: p.cy };
                flushOffscreen();
                return;
              }
              scheduleDraw();
            }}
            onPointerUp={(ev) => {
              panningRef.current = null;
              const ss = shapeStartRef.current;
              shapeStartRef.current = null;
              const g = gridRef.current;
              const cells = cellsRef.current;
              if (ss && g && cells) {
                const p = toCell(ev);
                if (modeRef.current === 'rect_free') {
                  const x0 = Math.max(0, Math.min(ss.cx, p.cx));
                  const y0 = Math.max(0, Math.min(ss.cy, p.cy));
                  const x1 = Math.min(g.width - 1, Math.max(ss.cx, p.cx));
                  const y1 = Math.min(g.height - 1, Math.max(ss.cy, p.cy));
                  const st: Stroke = { value: FREE, idx: [], old: [] };
                  for (let y = y0; y <= y1; y++) {
                    for (let x = x0; x <= x1; x++) {
                      const i = y * g.width + x;
                      if (cells[i] === FREE) continue;
                      st.idx.push(i);
                      st.old.push(cells[i]);
                      cells[i] = FREE;
                      paintCell(i);
                    }
                  }
                  if (st.idx.length > 0) {
                    undoRef.current.push(st);
                    redoRef.current = [];
                    setUndoLen(undoRef.current.length);
                    setRedoLen(0);
                    flushOffscreen();
                    recount();
                  } else {
                    scheduleDraw();
                  }
                } else if (modeRef.current === 'line_occupied') {
                  strokeRef.current = { value: OCCUPIED, idx: [], old: [] };
                  touchedRef.current = new Set();
                  stamp(ss.cx, ss.cy);
                  drawLine(ss, p);
                  flushOffscreen();
                }
              }
              if (strokeRef.current && strokeRef.current.idx.length > 0) {
                undoRef.current.push(strokeRef.current);
                redoRef.current = [];
                setUndoLen(undoRef.current.length);
                setRedoLen(0);
              }
              strokeRef.current = null;
              touchedRef.current = null;
              lastRef.current = null;
              recount();
            }}
            onPointerLeave={() => {
              hoverRef.current = null;
              scheduleDraw();
            }}
            onWheel={(ev) => {
              if (!gridRef.current) return;
              ev.preventDefault();
              const p = toCell(ev);
              const k = Math.exp(-ev.deltaY * 0.0015);
              const v = viewRef.current;
              const s = Math.min(80, Math.max(0.25, v.s * k));
              v.x = p.sx - ((p.sx - v.x) * s) / v.s;
              v.y = p.sy - ((p.sy - v.y) * s) / v.s;
              v.s = s;
              scheduleDraw();
            }}
          />
        </div>

        {/* Footer: stats + new version save */}
        <div className="px-4 py-3 border-t border-slate-200/80 dark:border-slate-700/80 flex flex-wrap items-center justify-between gap-3 bg-slate-50/75 dark:bg-slate-950/40">
          <div className="text-xs text-slate-600 dark:text-slate-300 space-y-0.5">
            <div className="font-mono">
              {dirty
                ? `已改动：空闲 ${counts.free} · 障碍 ${counts.occupied} · 未知 ${counts.unknown} 格`
                : '尚未改动（左键涂画；右键/按住空格拖动平移；滚轮缩放；[ ] 调笔刷）'}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              data-testid="map-edit-overwrite-btn"
              disabled={!dirty || saving}
              onClick={() => void handleSave(true)}
              className="h-8 px-3 rounded-lg text-xs font-semibold bg-emerald-600 hover:bg-emerald-500 text-white disabled:opacity-40 inline-flex items-center gap-1.5 cursor-pointer"
              title="直接覆盖保存至当前地图"
            >
              <Save className="w-3.5 h-3.5" />
              <span>{saving ? '保存中...' : '直接保存'}</span>
            </button>
            <input
              data-testid="map-edit-new-name-input"
              type="text"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder="新版本地图名称"
              className="h-8 px-2.5 rounded-lg text-xs font-mono bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-700 text-slate-800 dark:text-slate-100 w-44"
            />
            <button
              type="button"
              data-testid="map-edit-save-btn"
              disabled={!dirty || saving || !newName.trim()}
              onClick={() => void handleSave(false)}
              className="h-8 px-3.5 rounded-lg text-xs font-semibold btn-accent-grad disabled:opacity-40 inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Save className="w-3.5 h-3.5" />
              <span>{saving ? '保存中...' : '另存为新版本'}</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
