import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  Columns3,
  Eye,
  Loader2,
  Maximize2,
  Pause,
  Play,
  RefreshCw,
  ScanSearch,
  Square,
  X,
} from 'lucide-react';
import type {
  CameraSource,
  LatestVisionFrame,
  RobotStatus,
  VisionYoloBoxesResponse,
} from '../types/console';
import { consoleApi } from '../services/api';
import { formatClockTime } from '../utils/consoleHelpers';

interface RobotCameraCardProps {
  status: RobotStatus;
  compact?: boolean;
  defaultStreamMode?: 'snapshot' | 'mjpeg';
  showSourceSelector?: boolean;
}

const CAMERA_LABELS: Array<{ id: CameraSource; label: string }> = [
  { id: 'rgb_front', label: '前视主摄' },
  { id: 'rgbd_head', label: '头部俯视' },
  { id: 'rgb_rear', label: '后置视角' },
];

const BOX_COLORS = ['#22d3ee', '#34d399', '#f59e0b', '#f472b6', '#a78bfa', '#38bdf8'];

function renderYoloSvgOverlay(
  res: VisionYoloBoxesResponse | undefined,
  fit: 'cover' | 'contain'
) {
  if (!res?.ok || !Array.isArray(res.detections) || res.detections.length === 0) {
    return null;
  }
  const iw = Math.max(64, res.image_width || 640);
  const ih = Math.max(64, res.image_height || 480);
  const strokeW = Math.max(2, iw / 240);
  const fontSize = Math.max(12, Math.round(iw / 42));
  return (
    <svg
      data-testid={`yolo-svg-overlay-${res.source}`}
      viewBox={`0 0 ${iw} ${ih}`}
      preserveAspectRatio={fit === 'cover' ? 'xMidYMid slice' : 'xMidYMid meet'}
      className="pointer-events-none absolute inset-0 w-full h-full"
    >
      {res.detections.map((det, idx) => {
        const box = det.bbox_xyxy;
        if (!Array.isArray(box) || box.length < 4) return null;
        const x1 = Math.max(0, Math.min(iw, Number(box[0])));
        const y1 = Math.max(0, Math.min(ih, Number(box[1])));
        const x2 = Math.max(x1 + 2, Math.min(iw, Number(box[2])));
        const y2 = Math.max(y1 + 2, Math.min(ih, Number(box[3])));
        const color = BOX_COLORS[idx % BOX_COLORS.length];
        const title = `${det.canonical_label || det.label} ${Math.round((det.conf || 0) * 100)}%`;
        const tagW = Math.min(iw - x1, Math.max(fontSize * 3.5, title.length * fontSize * 0.62 + 12));
        const tagH = fontSize + 8;
        const tagY = y1 >= tagH ? y1 - tagH : y1;
        return (
          <g key={`${det.label}-${idx}`}>
            <rect
              x={x1}
              y={y1}
              width={x2 - x1}
              height={y2 - y1}
              fill="none"
              stroke={color}
              strokeWidth={strokeW}
              rx={4}
            />
            <rect
              x={x1}
              y={tagY}
              width={tagW}
              height={tagH}
              fill="rgba(15, 23, 42, 0.84)"
              rx={3}
            />
            <text
              x={x1 + 5}
              y={tagY + fontSize}
              fill={color}
              fontSize={fontSize}
              fontWeight="700"
              fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
            >
              {title}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function RobotCameraCard({
  status,
  compact = false,
  defaultStreamMode = 'snapshot',
  showSourceSelector = true,
}: RobotCameraCardProps) {
  const [framesBySource, setFramesBySource] = useState<Partial<Record<CameraSource, LatestVisionFrame>>>({});
  const [paused, setPaused] = useState(false);
  const [enlargedSource, setEnlargedSource] = useState<CameraSource | null>(null);
  const [loading, setLoading] = useState(false);
  const [measuredFps, setMeasuredFps] = useState<number>(0);
  const [streamMode, setStreamMode] = useState<'snapshot' | 'mjpeg'>(defaultStreamMode);
  const [cameraSource, setCameraSource] = useState<CameraSource>('rgb_front');
  const [viewLayout, setViewLayout] = useState<'single' | 'triple'>('single');
  const [mjpegErrors, setMjpegErrors] = useState<Partial<Record<CameraSource, boolean>>>({});

  const [yoloEnabled, setYoloEnabled] = useState(false);
  const [yoloBySource, setYoloBySource] = useState<Partial<Record<CameraSource, VisionYoloBoxesResponse>>>({});

  const [ovEnabled, setOvEnabled] = useState(false);
  const [ovBusy, setOvBusy] = useState(false);
  const [ovCount, setOvCount] = useState(0);
  const [locateQuery, setLocateQuery] = useState('');
  const [locateBusy, setLocateBusy] = useState(false);
  const [locateResult, setLocateResult] = useState<{
    found: boolean;
    label?: string;
    confidence?: number;
    distance_m?: number | null;
    summary_cn?: string;
    reason?: string;
  } | null>(null);

  const inFlightRef = useRef(false);
  const yoloInFlightRef = useRef(false);
  const mountedRef = useRef(true);
  const abortRef = useRef<AbortController | null>(null);
  const yoloAbortRef = useRef<AbortController | null>(null);
  const lastFrameIdRef = useRef<string>('');
  const lastChangeMsRef = useRef<number>(0);

  const effectiveTriple = viewLayout === 'triple' && showSourceSelector;
  const activeSources: CameraSource[] = effectiveTriple
    ? ['rgb_front', 'rgbd_head', 'rgb_rear']
    : [cameraSource];
  const frame = framesBySource[cameraSource] ?? null;
  const mjpegError = Boolean(mjpegErrors[cameraSource]);

  useEffect(() => {
    mountedRef.current = true;
    void consoleApi
      .getDiscoveredObjects()
      .then((res) => {
        if (!mountedRef.current) return;
        setOvEnabled(Boolean(res?.open_vocab?.enabled));
        setOvCount(res?.objects?.length ?? res?.open_vocab?.count ?? 0);
      })
      .catch(() => {});
    return () => {
      mountedRef.current = false;
      abortRef.current?.abort();
      abortRef.current = null;
      yoloAbortRef.current?.abort();
      yoloAbortRef.current = null;
    };
  }, []);

  const handleToggleStandaloneYolo = async () => {
    setOvBusy(true);
    try {
      const res = await consoleApi.configureOpenVocab({ enabled: !ovEnabled });
      setOvEnabled(Boolean(res.open_vocab?.enabled));
      setOvCount(res.discovered_objects?.length ?? res.open_vocab?.count ?? 0);
    } catch {
      // keep existing UI state cleanly
    } finally {
      if (mountedRef.current) setOvBusy(false);
    }
  };

  const handleLocateOnce = async () => {
    const q = locateQuery.trim() || 'chair';
    setLocateBusy(true);
    try {
      const res = await consoleApi.locateObject({ object_name: q });
      if (!mountedRef.current) return;
      setLocateResult({
        found: Boolean(res.found),
        label: res.canonical_label || res.label || q,
        confidence: typeof res.confidence === 'number' ? res.confidence : undefined,
        distance_m: res.distance_m,
        summary_cn: res.summary_cn,
        reason: res.reason,
      });
    } catch (err) {
      if (mountedRef.current) {
        setLocateResult({
          found: false,
          summary_cn: err instanceof Error ? err.message : '视觉检测请求失败',
        });
      }
    } finally {
      if (mountedRef.current) setLocateBusy(false);
    }
  };

  const fetchLatest = useCallback(async (sourcesToFetch?: CameraSource[]) => {
    if (inFlightRef.current || !mountedRef.current) return;
    const targets: CameraSource[] =
      sourcesToFetch && sourcesToFetch.length > 0
        ? sourcesToFetch
        : effectiveTriple
          ? ['rgb_front', 'rgbd_head', 'rgb_rear']
          : [cameraSource];
    inFlightRef.current = true;
    setLoading(true);
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const results = await Promise.all(
        targets.map(async (src) => {
          const next = await consoleApi.getLatestVisionFrame(src, controller.signal);
          return [src, next] as const;
        })
      );
      if (!mountedRef.current) return;
      setFramesBySource((prev) => {
        const merged = { ...prev };
        for (const [src, next] of results) {
          merged[src] = next;
        }
        return merged;
      });
      const primary = results.find(([src]) => src === cameraSource)?.[1];
      if (primary && primary.available && primary.image_b64) {
        const key = `${primary.frame_id || ''}:${primary.timestamp_s || ''}`;
        const nowMs = performance.now();
        if (key !== lastFrameIdRef.current) {
          if (lastChangeMsRef.current > 0) {
            const dt = (nowMs - lastChangeMsRef.current) / 1000.0;
            if (dt > 0.05 && dt < 15.0) {
              setMeasuredFps(Math.round((1.0 / dt) * 10) / 10);
            }
          }
          lastFrameIdRef.current = key;
          lastChangeMsRef.current = nowMs;
        }
      }
    } catch {
      // Keep last cached preview cleanly without noisy alerts
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      inFlightRef.current = false;
      if (mountedRef.current) {
        setLoading(false);
      }
    }
  }, [cameraSource, effectiveTriple]);

  useEffect(() => {
    const needsSnapshotSources = activeSources.filter(
      (src) => streamMode !== 'mjpeg' || Boolean(mjpegErrors[src])
    );
    if (paused || needsSnapshotSources.length === 0) {
      abortRef.current?.abort();
      abortRef.current = null;
      return;
    }
    void fetchLatest(needsSnapshotSources);
    const timer = window.setInterval(() => {
      if (typeof document !== 'undefined' && document.hidden) return;
      void fetchLatest(needsSnapshotSources);
    }, 650);
    return () => {
      window.clearInterval(timer);
      abortRef.current?.abort();
      abortRef.current = null;
    };
  }, [fetchLatest, paused, streamMode, cameraSource, effectiveTriple, mjpegErrors]);

  useEffect(() => {
    if (!yoloEnabled || paused) {
      yoloAbortRef.current?.abort();
      yoloAbortRef.current = null;
      if (!yoloEnabled) {
        setYoloBySource({});
      }
      return;
    }
    const sources = effectiveTriple
      ? (['rgb_front', 'rgbd_head', 'rgb_rear'] as CameraSource[])
      : [cameraSource];
    const pollYolo = async () => {
      if (yoloInFlightRef.current || !mountedRef.current) return;
      if (typeof document !== 'undefined' && document.hidden) return;
      yoloInFlightRef.current = true;
      const controller = new AbortController();
      yoloAbortRef.current = controller;
      try {
        const resList = await Promise.all(
          sources.map(async (src) => {
            try {
              const r = await consoleApi.getVisionYoloBoxes(src, controller.signal);
              return [src, r] as const;
            } catch {
              return null;
            }
          })
        );
        if (!mountedRef.current) return;
        setYoloBySource((prev) => {
          const next = { ...prev };
          for (const entry of resList) {
            if (entry) {
              next[entry[0]] = entry[1];
            }
          }
          return next;
        });
      } finally {
        if (yoloAbortRef.current === controller) {
          yoloAbortRef.current = null;
        }
        yoloInFlightRef.current = false;
      }
    };
    void pollYolo();
    const timer = window.setInterval(() => {
      void pollYolo();
    }, 450);
    return () => {
      window.clearInterval(timer);
      yoloAbortRef.current?.abort();
      yoloAbortRef.current = null;
    };
  }, [yoloEnabled, paused, effectiveTriple, cameraSource]);

  useEffect(() => {
    if (!enlargedSource) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') setEnlargedSource(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [enlargedSource]);

  const useMjpeg = streamMode === 'mjpeg' && !paused && !mjpegError;
  const hasSnapshot = Boolean(frame?.available && frame?.image_b64);
  const hasFrame = useMjpeg || hasSnapshot;
  const displayFps =
    useMjpeg
      ? 6.0
      : typeof frame?.fps === 'number' && frame.fps > 0
        ? frame.fps
        : measuredFps > 0
          ? measuredFps
          : 0;
  const tsText = frame?.timestamp_s
    ? formatClockTime(new Date(frame.timestamp_s * 1000))
    : '--:--:--';
  const ageText =
    typeof frame?.age_s === 'number' ? `${frame.age_s.toFixed(1)}s前` : '';

  const getCamVisualState = (src: CameraSource) => {
    const camFrame = framesBySource[src] ?? null;
    const camMjpegErr = Boolean(mjpegErrors[src]);
    const camUseMjpeg = streamMode === 'mjpeg' && !paused && !camMjpegErr;
    const camHasSnap = Boolean(camFrame?.available && camFrame?.image_b64);
    const camHasFrame = camUseMjpeg || camHasSnap;
    const camImgSrc = camUseMjpeg
      ? `/api/vision/mjpeg?source=${encodeURIComponent(src)}&fps=6`
      : camHasSnap
        ? `data:image/jpeg;base64,${camFrame!.image_b64}`
        : '';
    return { camFrame, camUseMjpeg, camHasFrame, camImgSrc };
  };

  const enlargedState = enlargedSource ? getCamVisualState(enlargedSource) : null;
  const enlargedYolo = enlargedSource && yoloEnabled ? yoloBySource[enlargedSource] : undefined;
  const totalLiveYoloBoxes = activeSources.reduce(
    (sum, src) => sum + (yoloBySource[src]?.detections?.length ?? 0),
    0
  );

  return (
    <>
      <section
        aria-label="机器人第一视角实时画面"
        className="glass-panel rounded-2xl overflow-hidden flex flex-col shrink-0"
      >
        {/* Top Viewport Header */}
        <div className="px-3 py-2 flex items-center justify-between gap-2 border-b border-slate-200/70 dark:border-slate-800/80">
          <div className="flex items-center gap-1.5 min-w-0">
            <Camera className="w-3.5 h-3.5 text-cyan-600 dark:text-cyan-400 shrink-0" />
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100 whitespace-nowrap">
              第一视角画面
            </span>
            <span
              className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10px] font-mono font-semibold ${
                hasFrame && !paused
                  ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                  : 'bg-slate-200/80 dark:bg-slate-800 text-slate-500 dark:text-slate-400'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  hasFrame && !paused ? 'bg-emerald-500 animate-pulse' : 'bg-slate-400'
                }`}
              />
              {paused ? 'PAUSED' : useMjpeg ? 'MJPEG' : hasSnapshot ? 'LIVE' : 'IDLE'}
            </span>
          </div>

          <div className="flex items-center gap-1 shrink-0 flex-wrap justify-end">
            <button
              type="button"
              data-testid="camera-yolo-overlay-toggle"
              onClick={() => setYoloEnabled((v) => !v)}
              title="显式开启/关闭相机画面上的实时 YOLO 检测框叠加"
              className={`px-1.5 py-0.5 rounded text-[10px] font-semibold border cursor-pointer transition-colors ${
                yoloEnabled
                  ? 'bg-violet-600 border-violet-500 text-white shadow-xs'
                  : 'bg-slate-100 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300'
              }`}
            >
              {yoloEnabled ? `YOLO框 开 (${totalLiveYoloBoxes})` : 'YOLO框 关'}
            </button>
            {showSourceSelector && (
              <button
                type="button"
                data-testid="camera-triple-view-toggle"
                onClick={() => setViewLayout((v) => (v === 'triple' ? 'single' : 'triple'))}
                title="切换单视角或三视角（前视主摄 + 头部俯视 + 后置视角）同时预览"
                className={`px-1.5 py-0.5 rounded text-[10px] font-medium border inline-flex items-center gap-1 cursor-pointer ${
                  effectiveTriple
                    ? 'bg-cyan-600 border-cyan-500 text-white'
                    : 'bg-slate-100 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300'
                }`}
              >
                {effectiveTriple ? <Square className="w-2.5 h-2.5" /> : <Columns3 className="w-2.5 h-2.5" />}
                <span>{effectiveTriple ? '三视角' : '单视角'}</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                setMjpegErrors({});
                setStreamMode((m) => (m === 'mjpeg' ? 'snapshot' : 'mjpeg'));
              }}
              className={`px-1.5 py-0.5 rounded text-[10px] font-mono border cursor-pointer ${
                streamMode === 'mjpeg' && !mjpegError
                  ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-700 dark:text-cyan-300'
                  : 'bg-slate-100 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-500'
              }`}
              title="切换 MJPEG 流畅流或低频单帧"
            >
              {streamMode === 'mjpeg' ? '流畅' : '单帧'}
            </button>
            <span className="hidden sm:inline font-mono text-[10.5px] text-slate-500 dark:text-slate-400 tabular-nums mr-0.5">
              {displayFps > 0 ? `${displayFps.toFixed(1)}fps` : tsText}
            </span>
            {!useMjpeg && (
              <button
                type="button"
                onClick={() => void fetchLatest()}
                disabled={loading}
                aria-label="手动刷新头部画面"
                title="手动刷新一帧"
                className="p-1 rounded-lg text-slate-500 hover:text-slate-800 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer disabled:opacity-50"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              </button>
            )}
            <button
              type="button"
              onClick={() => setPaused((v) => !v)}
              aria-label={paused ? '恢复画面轮询' : '暂停画面轮询'}
              title={paused ? '恢复预览' : '暂停预览'}
              className="p-1 rounded-lg text-slate-500 hover:text-slate-800 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
            >
              {paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
            </button>
            {hasFrame && (
              <button
                type="button"
                onClick={() => setEnlargedSource(cameraSource)}
                aria-label="放大查看实时画面"
                title="点击放大画面"
                className="p-1 rounded-lg text-slate-500 hover:text-slate-800 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
              >
                <Maximize2 className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>

        {showSourceSelector && !effectiveTriple && (
          <div className="px-2.5 py-1.5 flex items-center gap-1 border-b border-slate-200/60 dark:border-slate-800/70 bg-slate-50/70 dark:bg-slate-900/50">
            {CAMERA_LABELS.map((cam) => (
              <button
                key={cam.id}
                type="button"
                onClick={() => {
                  setMjpegErrors((prev) => ({ ...prev, [cam.id]: false }));
                  setMeasuredFps(0);
                  lastFrameIdRef.current = '';
                  lastChangeMsRef.current = 0;
                  setCameraSource(cam.id);
                }}
                className={`px-2 py-0.5 rounded-md text-[10.5px] font-medium cursor-pointer transition-colors ${
                  cameraSource === cam.id
                    ? 'bg-cyan-600 text-white'
                    : 'text-slate-600 dark:text-slate-300 hover:bg-slate-200/70 dark:hover:bg-slate-800'
                }`}
              >
                {cam.label}
              </button>
            ))}
          </div>
        )}

        {/* Camera Aspect Viewport(s) */}
        {effectiveTriple ? (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-1.5 p-1.5 bg-slate-950">
            {CAMERA_LABELS.map((cam) => {
              const { camUseMjpeg, camHasFrame, camImgSrc } = getCamVisualState(cam.id);
              const camYolo = yoloEnabled ? yoloBySource[cam.id] : undefined;
              const detCnt = camYolo?.detections?.length ?? 0;
              return (
                <div
                  key={cam.id}
                  className={`relative aspect-[16/10] bg-slate-900 rounded-lg overflow-hidden border border-slate-800 flex items-center justify-center ${
                    camHasFrame ? 'cursor-zoom-in' : ''
                  }`}
                  onClick={() => {
                    if (camHasFrame) setEnlargedSource(cam.id);
                  }}
                >
                  {camHasFrame ? (
                    <>
                      <img
                        src={camImgSrc}
                        alt={`灵犀 X2 ${cam.label}`}
                        className="w-full h-full object-cover"
                        onError={() => {
                          if (camUseMjpeg) {
                            setMjpegErrors((prev) => ({ ...prev, [cam.id]: true }));
                            void fetchLatest([cam.id]);
                          }
                        }}
                      />
                      {yoloEnabled && renderYoloSvgOverlay(camYolo, 'cover')}
                    </>
                  ) : (
                    <div className="flex flex-col items-center gap-1 text-slate-500 px-2 text-center">
                      <CameraOff className="w-4 h-4" />
                      <span className="text-[10px]">等待 {cam.label} 帧</span>
                    </div>
                  )}
                  <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-slate-950/85 via-slate-950/35 to-transparent px-2 py-1 flex items-center justify-between text-[9.5px] font-mono text-slate-200 pointer-events-none">
                    <span>{cam.label}</span>
                    <span>
                      {yoloEnabled
                        ? camYolo?.ok
                          ? `YOLO ${detCnt} 框`
                          : camYolo?.reason || '识别中…'
                        : cam.id}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <div
            className={`relative bg-slate-950 flex items-center justify-center overflow-hidden ${
              compact ? 'aspect-[16/9]' : 'aspect-[16/10]'
            } ${hasFrame ? 'cursor-zoom-in' : ''}`}
            onClick={() => {
              if (hasFrame) setEnlargedSource(cameraSource);
            }}
          >
            {hasFrame ? (
              <>
                {(() => {
                  const { camImgSrc } = getCamVisualState(cameraSource);
                  return (
                    <img
                      src={camImgSrc}
                      alt="灵犀 X2 头部相机第一视角实时画面"
                      className="w-full h-full object-cover"
                      onError={() => {
                        if (useMjpeg) {
                          setMjpegErrors((prev) => ({ ...prev, [cameraSource]: true }));
                          void fetchLatest([cameraSource]);
                        }
                      }}
                    />
                  );
                })()}
                {yoloEnabled && renderYoloSvgOverlay(yoloBySource[cameraSource], 'cover')}
                <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-slate-950/80 via-slate-950/30 to-transparent px-2.5 py-1.5 flex items-center justify-between text-[10px] font-mono text-slate-200 pointer-events-none">
                  <span>
                    {cameraSource} · {useMjpeg ? '6 FPS 实时流' : '零缓存直出'}
                    {yoloEnabled
                      ? ` · YOLO ${yoloBySource[cameraSource]?.detections?.length ?? 0} 框${
                          typeof yoloBySource[cameraSource]?.latency_ms === 'number'
                            ? ` (${yoloBySource[cameraSource]!.latency_ms!.toFixed(0)}ms)`
                            : ''
                        }`
                      : ''}
                  </span>
                  <span>{useMjpeg ? 'MJPEG' : ageText ? `${tsText} (${ageText})` : tsText}</span>
                </div>
              </>
            ) : (
              <div className="flex flex-col items-center justify-center gap-1.5 px-4 text-center text-slate-400">
                <CameraOff className="w-6 h-6 text-slate-500" />
                <p className="text-xs font-medium text-slate-300">
                  当前通道 ({cameraSource}) 无实时压缩帧
                </p>
                <p className="text-[10.5px] text-slate-500 leading-snug">
                  等待机载 Orin 压缩相机流（主前视已切至原生 10Hz 双目左摄）；也可切换上方视角
                </p>
                <div className="flex items-center gap-1.5 mt-1">
                  {CAMERA_LABELS.filter((c) => c.id !== cameraSource).map((alt) => (
                    <button
                      key={alt.id}
                      type="button"
                      onClick={() => {
                        setMjpegErrors((prev) => ({ ...prev, [alt.id]: false }));
                        setCameraSource(alt.id);
                      }}
                      className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 text-[10.5px] cursor-pointer"
                    >
                      切至{alt.label}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Standalone YOLOE Open-Vocab Detection & 3D Localization Strip */}
        <div className="px-2.5 py-2 border-t border-slate-200/70 dark:border-slate-800/80 bg-slate-50/75 dark:bg-slate-900/60 space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <button
              type="button"
              data-testid="standalone-open-vocab-toggle"
              disabled={ovBusy}
              onClick={() => void handleToggleStandaloneYolo()}
              className={`px-2 py-1 rounded-lg text-[10.5px] font-medium inline-flex items-center gap-1 border cursor-pointer disabled:opacity-50 ${
                ovEnabled
                  ? 'bg-violet-600 text-white border-violet-500'
                  : 'bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-200 border-slate-200 dark:border-slate-700 hover:border-violet-400'
              }`}
              title="无需开启建图，随时开关独立 YOLOE 开放词汇视觉感知"
            >
              <Eye className="w-3 h-3" />
              <span>{ovEnabled ? 'YOLOE 检测中' : '开启独立 YOLOE 检测'}</span>
            </button>
            <span className="text-[10px] font-mono text-slate-500 dark:text-slate-400">
              {status.vision_detector_ready !== false ? 'YOLOE 就绪' : 'YOLOE 离线'}
              {ovCount > 0 ? ` · 发现 ${ovCount}` : ''}
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              data-testid="standalone-vision-locate-input"
              value={locateQuery}
              onChange={(e) => setLocateQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') void handleLocateOnce();
              }}
              placeholder="输入任意物体做 3D 定位（如：桌子、椅子、机械臂）"
              className="flex-1 min-w-0 h-7 px-2 rounded-lg text-[11px] bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
            />
            <button
              type="button"
              data-testid="standalone-vision-locate-btn"
              disabled={locateBusy}
              onClick={() => void handleLocateOnce()}
              className="h-7 px-2.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-white text-[11px] font-medium inline-flex items-center gap-1 shrink-0 cursor-pointer disabled:opacity-50"
            >
              {locateBusy ? <Loader2 className="w-3 h-3 animate-spin" /> : <ScanSearch className="w-3 h-3" />}
              <span>定位</span>
            </button>
          </div>
          {locateResult && (
            <div
              className={`text-[10.5px] rounded-lg px-2 py-1 border ${
                locateResult.found
                  ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-700 dark:text-emerald-300'
                  : 'bg-amber-500/10 border-amber-500/30 text-amber-700 dark:text-amber-300'
              }`}
            >
              {locateResult.summary_cn ||
                (locateResult.found
                  ? `检测到「${locateResult.label}」${
                      typeof locateResult.distance_m === 'number' ? ` · 约 ${locateResult.distance_m.toFixed(2)}m` : ''
                    }`
                  : `未检测到（${locateResult.reason || 'not_found'}）`)}
            </div>
          )}
        </div>
      </section>

      {/* Click-to-Enlarge Lightbox Modal */}
      {enlargedSource && enlargedState?.camHasFrame && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="头部相机放大实时画面"
          className="fixed inset-0 z-50 bg-slate-950/85 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setEnlargedSource(null)}
        >
          <div
            className="relative max-w-4xl w-full rounded-2xl overflow-hidden bg-slate-950 border border-slate-700 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-4 py-2.5 bg-slate-900/90 border-b border-slate-800 flex items-center justify-between text-xs text-slate-200">
              <span className="font-mono">
                灵犀 X2 {enlargedSource} · {displayFps > 0 ? `${displayFps.toFixed(1)} FPS · ` : ''}
                {enlargedState.camUseMjpeg ? 'MJPEG LIVE' : `${tsText} ${ageText ? `(${ageText})` : ''}`}
                {yoloEnabled && enlargedYolo?.ok ? ` · YOLO ${enlargedYolo.detections.length} 框` : ''}
              </span>
              <button
                type="button"
                aria-label="关闭放大画面"
                onClick={() => setEnlargedSource(null)}
                className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="relative bg-black flex items-center justify-center">
              <img
                src={enlargedState.camImgSrc}
                alt="灵犀 X2 头部相机放大实时画面"
                className="w-full max-h-[80vh] object-contain bg-black"
              />
              {yoloEnabled && renderYoloSvgOverlay(enlargedYolo, 'contain')}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
