/**
 * Shared live SLAM, 2D Grid, RViz Global/Local Costmaps, Saved Maps & System Monitor hook.
 * Keeps point cloud buffers and costmap bitmaps warm across left-sidebar page transitions.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  CostmapLayerMeta,
  PoiCaptureTarget,
  SavedMapItem,
  SlamGridMeta,
  SlamMonitorSnapshot,
} from '../types/console';
import { consoleApi } from '../services/api';
import { PointBuffer } from '../utils/pointCloudStream';

export interface SlamLiveData {
  mapBuf: PointBuffer;
  scanBuf: PointBuffer;
  cloudTick: number;
  cloudExtent: [number, number, number, number, number, number] | null;
  cloudVoxelSize: number;
  cloudSynthetic: boolean;
  cloudPointTotal: number;
  gridMeta: SlamGridMeta | null;
  gridBitmap: ImageBitmap | null;
  globalCostmapMeta: CostmapLayerMeta | null;
  globalCostmapBitmap: ImageBitmap | null;
  localCostmapMeta: CostmapLayerMeta | null;
  localCostmapBitmap: ImageBitmap | null;
  monitor: SlamMonitorSnapshot | null;
  savedMaps: SavedMapItem[];
  officialMaps: SavedMapItem[];
  officialDbError: string;
  activeMapName: string;
  poiTargets: PoiCaptureTarget[];
  refreshMaps: () => Promise<void>;
  refreshMonitor: () => Promise<void>;
  refreshGridAndCostmaps: () => Promise<void>;
  clearCloud: () => Promise<void>;
}

export interface SlamPollOptions {
  /** Fast 1.5s monitor polling on SLAM/Monitor pages. */
  pollMonitor: boolean;
  /** Relaxed background monitor cadence (ms) on desktop non-SLAM pages; 0 disables completely (e.g. mobile). */
  backgroundMonitorMs?: number;
  /** Poll 2D occupancy grid PNG & metadata (only when a 2D/3D map canvas is mounted). */
  pollGrid: boolean;
  /** Poll binary 3D map & live scan point clouds (only on Mapping & Navigation views). */
  pollCloud: boolean;
  /** Poll RViz global & local costmap overlays (only on Navigation view). */
  pollCostmaps: boolean;
}

export function useSlamLiveData(opts: SlamPollOptions): SlamLiveData {
  const { pollMonitor, backgroundMonitorMs = 0, pollGrid, pollCloud, pollCostmaps } = opts;
  const mapBufRef = useRef<PointBuffer>(new PointBuffer());
  const scanBufRef = useRef<PointBuffer>(new PointBuffer());
  const cloudEpochRef = useRef(-1);
  const cloudOffsetRef = useRef(0);
  const [cloudTick, setCloudTick] = useState(0);
  const [cloudExtent, setCloudExtent] = useState<[number, number, number, number, number, number] | null>(null);
  const [cloudVoxelSize, setCloudVoxelSize] = useState(0.10);
  const [cloudSynthetic, setCloudSynthetic] = useState(true);
  const [cloudPointTotal, setCloudPointTotal] = useState(0);

  const [gridMeta, setGridMeta] = useState<SlamGridMeta | null>(null);
  const [gridBitmap, setGridBitmap] = useState<ImageBitmap | null>(null);
  const gridBmpRef = useRef<ImageBitmap | null>(null);

  const [globalCostmapMeta, setGlobalCostmapMeta] = useState<CostmapLayerMeta | null>(null);
  const [globalCostmapBitmap, setGlobalCostmapBitmap] = useState<ImageBitmap | null>(null);
  const globalCostBmpRef = useRef<ImageBitmap | null>(null);
  const globalCostVerRef = useRef(-1);

  const [localCostmapMeta, setLocalCostmapMeta] = useState<CostmapLayerMeta | null>(null);
  const [localCostmapBitmap, setLocalCostmapBitmap] = useState<ImageBitmap | null>(null);
  const localCostBmpRef = useRef<ImageBitmap | null>(null);
  const localCostVerRef = useRef(-1);

  const [monitor, setMonitor] = useState<SlamMonitorSnapshot | null>(null);
  const [savedMaps, setSavedMaps] = useState<SavedMapItem[]>([]);
  const [officialMaps, setOfficialMaps] = useState<SavedMapItem[]>([]);
  const [officialDbError, setOfficialDbError] = useState('');
  const [activeMapName, setActiveMapName] = useState('');
  const [poiTargets, setPoiTargets] = useState<PoiCaptureTarget[]>([]);

  const gridMetaRef = useRef<SlamGridMeta | null>(null);
  const gridSigRef = useRef('');

  const replaceBitmap = (
    ref: React.MutableRefObject<ImageBitmap | null>,
    setter: React.Dispatch<React.SetStateAction<ImageBitmap | null>>,
    next: ImageBitmap
  ) => {
    const prev = ref.current;
    ref.current = next;
    setter(next);
    if (prev && prev !== next) {
      // Defer close until after React commits & active canvas/WebGL effects finish drawing
      window.setTimeout(() => {
        try {
          prev.close();
        } catch {
          // ignore already closed bitmap
        }
      }, 600);
    }
  };

  const clearBitmap = (
    ref: React.MutableRefObject<ImageBitmap | null>,
    setter: React.Dispatch<React.SetStateAction<ImageBitmap | null>>
  ) => {
    const prev = ref.current;
    ref.current = null;
    setter(null);
    if (prev) {
      window.setTimeout(() => {
        try {
          prev.close();
        } catch {
          // ignore already closed bitmap
        }
      }, 600);
    }
  };

  const fetchCostmapLayer = useCallback(async (layer: 'global' | 'local', force = false) => {
    try {
      const res = await fetch(`/api/slam/costmap.png?layer=${layer}&t=${Date.now()}`, { cache: 'no-store' });
      if (!res.ok) return;
      const ver = Number(res.headers.get('X-Version') || '0');
      const sz = (res.headers.get('X-Size') || '0,0').split(',').map(Number);
      const ori = (res.headers.get('X-Origin') || '0,0,0').split(',').map(Number);
      const resolution = Number(res.headers.get('X-Resolution') || '0.18');
      const source = res.headers.get('X-Source') || '';
      const width = sz[0] || 0;
      const height = sz[1] || 0;
      if (width <= 4 || height <= 4) return;
      const verRef = layer === 'global' ? globalCostVerRef : localCostVerRef;
      if (!force && ver > 0 && ver === verRef.current) return;
      verRef.current = ver;
      const blob = await res.blob();
      const bmp = await createImageBitmap(blob);
      const meta: CostmapLayerMeta = {
        available: true,
        width,
        height,
        resolution,
        origin: [ori[0] || 0, ori[1] || 0, ori[2] || 0],
        version: ver,
        source,
      };
      if (layer === 'global') {
        setGlobalCostmapMeta(meta);
        replaceBitmap(globalCostBmpRef, setGlobalCostmapBitmap, bmp);
      } else {
        setLocalCostmapMeta(meta);
        replaceBitmap(localCostBmpRef, setLocalCostmapBitmap, bmp);
      }
    } catch {
      // keep previous costmap
    }
  }, []);

  const refreshGridAndCostmaps = useCallback(
    async (forceCostmaps = true) => {
      let gridSigChanged = false;
      try {
        const meta = await consoleApi.getSlamGrid();
        gridMetaRef.current = meta;
        setGridMeta(meta);
        if (!meta || meta.available === false || meta.source === 'projected_empty') {
          gridSigRef.current = '';
          globalCostVerRef.current = -1;
          clearBitmap(gridBmpRef, setGridBitmap);
          setGlobalCostmapMeta(null);
          clearBitmap(globalCostBmpRef, setGlobalCostmapBitmap);
          return;
        }
        const sig = `${meta.width}x${meta.height}:${meta.source}:${meta.resolution}`;
        gridSigChanged = sig !== gridSigRef.current;
        gridSigRef.current = sig;
        const res = await fetch(`/api/slam/grid.png?t=${Date.now()}`, { cache: 'no-store' });
        if (res.ok) {
          const bmp = await createImageBitmap(await res.blob());
          replaceBitmap(gridBmpRef, setGridBitmap, bmp);
        }
      } catch {
        // keep previous grid
      }
      if (pollCostmaps && (forceCostmaps || gridSigChanged || !globalCostBmpRef.current || !localCostBmpRef.current)) {
        await Promise.all([
          fetchCostmapLayer('global', forceCostmaps || gridSigChanged || !globalCostBmpRef.current),
          fetchCostmapLayer('local', forceCostmaps || !localCostBmpRef.current),
        ]);
      }
    },
    [pollCostmaps, fetchCostmapLayer]
  );

  const refreshMaps = useCallback(async () => {
    try {
      const res = await consoleApi.getSavedMaps();
      setSavedMaps(res.maps || []);
      setOfficialMaps(res.official_maps || []);
      setOfficialDbError(res.official_db_error || '');
      setActiveMapName(res.active_map_name || '');
    } catch {
      // ignore
    }
  }, []);

  const refreshMonitor = useCallback(async () => {
    try {
      const snap = await consoleApi.getSlamMonitor();
      setMonitor(snap);
      if (snap.active_map_name !== undefined) {
        setActiveMapName(snap.active_map_name || '');
      }
      if (pollCostmaps && snap.costmaps) {
        const gVer = snap.costmaps.global?.version ?? 0;
        const lVer = snap.costmaps.local?.version ?? 0;
        if (gVer !== globalCostVerRef.current || !globalCostBmpRef.current) {
          void fetchCostmapLayer('global', !globalCostBmpRef.current);
        }
        if (lVer !== localCostVerRef.current || !localCostBmpRef.current) {
          void fetchCostmapLayer('local', !localCostBmpRef.current);
        }
      }
    } catch {
      // keep last monitor snapshot
    }
  }, [pollCostmaps, fetchCostmapLayer]);

  const clearCloud = useCallback(async () => {
    await consoleApi.clearPointCloud();
    mapBufRef.current.clear();
    scanBufRef.current.clear();
    cloudEpochRef.current = -1;
    cloudOffsetRef.current = 0;
    setCloudPointTotal(0);
    setCloudTick((v) => v + 1);
    await refreshGridAndCostmaps();
  }, [refreshGridAndCostmaps]);

  // Initial load of saved maps & POI targets
  useEffect(() => {
    void refreshMaps();
    consoleApi
      .getPoiCaptureTargets()
      .then((res) => setPoiTargets(res.targets || []))
      .catch(() => {});
  }, [refreshMaps]);

  // Periodic monitor polling (1.5s when active, relaxed background interval on other desktop pages, off in mobile)
  useEffect(() => {
    const intervalMs = pollMonitor ? 1500 : backgroundMonitorMs;
    if (!intervalMs || intervalMs <= 0) return;
    let alive = true;
    let timer = 0;
    const loop = async () => {
      if (!document.hidden) {
        await refreshMonitor();
      }
      if (alive) timer = window.setTimeout(loop, intervalMs);
    };
    void loop();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [refreshMonitor, pollMonitor, backgroundMonitorMs]);

  // Periodic 2D grid refresh (only when a view with a 2D/3D map canvas is active; costmaps follow version updates)
  useEffect(() => {
    if (!pollGrid) return;
    let alive = true;
    let timer = 0;
    const loop = async () => {
      if (!document.hidden) {
        await refreshGridAndCostmaps(false);
      }
      if (alive) timer = window.setTimeout(loop, pollCostmaps ? 2400 : 3500);
    };
    void loop();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [refreshGridAndCostmaps, pollGrid, pollCostmaps]);

  // Incremental 3D point cloud pulling (single-flight with abort timeout for weak Wi-Fi resilience)
  useEffect(() => {
    if (!pollCloud) return;
    let alive = true;
    let timer = 0;
    let inFlight = false;
    const pull = async () => {
      if (!document.hidden && !inFlight) {
        inFlight = true;
        const ac = new AbortController();
        const abortTimer = window.setTimeout(() => ac.abort(), 5500);
        try {
          const mapFrame = await consoleApi.getPointCloudBinary(
            {
              mode: 'map',
              epoch: cloudEpochRef.current,
              offset: cloudOffsetRef.current,
              maxPoints: 250_000,
            },
            ac.signal
          );
          if (!alive) return;
          const h = mapFrame.head;
          if (h.reset || h.epoch !== cloudEpochRef.current) {
            mapBufRef.current.clear();
            cloudEpochRef.current = h.epoch;
            cloudOffsetRef.current = 0;
          }
          if (mapFrame.points.length > 0) {
            mapBufRef.current.append(mapFrame.points);
            cloudOffsetRef.current = (h.offset ?? cloudOffsetRef.current) + h.count;
          }
          setCloudPointTotal(h.total ?? mapBufRef.current.count);
          setCloudSynthetic(Boolean(h.synthetic));
          if (typeof h.voxel === 'number' && h.voxel > 0) setCloudVoxelSize(h.voxel);
          if (h.extent) setCloudExtent(h.extent);

          const liveFrame = await consoleApi.getPointCloudBinary(
            { mode: 'live', maxPoints: 100_000 },
            ac.signal
          );
          if (!alive) return;
          scanBufRef.current.replace(liveFrame.points);
          setCloudTick((v) => v + 1);
        } catch {
          // keep current buffer during transient Wi-Fi stalls
        } finally {
          window.clearTimeout(abortTimer);
          inFlight = false;
        }
      }
      if (alive) timer = window.setTimeout(pull, 450);
    };
    void pull();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [pollCloud]);

  // Dispose bitmaps on unmount
  useEffect(() => {
    return () => {
      try {
        gridBmpRef.current?.close();
        globalCostBmpRef.current?.close();
        localCostBmpRef.current?.close();
      } catch {
        // ignore
      }
    };
  }, []);

  return {
    mapBuf: mapBufRef.current,
    scanBuf: scanBufRef.current,
    cloudTick,
    cloudExtent,
    cloudVoxelSize,
    cloudSynthetic,
    cloudPointTotal,
    gridMeta,
    gridBitmap,
    globalCostmapMeta,
    globalCostmapBitmap,
    localCostmapMeta,
    localCostmapBitmap,
    monitor,
    savedMaps,
    officialMaps,
    officialDbError,
    activeMapName,
    poiTargets,
    refreshMaps,
    refreshMonitor,
    refreshGridAndCostmaps,
    clearCloud,
  };
}
