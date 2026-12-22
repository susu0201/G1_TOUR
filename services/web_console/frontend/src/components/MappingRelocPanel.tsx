import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  Compass,
  Disc,
  Eye,
  Film,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  ScanSearch,
  Sparkles,
  Square,
} from 'lucide-react';
import type {
  BagRefineJob,
  BagTopicOption,
  RecordedBagItem,
  SlamEngineId,
  SlamMonitorSnapshot,
} from '../types/console';
import { consoleApi } from '../services/api';

interface MappingRelocPanelProps {
  monitor: SlamMonitorSnapshot | null;
  onRefreshMonitor: () => void;
  onNotify: (msg: string, level?: 'info' | 'warn' | 'error') => void;
}

export function MappingRelocPanel({
  monitor,
  onRefreshMonitor,
  onNotify,
}: MappingRelocPanelProps) {
  const [bagTopics, setBagTopics] = useState<BagTopicOption[]>([]);
  const [slamEngine, setSlamEngine] = useState<SlamEngineId>('fast_lio');
  const [recordBag, setRecordBag] = useState(false);
  const [bagMode, setBagMode] = useState<'all' | 'custom'>('all');
  const [selectedTopics, setSelectedTopics] = useState<string[]>([]);
  const [includeCameras, setIncludeCameras] = useState(false);
  const [bagPrefix, setBagPrefix] = useState('mapping');
  const [enableOpenVocab, setEnableOpenVocab] = useState(false);
  const [openVocabPrompts, setOpenVocabPrompts] = useState(
    'cabinet, orange cabinet, curtain, green curtain, display screen, table, chair, robotic arm, humanoid robot, material cart, whiteboard, potted plant, door, fire extinguisher, 3d printer, shelf'
  );
  const [openVocabBusy, setOpenVocabBusy] = useState(false);
  const [mappingBusy, setMappingBusy] = useState(false);

  // Recorded bags & replay playback
  const [recordedBags, setRecordedBags] = useState<RecordedBagItem[]>([]);
  const [selectedBagName, setSelectedBagName] = useState('');
  const [playRate, setPlayRate] = useState<number>(1.0);
  const [playLoop, setPlayLoop] = useState(false);
  const [playBusy, setPlayBusy] = useState(false);
  const [seekDraft, setSeekDraft] = useState<number | null>(null);
  const [refineBusy, setRefineBusy] = useState(false);
  const [refineJob, setRefineJob] = useState<BagRefineJob | null>(null);
  const [officialMaps, setOfficialMaps] = useState<Array<{ map_id: string; map_name: string; has_pcd?: boolean; has_occupancy_png?: boolean }>>([]);
  const [importBusy, setImportBusy] = useState(false);

  const loadTopicsAndMaps = async () => {
    try {
      const [tRes, bRes, oRes] = await Promise.all([
        consoleApi.getBagTopics(),
        consoleApi.getRecordedBags(),
        consoleApi.getOfficialMaps().catch(() => ({ maps: [] })),
      ]);
      setOfficialMaps(oRes.maps || []);
      setBagTopics(tRes.topics || []);
      setSelectedTopics((prev) =>
        prev.length > 0
          ? prev
          : (tRes.topics || []).filter((t) => Boolean(t.default_selected ?? t.default_in_all)).map((t) => t.topic)
      );
      const bags = bRes.bags || [];
      setRecordedBags(bags);
      if (bags.length > 0 && !bags.some((b) => b.name === selectedBagName)) {
        setSelectedBagName(bags[0].name);
      }
    } catch {
      // ignore transient
    }
  };

  useEffect(() => {
    void loadTopicsAndMaps();
  }, []);

  const mappingActive = Boolean(monitor?.mapping_active ?? monitor?.mapping?.active);
  const bagRecording = Boolean(monitor?.bag?.recording);
  const openVocabLive = Boolean(monitor?.open_vocab?.enabled);
  const discoveredCount = monitor?.discovered_objects?.length ?? monitor?.open_vocab?.count ?? 0;
  const odomStuckWarning = monitor?.odom_stuck_warning || '';
  const engineOptions = monitor?.slam_engine?.engines ?? [
    {
      id: 'fast_lio' as SlamEngineId,
      label: '自研 FAST-LIO2（openloong E1R 标定 · 推荐）',
      short_label: 'FAST-LIO2',
      available: true,
      running: false,
      description: '移植自 openloong_final，含 X2 胸部 E1R 外参标定 + 持久地形代价地图 + A* 路径规划',
    },
    {
      id: 'official' as SlamEngineId,
      label: '官方 SLAM（智元原厂）',
      short_label: '官方 SLAM',
      available: true,
      running: false,
      description: '独立进程组拉起原厂 slam + map_manager（3D LIO + 官方地图库）',
    },
    {
      id: 'lightweight' as SlamEngineId,
      label: '轻量预览（IMU+2D 匹配 / 录包回放）',
      short_label: '轻量预览',
      available: true,
      running: false,
      description: '零额外进程开销，适合轻量预览与 .db3 离线回放',
    },
  ];
  const selectedEngineMeta = engineOptions.find((e) => e.id === slamEngine) ?? engineOptions[0];

  const handleToggleTopic = (topic: string) => {
    setSelectedTopics((prev) =>
      prev.includes(topic) ? prev.filter((t) => t !== topic) : [...prev, topic]
    );
  };

  const handleStartMapping = async () => {
    if (recordBag && bagMode === 'custom' && selectedTopics.length === 0) {
      onNotify('自定义录包请至少勾选 1 个话题', 'warn');
      return;
    }
    setMappingBusy(true);
    try {
      const res = await consoleApi.startMapping({
        slam_engine: slamEngine,
        record_bag: recordBag,
        bag_mode: bagMode,
        topics: bagMode === 'custom' ? selectedTopics : undefined,
        include_cameras: includeCameras,
        prefix: bagPrefix.trim() || 'mapping',
        enable_open_vocab: enableOpenVocab,
        open_vocab_prompts: enableOpenVocab ? openVocabPrompts : undefined,
      });
      onNotify(res.message || '已触发建图', res.success === false ? 'warn' : 'info');
      onRefreshMonitor();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '启动建图失败', 'error');
    } finally {
      setMappingBusy(false);
    }
  };

  const handleToggleOpenVocabLive = async (nextEnabled: boolean, scanNow = false) => {
    setOpenVocabBusy(true);
    try {
      const res = await consoleApi.configureOpenVocab({
        enabled: nextEnabled,
        prompts: openVocabPrompts,
        scan_now: scanNow,
      });
      setEnableOpenVocab(res.open_vocab.enabled);
      onNotify(
        scanNow
          ? `已完成 1 帧开放词汇扫描，累计发现 ${res.discovered_objects.length} 处候选设备`
          : res.message,
        'info'
      );
      onRefreshMonitor();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '配置开放词汇检测失败', 'error');
    } finally {
      setOpenVocabBusy(false);
    }
  };

  const handleStopMapping = async () => {
    setMappingBusy(true);
    try {
      const res = await consoleApi.stopMapping();
      onNotify(res.message || '已停止建图', res.success === false ? 'warn' : 'info');
      onRefreshMonitor();
      await loadTopicsAndMaps();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '停止建图失败', 'error');
    } finally {
      setMappingBusy(false);
    }
  };

  const handleStopEngine = async () => {
    setMappingBusy(true);
    try {
      const res = await consoleApi.stopSlamEngine();
      onNotify(res.message || '已停止当前 SLAM 引擎', res.success ? 'info' : 'warn');
      onRefreshMonitor();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '停止引擎失败', 'error');
    } finally {
      setMappingBusy(false);
    }
  };

  const handleSeekReplay = async (posS: number, rate?: number) => {
    try {
      await consoleApi.seekBagPlayback({ position_s: posS, ...(rate !== undefined ? { rate } : {}) });
      onRefreshMonitor();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '跳转回放失败', 'warn');
    }
  };

  const handleStartBagReplay = async () => {
    if (!selectedBagName) {
      onNotify('请先选择一个已录制的数据包', 'warn');
      return;
    }
    setPlayBusy(true);
    try {
      const res = await consoleApi.startBagPlayback({
        bag_name: selectedBagName,
        rate: playRate,
        loop: playLoop,
        clear_cloud: true,
      });
      onNotify(res.message || `已开始回放 ${selectedBagName}`, res.success === false ? 'warn' : 'info');
      onRefreshMonitor();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '数据包回放启动失败', 'error');
    } finally {
      setPlayBusy(false);
    }
  };

  const handleToggleReplayPause = async () => {
    setPlayBusy(true);
    try {
      const res = await consoleApi.toggleBagPlaybackPause();
      onNotify(res.message || '已切换回放暂停状态', 'info');
      onRefreshMonitor();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '回放暂停/恢复失败', 'error');
    } finally {
      setPlayBusy(false);
    }
  };

  const handleStopReplay = async () => {
    setPlayBusy(true);
    try {
      const res = await consoleApi.stopBagPlayback();
      onNotify(res.message || '已停止数据包回放', 'info');
      onRefreshMonitor();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '停止回放失败', 'error');
    } finally {
      setPlayBusy(false);
    }
  };

  const playback = monitor?.bag_playback;
  const replayPlaying = Boolean(playback?.playing);
  const replayPaused = Boolean(playback?.paused);

  useEffect(() => {
    if (!refineJob || refineJob.status !== 'running') return;
    const timer = window.setInterval(() => {
      void consoleApi
        .getBagRefineStatus(refineJob.job_id)
        .then((res) => {
          if (res.job) {
            setRefineJob(res.job);
            if (res.job.status === 'done') {
              const loops = Array.isArray((res.job.metrics as Record<string, unknown> | undefined)?.loop_constraints)
                ? ((res.job.metrics as Record<string, unknown>).loop_constraints as unknown[]).length
                : 0;
              onNotify(`4090 闭环精修完成：${res.job.output_name}（${loops} 处回环）`, 'info');
              onRefreshMonitor();
            } else if (res.job.status === 'failed') {
              onNotify(`4090 闭环精修失败：${res.job.error || '未知错误'}`, 'error');
            }
          }
        })
        .catch(() => {
          // ignore transient poll error
        });
    }, 1500);
    return () => window.clearInterval(timer);
  }, [refineJob, onNotify, onRefreshMonitor]);

  const handleStartRefine = async () => {
    if (!selectedBagName) {
      onNotify('请先选择一个已录制的数据包', 'warn');
      return;
    }
    setRefineBusy(true);
    try {
      const res = await consoleApi.startBagRefine({ bag_name: selectedBagName });
      setRefineJob({
        job_id: res.job_id,
        status: res.status,
        bag_name: res.bag_name,
        output_name: res.output_name,
      });
      onNotify(`已提交 4090 离线闭环精修任务：${res.output_name}`, 'info');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '提交 4090 闭环精修失败', 'error');
    } finally {
      setRefineBusy(false);
    }
  };

  return (
    <div className="space-y-3">
      {/* 1. Mapping + Optional Bag Recording */}
      <section className="glass-panel rounded-2xl p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Compass className="w-3.5 h-3.5 text-cyan-600 dark:text-cyan-400" />
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              在线建图与可选 ROS2 录包
            </span>
          </div>
          <span
            className={`px-2 py-0.5 rounded text-[10px] font-mono font-semibold ${
              mappingActive
                ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                : 'bg-slate-100 dark:bg-slate-800 text-slate-500'
            }`}
          >
            {mappingActive ? 'MAPPING LIVE' : 'IDLE'}
          </span>
        </div>

        {/* Selectable SLAM Algorithm Picker (Official Agibot SLAM vs Ported openloong FAST-LIO2) */}
        <div className="rounded-xl bg-slate-50/90 dark:bg-slate-950/60 border border-slate-200/80 dark:border-slate-800 p-2.5 space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-slate-700 dark:text-slate-200">建图 SLAM 算法引擎</span>
            <div className="flex items-center gap-1.5">
              <span className="font-mono text-[10px] text-cyan-700 dark:text-cyan-300">
                {monitor?.slam_engine?.active === 'conflict' ? '双引擎冲突' : monitor?.slam_engine?.external ? '外部托管' : monitor?.slam_engine?.active === 'official'
                  ? '官方运行中'
                  : monitor?.slam_engine?.active === 'fast_lio'
                    ? 'FAST-LIO2 运行中'
                    : monitor?.slam_engine?.official_slam_running
                      ? '官方已就绪'
                      : '待启动'}
              </span>
              {monitor?.slam_engine?.running && !monitor?.slam_engine?.external && (
                <button
                  type="button"
                  data-testid="mapping-stop-engine-btn"
                  disabled={mappingBusy}
                  onClick={() => void handleStopEngine()}
                  className="px-1.5 py-0.5 rounded bg-rose-500/12 border border-rose-500/40 text-rose-700 dark:text-rose-300 text-[10px] font-semibold hover:bg-rose-500/20 cursor-pointer"
                  title="彻底停止后台 SLAM 进程并释放传感器占位"
                >
                  停止引擎
                </button>
              )}
            </div>
          </div>
          <div className="grid grid-cols-3 gap-1">
            {engineOptions.map((opt) => {
              const active = (mappingActive ? monitor?.slam_engine?.active : slamEngine) === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  data-testid={`slam-engine-${opt.id}`}
                  disabled={mappingActive || !opt.available}
                  onClick={() => setSlamEngine(opt.id)}
                  title={opt.description}
                  className={`py-1.5 px-1.5 rounded-lg border text-[11px] font-semibold transition cursor-pointer disabled:opacity-45 ${
                    active
                      ? 'bg-cyan-600 text-white border-cyan-600 shadow-xs'
                      : 'bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-cyan-400'
                  }`}
                >
                  <div className="truncate">{opt.short_label}</div>
                </button>
              );
            })}
          </div>
          <p className="text-[10.5px] leading-snug text-slate-500 dark:text-slate-400">
            {selectedEngineMeta.description}
          </p>
        </div>

        {odomStuckWarning && (
          <div className="rounded-xl bg-amber-500/12 border border-amber-500/40 px-2.5 py-2 text-[11px] text-amber-800 dark:text-amber-200 flex items-start gap-2">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
            <span>{odomStuckWarning}</span>
          </div>
        )}

        {monitor?.slam_engine?.last_error && (
          <div
            data-testid="slam-engine-error"
            className="rounded-xl bg-red-500/12 border border-red-500/40 px-2.5 py-2 text-[11px] text-red-700 dark:text-red-300 flex items-start gap-2"
          >
            <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-red-600 dark:text-red-400" />
            <span className="break-all">{monitor.slam_engine.last_error}</span>
          </div>
        )}

        {/* Optional Open-Vocabulary Visual Discovery during Mapping */}
        <div className="rounded-xl bg-violet-500/6 dark:bg-violet-950/30 border border-violet-300/60 dark:border-violet-800/60 p-2.5 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <label className="flex items-center gap-2 text-xs font-medium text-slate-800 dark:text-slate-100 cursor-pointer">
              <input
                type="checkbox"
                data-testid="mapping-open-vocab-toggle"
                checked={openVocabLive}
                disabled={openVocabBusy}
                onChange={(e) => {
                  const checked = e.target.checked;
                  setEnableOpenVocab(checked);
                  void handleToggleOpenVocabLive(checked, false);
                }}
              />
              <span className="inline-flex items-center gap-1">
                <Eye className="w-3.5 h-3.5 text-violet-600 dark:text-violet-400" />
                <span>持续开启开放词汇视觉检测</span>
              </span>
            </label>
            <span className="px-1.5 py-0.5 rounded bg-violet-500/15 text-violet-700 dark:text-violet-300 font-mono text-[10px]">
              候选 {discoveredCount}
            </span>
          </div>
          <p className="text-[10.5px] text-slate-500 dark:text-slate-400 leading-snug">
            注：YOLOE + RGB-D/雷达 3D 视觉定位默认常驻在线，自然语言指令随时自动调用；此处仅用于建图顺便批量采集 POI。
          </p>
          {(enableOpenVocab || openVocabLive) && (
            <div className="space-y-1.5">
              <input
                type="text"
                data-testid="mapping-open-vocab-prompts"
                value={openVocabPrompts}
                onChange={(e) => setOpenVocabPrompts(e.target.value)}
                placeholder="检测词表（逗号分隔），例如：robotic arm, display screen, cabinet"
                className="w-full px-2 py-1 rounded bg-white dark:bg-slate-900 border border-violet-200 dark:border-violet-800 font-mono text-[10.5px]"
              />
              <div className="flex items-center justify-between gap-2 text-[10.5px] text-slate-500 dark:text-slate-400">
                <span>自动记录设备 3D/2D 坐标，在「04 空间与资料」一键标定入库。</span>
                {openVocabLive && (
                  <button
                    type="button"
                    disabled={openVocabBusy}
                    onClick={() => void handleToggleOpenVocabLive(true, true)}
                    className="px-2 py-0.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-white text-[10.5px] font-medium inline-flex items-center gap-1 shrink-0 cursor-pointer disabled:opacity-50"
                  >
                    <ScanSearch className="w-3 h-3" />
                    <span>扫一帧</span>
                  </button>
                )}
              </div>
              {monitor?.open_vocab?.last_error && (
                <div className="text-[10px] text-amber-600 dark:text-amber-300 truncate" title={monitor.open_vocab.last_error}>
                  {monitor.open_vocab.last_error}
                </div>
              )}
            </div>
          )}
        </div>

        <label className="flex items-center gap-2 text-xs text-slate-700 dark:text-slate-200 cursor-pointer">
          <input
            type="checkbox"
            checked={recordBag}
            onChange={(e) => setRecordBag(e.target.checked)}
            disabled={mappingActive}
          />
          <span>开启建图时同步录制 ROS2 Bag（便于事后离线重算地图）</span>
        </label>

        {recordBag && (
          <div className="rounded-xl bg-slate-50/90 dark:bg-slate-950/60 border border-slate-200/80 dark:border-slate-800 p-2.5 space-y-2 text-[11px]">
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                disabled={mappingActive}
                onClick={() => setBagMode('all')}
                className={`py-1 px-2 rounded-lg border font-medium cursor-pointer ${
                  bagMode === 'all'
                    ? 'bg-cyan-600 text-white border-cyan-600'
                    : 'bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300'
                }`}
              >
                全录核心 SLAM 话题
              </button>
              <button
                type="button"
                disabled={mappingActive}
                onClick={() => setBagMode('custom')}
                className={`py-1 px-2 rounded-lg border font-medium cursor-pointer ${
                  bagMode === 'custom'
                    ? 'bg-cyan-600 text-white border-cyan-600'
                    : 'bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300'
                }`}
              >
                自定义勾选话题
              </button>
            </div>

            {bagMode === 'all' && (
              <label className="flex items-center gap-1.5 text-[11px] text-amber-700 dark:text-amber-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={includeCameras}
                  onChange={(e) => setIncludeCameras(e.target.checked)}
                  disabled={mappingActive}
                />
                <span>同时包含三路压缩相机流（大带宽/占磁盘）</span>
              </label>
            )}

            {bagMode === 'custom' && (
              <div className="space-y-1 max-h-36 overflow-y-auto console-scroll pr-1">
                {bagTopics.map((opt) => (
                  <label
                    key={opt.id}
                    className="flex items-start gap-1.5 py-0.5 cursor-pointer text-slate-700 dark:text-slate-200"
                  >
                    <input
                      type="checkbox"
                      checked={selectedTopics.includes(opt.topic)}
                      onChange={() => handleToggleTopic(opt.topic)}
                      disabled={mappingActive}
                      className="mt-0.5"
                    />
                    <span className="min-w-0">
                      <span className="font-medium">{opt.label}</span>
                      <span className="block font-mono text-[10px] text-slate-400 truncate">
                        {opt.topic}
                      </span>
                    </span>
                  </label>
                ))}
              </div>
            )}

            <div className="flex items-center gap-2">
              <span className="text-[10.5px] text-slate-500 whitespace-nowrap">前缀名</span>
              <input
                type="text"
                value={bagPrefix}
                onChange={(e) => setBagPrefix(e.target.value)}
                disabled={mappingActive}
                className="flex-1 px-2 py-1 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 font-mono text-[11px]"
              />
            </div>
          </div>
        )}

        <div className="flex items-center gap-2">
          {!mappingActive ? (
            <button
              type="button"
              disabled={mappingBusy}
              onClick={() => void handleStartMapping()}
              className="flex-1 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              {mappingBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              <span>启动建图{recordBag ? ' + 录包' : ''}</span>
            </button>
          ) : (
            <button
              type="button"
              disabled={mappingBusy}
              onClick={() => void handleStopMapping()}
              className="flex-1 py-2 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              <Square className="w-3.5 h-3.5" />
              <span>停止建图{bagRecording ? '并落盘录包' : ''}</span>
            </button>
          )}
        </div>
      </section>

      {/* 2. Recorded Bag Library & Playback */}
      <section className="glass-panel rounded-2xl p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Film className="w-3.5 h-3.5 text-violet-600 dark:text-violet-400" />
            <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
              已录数据包与回放查看 ({recordedBags.length})
            </span>
          </div>
          <button
            type="button"
            onClick={() => void loadTopicsAndMaps()}
            className="p-1 rounded hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-400 cursor-pointer"
            title="刷新数据包列表"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        </div>

        {recordedBags.length > 0 ? (
          <>
            <select
              value={selectedBagName}
              onChange={(e) => setSelectedBagName(e.target.value)}
              disabled={replayPlaying}
              className="w-full px-2 py-1.5 rounded-lg bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-[11px] font-mono"
            >
              {recordedBags.map((b) => (
                <option key={b.name} value={b.name}>
                  {b.name} ({b.duration_s}s · {b.size_mb}MB · {b.topic_count}话题)
                </option>
              ))}
            </select>

            <div className="flex items-center justify-between gap-2 text-[11px]">
              <div className="inline-flex items-center gap-1">
                <span className="text-slate-500">倍速</span>
                {[0.5, 1, 2, 4, 8].map((r) => (
                  <button
                    key={r}
                    type="button"
                    onClick={() => {
                      setPlayRate(r);
                      if (replayPlaying) {
                        void handleSeekReplay(playback?.elapsed_s ?? 0, r);
                      }
                    }}
                    className={`px-1.5 py-0.5 rounded font-mono cursor-pointer ${
                      (replayPlaying ? playback?.rate : playRate) === r
                        ? 'bg-violet-600 text-white font-semibold'
                        : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                    }`}
                  >
                    {r}x
                  </button>
                ))}
              </div>
              <label className="inline-flex items-center gap-1 cursor-pointer text-slate-600 dark:text-slate-300">
                <input
                  type="checkbox"
                  checked={playLoop}
                  disabled={replayPlaying}
                  onChange={(e) => setPlayLoop(e.target.checked)}
                />
                <span>循环</span>
              </label>
            </div>

            {replayPlaying && playback && (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-[10.5px] font-mono text-violet-700 dark:text-violet-300">
                  <span className="truncate">
                    {replayPaused ? '已暂停' : '隔离回放中'} · {playback.bag_name}
                  </span>
                  <span className="shrink-0">
                    {playback.elapsed_s.toFixed(1)}s / {playback.duration_s.toFixed(1)}s ({playback.progress_pct.toFixed(0)}%)
                  </span>
                </div>
                <input
                  type="range"
                  data-testid="bag-replay-seek-slider"
                  min={0}
                  max={Math.max(1, playback.duration_s || 1)}
                  step={0.5}
                  value={seekDraft !== null ? seekDraft : Math.min(playback.duration_s || 1, playback.elapsed_s || 0)}
                  onChange={(e) => setSeekDraft(Number(e.target.value))}
                  onPointerUp={() => {
                    if (seekDraft !== null) {
                      const v = seekDraft;
                      setSeekDraft(null);
                      void handleSeekReplay(v);
                    }
                  }}
                  onKeyUp={() => {
                    if (seekDraft !== null) {
                      const v = seekDraft;
                      setSeekDraft(null);
                      void handleSeekReplay(v);
                    }
                  }}
                  className="w-full accent-violet-600 cursor-pointer h-1.5"
                />
                {(playback.odom_topic || typeof playback.odom_hit_rate === 'number') && (
                  <div className="flex items-center justify-between text-[10px] font-mono text-slate-500 dark:text-slate-400">
                    <span className="truncate">位姿: {playback.odom_topic || 'lightweight'}</span>
                    <span>匹配率 {Math.round((playback.odom_hit_rate ?? 1) * 100)}%</span>
                  </div>
                )}
              </div>
            )}

            <div className="space-y-1.5">
              {!replayPlaying ? (
                <>
                  <button
                    type="button"
                    data-testid="bag-refine-4090-btn"
                    disabled={refineBusy || refineJob?.status === 'running' || !selectedBagName}
                    onClick={() => void handleStartRefine()}
                    title="直接读取数据包，在 4090 闭环精修并输出最终 2D/3D 地图入库"
                    className="w-full py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                  >
                    {refineBusy || refineJob?.status === 'running' ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Sparkles className="w-3.5 h-3.5" />
                    )}
                    <span>一键生成最终地图 (4090 闭环精修)</span>
                  </button>
                  <button
                    type="button"
                    disabled={playBusy || !selectedBagName}
                    onClick={() => void handleStartBagReplay()}
                    className="w-full py-1 rounded-lg bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 text-[11px] font-medium inline-flex items-center justify-center gap-1 cursor-pointer disabled:opacity-50"
                  >
                    {playBusy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Play className="w-3 h-3" />}
                    <span>可选：回放查看过程</span>
                  </button>
                </>
              ) : (
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={playBusy}
                    onClick={() => void handleToggleReplayPause()}
                    className="flex-1 py-1.5 rounded-xl bg-amber-500 hover:bg-amber-600 text-slate-950 text-xs font-semibold inline-flex items-center justify-center gap-1 cursor-pointer"
                  >
                    {replayPaused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
                    <span>{replayPaused ? '继续' : '暂停'}</span>
                  </button>
                  <button
                    type="button"
                    disabled={playBusy}
                    onClick={() => void handleStopReplay()}
                    className="px-3 py-1.5 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold inline-flex items-center justify-center gap-1 cursor-pointer"
                  >
                    <Square className="w-3.5 h-3.5" />
                    <span>停止</span>
                  </button>
                </div>
              )}
            </div>
            {refineJob && (
              <div
                data-testid="bag-refine-status-box"
                className={`px-2.5 py-1.5 rounded-lg border text-[11px] font-mono ${
                  refineJob.status === 'done'
                    ? 'bg-emerald-500/10 border-emerald-500/35 text-emerald-700 dark:text-emerald-300'
                    : refineJob.status === 'failed'
                      ? 'bg-rose-500/10 border-rose-500/35 text-rose-700 dark:text-rose-300'
                      : 'bg-cyan-500/10 border-cyan-500/35 text-cyan-700 dark:text-cyan-300'
                }`}
              >
                {refineJob.status === 'running' && `正在 4090 闭环精修 ${refineJob.bag_name} -> ${refineJob.output_name}...`}
                {refineJob.status === 'done' && `精修完成: ${refineJob.output_name}（已写入场景地图库）`}
                {refineJob.status === 'failed' && `精修失败: ${refineJob.error || '未知错误'}`}
              </div>
            )}
            <p className="text-[10.5px] text-slate-500 dark:text-slate-400">
              进程内隔离回放不干扰真机传感器；或点击「4090 闭环精修」直接离线消除漂移与地面歪斜。
            </p>
          </>
        ) : (
          <p className="text-[11px] text-slate-500 dark:text-slate-400">
            暂未检测到已录数据包（录包默认安全保存至 `data/bags`，同时扫描 `logs/bags` 与 `/agibot/data/bag`）。
          </p>
        )}
        {officialMaps.length > 0 && (
          <div className="pt-1.5 border-t border-slate-200/70 dark:border-slate-700/70 space-y-1">
            <div className="text-[10.5px] font-semibold text-slate-600 dark:text-slate-300">
              官方建图库直读 ({officialMaps.length})
            </div>
            {officialMaps.slice(0, 3).map((om) => (
              <div key={om.map_id} className="flex items-center justify-between gap-2 text-[11px]">
                <span className="truncate font-mono text-slate-700 dark:text-slate-200">
                  {om.map_name || om.map_id}
                </span>
                <button
                  type="button"
                  disabled={importBusy}
                  onClick={() => {
                    setImportBusy(true);
                    void consoleApi
                      .importOfficialMap({ map_id: om.map_id || om.map_name })
                      .then((res) => {
                        onNotify(res.message || '已导入官方地图', 'info');
                        onRefreshMonitor();
                      })
                      .catch((err) => onNotify(err instanceof Error ? err.message : '导入官方地图失败', 'error'))
                      .finally(() => setImportBusy(false));
                  }}
                  className="px-2 py-0.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-[10.5px] font-medium cursor-pointer shrink-0 disabled:opacity-50"
                >
                  导入地图库
                </button>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
