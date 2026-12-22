import { useCallback, useEffect, useState } from 'react';
import { Mic, RefreshCw, Volume2 } from 'lucide-react';
import type { AsrDebugResponse } from '../types/console';
import { consoleApi } from '../services/api';

export function AsrDiagnosticPanel() {
  const [data, setData] = useState<AsrDebugResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const loadRecent = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await consoleApi.getAsrDebugRecent(30);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : '读取 4090 语音诊断缓存失败');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadRecent();
  }, [loadRecent]);

  const clips = data?.clips || [];

  return (
    <div className="h-full min-h-0 flex flex-col gap-3">
      <div className="glass-panel rounded-2xl p-3 flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2">
          <Mic className="w-4 h-4 text-cyan-600 dark:text-cyan-400" />
          <div>
            <div className="text-xs font-bold text-slate-900 dark:text-slate-100">
              4090 语音识别实时抓包与回听诊断 ({clips.length})
            </div>
            <div className="text-[11px] text-slate-500 dark:text-slate-400">
              直连本地 `:8115/asr/debug/recent`（即使机器人离线也可查看历史拾音增益与 ASR 结果） · 引擎: {data?.engine || '--'}
            </div>
          </div>
        </div>
        <button
          type="button"
          onClick={() => void loadRecent()}
          disabled={loading}
          className="h-8 px-3 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          <span>刷新抓包</span>
        </button>
      </div>

      {error && (
        <div className="glass-panel rounded-xl px-3 py-2 text-xs text-rose-600 dark:text-rose-400 shrink-0">
          {error}
        </div>
      )}

      <div className="flex-1 min-h-0 overflow-y-auto console-scroll space-y-2 pr-0.5">
        {clips.length === 0 ? (
          <div className="glass-panel rounded-2xl p-6 text-center text-xs text-slate-500 dark:text-slate-400">
            暂无近期 ASR 识别记录。对机器人说话后点右上角「刷新抓包」即可试听处理后音频与查看 RMS/增益统计。
          </div>
        ) : (
          clips.map((c) => (
            <div
              key={c.id}
              className="glass-panel rounded-2xl p-3 flex flex-col md:flex-row md:items-center justify-between gap-3"
            >
              <div className="min-w-0 space-y-1 flex-1">
                <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
                  <span className="font-semibold text-slate-700 dark:text-slate-200">{c.timestamp}</span>
                  <span className="px-1.5 py-0.5 rounded bg-slate-900/5 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                    {c.engine}
                  </span>
                  <span className="text-slate-500">{c.duration_ms}ms · ASR {c.asr_ms}ms</span>
                  {c.audio_prep?.is_silence && (
                    <span className="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-700 dark:text-amber-300">
                      静音门控拦截
                    </span>
                  )}
                  {typeof c.audio_prep?.gain_db === 'number' && (
                    <span className="text-cyan-700 dark:text-cyan-300">
                      增益 {c.audio_prep.gain_db > 0 ? `+${c.audio_prep.gain_db.toFixed(1)}` : c.audio_prep.gain_db.toFixed(1)}dB
                    </span>
                  )}
                </div>
                <div className="text-sm font-medium text-slate-900 dark:text-slate-100">
                  {c.text || <span className="text-slate-400 italic">(空识别结果)</span>}
                </div>
                {c.raw_text && c.raw_text !== c.text && (
                  <div className="text-[11px] text-slate-500">原始输出: {c.raw_text}</div>
                )}
              </div>

              {c.proc_wav && (
                <div className="flex items-center gap-2 shrink-0">
                  <Volume2 className="w-3.5 h-3.5 text-slate-400" />
                  <audio
                    controls
                    preload="none"
                    src={`/api/asr/debug/file/${encodeURIComponent(c.proc_wav)}`}
                    className="h-8 w-52"
                  />
                </div>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
}
