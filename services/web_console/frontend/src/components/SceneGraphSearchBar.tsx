import type { FormEvent } from 'react';
import { Loader2, Search, Trash2, X } from 'lucide-react';
import type { SceneNodeLayerFilter } from '../types/console';

interface SceneGraphSearchBarProps {
  query: string;
  onQueryChange: (query: string) => void;
  onSearch: (query: string) => void;
  onClear: () => void;
  filter: SceneNodeLayerFilter;
  onFilterChange: (filter: SceneNodeLayerFilter) => void;
  searching?: boolean;
  hasActiveSearch?: boolean;
  hitCount?: number;
  counts?: {
    all: number;
    verified_poi: number;
    open_vocab_3d: number;
  };
  clearing?: boolean;
  onClearOpenVocab?: () => void;
  className?: string;
}

const FILTER_PILLS: Array<{ id: SceneNodeLayerFilter; label: string }> = [
  { id: 'all', label: '全部' },
  { id: 'verified_poi', label: '已验证 POI' },
  { id: 'open_vocab_3d', label: '开放词汇 3D' },
];

/** Single-line 3D Scene Graph semantic search bar with compact layer filter pills. */
export function SceneGraphSearchBar({
  query,
  onQueryChange,
  onSearch,
  onClear,
  filter,
  onFilterChange,
  searching = false,
  hasActiveSearch = false,
  hitCount = 0,
  counts,
  clearing = false,
  onClearOpenVocab,
  className = '',
}: SceneGraphSearchBarProps) {
  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = query.trim();
    if (!trimmed) {
      onClear();
      return;
    }
    onSearch(trimmed);
  };

  return (
    <div
      data-testid="scene-graph-search-bar"
      className={`glass-panel rounded-xl px-2.5 py-1.5 flex flex-wrap items-center gap-2 ${className}`}
    >
      <form onSubmit={handleSubmit} className="flex-1 min-w-[220px] flex items-center gap-1.5">
        <div className="relative flex-1 min-w-0">
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            data-testid="scene-graph-search-input"
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape' && (query || hasActiveSearch)) {
                e.preventDefault();
                onClear();
              }
            }}
            placeholder="输入开放词汇检索物体，如“蓝色机械臂 / 灭火器 / 1801设备”"
            className="w-full h-7 pl-7 pr-7 rounded-lg text-[11.5px] bg-white/85 dark:bg-slate-900/80 border border-slate-200/85 dark:border-slate-700/80 text-slate-800 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none focus:ring-1 focus:ring-cyan-500"
          />
          {(query || hasActiveSearch) && (
            <button
              type="button"
              data-testid="scene-graph-search-clear"
              onClick={onClear}
              title="清空检索"
              className="absolute right-1.5 top-1/2 -translate-y-1/2 p-0.5 rounded text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
        <button
          type="submit"
          data-testid="scene-graph-search-submit"
          disabled={searching}
          className="h-7 px-2.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-[11px] font-semibold inline-flex items-center gap-1 shrink-0 cursor-pointer disabled:opacity-55"
        >
          {searching ? <Loader2 className="w-3 h-3 animate-spin" /> : <Search className="w-3 h-3" />}
          <span>检索</span>
        </button>
        {hasActiveSearch && (
          <span
            data-testid="scene-graph-hit-badge"
            className={`px-2 py-0.5 rounded-md text-[10.5px] font-mono font-semibold shrink-0 ${
              hitCount > 0
                ? 'bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 border border-cyan-500/35'
                : 'bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/35'
            }`}
          >
            {hitCount > 0 ? `命中 ${hitCount}` : '无匹配'}
          </span>
        )}
      </form>

      <div
        role="group"
        aria-label="3D 场景节点图层筛选"
        className="inline-flex items-center p-0.5 rounded-lg bg-slate-900/6 dark:bg-slate-800/90 border border-slate-200/70 dark:border-slate-700/80 shrink-0"
      >
        {FILTER_PILLS.map((pill) => {
          const active = filter === pill.id;
          const cnt = counts ? counts[pill.id] : undefined;
          const activeColor =
            pill.id === 'verified_poi'
              ? 'bg-emerald-600 text-white shadow-xs'
              : pill.id === 'open_vocab_3d'
                ? 'bg-amber-500 text-slate-950 shadow-xs'
                : 'bg-white dark:bg-slate-700 text-cyan-700 dark:text-cyan-300 shadow-xs';
          return (
            <button
              key={pill.id}
              type="button"
              data-testid={`scene-filter-${pill.id}`}
              onClick={() => onFilterChange(pill.id)}
              className={`h-6 px-2 rounded-md text-[10.5px] font-semibold inline-flex items-center gap-1 cursor-pointer transition whitespace-nowrap ${
                active
                  ? activeColor
                  : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
              }`}
            >
              <span>{pill.label}</span>
              {typeof cnt === 'number' && (
                <span className={`font-mono text-[9.5px] ${active ? 'opacity-90' : 'opacity-65'}`}>
                  {cnt}
                </span>
              )}
            </button>
          );
        })}
      </div>
      {onClearOpenVocab && (counts?.open_vocab_3d ?? 0) > 0 && (
        <button
          type="button"
          data-testid="scene-clear-openvocab-btn"
          disabled={clearing}
          onClick={onClearOpenVocab}
          title="清空所有未晋升的开放词汇 YOLO 误检节点（保留已验证 POI）"
          className="h-7 px-2 rounded-lg border border-rose-500/35 bg-rose-500/10 hover:bg-rose-500/20 text-rose-700 dark:text-rose-300 text-[10.5px] font-semibold inline-flex items-center gap-1 cursor-pointer disabled:opacity-50 shrink-0 whitespace-nowrap"
        >
          {clearing ? <Loader2 className="w-3 h-3 animate-spin" /> : <Trash2 className="w-3 h-3" />}
          <span>清空误检 ({counts?.open_vocab_3d ?? 0})</span>
        </button>
      )}
    </div>
  );
}
