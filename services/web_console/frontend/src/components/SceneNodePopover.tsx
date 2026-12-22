import { CheckCircle2, Compass, Loader2, MapPin, Navigation, Sparkles, Trash2, X } from 'lucide-react';
import type { SceneNode3D } from '../types/console';
import {
  formatGeometrySource,
  getSceneNodeCoords,
  getSceneNodeDisplayName,
  getSceneNodeKind,
  getSceneNodeSafeStandpoint,
  getSceneNodeThumbnailSrc,
} from '../utils/sceneGraph3d';

interface SceneNodePopoverProps {
  node: SceneNode3D;
  similarityScore?: number;
  promoting?: boolean;
  navigating?: boolean;
  deleting?: boolean;
  onPromote: (node: SceneNode3D) => void;
  onNavigate: (node: SceneNode3D) => void;
  onDeleteNode?: (node: SceneNode3D) => void;
  onClose: () => void;
  className?: string;
}

/** Floating Node Action Card shown when a 2D/3D scene graph node is selected. */
export function SceneNodePopover({
  node,
  similarityScore,
  promoting = false,
  navigating = false,
  deleting = false,
  onPromote,
  onNavigate,
  onDeleteNode,
  onClose,
  className = '',
}: SceneNodePopoverProps) {
  const kind = getSceneNodeKind(node);
  const displayName = getSceneNodeDisplayName(node);
  const coords = getSceneNodeCoords(node);
  const standpoint = getSceneNodeSafeStandpoint(node);
  const thumbSrc = getSceneNodeThumbnailSrc(node);
  const geomSource = formatGeometrySource(node);
  const isVerified = kind === 'verified_poi';

  return (
    <div
      data-testid="scene-node-popover"
      className={`glass-panel rounded-2xl p-3 w-72 max-w-[calc(100%-20px)] shadow-xl border ${
        isVerified
          ? 'border-emerald-500/45 dark:border-emerald-400/35'
          : 'border-amber-500/50 dark:border-amber-400/40'
      } bg-white/92 dark:bg-slate-900/92 text-xs space-y-2.5 ${className}`}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 space-y-1">
          <div className="flex items-center gap-1.5 flex-wrap">
            <span
              className={`px-1.5 py-0.5 rounded-md text-[10px] font-semibold inline-flex items-center gap-1 ${
                isVerified
                  ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/35'
                  : 'bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/40'
              }`}
            >
              {isVerified ? <CheckCircle2 className="w-3 h-3" /> : <Sparkles className="w-3 h-3" />}
              <span>{isVerified ? '已验证 POI' : '开放词汇 3D'}</span>
            </span>
            {node.room_id && (
              <span className="px-1.5 py-0.5 rounded-md bg-cyan-500/12 text-cyan-700 dark:text-cyan-300 border border-cyan-500/30 font-mono text-[10px]">
                {node.room_id}
              </span>
            )}
            {typeof similarityScore === 'number' && Number.isFinite(similarityScore) && (
              <span className="px-1.5 py-0.5 rounded-md bg-indigo-500/15 text-indigo-700 dark:text-indigo-300 border border-indigo-500/35 font-mono text-[10px] font-semibold">
                匹配 {(similarityScore * 100).toFixed(0)}%
              </span>
            )}
          </div>
          <div className="font-bold text-[13px] text-slate-900 dark:text-slate-100 truncate" title={displayName}>
            {displayName}
          </div>
          {node.label && node.label !== displayName && (
            <div className="text-[10.5px] text-slate-500 dark:text-slate-400 truncate font-mono">
              {node.label}
            </div>
          )}
        </div>
        <button
          type="button"
          data-testid="scene-node-close-btn"
          onClick={onClose}
          title="关闭节点卡片"
          className="p-1 rounded-lg text-slate-400 hover:text-slate-700 dark:hover:text-slate-100 hover:bg-slate-200/60 dark:hover:bg-slate-800 cursor-pointer shrink-0"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>

      {thumbSrc && (
        <div className="rounded-xl overflow-hidden border border-slate-200/80 dark:border-slate-700/80 bg-slate-950 h-28 flex items-center justify-center">
          <img
            src={thumbSrc}
            alt={displayName}
            className="w-full h-full object-cover"
          />
        </div>
      )}

      <div className="grid grid-cols-2 gap-x-2 gap-y-1 rounded-xl bg-slate-900/5 dark:bg-slate-800/70 px-2.5 py-2 text-[10.5px] border border-slate-200/60 dark:border-slate-700/60">
        <div className="col-span-2 flex items-center justify-between gap-2">
          <span className="text-slate-500 dark:text-slate-400 inline-flex items-center gap-1">
            <MapPin className="w-3 h-3 text-cyan-500" />
            <span>3D 坐标</span>
          </span>
          <span className="font-mono text-slate-800 dark:text-slate-100 tabular-nums">
            ({coords.x.toFixed(2)}, {coords.y.toFixed(2)}, {coords.z.toFixed(2)})
          </span>
        </div>
        <div className="flex items-center justify-between gap-1">
          <span className="text-slate-500 dark:text-slate-400">置信度</span>
          <span className="font-mono text-slate-800 dark:text-slate-100">
            {typeof node.confidence === 'number' && Number.isFinite(node.confidence)
              ? `${(node.confidence * 100).toFixed(0)}%`
              : '—'}
          </span>
        </div>
        <div className="flex items-center justify-between gap-1">
          <span className="text-slate-500 dark:text-slate-400">几何来源</span>
          <span className="font-mono text-slate-800 dark:text-slate-100 truncate" title={geomSource}>
            {geomSource}
          </span>
        </div>
        {standpoint && (
          <div className="col-span-2 flex items-center justify-between gap-2 pt-0.5 border-t border-slate-200/60 dark:border-slate-700/50">
            <span className="text-slate-500 dark:text-slate-400 inline-flex items-center gap-1">
              <Compass className="w-3 h-3 text-amber-500" />
              <span>安全站位</span>
            </span>
            <span className="font-mono text-amber-700 dark:text-amber-300 tabular-nums">
              ({standpoint.x.toFixed(2)}, {standpoint.y.toFixed(2)})
            </span>
          </div>
        )}
      </div>

      <div className="flex flex-col gap-1.5">
        {kind === 'open_vocab_3d' && (
          <button
            type="button"
            data-testid="scene-node-promote-btn"
            disabled={promoting || navigating || deleting}
            onClick={() => onPromote(node)}
            className="w-full h-8 px-3 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 font-semibold text-[11.5px] inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 transition"
          >
            {promoting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
            <span>一键晋升为讲解 POI</span>
          </button>
        )}
        <button
          type="button"
          data-testid="scene-node-navigate-btn"
          disabled={navigating || promoting || deleting}
          onClick={() => onNavigate(node)}
          className="w-full h-8 px-3 rounded-xl btn-accent-grad font-semibold text-[11.5px] inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 transition"
        >
          {navigating ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Navigation className="w-3.5 h-3.5" />}
          <span>指派 Agent 前往</span>
        </button>
        {kind === 'open_vocab_3d' && onDeleteNode && (
          <button
            type="button"
            data-testid="scene-node-delete-btn"
            disabled={deleting || promoting || navigating}
            onClick={() => onDeleteNode(node)}
            className="w-full h-7 px-3 rounded-xl border border-rose-500/40 bg-rose-500/10 hover:bg-rose-500/20 text-rose-700 dark:text-rose-300 font-semibold text-[11px] inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 transition"
          >
            {deleting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Trash2 className="w-3.5 h-3.5" />}
            <span>删除此误检节点</span>
          </button>
        )}
      </div>
    </div>
  );
}
