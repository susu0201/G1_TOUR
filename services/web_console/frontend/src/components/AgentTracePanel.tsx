import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  Clock,
  Crosshair,
  Hand,
  Loader2,
  Lock,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  Wrench,
  XCircle,
} from 'lucide-react';
import type {
  AgentPolicyState,
  AgentSubgoalStatus,
  AgentTaskState,
  AgentTaskStatus,
  AgentTraceEvent,
  AgentVisionHit,
  AutonomyLevel,
} from '../types/console';
import {
  extractVisionHit,
  getAutonomyOption,
  isAgentTaskActive,
} from '../utils/agentTrace';

interface AgentTracePanelProps {
  task: AgentTaskState | null;
  recentTasks?: AgentTaskState[];
  policy?: AgentPolicyState | null;
  autonomyLevel: AutonomyLevel;
  cancelling?: boolean;
  onCancelTask: (taskId?: string) => void;
  onSelectTask?: (task: AgentTaskState) => void;
  onRefresh?: () => void;
}

interface TraceStepCardData {
  key: string;
  stepNumber: number;
  thoughtSummary?: string;
  toolName?: string;
  toolArgs?: Record<string, unknown>;
  visionHit?: AgentVisionHit | null;
  policyGate?: {
    code: string;
    allowed: boolean;
    reason?: string;
  } | null;
  resultSummary?: string;
  ok?: boolean;
  error?: string;
  latencyMs?: number;
  status: 'running' | 'done' | 'failed' | 'blocked';
}

function getTaskStatusBadge(status: AgentTaskStatus | string): {
  label: string;
  className: string;
  pulsing?: boolean;
} {
  switch (status) {
    case 'planning':
      return {
        label: '规划中',
        className: 'bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 border-cyan-500/40',
        pulsing: true,
      };
    case 'running':
      return {
        label: '执行中',
        className: 'bg-blue-500/15 text-blue-700 dark:text-blue-300 border-blue-500/40',
        pulsing: true,
      };
    case 'waiting_confirm':
      return {
        label: '待确认',
        className: 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/40',
        pulsing: true,
      };
    case 'done':
    case 'completed':
      return {
        label: '已完成',
        className: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/40',
      };
    case 'cancelled':
      return {
        label: '已打断接管',
        className: 'bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/40',
      };
    case 'blocked':
      return {
        label: '安全拦截',
        className: 'bg-amber-500/18 text-amber-800 dark:text-amber-300 border-amber-500/50',
      };
    case 'failed':
      return {
        label: '执行失败',
        className: 'bg-red-500/15 text-red-700 dark:text-red-300 border-red-500/40',
      };
    default:
      return {
        label: '待命',
        className: 'bg-slate-500/12 text-slate-600 dark:text-slate-300 border-slate-400/40',
      };
  }
}

function getAutonomyBadgeClass(level: AutonomyLevel): string {
  switch (level) {
    case 'L2_AUTONOMOUS_EXPLORE':
      return 'bg-violet-500/15 text-violet-700 dark:text-violet-300 border-violet-500/40';
    case 'L1_VISUAL_APPROACH':
      return 'bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 border-cyan-500/40';
    default:
      return 'bg-slate-500/12 text-slate-700 dark:text-slate-300 border-slate-400/40';
  }
}

function SubgoalStatusIcon({ status }: { status: AgentSubgoalStatus }) {
  switch (status) {
    case 'done':
      return <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500 shrink-0" />;
    case 'running':
      return <Loader2 className="w-3.5 h-3.5 text-cyan-500 animate-spin shrink-0" />;
    case 'failed':
      return <XCircle className="w-3.5 h-3.5 text-rose-500 shrink-0" />;
    case 'blocked':
      return <Lock className="w-3.5 h-3.5 text-amber-500 shrink-0" />;
    default:
      return <Circle className="w-3.5 h-3.5 text-slate-400 shrink-0" />;
  }
}

function groupEventsIntoSteps(events: AgentTraceEvent[]): TraceStepCardData[] {
  const cards: TraceStepCardData[] = [];
  const stepMap = new Map<number, TraceStepCardData>();
  let seqCounter = 0;

  const getLatestCard = (): TraceStepCardData | null =>
    cards.length > 0 ? cards[cards.length - 1] : null;

  const ensureCard = (explicitStep?: number, forceNew = false): TraceStepCardData => {
    if (typeof explicitStep === 'number' && explicitStep > 0) {
      const existing = stepMap.get(explicitStep);
      if (existing && !forceNew) {
        return existing;
      }
      if (!existing) {
        const created: TraceStepCardData = {
          key: `step-${explicitStep}-${cards.length}`,
          stepNumber: explicitStep,
          status: 'running',
        };
        stepMap.set(explicitStep, created);
        cards.push(created);
        return created;
      }
    }

    const latest = getLatestCard();
    if (!latest || forceNew) {
      seqCounter += 1;
      const stepNum = typeof explicitStep === 'number' && explicitStep > 0 ? explicitStep : seqCounter;
      const created: TraceStepCardData = {
        key: `seq-${seqCounter}-${cards.length}`,
        stepNumber: stepNum,
        status: 'running',
      };
      cards.push(created);
      return created;
    }

    return latest;
  };

  for (const ev of events) {
    if (ev.type === 'agent_plan') {
      continue;
    }
    const explicitStep = ev.step_index ?? ev.step;

    if (ev.type === 'agent_step') {
      const card = ensureCard(explicitStep, explicitStep === undefined);
      const thought = ev.thought_summary || ev.thought;
      if (thought) card.thoughtSummary = thought;
      if (ev.status === 'failed') card.status = 'failed';
      else if (ev.status === 'blocked') card.status = 'blocked';
      else if (ev.status === 'done' || ev.status === 'completed') card.status = 'done';
      continue;
    }

    if (ev.type === 'mcp_tool_call') {
      const latest = getLatestCard();
      const shouldStartNew = Boolean(latest?.toolName && explicitStep === undefined);
      const card = ensureCard(explicitStep, shouldStartNew);
      card.toolName = ev.tool_name || ev.tool || ev.name || 'unknown_tool';
      card.toolArgs = ev.arguments ?? ev.args;
      continue;
    }

    if (ev.type === 'policy_gate') {
      const card = ensureCard(explicitStep, false);
      const code =
        ev.gate_code ||
        ev.decision ||
        (ev.allowed === false ? 'POLICY_DENIED' : 'ALLOW');
      const allowed = ev.allowed !== false && code !== 'POLICY_DENIED' && code !== 'SAFETY_BLOCKED';
      card.policyGate = {
        code,
        allowed,
        reason: ev.reason || ev.detail,
      };
      if (!allowed) {
        card.status = 'blocked';
      }
      continue;
    }

    if (ev.type === 'vision_hit') {
      const card = ensureCard(explicitStep, false);
      card.visionHit = extractVisionHit(ev);
      continue;
    }

    if (ev.type === 'mcp_tool_result') {
      const card = ensureCard(explicitStep, false);
      const ok = ev.ok !== false && ev.success !== false && !ev.error;
      card.ok = ok;
      card.error = ev.error;
      card.latencyMs = ev.latency_ms;
      if (ev.result_summary || ev.summary) {
        card.resultSummary = ev.result_summary || ev.summary;
      } else if (ev.result !== undefined) {
        card.resultSummary =
          typeof ev.result === 'string' ? ev.result : JSON.stringify(ev.result);
      }
      if (card.status !== 'blocked') {
        card.status = ok ? 'done' : 'failed';
      }
    }
  }

  return cards;
}

function resolveSnapshotSrc(hit: AgentVisionHit): string | null {
  if (hit.snapshot_url) return hit.snapshot_url;
  const raw = hit.snapshot_b64 || hit.thumbnail_b64;
  if (!raw) return null;
  if (raw.startsWith('data:image/')) return raw;
  return `data:image/jpeg;base64,${raw}`;
}

function resolveImageSize(hit: AgentVisionHit): [number, number] {
  if (Array.isArray(hit.image_size) && hit.image_size.length >= 2) {
    return [Math.max(1, hit.image_size[0]), Math.max(1, hit.image_size[1])];
  }
  if (hit.image_size && !Array.isArray(hit.image_size)) {
    return [Math.max(1, hit.image_size.width), Math.max(1, hit.image_size.height)];
  }
  if (hit.image_width && hit.image_height) {
    return [Math.max(1, hit.image_width), Math.max(1, hit.image_height)];
  }
  return [640, 360];
}

function VisionHitCard({ hit }: { hit: AgentVisionHit }) {
  const imgSrc = resolveSnapshotSrc(hit);
  const [imgW, imgH] = resolveImageSize(hit);
  const confVal = hit.conf ?? hit.confidence;

  const bboxRect = useMemo(() => {
    const b = hit.bbox_xyxy;
    if (!b || b.length < 4) return null;
    const isNorm = b.every((v) => Math.abs(v) <= 1.05);
    const x1 = isNorm ? b[0] * imgW : b[0];
    const y1 = isNorm ? b[1] * imgH : b[1];
    const x2 = isNorm ? b[2] * imgW : b[2];
    const y2 = isNorm ? b[3] * imgH : b[3];
    const w = Math.max(2, x2 - x1);
    const h = Math.max(2, y2 - y1);
    return { x: x1, y: y1, w, h };
  }, [hit.bbox_xyxy, imgW, imgH]);

  const polygonPoints = useMemo(() => {
    const poly = hit.polygon_uv;
    if (!poly || poly.length < 3) return null;
    const isNorm = poly.every(([x, y]) => Math.abs(x) <= 1.05 && Math.abs(y) <= 1.05);
    return poly
      .map(([x, y]) => `${(isNorm ? x * imgW : x).toFixed(1)},${(isNorm ? y * imgH : y).toFixed(1)}`)
      .join(' ');
  }, [hit.polygon_uv, imgW, imgH]);

  const hasGeometry = Boolean(bboxRect || polygonPoints);

  return (
    <div
      data-testid="agent-vision-hit"
      className="rounded-xl bg-slate-950/90 border border-cyan-500/35 p-2 space-y-2 text-slate-100"
    >
      {(imgSrc || hasGeometry) && (
        <div className="relative w-full aspect-video rounded-lg overflow-hidden bg-slate-900 border border-slate-800">
          {imgSrc ? (
            <img
              src={imgSrc}
              alt={hit.label || '视觉命中快照'}
              className="w-full h-full object-contain"
            />
          ) : (
            <div className="w-full h-full flex items-center justify-center text-[10.5px] text-slate-500 font-mono">
              {imgW}×{imgH} 视觉空间坐标系
            </div>
          )}
          {hasGeometry && (
            <svg
              viewBox={`0 0 ${imgW} ${imgH}`}
              preserveAspectRatio="xMidYMid meet"
              className="absolute inset-0 w-full h-full pointer-events-none"
            >
              {polygonPoints && (
                <polygon
                  points={polygonPoints}
                  fill="rgba(34, 211, 238, 0.16)"
                  stroke="#22d3ee"
                  strokeWidth={Math.max(2, imgW * 0.004)}
                />
              )}
              {bboxRect && (
                <g>
                  <rect
                    x={bboxRect.x}
                    y={bboxRect.y}
                    width={bboxRect.w}
                    height={bboxRect.h}
                    fill="rgba(16, 185, 129, 0.14)"
                    stroke="#34d399"
                    strokeWidth={Math.max(2, imgW * 0.005)}
                    rx={Math.max(2, imgW * 0.006)}
                  />
                  {hit.label && (
                    <text
                      x={bboxRect.x + 4}
                      y={Math.max(14, bboxRect.y - 6)}
                      fill="#6ee7b7"
                      fontSize={Math.max(12, imgW * 0.028)}
                      fontWeight="bold"
                      fontFamily="monospace"
                    >
                      {hit.label}
                    </text>
                  )}
                </g>
              )}
            </svg>
          )}
        </div>
      )}

      <div className="flex flex-wrap items-center gap-1.5 text-[10.5px] font-mono">
        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/35 font-sans font-semibold">
          <Crosshair className="w-3 h-3" />
          <span>{hit.label || hit.canonical_label || hit.query || '目标命中'}</span>
        </span>
        {typeof hit.distance_m === 'number' && (
          <span className="px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-200 border border-cyan-500/35">
            距离 {hit.distance_m.toFixed(2)}m
          </span>
        )}
        {hit.range_source && (
          <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">
            {hit.range_source}
          </span>
        )}
        {typeof confVal === 'number' && (
          <span className="px-1.5 py-0.5 rounded bg-slate-800 text-amber-300 border border-slate-700">
            conf {(confVal * 100).toFixed(0)}%
          </span>
        )}
        {hit.direction_cn && (
          <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700 font-sans">
            {hit.direction_cn}
          </span>
        )}
      </div>
    </div>
  );
}

export function AgentTracePanel({
  task,
  recentTasks = [],
  policy,
  autonomyLevel,
  cancelling = false,
  onCancelTask,
  onSelectTask,
  onRefresh,
}: AgentTracePanelProps) {
  const [collapsedSteps, setCollapsedSteps] = useState<Record<string, boolean>>({});

  const effectiveAutonomy = task?.autonomy_level ?? policy?.autonomy_level ?? autonomyLevel;
  const autonomyMeta = getAutonomyOption(effectiveAutonomy);
  const running = isAgentTaskActive(task);
  const statusBadge = task ? getTaskStatusBadge(task.status) : null;

  const stepCards = useMemo(() => {
    if (!task?.events) return [];
    return groupEventsIntoSteps(task.events);
  }, [task?.events]);

  const toggleStep = (key: string) => {
    setCollapsedSteps((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  return (
    <div
      data-testid="agent-trace-panel"
      className="flex-1 min-h-0 flex flex-col overflow-hidden"
    >
      {/* Task Overview & History Selector */}
      <div className="px-3.5 py-2.5 border-b border-slate-200/75 dark:border-slate-800/80 bg-white/45 dark:bg-slate-900/45 space-y-2 shrink-0">
        {task ? (
          <>
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0 flex-1 space-y-1">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span
                    className={`px-1.5 py-0.5 rounded-md border text-[10px] font-mono font-semibold ${getAutonomyBadgeClass(
                      effectiveAutonomy
                    )}`}
                  >
                    {autonomyMeta.badgeLabel}
                  </span>
                  {statusBadge && (
                    <span
                      className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full border text-[10px] font-semibold ${statusBadge.className}`}
                    >
                      {statusBadge.pulsing && (
                        <span className="w-1.5 h-1.5 rounded-full bg-current animate-pulse" />
                      )}
                      <span>{statusBadge.label}</span>
                    </span>
                  )}
                  {typeof task.current_step === 'number' && task.current_step > 0 && (
                    <span className="text-[10.5px] font-mono text-slate-500 dark:text-slate-400">
                      步骤 {task.current_step}
                      {task.max_steps ? `/${task.max_steps}` : ''}
                    </span>
                  )}
                </div>
                <h4 className="text-xs font-semibold text-slate-900 dark:text-slate-100 leading-snug line-clamp-2">
                  {task.goal || '自主探索 / 视觉趋近任务'}
                </h4>
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                {onRefresh && (
                  <button
                    type="button"
                    onClick={onRefresh}
                    title="刷新任务轨迹"
                    className="h-7 w-7 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/80 dark:bg-slate-800/80 text-slate-600 dark:text-slate-300 hover:border-cyan-400 inline-flex items-center justify-center cursor-pointer"
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                  </button>
                )}
                {running && (
                  <button
                    type="button"
                    data-testid="agent-interrupt-takeover-btn"
                    disabled={cancelling}
                    onClick={() => onCancelTask(task.task_id)}
                    className="h-7 px-2.5 rounded-lg bg-red-600 hover:bg-red-700 disabled:opacity-50 text-white text-[11px] font-bold inline-flex items-center gap-1 shadow-sm shadow-red-600/25 cursor-pointer whitespace-nowrap"
                  >
                    {cancelling ? (
                      <Loader2 className="w-3 h-3 animate-spin" />
                    ) : (
                      <Hand className="w-3 h-3" />
                    )}
                    <span>打断并接管</span>
                  </button>
                )}
              </div>
            </div>

            {/* Subgoal Horizontal Stepper */}
            {task.subgoals && task.subgoals.length > 0 && (
              <div
                data-testid="agent-subgoal-stepper"
                className="flex items-center gap-1.5 overflow-x-auto console-scroll pt-1 pb-0.5"
              >
                {task.subgoals.map((sg, idx) => {
                  const isActive = sg.status === 'running';
                  const isDone = sg.status === 'done';
                  const isBlocked = sg.status === 'blocked' || sg.status === 'failed';
                  return (
                    <div key={sg.id || idx} className="flex items-center gap-1.5 shrink-0">
                      <div
                        title={sg.detail || sg.title}
                        className={`px-2 py-1 rounded-lg border text-[11px] inline-flex items-center gap-1.5 max-w-[155px] ${
                          isActive
                            ? 'bg-cyan-500/15 border-cyan-500/50 text-cyan-800 dark:text-cyan-200 font-semibold'
                            : isDone
                              ? 'bg-emerald-500/12 border-emerald-500/40 text-emerald-800 dark:text-emerald-300'
                              : isBlocked
                                ? 'bg-rose-500/12 border-rose-500/40 text-rose-800 dark:text-rose-300'
                                : 'bg-white/70 dark:bg-slate-800/70 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400'
                        }`}
                      >
                        <SubgoalStatusIcon status={sg.status} />
                        <span className="truncate">{sg.title}</span>
                      </div>
                      {idx < task.subgoals.length - 1 && (
                        <span className="w-3 h-px bg-slate-300 dark:bg-slate-700 shrink-0" />
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            {recentTasks.length > 1 && onSelectTask && (
              <div className="flex items-center gap-1.5 pt-0.5 text-[11px]">
                <span className="text-slate-400 shrink-0">任务切换:</span>
                <select
                  value={task.task_id}
                  onChange={(e) => {
                    const hit = recentTasks.find((t) => t.task_id === e.target.value);
                    if (hit) onSelectTask(hit);
                  }}
                  className="flex-1 min-w-0 px-2 py-0.5 rounded-md bg-white/85 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-[11px] text-slate-700 dark:text-slate-200 truncate cursor-pointer"
                >
                  {recentTasks.map((t) => (
                    <option key={t.task_id} value={t.task_id}>
                      [{getTaskStatusBadge(t.status).label}] {t.goal}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </>
        ) : (
          <div className="flex items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2 min-w-0">
              <span
                className={`px-1.5 py-0.5 rounded-md border text-[10px] font-mono font-semibold shrink-0 ${getAutonomyBadgeClass(
                  effectiveAutonomy
                )}`}
              >
                {autonomyMeta.badgeLabel}
              </span>
              <span className="text-slate-600 dark:text-slate-300 truncate">
                {autonomyMeta.description}
              </span>
            </div>
            {onRefresh && (
              <button
                type="button"
                onClick={onRefresh}
                title="刷新历史任务"
                className="h-7 w-7 rounded-lg border border-slate-200 dark:border-slate-700 bg-white/80 dark:bg-slate-800/80 text-slate-600 dark:text-slate-300 inline-flex items-center justify-center shrink-0 cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        )}
      </div>

      {/* Step Trace Timeline */}
      <div className="flex-1 min-h-0 overflow-y-auto console-scroll p-3 space-y-2.5">
        {!task ? (
          <div className="h-full min-h-[220px] flex flex-col items-center justify-center text-center px-4 py-8">
            <div className="w-11 h-11 rounded-2xl bg-cyan-500/12 border border-cyan-500/30 text-cyan-600 dark:text-cyan-400 flex items-center justify-center mb-2.5">
              <Bot className="w-5 h-5" />
            </div>
            <h4 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              暂无运行中的 Agent 推理轨迹
            </h4>
            <p className="text-[11.5px] text-slate-500 dark:text-slate-400 max-w-xs mt-1 leading-relaxed">
              在顶部选择 <strong className="text-cyan-700 dark:text-cyan-300">视野趋近 L1</strong> 或{' '}
              <strong className="text-violet-700 dark:text-violet-300">自主探索 L2</strong>，并在对话区发送目标指令，即可在此实时查看子目标规划、MCP 工具调用、视觉命中框与安全门控。
            </p>
          </div>
        ) : stepCards.length === 0 ? (
          <div className="rounded-xl glass-panel p-3.5 flex items-center gap-2.5 text-xs text-slate-600 dark:text-slate-300">
            {running ? (
              <Loader2 className="w-4 h-4 animate-spin text-cyan-500 shrink-0" />
            ) : (
              <Terminal className="w-4 h-4 text-slate-400 shrink-0" />
            )}
            <span>
              {running
                ? task.current_step_summary || '正在规划子目标并调度 MCP 工具...'
                : task.summary || '该任务未产生详细工具调用步骤'}
            </span>
          </div>
        ) : (
          stepCards.map((card, idx) => {
            const isLast = idx === stepCards.length - 1;
            const defaultExpanded =
              isLast ||
              Boolean(card.visionHit) ||
              Boolean(card.policyGate && !card.policyGate.allowed) ||
              card.status === 'failed';
            const expanded =
              collapsedSteps[card.key] !== undefined
                ? !collapsedSteps[card.key]
                : defaultExpanded;

            const gateDenied = card.policyGate && !card.policyGate.allowed;
            const gateCode = card.policyGate?.code;

            return (
              <div
                key={card.key}
                data-testid="agent-trace-step-card"
                className={`rounded-xl border transition overflow-hidden ${
                  gateDenied
                    ? 'bg-rose-50/75 dark:bg-rose-950/25 border-rose-300/80 dark:border-rose-800/60'
                    : card.status === 'failed'
                      ? 'bg-red-50/70 dark:bg-red-950/20 border-red-300/70 dark:border-red-800/50'
                      : card.status === 'running'
                        ? 'bg-cyan-50/65 dark:bg-cyan-950/25 border-cyan-300/80 dark:border-cyan-700/60'
                        : 'bg-white/80 dark:bg-slate-900/75 border-slate-200/85 dark:border-slate-800'
                }`}
              >
                <button
                  type="button"
                  onClick={() => toggleStep(card.key)}
                  className="w-full px-3 py-2 flex items-center justify-between gap-2 text-left cursor-pointer hover:bg-slate-900/3 dark:hover:bg-white/3"
                >
                  <div className="flex items-center gap-1.5 min-w-0 flex-1">
                    {expanded ? (
                      <ChevronDown className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                    ) : (
                      <ChevronRight className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                    )}
                    <span className="px-1.5 py-0.5 rounded bg-slate-200/80 dark:bg-slate-800 text-[10px] font-mono font-bold text-slate-700 dark:text-slate-200 shrink-0">
                      #{card.stepNumber}
                    </span>
                    {card.toolName ? (
                      <span className="inline-flex items-center gap-1 text-xs font-mono font-semibold text-cyan-800 dark:text-cyan-300 truncate">
                        <Wrench className="w-3 h-3 shrink-0" />
                        <span className="truncate">{card.toolName}</span>
                      </span>
                    ) : (
                      <span className="text-xs font-medium text-slate-700 dark:text-slate-200 truncate">
                        {card.thoughtSummary || '推理步骤'}
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-1.5 shrink-0">
                    {gateDenied && gateCode && (
                      <span className="px-1.5 py-0.5 rounded bg-rose-600 text-white text-[10px] font-mono font-bold inline-flex items-center gap-1">
                        <ShieldAlert className="w-2.5 h-2.5" />
                        <span>{gateCode}</span>
                      </span>
                    )}
                    {!gateDenied && card.policyGate?.allowed && (
                      <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 text-[10px] font-mono inline-flex items-center gap-0.5">
                        <ShieldCheck className="w-2.5 h-2.5" />
                        <span>ALLOW</span>
                      </span>
                    )}
                    {typeof card.latencyMs === 'number' && (
                      <span className="text-[10px] font-mono text-slate-400 inline-flex items-center gap-0.5">
                        <Clock className="w-2.5 h-2.5" />
                        {Math.round(card.latencyMs)}ms
                      </span>
                    )}
                    {card.status === 'running' && (
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-cyan-500" />
                    )}
                    {card.status === 'done' && (
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" />
                    )}
                    {card.status === 'failed' && (
                      <AlertTriangle className="w-3.5 h-3.5 text-red-500" />
                    )}
                  </div>
                </button>

                {expanded && (
                  <div className="px-3 pb-2.5 pt-1 border-t border-slate-200/60 dark:border-slate-800/80 space-y-2 text-xs">
                    {card.thoughtSummary && (
                      <p className="text-[11.5px] leading-relaxed text-slate-700 dark:text-slate-200">
                        {card.thoughtSummary}
                      </p>
                    )}

                    {card.toolName && card.toolArgs && Object.keys(card.toolArgs).length > 0 && (
                      <pre className="rounded-lg bg-slate-950/90 text-cyan-200 border border-slate-800 px-2.5 py-1.5 text-[11px] font-mono overflow-x-auto console-scroll">
                        {JSON.stringify(card.toolArgs, null, 2)}
                      </pre>
                    )}

                    {card.policyGate && !card.policyGate.allowed && (
                      <div className="rounded-lg bg-rose-500/15 border border-rose-500/40 px-2.5 py-1.5 text-[11px] text-rose-800 dark:text-rose-200 flex items-start gap-1.5">
                        <ShieldAlert className="w-3.5 h-3.5 text-rose-600 dark:text-rose-400 shrink-0 mt-0.5" />
                        <div>
                          <strong className="font-mono">{card.policyGate.code}</strong>
                          {card.policyGate.reason && (
                            <span className="ml-1.5">{card.policyGate.reason}</span>
                          )}
                        </div>
                      </div>
                    )}

                    {card.visionHit && <VisionHitCard hit={card.visionHit} />}

                    {(card.resultSummary || card.error) && (
                      <div
                        className={`rounded-lg px-2.5 py-1.5 text-[11.5px] leading-relaxed border ${
                          card.error || card.ok === false
                            ? 'bg-red-500/10 border-red-400/40 text-red-800 dark:text-red-200'
                            : 'bg-slate-100/80 dark:bg-slate-800/70 border-slate-200/80 dark:border-slate-700/70 text-slate-700 dark:text-slate-200'
                        }`}
                      >
                        <span className="font-semibold text-[10.5px] uppercase tracking-wider text-slate-400 mr-1.5">
                          结果:
                        </span>
                        <span className="break-words">{card.error || card.resultSummary}</span>
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
