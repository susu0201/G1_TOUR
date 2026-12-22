import type {
  AgentSubgoal,
  AgentSubgoalStatus,
  AgentTaskState,
  AgentTraceEvent,
  AgentTraceEventType,
  AgentVisionHit,
  AutonomyLevel,
  InteractStreamEvent,
} from '../types/console';

export const AUTONOMY_OPTIONS: Array<{
  value: AutonomyLevel;
  shortLabel: string;
  label: string;
  badgeLabel: string;
  description: string;
}> = [
  {
    value: 'L0_QA_ONLY',
    shortLabel: 'L0',
    label: '仅问答 L0',
    badgeLabel: 'L0 仅问答',
    description: '只允许只读问答、知识检索与状态查询，禁止自主导航或趋近移动',
  },
  {
    value: 'L1_VISUAL_APPROACH',
    shortLabel: 'L1',
    label: '视野趋近 L1',
    badgeLabel: 'L1 视野趋近',
    description: '允许视觉定位目标并执行受限步距趋近与视角对准',
  },
  {
    value: 'L2_AUTONOMOUS_EXPLORE',
    shortLabel: 'L2',
    label: '自主探索 L2',
    badgeLabel: 'L2 自主探索',
    description: '允许跨区域多步规划、场景检索与自主导航探索',
  },
];

export const AGENT_TRACE_EVENT_TYPES = new Set<string>([
  'agent_plan',
  'agent_step',
  'mcp_tool_call',
  'vision_hit',
  'mcp_tool_result',
  'policy_gate',
]);

export function isAgentTraceEvent(ev: InteractStreamEvent | AgentTraceEvent): ev is AgentTraceEvent {
  return AGENT_TRACE_EVENT_TYPES.has(ev.type);
}

export function isAgentTaskActive(task?: Partial<AgentTaskState> | null): boolean {
  if (!task || !task.status) return false;
  return task.status === 'planning' || task.status === 'running' || task.status === 'waiting_confirm';
}

export function getAutonomyOption(level?: AutonomyLevel | string | null) {
  return AUTONOMY_OPTIONS.find((opt) => opt.value === level) ?? AUTONOMY_OPTIONS[0];
}

export function shouldEnableAgentLoop(queryText: string, autonomyLevel?: AutonomyLevel): boolean {
  const text = queryText.trim();
  if (!text) return false;
  // Unambiguous short control commands (stop, pause, resume, standby, gesture, simple micro-move)
  // belong to sub-millisecond Fast-Path rather than multi-step ReAct agent loops.
  if (
    text.length <= 16 &&
    /^(?:请|麻烦|帮我|你)?(?:停|停下|停一下|别动|不要动|暂停(?:导航|导览)?|继续(?:走|导航)?|恢复(?:导航|导览)?|回(?:去|到)?(?:大厅)?待机位|比(?:个)?心|挥挥手|握个手|点个赞|敬礼|鼓掌|往前走.*米|往后退.*米|左转\d+度|右转\d+度)(?:吧|呀|一下)?[。！!]?$/.test(
      text
    )
  ) {
    return false;
  }
  // Pure greetings, self-intro, date/time/weather, or general static Q&A go straight to low-latency chat
  const isEmbodiedIntent =
    /(带我去|带我们去|前往|导航到|走过去|走近|靠近|趋近|去找|找一下|帮我找|探索|巡检|巡逻|看看.*在哪|定位.*位置|查看.*设备|去.*房间|去.*展台|去.*实验室|去看看|回去|回待机|待机位|往前|往后|左转|右转|前进|后退|停下|停止|比心|握手|挥手|敬礼|鞠躬|点赞|跳舞|做个手势|换个手势|换个表情|音量)/.test(
      text
    );
  if (!isEmbodiedIntent) {
    return false;
  }
  return autonomyLevel !== 'L0_QA_ONLY' || /(带我去|带我们去|前往|导航到|走过去|靠近|趋近|去找|找一下|帮我找|探索|巡检|巡逻|看看.*在哪|定位.*位置|查看.*设备|去.*房间|去.*展台)/.test(text);
}

export function extractVisionHit(ev: AgentTraceEvent): AgentVisionHit | null {
  if (ev.vision_hit) {
    return ev.vision_hit;
  }
  if (
    ev.type === 'vision_hit' ||
    ev.snapshot_b64 ||
    ev.thumbnail_b64 ||
    ev.snapshot_url ||
    ev.bbox_xyxy ||
    ev.polygon_uv ||
    ev.distance_m !== undefined
  ) {
    return {
      label: ev.label,
      conf: ev.conf ?? ev.confidence,
      confidence: ev.confidence ?? ev.conf,
      distance_m: ev.distance_m,
      range_source: ev.range_source,
      bbox_xyxy: ev.bbox_xyxy,
      polygon_uv: ev.polygon_uv,
      image_size: ev.image_size,
      image_width: ev.image_width,
      image_height: ev.image_height,
      snapshot_b64: ev.snapshot_b64,
      thumbnail_b64: ev.thumbnail_b64,
      snapshot_url: ev.snapshot_url,
    };
  }
  return null;
}

function normalizeSubgoalStatus(raw?: string): AgentSubgoalStatus {
  if (raw === 'running' || raw === 'done' || raw === 'failed' || raw === 'blocked' || raw === 'pending') {
    return raw;
  }
  if (raw === 'completed' || raw === 'success') return 'done';
  if (raw === 'error') return 'failed';
  return 'running';
}

export function normalizeStreamEventToTraceEvent(ev: InteractStreamEvent): AgentTraceEvent {
  const rawStatus = (ev as unknown as { status?: unknown }).status;
  return {
    id: ev.id,
    type: ev.type as AgentTraceEventType,
    task_id: ev.task_id,
    session_id: ev.session_id,
    step_index: ev.step_index,
    step: ev.step,
    ts: ev.ts,
    timestamp: ev.timestamp,
    goal: ev.goal,
    autonomy_level: ev.autonomy_level,
    subgoals: ev.subgoals,
    thought: ev.thought,
    thought_summary: ev.thought_summary,
    subgoal_id: ev.subgoal_id,
    status: ev.agent_status ?? (typeof rawStatus === 'string' ? rawStatus : undefined),
    tool: ev.tool,
    tool_name: ev.tool_name,
    name: ev.name,
    arguments: ev.arguments,
    args: ev.args,
    call_id: ev.call_id,
    vision_hit: ev.vision_hit,
    label: ev.label,
    conf: ev.conf,
    confidence: ev.confidence,
    distance_m: ev.distance_m,
    range_source: ev.range_source,
    bbox_xyxy: ev.bbox_xyxy,
    polygon_uv: ev.polygon_uv,
    image_size: ev.image_size,
    image_width: ev.image_width,
    image_height: ev.image_height,
    snapshot_b64: ev.snapshot_b64,
    thumbnail_b64: ev.thumbnail_b64,
    snapshot_url: ev.snapshot_url,
    ok: ev.ok,
    success: ev.success,
    result: ev.result,
    summary: ev.summary,
    result_summary: ev.result_summary,
    latency_ms: ev.latency_ms,
    error: ev.error,
    allowed: ev.allowed,
    decision: ev.decision,
    gate_code: ev.gate_code,
    reason: ev.reason,
    detail: ev.detail,
  };
}

export function reduceAgentTraceEvent(
  prev: AgentTaskState | null,
  rawEv: InteractStreamEvent | AgentTraceEvent,
  fallbackGoal = '多模态自主任务',
  fallbackAutonomy: AutonomyLevel = 'L0_QA_ONLY'
): AgentTaskState {
  const ev: AgentTraceEvent =
    'brain' in rawEv || 'delta' in rawEv || 'agent_status' in rawEv
      ? normalizeStreamEventToTraceEvent(rawEv as InteractStreamEvent)
      : (rawEv as AgentTraceEvent);

  const now = ev.ts ?? Date.now() / 1000;
  const isNewTask = Boolean(ev.type === 'agent_plan' && (!prev || (ev.task_id && prev.task_id !== ev.task_id) || !isAgentTaskActive(prev)));

  const base: AgentTaskState = isNewTask || !prev
    ? {
        task_id: ev.task_id || `task-${Date.now()}`,
        session_id: ev.session_id,
        goal: ev.goal || fallbackGoal,
        autonomy_level: ev.autonomy_level || fallbackAutonomy,
        status: ev.type === 'agent_plan' ? 'running' : 'running',
        current_step: ev.step_index ?? ev.step ?? 0,
        subgoals: Array.isArray(ev.subgoals) ? ev.subgoals : [],
        events: [],
        started_at: now,
        updated_at: now,
      }
    : {
        ...prev,
        updated_at: now,
        ...(ev.task_id && !prev.task_id ? { task_id: ev.task_id } : {}),
        ...(ev.session_id ? { session_id: ev.session_id } : {}),
        ...(ev.goal ? { goal: ev.goal } : {}),
        ...(ev.autonomy_level ? { autonomy_level: ev.autonomy_level } : {}),
      };

  const eventWithId: AgentTraceEvent = {
    ...ev,
    id: ev.id || `${ev.type}-${base.events.length}-${Math.round(now * 1000)}`,
    ts: now,
  };
  const alreadyExists = Boolean(ev.id && base.events.some((e) => e.id === ev.id));
  const nextEvents = alreadyExists ? base.events : [...base.events, eventWithId];

  let nextSubgoals: AgentSubgoal[] = base.subgoals;
  let nextStatus = base.status;
  let nextStep = base.current_step ?? 0;
  let nextSummary = base.current_step_summary;
  let nextError = base.error;

  if (ev.type === 'agent_plan') {
    if (Array.isArray(ev.subgoals)) {
      nextSubgoals = ev.subgoals;
    }
    nextSummary = ev.subgoals?.length
      ? `已规划 ${ev.subgoals.length} 个子目标`
      : '正在制定执行计划...';
    nextStatus = 'running';
  } else if (ev.type === 'agent_step') {
    nextStep = ev.step_index ?? ev.step ?? (nextStep + 1);
    const thought = ev.thought_summary || ev.thought;
    if (thought) {
      nextSummary = thought;
    }
    if (ev.subgoal_id && nextSubgoals.length > 0) {
      const mappedSubStatus = normalizeSubgoalStatus(ev.status);
      nextSubgoals = nextSubgoals.map((sg) =>
        sg.id === ev.subgoal_id ? { ...sg, status: mappedSubStatus } : sg
      );
    }
    if (ev.status === 'cancelled') {
      nextStatus = 'cancelled';
    } else if (ev.status === 'failed') {
      nextStatus = 'failed';
    } else if (ev.status === 'blocked') {
      nextStatus = 'blocked';
    } else if (nextStatus === 'idle' || nextStatus === 'planning') {
      nextStatus = 'running';
    }
  } else if (ev.type === 'mcp_tool_call') {
    const toolName = ev.tool_name || ev.tool || ev.name || 'tool';
    nextSummary = `调用工具 ${toolName}`;
  } else if (ev.type === 'vision_hit') {
    const hit = extractVisionHit(ev);
    if (hit?.label) {
      const dist = typeof hit.distance_m === 'number' ? ` · ${hit.distance_m.toFixed(2)}m` : '';
      nextSummary = `视觉命中 ${hit.label}${dist}`;
    }
  } else if (ev.type === 'mcp_tool_result') {
    const toolName = ev.tool_name || ev.tool || ev.name;
    const summaryText = ev.result_summary || ev.summary;
    if (summaryText) {
      nextSummary = summaryText;
    } else if (toolName) {
      nextSummary = `${toolName} ${ev.ok === false || ev.success === false ? '执行失败' : '执行完成'}`;
    }
    if (ev.error) {
      nextError = ev.error;
    }
  } else if (ev.type === 'policy_gate') {
    const code = ev.gate_code || ev.decision || (ev.allowed === false ? 'POLICY_DENIED' : 'ALLOW');
    if (code === 'POLICY_DENIED' || code === 'SAFETY_BLOCKED' || ev.allowed === false) {
      nextSummary = `${code}: ${ev.reason || ev.detail || '策略拦截'}`;
    } else if (code === 'CONFIRM_REQUIRED') {
      nextStatus = 'waiting_confirm';
      nextSummary = ev.reason || ev.detail || '等待操作员确认导航';
    }
  }

  return {
    ...base,
    status: nextStatus,
    current_step: nextStep,
    current_step_summary: nextSummary,
    subgoals: nextSubgoals,
    events: nextEvents,
    error: nextError,
  };
}

export function getAgentStepSummary(task?: Partial<AgentTaskState> | null): string {
  if (!task) return '';
  if (task.current_step_summary) return task.current_step_summary;
  if (task.events && task.events.length > 0) {
    const last = task.events[task.events.length - 1];
    if (last.thought_summary || last.thought) return String(last.thought_summary || last.thought);
    if (last.result_summary || last.summary) return String(last.result_summary || last.summary);
    if (last.tool_name || last.tool || last.name) {
      return `工具 ${last.tool_name || last.tool || last.name}`;
    }
  }
  return task.goal || '';
}
