import type {
  BrainLinkState,
  BrainProfile,
  RobotState,
  RoomInfo,
  ToolExecutionRecord,
} from '../types/console';

export interface StateBadgeStyle {
  label: string;
  zhLabel: string;
  className: string;
  breathing?: boolean;
}

export function getRobotStateBadge(state: RobotState | string): StateBadgeStyle {
  switch (state) {
    case 'CONNECTING':
      return {
        label: 'CONNECTING',
        zhLabel: '连接中',
        className:
          'bg-slate-200/80 text-slate-600 border-slate-300 dark:bg-slate-800/80 dark:text-slate-300 dark:border-slate-700',
        breathing: true,
      };
    case 'IDLE':
      return {
        label: 'IDLE',
        zhLabel: '待机就绪',
        className:
          'bg-slate-200/80 text-slate-700 border-slate-300 dark:bg-slate-800/90 dark:text-slate-200 dark:border-slate-700',
      };
    case 'WELCOME':
    case 'WELCOMING':
      return {
        label: 'WELCOMING',
        zhLabel: '迎宾中',
        className:
          'bg-cyan-100/90 text-cyan-800 border-cyan-300 dark:bg-cyan-950/80 dark:text-cyan-300 dark:border-cyan-700/70',
      };
    case 'NAVIGATING':
      return {
        label: 'NAVIGATING',
        zhLabel: '导航前行',
        className:
          'bg-blue-100/90 text-blue-800 border-blue-300 dark:bg-blue-950/80 dark:text-blue-300 dark:border-blue-700/70',
        breathing: true,
      };
    case 'RETURNING':
      return {
        label: 'RETURNING',
        zhLabel: '返航回桩',
        className:
          'bg-blue-100/90 text-blue-800 border-blue-300 dark:bg-blue-950/80 dark:text-blue-300 dark:border-blue-700/70',
        breathing: true,
      };
    case 'ALIGNING':
      return {
        label: 'ALIGNING',
        zhLabel: '展台对准',
        className:
          'bg-indigo-100/90 text-indigo-800 border-indigo-300 dark:bg-indigo-950/80 dark:text-indigo-300 dark:border-indigo-700/70',
      };
    case 'EXPLAINING':
      return {
        label: 'EXPLAINING',
        zhLabel: '正式讲解',
        className:
          'bg-emerald-100/90 text-emerald-800 border-emerald-300 dark:bg-emerald-950/80 dark:text-emerald-300 dark:border-emerald-700/70',
      };
    case 'QA':
      return {
        label: 'QA',
        zhLabel: '多模态问答',
        className:
          'bg-violet-100/90 text-violet-800 border-violet-300 dark:bg-violet-950/80 dark:text-violet-300 dark:border-violet-700/70',
      };
    case 'PAUSED':
      return {
        label: 'PAUSED',
        zhLabel: '已暂停',
        className:
          'bg-amber-100/90 text-amber-900 border-amber-300 dark:bg-amber-950/80 dark:text-amber-300 dark:border-amber-700/70',
      };
    case 'WAITING_DOOR':
      return {
        label: 'WAITING_DOOR',
        zhLabel: '等待开门',
        className:
          'bg-orange-100/90 text-orange-900 border-orange-300 dark:bg-orange-950/80 dark:text-orange-300 dark:border-orange-700/70',
      };
    case 'YIELDING_CROWD':
      return {
        label: 'YIELDING_CROWD',
        zhLabel: '礼让人群',
        className:
          'bg-orange-100/90 text-orange-900 border-orange-300 dark:bg-orange-950/80 dark:text-orange-300 dark:border-orange-700/70',
      };
    case 'ESTOP':
      return {
        label: 'ESTOP',
        zhLabel: '紧急停止',
        className:
          'bg-red-600 text-white border-red-500 shadow-sm shadow-red-600/30',
      };
    default:
      return {
        label: String(state || 'UNKNOWN'),
        zhLabel: '状态未知',
        className:
          'bg-slate-200/80 text-slate-700 border-slate-300 dark:bg-slate-800/90 dark:text-slate-200 dark:border-slate-700',
      };
  }
}

export function getBrainLinkDisplay(
  linkState: BrainLinkState,
  rttMs: number | null
): { label: string; dotClass: string; textClass: string; isAlert: boolean } {
  if (linkState === 'ONLINE') {
    return {
      label: rttMs !== null ? `ONLINE · ${rttMs} ms` : 'ONLINE',
      dotClass: 'bg-emerald-500',
      textClass: 'text-emerald-700 dark:text-emerald-400',
      isAlert: false,
    };
  }
  if (linkState === 'DEGRADED') {
    return {
      label: rttMs !== null ? `DEGRADED · ${rttMs} ms` : 'DEGRADED',
      dotClass: 'bg-amber-500',
      textClass: 'text-amber-700 dark:text-amber-400',
      isAlert: true,
    };
  }
  return {
    label: 'OFFLINE_FALLBACK',
    dotClass: 'bg-red-500',
    textClass: 'text-red-700 dark:text-red-400',
    isAlert: true,
  };
}

export function getProfileShortName(profile?: string): string {
  switch (profile) {
    case 'modular_bonsai_27b_nothink':
      return 'Bonsai-27B 极速';
    case 'modular_bonsai_27b_medium':
      return 'Bonsai-27B 思考';
    default:
      return profile || 'Bonsai-27B 极速';
  }
}

export function formatToolExecutionSummary(exec: ToolExecutionRecord): {
  toolName: string;
  argsJson: string;
  outcome: string;
  success: boolean;
} {
  const toolName = exec.tool || exec.name || 'robot_action';
  const argsJson = exec.arguments ? JSON.stringify(exec.arguments) : '{}';
  const result = typeof exec.result === 'object' && exec.result ? exec.result : exec;
  const status = (result.status ?? exec.status ?? '').split(':')[0].toLowerCase();
  const id = result.task_id ?? exec.task_id;
  const labels: Record<string, string> = {
    accepted: '请求已受理', running: '执行中', completed: '执行完成',
    rejected: '请求被拒绝', failed: '执行失败', aborted: '执行中止', cancelled: '已取消',
  };
  const negative = ['rejected', 'failed', 'aborted', 'cancelled'].includes(status);
  const refused = exec.success === false || result.success === false;
  const success = !negative && !refused && (result.success === true || exec.success === true || status === 'completed');
  const label = negative ? labels[status] : refused ? labels.rejected : labels[status] ?? (success ? labels.accepted : '结果未确认');
  const message = typeof exec.result === 'string' ? exec.result : result.message || exec.message;
  const reason = result.reason || exec.reason;
  const outcome = [label, id != null ? `#${id}` : '', message, reason && !message?.includes(reason) ? reason : '']
    .filter(Boolean).join(' · ');

  return { toolName, argsJson, outcome, success };
}

export interface MarkdownSegment {
  type: 'text' | 'bold' | 'code';
  value: string;
}

export interface MarkdownBlock {
  type: 'paragraph' | 'list-item';
  segments: MarkdownSegment[];
}

export function parseSafeMarkdown(input: string): MarkdownBlock[] {
  const lines = input.split('\n');
  const blocks: MarkdownBlock[] = [];

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;

    const isList = /^[-•*]\s+/.test(trimmed);
    const content = isList ? trimmed.replace(/^[-•*]\s+/, '') : trimmed;
    const segments: MarkdownSegment[] = [];

    const tokenRegex = /(\*\*[^*]+\*\*|`[^`]+`)/g;
    let lastIndex = 0;
    let match: RegExpExecArray | null;

    while ((match = tokenRegex.exec(content)) !== null) {
      if (match.index > lastIndex) {
        segments.push({ type: 'text', value: content.slice(lastIndex, match.index) });
      }
      const token = match[0];
      if (token.startsWith('**') && token.endsWith('**')) {
        segments.push({ type: 'bold', value: token.slice(2, -2) });
      } else if (token.startsWith('`') && token.endsWith('`')) {
        segments.push({ type: 'code', value: token.slice(1, -1) });
      }
      lastIndex = match.index + token.length;
    }

    if (lastIndex < content.length) {
      segments.push({ type: 'text', value: content.slice(lastIndex) });
    }

    blocks.push({
      type: isList ? 'list-item' : 'paragraph',
      segments,
    });
  }

  return blocks;
}

export function formatClockTime(date: Date = new Date()): string {
  const hh = String(date.getHours()).padStart(2, '0');
  const mm = String(date.getMinutes()).padStart(2, '0');
  const ss = String(date.getSeconds()).padStart(2, '0');
  return `${hh}:${mm}:${ss}`;
}

export function resolveCurrentLocationLabel(
  rooms: RoomInfo[],
  roomId: string | null,
  poiId: string | null
): string {
  if (!roomId && !poiId) return '待定位';
  const room = roomId ? rooms.find((r) => r.room_id === roomId) : undefined;
  const device = poiId ? room?.devices.find((d) => d.poi_id === poiId) : undefined;
  if (room && device) return `${room.room_id} · ${device.name}`;
  if (room) return `${room.room_id} · ${room.name}`;
  return roomId || poiId || '待定位';
}
