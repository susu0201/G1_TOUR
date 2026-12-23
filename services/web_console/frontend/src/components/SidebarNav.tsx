/**
 * Left navigation rail ported directly from Leonhart999/slam-autonav-console (App.vue, MIT License)
 * and adapted for AgiBot X2 Multi-Task Operations Platform (Tour / Inspection / SLAM / Maps / Nav).
 */

import {
  Bot,
  Compass,
  Layers,
  Moon,
  Navigation,
  Radar,
  Settings,
  Smartphone,
  Sun,
} from 'lucide-react';
import type { ConsolePageId } from '../types/console';

export interface NavPageMeta {
  id: ConsolePageId;
  no?: string;
  label: string;
  subtitle: string;
  path: string;
  group: 'workflow' | 'tool';
}

export const CONSOLE_PAGES: NavPageMeta[] = [
  { id: 'tasks', no: '01', label: '作业主控', subtitle: '导览 / 巡检 / 对话', path: '/tasks', group: 'workflow' },
  { id: 'mapping', no: '02', label: '建图与地图', subtitle: '3D 建图 / 回放 / 地图库', path: '/mapping', group: 'workflow' },
  { id: 'navigation', no: '03', label: '定位与导航', subtitle: '选图 / 重定位 / 航点', path: '/navigation', group: 'workflow' },
  { id: 'space', no: '04', label: '空间与资料', subtitle: '区域标注 / 知识库', path: '/space', group: 'workflow' },
  { id: 'system', no: '05', label: '系统与诊断', subtitle: '监控 / 设置 / 语音诊断', path: '/system', group: 'tool' },
];

const PAGE_ICONS: Record<ConsolePageId, typeof Bot> = {
  tasks: Bot,
  mapping: Radar,
  navigation: Navigation,
  space: Layers,
  system: Settings,
};

interface SidebarNavProps {
  activePage: ConsolePageId;
  connected: boolean;
  darkMode: boolean;
  mapReady: boolean;
  onSelectPage: (page: ConsolePageId) => void;
  onSetDarkMode: (dark: boolean) => void;
  onSwitchMobile: () => void;
}

function RadarMark() {
  return (
    <svg width="38" height="38" viewBox="0 0 40 40" className="shrink-0" aria-hidden="true">
      <defs>
        <linearGradient id="x2RadarGrad" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#06b6d4" />
          <stop offset="100%" stopColor="#2563eb" />
        </linearGradient>
      </defs>
      <circle cx="20" cy="20" r="18" fill="none" stroke="url(#x2RadarGrad)" strokeWidth="1.5" opacity="0.32" />
      <circle cx="20" cy="20" r="12" fill="none" stroke="url(#x2RadarGrad)" strokeWidth="1.2" opacity="0.5" />
      <circle cx="20" cy="20" r="6" fill="none" stroke="url(#x2RadarGrad)" strokeWidth="1.1" opacity="0.65" />
      <path d="M20 20 L33 11 A16 16 0 0 0 20 4 Z" fill="url(#x2RadarGrad)" opacity="0.28" />
      <line x1="20" y1="20" x2="33" y2="11" stroke="url(#x2RadarGrad)" strokeWidth="2" strokeLinecap="round" />
      <circle cx="20" cy="20" r="2.6" fill="url(#x2RadarGrad)" />
    </svg>
  );
}

export function SidebarNav({
  activePage,
  connected,
  darkMode,
  mapReady,
  onSelectPage,
  onSetDarkMode,
  onSwitchMobile,
}: SidebarNavProps) {
  const workflowPages = CONSOLE_PAGES.filter((p) => p.group === 'workflow');
  const toolPages = CONSOLE_PAGES.filter((p) => p.group === 'tool');

  return (
    <aside
      data-testid="left-sidebar-nav"
      className="glass-rail rounded-[20px] flex flex-col min-h-0 px-2.5 pt-4 pb-3 select-none w-[212px] xl:w-[222px] shrink-0"
    >
      {/* Brand header */}
      <div className="flex items-center gap-2.5 px-1.5 pb-3.5 mb-2.5 border-b border-slate-900/8 dark:border-slate-400/12">
        <RadarMark />
        <div className="min-w-0">
          <div className="text-[16px] font-bold tracking-[0.08em] bg-gradient-to-r from-cyan-500 to-blue-600 bg-clip-text text-transparent leading-tight">
            UNITREE G1
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400 tracking-wide truncate mt-0.5">
            智能作业与导航中控
          </div>
        </div>
      </div>

      {/* Numbered workflow navigation */}
      <nav className="flex flex-col gap-1 flex-1 min-h-0 overflow-y-auto console-scroll -mx-2.5 px-2.5" aria-label="主工作流导航">
        <div className="flex items-center gap-2 px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400 dark:text-slate-500">
          <span>导航工作区</span>
          <span className="h-px flex-1 bg-slate-900/8 dark:bg-slate-400/12" />
        </div>
        {workflowPages.map((p, i) => {
          const Icon = PAGE_ICONS[p.id];
          const isActive = activePage === p.id;
          return (
            <button
              key={p.id}
              type="button"
              data-testid={`nav-item-${p.id}`}
              onClick={() => onSelectPage(p.id)}
              aria-current={isActive ? 'page' : undefined}
              className={`relative flex items-center gap-2.5 h-[40px] px-2.5 rounded-xl text-left transition-all cursor-pointer shrink-0 ${
                isActive
                  ? 'rail-nav-active text-slate-900 dark:text-white font-semibold'
                  : 'text-slate-600 dark:text-slate-300 hover:bg-white/60 dark:hover:bg-slate-800/50 hover:text-slate-900 dark:hover:text-white'
              }`}
            >
              <span
                className={`font-mono text-[10.5px] shrink-0 ${
                  isActive ? 'text-cyan-600 dark:text-cyan-400 font-bold' : 'text-slate-400 dark:text-slate-500'
                }`}
              >
                {p.no || `0${i + 1}`}
              </span>
              <Icon
                className={`w-[16px] h-[16px] shrink-0 ${
                  isActive ? 'text-cyan-600 dark:text-cyan-400' : 'text-slate-500 dark:text-slate-400'
                }`}
              />
              <span className="text-[13px] truncate flex-1">{p.label}</span>
              {p.id === 'space' && !mapReady && (
                <span className="text-[9.5px] px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-700 dark:text-amber-300 font-medium shrink-0">
                  待建图
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Bottom tool group (Monitor & Settings) */}
      <nav className="flex flex-col gap-1 pt-2.5 mt-2 border-t border-slate-900/8 dark:border-slate-400/12" aria-label="系统工具">
        {toolPages.map((p) => {
          const Icon = PAGE_ICONS[p.id];
          const isActive = activePage === p.id;
          return (
            <button
              key={p.id}
              type="button"
              data-testid={`nav-item-${p.id}`}
              onClick={() => onSelectPage(p.id)}
              aria-current={isActive ? 'page' : undefined}
              className={`relative flex items-center gap-2.5 h-[36px] px-2.5 rounded-xl text-left transition-all cursor-pointer ${
                isActive
                  ? 'rail-nav-active text-slate-900 dark:text-white font-semibold'
                  : 'text-slate-600 dark:text-slate-300 hover:bg-white/60 dark:hover:bg-slate-800/50 hover:text-slate-900 dark:hover:text-white'
              }`}
            >
              <span className="font-mono text-[10.5px] shrink-0 text-slate-400 dark:text-slate-500">
                {p.no || '05'}
              </span>
              <Icon
                className={`w-[15px] h-[15px] shrink-0 ${
                  isActive ? 'text-cyan-600 dark:text-cyan-400' : 'text-slate-500 dark:text-slate-400'
                }`}
              />
              <span className="text-[13px] truncate flex-1">{p.label}</span>
              {p.id === 'system' && (
                <span
                  className={`w-2 h-2 rounded-full shrink-0 ${
                    connected
                      ? 'bg-emerald-500 shadow-[0_0_0_3px_rgba(16,185,129,0.2)]'
                      : 'bg-red-500 shadow-[0_0_0_3px_rgba(239,68,68,0.2)]'
                  }`}
                  title={connected ? '网关/后端正常' : '后端断连'}
                />
              )}
            </button>
          );
        })}
      </nav>

      {/* Rail footer: theme switcher + mobile toggle + ROS stamp */}
      <div className="pt-2.5 mt-2 border-t border-slate-900/8 dark:border-slate-400/12 space-y-2">
        <div className="flex items-center gap-1.5">
          <div className="flex-1 grid grid-cols-2 p-0.5 rounded-lg bg-slate-900/6 dark:bg-slate-800/80 border border-slate-900/8 dark:border-slate-700/70">
            <button
              type="button"
              onClick={() => onSetDarkMode(false)}
              title="浅色磨砂主题"
              className={`h-7 rounded-md flex items-center justify-center gap-1 text-[11px] font-medium transition cursor-pointer ${
                !darkMode
                  ? 'bg-white text-cyan-700 shadow-xs'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Sun className="w-3.5 h-3.5" />
              <span>浅色</span>
            </button>
            <button
              type="button"
              onClick={() => onSetDarkMode(true)}
              title="深色 HUD 主题"
              className={`h-7 rounded-md flex items-center justify-center gap-1 text-[11px] font-medium transition cursor-pointer ${
                darkMode
                  ? 'bg-slate-700 text-cyan-300 shadow-xs'
                  : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              <Moon className="w-3.5 h-3.5" />
              <span>深色</span>
            </button>
          </div>
          <button
            type="button"
            onClick={onSwitchMobile}
            title="切换手持端精简视图"
            className="h-8 w-8 rounded-lg flex items-center justify-center bg-white/70 dark:bg-slate-800/80 border border-slate-200/80 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-cyan-400 cursor-pointer shrink-0"
          >
            <Smartphone className="w-3.5 h-3.5" />
          </button>
        </div>
        <div className="flex items-center justify-between px-1 text-[10.5px] font-mono text-slate-400 dark:text-slate-500">
          <span className="inline-flex items-center gap-1">
            <Compass className="w-3 h-3 text-cyan-500" />
            ROS 2 · Humble
          </span>
          <span>v5.0</span>
        </div>
      </div>
    </aside>
  );
}
