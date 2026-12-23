import { useEffect, useState } from 'react';
import {
  Activity,
  Bot,
  Camera,
  CloudOff,
  Compass,
  Globe,
  Map as MapIcon,
  MessageSquareText,
  Radio,
  SlidersHorizontal,
  Sparkles,
  Wifi,
} from 'lucide-react';
import type {
  AgentPolicyState,
  AgentTaskState,
  BrainBackend,
  BrainProfile,
  BuiltinVoiceStatus,
  ChatMessage,
  CommandRequest,
  CustomRouteItem,
  DialogueDateSummary,
  InterruptMode,
  RobotPose,
  RobotStatus,
  RoomInfo,
  RoutePreviewResponse,
  WebSearchConfig,
  WorldToMapCalibration,
} from '../types/console';
import type { SlamLiveData } from '../hooks/useSlamLiveData';
import { consoleApi } from '../services/api';
import { DEFAULT_RVIZ_LAYERS } from '../utils/slamPrefs';
import {
  getBrainLinkDisplay,
  getProfileShortName,
  getRobotStateBadge,
  resolveCurrentLocationLabel,
} from '../utils/consoleHelpers';
import { OccupancyGrid2DCanvas } from './OccupancyGrid2DCanvas';
import { FloorPlanMap18F } from './FloorPlanMap18F';
import { MultimodalChatPanel } from './MultimodalChatPanel';
import { QuickControlStrip } from './QuickControlStrip';
import { RobotCameraCard } from './RobotCameraCard';
import type { SettingsSection } from '../views/SettingsView';

interface MobileFieldViewProps {
  darkMode: boolean;
  slam: SlamLiveData;
  status: RobotStatus;
  rooms: RoomInfo[];
  customRoutes: CustomRouteItem[];
  selectedRouteId: string;
  onSelectRouteId: (id: string) => void;
  onOpenRouteEditor: () => void;
  standbyPoint?: RobotPose | null;
  mapCalibration?: WorldToMapCalibration | null;
  messages: ChatMessage[];
  dialogueDates: DialogueDateSummary[];
  todayDate: string;
  selectedDialogueDate: string;
  onSelectDialogueDate: (date: string) => void;
  busyCommand: string | null;
  sendingChat: boolean;
  autoTts: boolean;
  playingMessageId?: string | null;
  onPlayMessageAudio?: (msg: ChatMessage) => void;
  onStopAudio?: () => void;
  builtinVoice: BuiltinVoiceStatus | null;
  builtinVoiceBusy: boolean;
  onToggleBuiltinVoice: (enabled: boolean) => Promise<void>;
  webSearchConfig: WebSearchConfig | null;
  webSearchBusy: boolean;
  onToggleWebSearch: (enabled: boolean) => Promise<void>;
  onToggleAutoTts: () => void;
  onClearChat: (dateStr?: string, deleteAll?: boolean) => void;
  onRequestTts?: (msgId: string, text: string, forceBrowserPlay?: boolean) => Promise<string | null>;
  onCommand: (cmd: CommandRequest) => Promise<void>;
  onSwitchBrain: (backend: BrainBackend, profile?: BrainProfile) => Promise<void>;
  onProbeBrain: () => Promise<void>;
  onOpenSettings: (tab?: SettingsSection) => void;
  onQuickRoomExplain?: (room: RoomInfo) => void;
  onSendText: (params: {
    queryText: string;
    attachRecentFrames: boolean;
    imageB64?: string;
    imagePreviewUrl?: string;
    sessionId?: string;
    enableAgentLoop?: boolean;
  }) => Promise<void>;
  onSendAudio: (params: {
    audio: Blob;
    fileName?: string;
    attachRecentFrames: boolean;
    imageB64?: string;
    imagePreviewUrl?: string;
  }) => Promise<void>;
  onNotify: (message: string, level?: 'info' | 'warn' | 'error') => void;
  sessionId?: string;
  activeAgentTask?: AgentTaskState | null;
  recentAgentTasks?: AgentTaskState[];
  agentPolicy?: AgentPolicyState | null;
  cancellingAgentTask?: boolean;
  onCancelAgentTask?: (taskId?: string) => Promise<void> | void;
  onSelectAgentTask?: (task: AgentTaskState) => void;
  onRefreshAgentTasks?: () => void;
}

type MobileDockTab = 'map' | 'vision' | 'control' | 'chat';

export function MobileFieldView({
  darkMode,
  slam,
  status,
  rooms,
  customRoutes,
  selectedRouteId,
  onSelectRouteId,
  onOpenRouteEditor,
  standbyPoint = null,
  mapCalibration = null,
  messages,
  dialogueDates,
  todayDate,
  selectedDialogueDate,
  onSelectDialogueDate,
  busyCommand,
  sendingChat,
  autoTts,
  playingMessageId,
  onPlayMessageAudio,
  onStopAudio,
  builtinVoice,
  builtinVoiceBusy,
  onToggleBuiltinVoice,
  webSearchConfig,
  webSearchBusy,
  onToggleWebSearch,
  onToggleAutoTts,
  onClearChat,
  onRequestTts,
  onCommand,
  onSwitchBrain,
  onProbeBrain,
  onOpenSettings,
  onQuickRoomExplain,
  onSendText,
  onSendAudio,
  onNotify,
  sessionId,
  activeAgentTask = null,
  recentAgentTasks = [],
  agentPolicy = null,
  cancellingAgentTask = false,
  onCancelAgentTask,
  onSelectAgentTask,
  onRefreshAgentTasks,
}: MobileFieldViewProps) {
  const [activeTab, setActiveTab] = useState<MobileDockTab>('map');
  const is18fScene = (status.map_source || 'svg_18f') !== 'slam_grid';
  const [mapViewMode, setMapViewMode] = useState<'svg_18f' | 'slam_2d'>('slam_2d');
  const [routePreview, setRoutePreview] = useState<RoutePreviewResponse | null>(null);
  const effectiveRouteId =
    customRoutes.find((r) => r.route_id === selectedRouteId)?.route_id || customRoutes[0]?.route_id || '';

  useEffect(() => {
    let cancelled = false;
    if (!effectiveRouteId) {
      setRoutePreview(null);
      return;
    }
    consoleApi
      .previewRoutePath(effectiveRouteId)
      .then((res) => {
        if (!cancelled) setRoutePreview(res);
      })
      .catch(() => {
        if (!cancelled) setRoutePreview(null);
      });
    return () => {
      cancelled = true;
    };
  }, [effectiveRouteId, customRoutes]);

  const isOfflineBrain = status.active_backend === 'offline_fallback';
  const builtinEnabled = Boolean(builtinVoice?.enabled ?? status.builtin_voice_enabled);
  const webSearchEnabled = Boolean(webSearchConfig?.enabled);
  const defaultCity = webSearchConfig?.default_city || '珠海';
  const stateBadge = getRobotStateBadge(status.state);
  const linkInfo = getBrainLinkDisplay(status.brain_link_state, status.brain_rtt_ms);
  const locationLabel = resolveCurrentLocationLabel(
    rooms,
    status.current_room_id,
    status.current_poi_id
  );

  return (
    <div className="flex flex-col gap-3 pb-24">
      {activeTab === 'map' && (
        <div className="min-h-[460px] flex flex-col gap-2">
          <div className="glass-panel rounded-2xl p-2.5 flex flex-wrap items-center gap-1.5">
            <select
              value={effectiveRouteId}
              onChange={(e) => onSelectRouteId(e.target.value)}
              className="flex-1 min-w-[108px] h-8 px-2 rounded-lg text-xs bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
            >
              {customRoutes.length === 0 ? (
                <option value="">暂无路线</option>
              ) : (
                customRoutes.map((rt) => (
                  <option key={rt.route_id} value={rt.route_id}>
                    {rt.name}（{rt.room_ids.length} 站）
                  </option>
                ))
              )}
            </select>
            <button
              type="button"
              onClick={onOpenRouteEditor}
              className="h-8 px-2.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-xs"
            >
              编排
            </button>
            <button
              type="button"
              disabled={Boolean(busyCommand)}
              onClick={() => void onCommand({ command: 'start_welcome', poi_id: effectiveRouteId })}
              className="h-8 px-3 rounded-lg btn-accent-grad text-xs font-semibold"
            >
              开始导览
            </button>
            {is18fScene && (
              <button
                type="button"
                onClick={() => setMapViewMode((m) => (m === 'svg_18f' ? 'slam_2d' : 'svg_18f'))}
                className="h-8 px-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-[11px]"
              >
                {mapViewMode === 'svg_18f' ? '切换2D栅格' : '18F布局图'}
              </button>
            )}
          </div>
          <div className="glass-panel rounded-2xl overflow-hidden h-[clamp(320px,calc(100dvh-316px),720px)]">
            {is18fScene && mapViewMode === 'svg_18f' ? (
              <FloorPlanMap18F
                compact
                hideHeader
                relocalized={slam.monitor?.relocalization?.state === 'localized'}
                rooms={rooms}
                customRoutes={customRoutes}
                selectedRouteId={effectiveRouteId}
                onSelectRouteId={onSelectRouteId}
                onOpenRouteEditor={onOpenRouteEditor}
                standbyPoint={standbyPoint}
                mapCalibration={mapCalibration ?? null}
                status={status}
                busyCommand={busyCommand}
                onCommand={onCommand}
                onQuickRoomExplain={onQuickRoomExplain}
              />
            ) : (
              <OccupancyGrid2DCanvas
                darkMode={darkMode}
                gridMeta={slam.gridMeta}
                gridBitmap={slam.gridBitmap}
                robotPose={slam.monitor?.pose ?? status.robot_pose ?? null}
                targetPose={status.target_pose ?? null}
                trajectory={slam.monitor?.trajectory || []}
                globalPath={slam.monitor?.global_path || []}
                localPath={slam.monitor?.local_path || []}
                waypoints={[]}
                pois={slam.poiTargets}
                sceneOverlay={slam.monitor?.scene_overlay ?? null}
                routePreviewPath={routePreview?.polyline || []}
                tourStops={status.tour_progress?.stops || routePreview?.stops || []}
                layers={{ ...DEFAULT_RVIZ_LAYERS, trail: true, annotations: true }}
                pickTool="pan"
              />
            )}
          </div>
          {rooms.length > 0 && (
            <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
              {rooms.map((rm) => (
                <button
                  key={rm.room_id}
                  type="button"
                  disabled={Boolean(busyCommand)}
                  onClick={() => onQuickRoomExplain?.(rm)}
                  className="h-7 px-2.5 rounded-lg bg-white/85 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-[11px] shrink-0"
                >
                  {rm.room_id} {rm.name}
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {activeTab === 'vision' && (
        <div className="space-y-3">
          <RobotCameraCard status={status} compact />

          <section className="glass-panel rounded-2xl p-3.5 space-y-2.5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-800 dark:text-slate-100">
                <Activity className="w-4 h-4 text-sky-500" />
                机载实时遥测摘要
              </div>
              <span className={`px-2 py-0.5 rounded-full text-[11px] font-semibold border ${stateBadge.className}`}>
                {stateBadge.zhLabel}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="rounded-xl bg-slate-100/80 dark:bg-slate-800/70 px-3 py-2">
                <div className="text-[11px] text-slate-500 dark:text-slate-400">当前位置</div>
                <div className="font-semibold text-slate-800 dark:text-slate-100 truncate mt-0.5">
                  {locationLabel}
                </div>
              </div>
              <div className="rounded-xl bg-slate-100/80 dark:bg-slate-800/70 px-3 py-2">
                <div className="text-[11px] text-slate-500 dark:text-slate-400">电量 / 温度</div>
                <div className="font-semibold text-slate-800 dark:text-slate-100 mt-0.5 tabular-nums">
                  {typeof status.battery_pct === 'number' ? `${status.battery_pct}%` : '--%'}
                  {' · '}
                  {typeof status.chassis_temp_c === 'number' ? `${status.chassis_temp_c.toFixed(1)}°C` : '--°C'}
                </div>
              </div>
              <div className="rounded-xl bg-slate-100/80 dark:bg-slate-800/70 px-3 py-2">
                <div className="text-[11px] text-slate-500 dark:text-slate-400">5090 大脑链路</div>
                <div className="font-semibold text-slate-800 dark:text-slate-100 mt-0.5 flex items-center gap-1.5">
                  <span className={`w-1.5 h-1.5 rounded-full ${linkInfo.dotClass}`} />
                  <span>{linkInfo.label}</span>
                </div>
              </div>
              <div className="rounded-xl bg-slate-100/80 dark:bg-slate-800/70 px-3 py-2">
                <div className="text-[11px] text-slate-500 dark:text-slate-400">大模型档位</div>
                <div className="font-semibold text-slate-800 dark:text-slate-100 truncate mt-0.5">
                  {getProfileShortName(status.active_profile)}
                </div>
              </div>
            </div>

            {status.detail_message && (
              <div className="text-xs text-slate-600 dark:text-slate-300 bg-slate-100/70 dark:bg-slate-900/50 rounded-xl px-3 py-2">
                {status.detail_message}
              </div>
            )}
          </section>
        </div>
      )}

      {activeTab === 'control' && (
        <div className="space-y-3">
          <QuickControlStrip
            status={status}
            busyCommand={busyCommand}
            onCommand={onCommand}
            onOpenPresets={() => onOpenSettings('presets')}
          />

          <section className="glass-panel rounded-2xl p-3.5 space-y-2.5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-800 dark:text-slate-100">
                <Radio className="w-4 h-4 text-emerald-500" />
                现场音频与联网开关
              </div>
              <button
                type="button"
                onClick={() => onOpenSettings('audio')}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800 text-[11px] font-medium text-slate-700 dark:text-slate-200 border border-slate-200/80 dark:border-slate-700"
              >
                <SlidersHorizontal className="w-3 h-3" />
                更多音色/标定
              </button>
            </div>

            <div className="grid grid-cols-2 gap-2">
              {(
                [
                  { mode: 'one_on_one_free' as InterruptMode, label: '1v1 自由打断' },
                  { mode: 'group_anti_false_trigger' as InterruptMode, label: '团体防误触' },
                ] as const
              ).map((item) => {
                const active = status.interrupt_mode === item.mode;
                return (
                  <button
                    key={item.mode}
                    type="button"
                    disabled={Boolean(busyCommand)}
                    onClick={() =>
                      void onCommand({ command: 'interrupt_mode', interrupt_mode: item.mode })
                    }
                    className={`py-2 px-2.5 rounded-xl text-xs font-semibold transition border ${
                      active
                        ? 'bg-emerald-600 text-white border-emerald-500'
                        : 'bg-slate-100/85 dark:bg-slate-800/75 text-slate-700 dark:text-slate-200 border-slate-200/80 dark:border-slate-700'
                    }`}
                  >
                    {item.label}
                  </button>
                );
              })}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={builtinVoiceBusy}
                onClick={() => void onToggleBuiltinVoice(!builtinEnabled)}
                className={`py-2 px-2.5 rounded-xl text-xs font-medium border flex items-center justify-center gap-1.5 transition ${
                  builtinEnabled
                    ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/35'
                    : 'bg-emerald-500/12 text-emerald-700 dark:text-emerald-300 border-emerald-500/30'
                }`}
              >
                <Bot className="w-3.5 h-3.5" />
                自带语音：{builtinEnabled ? '开启' : '独占导览'}
              </button>

              <button
                type="button"
                disabled={webSearchBusy}
                onClick={() => void onToggleWebSearch(!webSearchEnabled)}
                className={`py-2 px-2.5 rounded-xl text-xs font-medium border flex items-center justify-center gap-1.5 transition ${
                  webSearchEnabled
                    ? 'bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/35'
                    : 'bg-slate-100/85 dark:bg-slate-800/75 text-slate-700 dark:text-slate-300 border-slate-200/80 dark:border-slate-700'
                }`}
              >
                <Globe className="w-3.5 h-3.5" />
                联网({defaultCity})：{webSearchEnabled ? '开' : '关'}
              </button>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => void onProbeBrain()}
                className="py-2 px-2.5 rounded-xl text-xs font-medium bg-slate-100/85 dark:bg-slate-800/75 text-slate-700 dark:text-slate-200 border border-slate-200/80 dark:border-slate-700 flex items-center justify-center gap-1.5"
              >
                <Wifi className="w-3.5 h-3.5 text-sky-500" />
                探测 5090 链路
              </button>

              <button
                type="button"
                onClick={() =>
                  void onSwitchBrain(
                    isOfflineBrain ? 'local_omni' : 'offline_fallback',
                    isOfflineBrain ? 'modular_bonsai_27b_nothink' : undefined
                  )
                }
                className={`py-2 px-2.5 rounded-xl text-xs font-medium border flex items-center justify-center gap-1.5 ${
                  isOfflineBrain
                    ? 'bg-emerald-600 text-white border-emerald-500'
                    : 'bg-slate-100/85 dark:bg-slate-800/75 text-slate-700 dark:text-slate-200 border-slate-200/80 dark:border-slate-700'
                }`}
              >
                {isOfflineBrain ? (
                  <>
                    <Sparkles className="w-3.5 h-3.5" />
                    恢复 5090 大脑
                  </>
                ) : (
                  <>
                    <CloudOff className="w-3.5 h-3.5 text-amber-500" />
                    切离线保底
                  </>
                )}
              </button>
            </div>
          </section>
        </div>
      )}

      {activeTab === 'chat' && (
        <div className="h-[calc(100vh-146px)] min-h-[430px]">
          <MultimodalChatPanel
            status={status}
            messages={messages}
            sending={sendingChat}
            autoTts={autoTts}
            playingMessageId={playingMessageId}
            onPlayMessageAudio={onPlayMessageAudio}
            onStopAudio={onStopAudio}
            onToggleAutoTts={onToggleAutoTts}
            onClearChat={onClearChat}
            dialogueDates={dialogueDates}
            todayDate={todayDate}
            selectedDialogueDate={selectedDialogueDate}
            onSelectDialogueDate={onSelectDialogueDate}
            onRequestTts={onRequestTts}
            onSwitchBrain={onSwitchBrain}
            onSendText={onSendText}
            onSendAudio={onSendAudio}
            onNotify={onNotify}
            sessionId={sessionId}
            activeAgentTask={activeAgentTask}
            recentAgentTasks={recentAgentTasks}
            agentPolicy={agentPolicy}
            cancellingAgentTask={cancellingAgentTask}
            onCancelAgentTask={onCancelAgentTask}
            onSelectAgentTask={onSelectAgentTask}
            onRefreshAgentTasks={onRefreshAgentTasks}
          />
        </div>
      )}

      {/* Fixed Bottom 4-Tab Dock */}
      <nav
        aria-label="移动端主控导航"
        className="fixed bottom-0 inset-x-0 z-40 glass-header border-t border-slate-200/80 dark:border-slate-800/90 px-2 pt-1.5 pb-[calc(env(safe-area-inset-bottom)+6px)]"
      >
        <div className="max-w-md mx-auto grid grid-cols-4 gap-1.5">
          {(
            [
              { id: 'map' as MobileDockTab, label: '地图', icon: MapIcon },
              { id: 'vision' as MobileDockTab, label: '画面', icon: Camera },
              { id: 'control' as MobileDockTab, label: '控制', icon: Compass },
              { id: 'chat' as MobileDockTab, label: '对话', icon: MessageSquareText },
            ] as const
          ).map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`relative py-2 rounded-xl flex flex-col items-center justify-center gap-0.5 text-[11px] font-semibold transition ${
                  active
                    ? 'bg-sky-600 text-white shadow-sm'
                    : 'text-slate-600 dark:text-slate-300 hover:bg-slate-100/80 dark:hover:bg-slate-800/80'
                }`}
              >
                <Icon className="w-4 h-4" />
                <span>{item.label}</span>
                {item.id === 'chat' && messages.length > 0 && (
                  <span
                    className={`absolute top-1 right-2.5 min-w-[16px] h-4 px-1 rounded-full text-[9px] leading-4 text-center font-bold ${
                      active
                        ? 'bg-white text-sky-700'
                        : 'bg-sky-500 text-white'
                    }`}
                  >
                    {messages.length > 99 ? '99+' : messages.length}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      </nav>
    </div>
  );
}
