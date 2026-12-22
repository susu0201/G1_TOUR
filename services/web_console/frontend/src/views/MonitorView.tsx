/**
 * System Monitor View (系统监控) ported directly from Leonhart999/slam-autonav-console
 * (MonitorView.vue, MIT License):
 * 4 KPI tiles + Topic Hz progress-bar table + TF transform table + ROS 2 nodes + sensor specs.
 */

import { Activity, Cpu, HardDrive, Radio, RefreshCw } from 'lucide-react';
import type { RobotStatus, SlamMonitorSnapshot } from '../types/console';

interface MonitorViewProps {
  status: RobotStatus;
  monitor: SlamMonitorSnapshot | null;
  onRefresh: () => void;
}

export function MonitorView({ status, monitor, onRefresh }: MonitorViewProps) {
  const topics = monitor?.topics || [];
  const tfEdges = monitor?.tf_edges || [];
  const nodes = monitor?.ros_nodes || [];
  const healthyTopics = topics.filter((t) => t.healthy).length;
  const presentTf = tfEdges.filter((e) => e.present).length;
  const freeGb = monitor?.bag?.free_gb;

  return (
    <div className="h-full min-h-0 overflow-y-auto console-scroll space-y-3 pr-0.5">
      {/* 4 KPI Tiles (matching MonitorView.vue) */}
      <div className="grid grid-cols-2 xl:grid-cols-4 gap-3">
        <div className="glass-panel rounded-2xl p-4 flex items-center justify-between">
          <div>
            <div className="text-xs text-slate-500 dark:text-slate-400">ROS 2 监控话题</div>
            <div className="font-mono text-2xl font-bold text-slate-900 dark:text-slate-100 mt-1">
              {healthyTopics}
              <span className="text-sm font-normal text-slate-400"> / {topics.length}</span>
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">实时频率正常数</div>
          </div>
          <Radio className="w-8 h-8 text-cyan-500/75" />
        </div>

        <div className="glass-panel rounded-2xl p-4 flex items-center justify-between">
          <div>
            <div className="text-xs text-slate-500 dark:text-slate-400">TF 坐标变换链</div>
            <div className="font-mono text-2xl font-bold text-slate-900 dark:text-slate-100 mt-1">
              {presentTf}
              <span className="text-sm font-normal text-slate-400"> / {tfEdges.length}</span>
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">map → odom → base_link</div>
          </div>
          <Activity className="w-8 h-8 text-emerald-500/75" />
        </div>

        <div className="glass-panel rounded-2xl p-4 flex items-center justify-between">
          <div>
            <div className="text-xs text-slate-500 dark:text-slate-400">在线 ROS 2 节点</div>
            <div className="font-mono text-2xl font-bold text-slate-900 dark:text-slate-100 mt-1">
              {nodes.length}
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">
              模式：{status.bridge_mode === 'ros2' ? '真机 ROS 2' : '本地仿真'}
              {' · '}
              {status.audio_frontend_source === 'vqe_primary' ||
              (!status.audio_frontend_source && status.local_vqe_active)
                ? '官方 SSPE 降噪'
                : status.audio_frontend_source === 'capture_vad'
                  ? '原始单麦回退'
                  : '音频待机'}
            </div>
          </div>
          <Cpu className="w-8 h-8 text-indigo-500/75" />
        </div>

        <div className="glass-panel rounded-2xl p-4 flex items-center justify-between">
          <div>
            <div className="text-xs text-slate-500 dark:text-slate-400">录包存储可用空间</div>
            <div className="font-mono text-2xl font-bold text-slate-900 dark:text-slate-100 mt-1">
              {typeof freeGb === 'number' ? `${freeGb.toFixed(1)} GB` : '--'}
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">
              点云体素：{monitor ? monitor.map_point_count.toLocaleString() : '0'}
            </div>
          </div>
          <HardDrive className="w-8 h-8 text-amber-500/75" />
        </div>
      </div>

      {/* Topic Rate Monitoring Table */}
      <div className="glass-panel rounded-2xl overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-200/70 dark:border-slate-700/70 flex items-center justify-between">
          <h2 className="text-xs font-bold text-slate-900 dark:text-slate-100">
            关键传感器与控制话题频率 (Topic Hz)
          </h2>
          <button
            type="button"
            onClick={onRefresh}
            className="h-7 px-2.5 rounded-lg bg-white/80 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-[11px] inline-flex items-center gap-1 hover:border-cyan-400 cursor-pointer"
          >
            <RefreshCw className="w-3 h-3" />
            刷新
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-[10.5px] uppercase tracking-wider text-slate-500 dark:text-slate-400 border-b border-slate-200/70 dark:border-slate-700/70">
              <tr>
                <th className="px-4 py-2.5">标识</th>
                <th className="px-4 py-2.5">ROS 2 话题名</th>
                <th className="px-4 py-2.5">发布者</th>
                <th className="px-4 py-2.5 w-44">实测 / 期望频率</th>
                <th className="px-4 py-2.5">状态</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/60 dark:divide-slate-800/70">
              {topics.map((tp) => {
                const ratio = Math.min(100, Math.round((tp.hz / Math.max(0.1, tp.expected_hz)) * 100));
                return (
                  <tr key={tp.key} className="hover:bg-cyan-500/5">
                    <td className="px-4 py-2 font-mono font-semibold text-slate-800 dark:text-slate-200">
                      {tp.key}
                    </td>
                    <td className="px-4 py-2 font-mono text-[11px] text-slate-600 dark:text-slate-300">
                      {tp.name}
                    </td>
                    <td className="px-4 py-2 font-mono">{tp.publishers}</td>
                    <td className="px-4 py-2">
                      <div className="flex items-center gap-2">
                        <div className="flex-1 h-2 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              tp.healthy ? 'bg-gradient-to-r from-cyan-500 to-blue-600' : 'bg-slate-400'
                            }`}
                            style={{ width: `${ratio}%` }}
                          />
                        </div>
                        <span className="font-mono text-[11px] w-20 text-right">
                          {tp.hz.toFixed(1)}/{tp.expected_hz}Hz
                        </span>
                      </div>
                    </td>
                    <td className="px-4 py-2">
                      <span
                        className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10.5px] font-medium ${
                          tp.healthy
                            ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                            : tp.publishers > 0
                              ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300'
                              : 'bg-slate-500/12 text-slate-500'
                        }`}
                      >
                        <span
                          className={`w-1.5 h-1.5 rounded-full ${
                            tp.healthy ? 'bg-emerald-500' : tp.publishers > 0 ? 'bg-amber-500' : 'bg-slate-400'
                          }`}
                        />
                        {tp.healthy ? '正常' : tp.publishers > 0 ? '低频/等待' : '无发布者'}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* TF + ROS Nodes side by side */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
        <div className="glass-panel rounded-2xl overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-200/70 dark:border-slate-700/70 text-xs font-bold text-slate-900 dark:text-slate-100">
            TF 坐标变换监控
          </div>
          <table className="w-full text-left text-xs">
            <thead className="text-[10.5px] uppercase text-slate-500 border-b border-slate-200/70 dark:border-slate-700/70">
              <tr>
                <th className="px-4 py-2">父坐标系 → 子坐标系</th>
                <th className="px-4 py-2">类型 / 频率</th>
                <th className="px-4 py-2">状态</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/60 dark:divide-slate-800/70">
              {tfEdges.map((e) => (
                <tr key={`${e.parent}-${e.child}`}>
                  <td className="px-4 py-2 font-mono text-[11.5px]">
                    {e.parent} → {e.child}
                  </td>
                  <td className="px-4 py-2 font-mono text-[11px] text-slate-500">
                    {e.static ? 'static' : `${e.hz.toFixed(1)} Hz`}
                  </td>
                  <td className="px-4 py-2">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10.5px] font-medium ${
                        e.present
                          ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                          : 'bg-red-500/15 text-red-700 dark:text-red-300'
                      }`}
                    >
                      {e.present ? (e.simulated ? '仿真在线' : '在线') : '缺失'}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="glass-panel rounded-2xl p-4 space-y-2.5">
          <div className="text-xs font-bold text-slate-900 dark:text-slate-100">
            雷达与代价图诊断 / 在线 ROS 2 节点
          </div>
          {monitor?.lidar_specs && (
            <div className="p-2.5 rounded-xl bg-slate-900/5 dark:bg-slate-800/70 text-[11px] text-slate-600 dark:text-slate-300 space-y-1">
              <div className="font-semibold text-slate-800 dark:text-slate-100">
                {monitor.lidar_specs.model}（{monitor.lidar_specs.fov_h_deg}° × {monitor.lidar_specs.fov_v_deg}°，有效 {monitor.lidar_specs.range_min_m}~{monitor.lidar_specs.range_max_m}m）
              </div>
              <div>{monitor.lidar_specs.note}</div>
              <div className="font-mono text-[10.5px] text-cyan-700 dark:text-cyan-300">
                全局代价图：{monitor.costmaps?.global?.source || '未就绪'} · 局部代价图：{monitor.costmaps?.local?.source || '未就绪'}
              </div>
            </div>
          )}
          <div className="flex flex-wrap gap-1.5 max-h-36 overflow-y-auto console-scroll">
            {nodes.length === 0 ? (
              <span className="text-xs text-slate-400">当前为本地 standalone 模式（无外部 ROS 2 节点列表）</span>
            ) : (
              nodes.map((n) => (
                <span
                  key={n}
                  className="px-2 py-0.5 rounded-md bg-white/75 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 font-mono text-[10.5px] text-slate-700 dark:text-slate-300"
                >
                  {n}
                </span>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
