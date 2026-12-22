/**
 * Guarded Virtual Joystick + WASD/QE Teleop Pad ported from Leonhart999/slam-autonav-console
 * (TeleopPad.vue, MIT License) with 400ms deadman watchdog & bipedal low-speed clamps.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { Gamepad2, Lock, OctagonX, ShieldAlert, Unlock } from 'lucide-react';
import type { RobotStatus } from '../types/console';
import { consoleApi } from '../services/api';

interface TeleopPadProps {
  status: RobotStatus;
  onUnlockLocomotion?: () => void;
  onLockLocomotion?: () => void;
  onEmergencyStop?: () => void;
  onStatusUpdate?: (st: RobotStatus) => void;
  onNotify?: (msg: string, level?: 'info' | 'warn' | 'error') => void;
}

const PAD_SIZE = 136;
const KNOB_SIZE = 46;
const MAX_VX_FWD = 0.35;
const MAX_VX_BACK = 0.2;
const MAX_WZ = 0.3;

export function TeleopPad({
  status,
  onUnlockLocomotion,
  onLockLocomotion,
  onEmergencyStop,
  onStatusUpdate,
  onNotify,
}: TeleopPadProps) {
  const padRef = useRef<HTMLDivElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [stick, setStick] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [keysDown, setKeysDown] = useState<Set<string>>(new Set());
  const [watchdogOk, setWatchdogOk] = useState(true);
  const lastNonZeroRef = useRef(false);

  const isEstop = status.state === 'ESTOP';
  const postureReady = status.motion_posture_ready !== false;
  const blockReason = status.motion_block_reason || '';
  const unlocked = Boolean(status.enable_locomotion) && postureReady && !isEstop;

  const stopImmediately = useCallback(async () => {
    setStick({ x: 0, y: 0 });
    setDragging(false);
    lastNonZeroRef.current = false;
    try {
      const res = await consoleApi.stopTeleop();
      if (res.status) onStatusUpdate?.(res.status);
      setWatchdogOk(true);
    } catch {
      setWatchdogOk(false);
    }
  }, [onStatusUpdate]);

  // Combine virtual stick + WASD/QE keyboard
  const computeCmd = useCallback((): { vx: number; vy: number; wz: number } => {
    if (!unlocked) return { vx: 0, vy: 0, wz: 0 };
    let kx = 0;
    let ky = 0;
    let kw = 0;
    if (keysDown.has('w') || keysDown.has('arrowup')) kx += 1;
    if (keysDown.has('s') || keysDown.has('arrowdown')) kx -= 1;
    if (keysDown.has('a') || keysDown.has('arrowleft')) kw += 1;
    if (keysDown.has('d') || keysDown.has('arrowright')) kw -= 1;
    if (keysDown.has('q')) ky += 1;
    if (keysDown.has('e')) ky -= 1;

    const rawFwd = Math.abs(stick.y) > 0.05 ? stick.y : kx;
    const rawTurn = Math.abs(stick.x) > 0.05 ? -stick.x : kw;
    const vx = rawFwd >= 0 ? rawFwd * MAX_VX_FWD : rawFwd * MAX_VX_BACK;
    const vy = Math.max(-0.15, Math.min(0.15, ky * 0.12));
    const wz = Math.max(-MAX_WZ, Math.min(MAX_WZ, rawTurn * MAX_WZ));
    return {
      vx: Math.round(vx * 1000) / 1000,
      vy: Math.round(vy * 1000) / 1000,
      wz: Math.round(wz * 1000) / 1000,
    };
  }, [keysDown, stick, unlocked]);

  // 100ms teleop heartbeat while active; immediate stop when released
  useEffect(() => {
    const cmd = computeCmd();
    const active = Math.abs(cmd.vx) > 0.01 || Math.abs(cmd.vy) > 0.01 || Math.abs(cmd.wz) > 0.01;
    if (!active) {
      if (lastNonZeroRef.current) {
        lastNonZeroRef.current = false;
        void consoleApi.stopTeleop().then((r) => {
          if (r.status) onStatusUpdate?.(r.status);
          setWatchdogOk(true);
        }).catch(() => setWatchdogOk(false));
      }
      return;
    }

    lastNonZeroRef.current = true;
    let cancelled = false;
    const send = () => {
      if (cancelled) return;
      void consoleApi
        .sendTeleopVel({ vx: cmd.vx, vy: cmd.vy, wz: cmd.wz, timeout_s: 0.4 })
        .then((r) => {
          if (cancelled) return;
          if (r.status) onStatusUpdate?.(r.status);
          setWatchdogOk(r.result?.success !== false);
          if (r.result?.success === false && r.result?.message) {
            onNotify?.(r.result.message, 'warn');
          }
        })
        .catch(() => {
          if (!cancelled) setWatchdogOk(false);
        });
    };
    send();
    const timer = window.setInterval(send, 100);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [computeCmd, onNotify, onStatusUpdate]);

  // Keyboard WASD/QE + Space emergency halt + blur watchdog safety
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      const k = e.key.toLowerCase();
      if (k === ' ') {
        if (unlocked || lastNonZeroRef.current) {
          e.preventDefault();
          setKeysDown(new Set());
          void stopImmediately();
        }
        return;
      }
      if (!unlocked) return;
      if (['w', 'a', 's', 'd', 'q', 'e', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'].includes(k)) {
        e.preventDefault();
        setKeysDown((prev) => {
          if (prev.has(k)) return prev;
          const next = new Set(prev);
          next.add(k);
          return next;
        });
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      const k = e.key.toLowerCase();
      setKeysDown((prev) => {
        if (!prev.has(k)) return prev;
        const next = new Set(prev);
        next.delete(k);
        return next;
      });
    };
    const onBlur = () => {
      setKeysDown(new Set());
      if (lastNonZeroRef.current) void stopImmediately();
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
      if (lastNonZeroRef.current) {
        void consoleApi.stopTeleop().catch(() => {});
      }
    };
  }, [stopImmediately, unlocked]);

  const updateStickFromPointer = (clientX: number, clientY: number) => {
    const el = padRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const reach = (PAD_SIZE - KNOB_SIZE) / 2;
    let dx = (clientX - (r.left + r.width / 2)) / reach;
    let dy = -(clientY - (r.top + r.height / 2)) / reach;
    const len = Math.hypot(dx, dy);
    if (len > 1) {
      dx /= len;
      dy /= len;
    }
    setStick({ x: dx, y: dy });
  };

  const liveCmd = computeCmd();
  const reachPx = (PAD_SIZE - KNOB_SIZE) / 2;

  return (
    <section className="glass-panel rounded-2xl p-3 space-y-2.5 shrink-0">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <Gamepad2 className="w-3.5 h-3.5 text-cyan-600 dark:text-cyan-400" />
          <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
            受限安全遥控（WASD / 摇杆）
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <span
            className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-mono ${
              watchdogOk
                ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                : 'bg-rose-500/15 text-rose-600 dark:text-rose-300'
            }`}
            title="400ms 断连自动归零看门狗"
          >
            400ms WD
          </span>
          {unlocked ? (
            <button
              type="button"
              onClick={onLockLocomotion}
              className="px-2 py-0.5 rounded-lg text-[10.5px] font-medium bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/30 inline-flex items-center gap-1 cursor-pointer"
            >
              <Lock className="w-3 h-3" />
              锁定
            </button>
          ) : (
            <button
              type="button"
              disabled={isEstop || !postureReady}
              title={!postureReady ? blockReason || '需处于站立模式才可解锁遥控' : '解锁受限遥操作'}
              onClick={onUnlockLocomotion}
              className="px-2 py-0.5 rounded-lg text-[10.5px] font-medium bg-cyan-600 text-white hover:bg-cyan-700 disabled:opacity-45 inline-flex items-center gap-1 cursor-pointer"
            >
              <Unlock className="w-3 h-3" />
              {postureReady ? '解锁底盘' : `${status.mc_action || '非站立'}`}
            </button>
          )}
        </div>
      </div>

      {!postureReady && (
        <div className="rounded-xl bg-rose-500/12 border border-rose-500/35 px-2.5 py-1.5 text-[10.5px] text-rose-700 dark:text-rose-300">
          姿态门控：{blockReason || `当前 ${status.mc_action || '未知'} 非站立状态，已禁止底盘运动，请先切换为站立模式。`}
        </div>
      )}

      {!unlocked ? (
        <div className="rounded-xl bg-slate-100/80 dark:bg-slate-900/70 border border-slate-200/80 dark:border-slate-800 px-2.5 py-2 text-[11px] text-slate-600 dark:text-slate-400 flex items-start gap-2">
          <ShieldAlert className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
          <span>
            {isEstop
              ? '急停激活中，无法遥控。'
              : '底盘已锁定。提示：X2 为双足人形，长距走图请用实体遥控器/官方 App；解锁后仅作微调或 4090 仿真验证（限速 0.35m/s + 0.45m 避障急刹）。'}
          </span>
        </div>
      ) : (
        <div className="flex items-center gap-3">
          <div
            ref={padRef}
            className={`relative rounded-full select-none touch-none shrink-0 border transition-shadow ${
              dragging
                ? 'cursor-grabbing border-cyan-500 shadow-[0_0_0_4px_rgba(6,182,212,0.16)]'
                : 'cursor-grab border-cyan-500/30'
            } bg-slate-100 dark:bg-slate-900/90`}
            style={{ width: PAD_SIZE, height: PAD_SIZE }}
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setDragging(true);
              updateStickFromPointer(e.clientX, e.clientY);
            }}
            onPointerMove={(e) => {
              if (dragging) updateStickFromPointer(e.clientX, e.clientY);
            }}
            onPointerUp={() => {
              setDragging(false);
              setStick({ x: 0, y: 0 });
            }}
            onPointerCancel={() => {
              setDragging(false);
              setStick({ x: 0, y: 0 });
            }}
          >
            <div className="pointer-events-none absolute inset-[16%] rounded-full border border-dashed border-cyan-500/25" />
            <div className="pointer-events-none absolute left-[12%] right-[12%] top-1/2 h-px bg-cyan-500/20" />
            <div className="pointer-events-none absolute top-[12%] bottom-[12%] left-1/2 w-px bg-cyan-500/20" />
            <div
              className="pointer-events-none absolute rounded-full bg-gradient-to-br from-cyan-400 to-blue-600 shadow-md"
              style={{
                width: KNOB_SIZE,
                height: KNOB_SIZE,
                top: (PAD_SIZE - KNOB_SIZE) / 2,
                left: (PAD_SIZE - KNOB_SIZE) / 2,
                transform: `translate(${stick.x * reachPx}px, ${-stick.y * reachPx}px)`,
              }}
            />
          </div>

          <div className="flex-1 min-w-0 space-y-1.5 text-[11px]">
            <div className="font-mono text-slate-700 dark:text-slate-200 tabular-nums space-y-0.5">
              <div>前进 vx: {liveCmd.vx >= 0 ? '+' : ''}{liveCmd.vx.toFixed(2)} m/s</div>
              <div>横移 vy: {liveCmd.vy >= 0 ? '+' : ''}{liveCmd.vy.toFixed(2)} m/s</div>
              <div>转向 wz: {liveCmd.wz >= 0 ? '+' : ''}{liveCmd.wz.toFixed(2)} rad/s</div>
            </div>
            <p className="text-[10px] text-slate-500 dark:text-slate-400">
              键盘: W/S 前后 · A/D 转向 · Q/E 侧移 · 空格停车
            </p>
            <div className="flex gap-1.5">
              <button
                type="button"
                onClick={() => void stopImmediately()}
                className="flex-1 py-1 rounded-lg bg-slate-200 hover:bg-slate-300 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-800 dark:text-slate-100 font-medium cursor-pointer"
              >
                松手/停
              </button>
              {onEmergencyStop && (
                <button
                  type="button"
                  onClick={onEmergencyStop}
                  className="px-2 py-1 rounded-lg bg-red-600 hover:bg-red-700 text-white font-semibold inline-flex items-center gap-1 cursor-pointer"
                >
                  <OctagonX className="w-3 h-3" />
                  急停
                </button>
              )}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
