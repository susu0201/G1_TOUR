/**
 * Gapless Web Audio API streaming WAV chunk queue player.
 * Supports low-latency sequential playback as NDJSON WAV base64 chunks arrive,
 * plus clean interruption and autoplay-block notification.
 */

export interface StreamingPlayerCallbacks {
  onPlayingChange?: (playingId: string | null) => void;
  onAutoplayBlocked?: () => void;
}

export class StreamingWavPlayer {
  private ctx: AudioContext | null = null;
  private activeId: string | null = null;
  private epoch = 0;
  private nextStartTime = 0;
  private sources = new Set<AudioBufferSourceNode>();
  private decodeChain: Promise<void> = Promise.resolve();
  private streamCompleted = false;
  private blockedNotifiedEpoch = -1;
  private callbacks: StreamingPlayerCallbacks;

  constructor(callbacks: StreamingPlayerCallbacks = {}) {
    this.callbacks = callbacks;
  }

  private ensureContext(): AudioContext | null {
    if (typeof window === 'undefined') return null;
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return null;
    if (!this.ctx || this.ctx.state === 'closed') {
      this.ctx = new AudioCtx();
    }
    return this.ctx;
  }

  private setPlayingId(id: string | null): void {
    this.activeId = id;
    this.callbacks.onPlayingChange?.(id);
  }

  public getPlayingId(): string | null {
    return this.activeId;
  }

  public startSession(id: string): void {
    this.stop();
    this.epoch += 1;
    this.streamCompleted = false;
    this.nextStartTime = 0;
    this.decodeChain = Promise.resolve();
    this.setPlayingId(id);
    const ctx = this.ensureContext();
    if (ctx && ctx.state === 'suspended') {
      void ctx.resume().catch(() => {
        // Ignore; checked again on chunk schedule
      });
    }
  }

  public renameSession(oldId: string, newId: string): void {
    if (this.activeId === oldId && oldId !== newId) {
      this.setPlayingId(newId);
    }
  }

  public enqueueWavB64(sessionId: string, wavB64: string): void {
    if (!wavB64) return;
    const captureEpoch = this.epoch;
    this.decodeChain = this.decodeChain.then(async () => {
      if (captureEpoch !== this.epoch) return;
      const ctx = this.ensureContext();
      if (!ctx) return;
      if (ctx.state === 'suspended') {
        try {
          await ctx.resume();
        } catch {
          // Handled below if still suspended
        }
      }
      if (ctx.state === 'suspended') {
        if (this.blockedNotifiedEpoch !== captureEpoch) {
          this.blockedNotifiedEpoch = captureEpoch;
          this.callbacks.onAutoplayBlocked?.();
        }
        this.stop();
        return;
      }

      try {
        const binStr = window.atob(wavB64);
        const bytes = new Uint8Array(binStr.length);
        for (let i = 0; i < binStr.length; i += 1) {
          bytes[i] = binStr.charCodeAt(i);
        }
        const decoded = await ctx.decodeAudioData(bytes.buffer.slice(0));
        if (captureEpoch !== this.epoch) return;

        const src = ctx.createBufferSource();
        src.buffer = decoded;
        src.connect(ctx.destination);

        const now = ctx.currentTime;
        const startAt = Math.max(now + 0.015, this.nextStartTime);
        this.nextStartTime = startAt + decoded.duration;
        this.sources.add(src);

        src.onended = () => {
          this.sources.delete(src);
          if (
            captureEpoch === this.epoch &&
            this.streamCompleted &&
            this.sources.size === 0
          ) {
            this.setPlayingId(null);
          }
        };

        // Ensure UI reflects active sessionId even if renamed during decode
        if (this.activeId === null && captureEpoch === this.epoch) {
          this.setPlayingId(sessionId);
        }
        src.start(startAt);
      } catch {
        // Skip malformed chunk without crashing subsequent chunks
      }
    });
  }

  public markStreamComplete(): void {
    const captureEpoch = this.epoch;
    this.decodeChain = this.decodeChain.then(() => {
      if (captureEpoch !== this.epoch) return;
      this.streamCompleted = true;
      if (this.sources.size === 0) {
        this.setPlayingId(null);
      }
    });
  }

  public playAllChunks(sessionId: string, chunks: string[]): void {
    const valid = chunks.filter((c) => Boolean(c));
    if (valid.length === 0) return;
    this.startSession(sessionId);
    for (const chunk of valid) {
      this.enqueueWavB64(sessionId, chunk);
    }
    this.markStreamComplete();
  }

  public stop(): void {
    this.epoch += 1;
    this.streamCompleted = true;
    this.nextStartTime = 0;
    for (const src of this.sources) {
      try {
        src.onended = null;
        src.stop();
      } catch {
        // Already stopped
      }
    }
    this.sources.clear();
    if (this.activeId !== null) {
      this.setPlayingId(null);
    }
  }

  public destroy(): void {
    this.stop();
    if (this.ctx && this.ctx.state !== 'closed') {
      void this.ctx.close().catch(() => {});
    }
    this.ctx = null;
  }
}
