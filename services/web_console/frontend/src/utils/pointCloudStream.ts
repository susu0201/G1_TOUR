/**
 * PointBuffer, binary frame decoder, and ScenePalette ported from
 * Leonhart999/slam-autonav-console (MIT License) for React 19 + Three.js.
 */

export type RGB = [number, number, number];

export interface ScenePalette {
  ramp: [RGB, RGB, RGB, RGB];
  gridMajor: number;
  gridMinor: number;
  estLine: number;
  scanPoint: number;
  robotAccent: string;
  robotRing: number;
  floorTint: number;
  mapShade: string | null;
  canvasBg: string;
  canvasEdge: string;
}

// OpenLoong-verified Turbo 4-stop rainbow elevation ramp (floor blue -> cyan -> yellow -> wall red)
const TURBO_ELEVATION_RAMP: [RGB, RGB, RGB, RGB] = [
  [0.18, 0.45, 0.95],
  [0.12, 0.85, 0.72],
  [0.98, 0.78, 0.18],
  [0.96, 0.28, 0.28],
];

export const LIGHT_SCENE: ScenePalette = {
  ramp: TURBO_ELEVATION_RAMP,
  gridMajor: 0x334155,
  gridMinor: 0x1e293b,
  estLine: 0x60a5fa,
  scanPoint: 0xeaf8ff,
  robotAccent: '#22d3ee',
  robotRing: 0x22d3ee,
  floorTint: 0xcbd5e1,
  mapShade: null,
  canvasBg: '#070c16',
  canvasEdge: 'rgba(148,163,184,0.28)',
};

export const DARK_SCENE: ScenePalette = {
  ramp: TURBO_ELEVATION_RAMP,
  gridMajor: 0x3b4a68,
  gridMinor: 0x202b42,
  estLine: 0x60a5fa,
  scanPoint: 0xeaf8ff,
  robotAccent: '#22d3ee',
  robotRing: 0x22d3ee,
  floorTint: 0xb4bfd0,
  mapShade: 'rgba(8, 13, 24, 0.3)',
  canvasBg: '#070c16',
  canvasEdge: 'rgba(148,163,184,0.28)',
};

export interface CloudFrameHeader {
  type: 'scan' | 'map';
  epoch: number;
  offset?: number;
  count: number;
  total?: number;
  reset?: boolean;
  voxel?: number;
  pose?: { x: number; y: number; z?: number; yaw: number };
  extent?: [number, number, number, number, number, number] | null;
  synthetic?: boolean;
}

export interface DecodedCloudFrame {
  head: CloudFrameHeader;
  points: Float32Array;
}

const textDecoder = new TextDecoder('utf-8');

/** Decode `[4B LE uint32 headLen][4B-aligned JSON][Float32Array xyz...]`. */
export function decodeCloudBinaryFrame(buf: ArrayBuffer): DecodedCloudFrame {
  if (buf.byteLength < 8) {
    throw new Error('Empty pointcloud binary frame');
  }
  const headLen = new DataView(buf).getUint32(0, true);
  if (4 + headLen > buf.byteLength) {
    throw new Error(`Invalid pointcloud frame header length: ${headLen}`);
  }
  const headJson = textDecoder.decode(new Uint8Array(buf, 4, headLen));
  const head = JSON.parse(headJson) as CloudFrameHeader;
  const count = Math.max(0, Number(head.count || 0));
  const floatLen = Math.min(count * 3, Math.floor((buf.byteLength - 4 - headLen) / 4));
  const points = new Float32Array(buf, 4 + headLen, floatLen);
  return { head, points };
}

/** Growable (N * 3) Float32 buffer outside React state for zero-copy Three.js uploads. */
export class PointBuffer {
  data = new Float32Array(3 * 4096);
  count = 0;
  version = 0;
  resets = 0;
  private listeners = new Set<() => void>();

  subscribe(cb: () => void): () => void {
    this.listeners.add(cb);
    return () => {
      this.listeners.delete(cb);
    };
  }

  private notify(): void {
    for (const cb of this.listeners) {
      cb();
    }
  }

  append(pts: Float32Array): void {
    if (pts.length < 3) return;
    const need = this.count * 3 + pts.length;
    if (need > this.data.length) {
      const grown = new Float32Array(Math.max(need, this.data.length * 2));
      grown.set(this.data.subarray(0, this.count * 3));
      this.data = grown;
    }
    this.data.set(pts, this.count * 3);
    this.count += Math.floor(pts.length / 3);
    this.version++;
    this.notify();
  }

  replace(pts: Float32Array): void {
    this.count = 0;
    this.resets++;
    this.version++;
    if (pts.length >= 3) {
      this.append(pts);
    } else {
      this.notify();
    }
  }

  clear(): void {
    this.count = 0;
    this.resets++;
    this.version++;
    this.notify();
  }
}
