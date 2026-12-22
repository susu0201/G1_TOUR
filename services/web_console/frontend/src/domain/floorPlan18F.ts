import type { RobotPose, WorldToMapCalibration } from '../types/console';

export interface FloorDoorway {
  x: number;
  y: number;
  orient: 'h' | 'v';
  double?: boolean;
}

export interface FloorRoomGeometry {
  roomId: string;
  x: number;
  y: number;
  w: number;
  h: number;
  labelX: number;
  labelY: number;
  doors: ReadonlyArray<FloorDoorway>;
  /** Anchor on the annular corridor centerline outside the room door */
  corridorAnchor: { x: number; y: number; yawDeg: number };
  wing: 'north' | 'east' | 'south' | 'west';
}

export const FLOOR_18F_VIEWBOX = { width: 820, height: 920 };

export const DEFAULT_WORLD_TO_MAP: WorldToMapCalibration = {
  calibrated: false,
  origin_x: 0.0,
  origin_y: 0.0,
  scale_x: 18.0,
  scale_y: -18.0,
  rotation_deg: 0.0,
  svg_origin_x: 562.0,
  svg_origin_y: 380.0,
  view_width: 820,
  view_height: 920,
};

export const FLOOR_18F_COLUMNS: ReadonlyArray<{ x: number; y: number }> = [
  // North structural row (5)
  { x: 66, y: 54 },
  { x: 232, y: 54 },
  { x: 410, y: 54 },
  { x: 584, y: 54 },
  { x: 754, y: 54 },
  // West structural bay (3)
  { x: 62, y: 294 },
  { x: 62, y: 466 },
  { x: 62, y: 650 },
  // East structural bay (3)
  { x: 758, y: 294 },
  { x: 758, y: 466 },
  { x: 758, y: 650 },
  // South structural row (5)
  { x: 62, y: 868 },
  { x: 236, y: 868 },
  { x: 410, y: 868 },
  { x: 584, y: 868 },
  { x: 754, y: 868 },
];

/**
 * Exact architectural layout of 18F (annular corridor around central elevator/stair/restroom core):
 * - North: 1813 (left), 1814 (right)
 * - West:  1812 (upper), 1811 (lower)
 * - East:  1801 (upper), 1802 (lower)
 * - South: 1810 .. 1803 (left to right)
 */
export const FLOOR_18F_ROOMS: Record<string, FloorRoomGeometry> = {
  '1813': {
    roomId: '1813',
    x: 46,
    y: 36,
    w: 361,
    h: 201,
    labelX: 226,
    labelY: 132,
    doors: [
      { x: 126, y: 237, orient: 'h', double: true },
      { x: 290, y: 237, orient: 'h', double: true },
    ],
    corridorAnchor: { x: 262, y: 264, yawDeg: -90 },
    wing: 'north',
  },
  '1814': {
    roomId: '1814',
    x: 413,
    y: 36,
    w: 361,
    h: 201,
    labelX: 594,
    labelY: 132,
    doors: [
      { x: 516, y: 237, orient: 'h', double: true },
      { x: 682, y: 237, orient: 'h', double: true },
    ],
    corridorAnchor: { x: 562, y: 264, yawDeg: -90 },
    wing: 'north',
  },
  '1812': {
    roomId: '1812',
    x: 46,
    y: 285,
    w: 192,
    h: 251,
    labelX: 142,
    labelY: 406,
    doors: [
      { x: 238, y: 356, orient: 'v', double: true },
      { x: 238, y: 486, orient: 'v', double: true },
    ],
    corridorAnchor: { x: 262, y: 410, yawDeg: 180 },
    wing: 'west',
  },
  '1811': {
    roomId: '1811',
    x: 46,
    y: 542,
    w: 192,
    h: 170,
    labelX: 142,
    labelY: 622,
    doors: [{ x: 238, y: 626, orient: 'v', double: true }],
    corridorAnchor: { x: 262, y: 626, yawDeg: 180 },
    wing: 'west',
  },
  '1801': {
    roomId: '1801',
    x: 587,
    y: 281,
    w: 187,
    h: 268,
    labelX: 680,
    labelY: 412,
    doors: [
      { x: 587, y: 344, orient: 'v', double: true },
      { x: 587, y: 486, orient: 'v', double: true },
    ],
    corridorAnchor: { x: 562, y: 415, yawDeg: 0 },
    wing: 'east',
  },
  '1802': {
    roomId: '1802',
    x: 587,
    y: 555,
    w: 187,
    h: 151,
    labelX: 680,
    labelY: 626,
    doors: [{ x: 587, y: 630, orient: 'v', double: true }],
    corridorAnchor: { x: 562, y: 630, yawDeg: 0 },
    wing: 'east',
  },
  '1810': {
    roomId: '1810',
    x: 46,
    y: 798,
    w: 110,
    h: 86,
    labelX: 101,
    labelY: 838,
    doors: [{ x: 136, y: 798, orient: 'h' }],
    corridorAnchor: { x: 136, y: 752, yawDeg: 90 },
    wing: 'south',
  },
  '1809': {
    roomId: '1809',
    x: 160,
    y: 798,
    w: 86,
    h: 86,
    labelX: 203,
    labelY: 838,
    doors: [{ x: 180, y: 798, orient: 'h' }],
    corridorAnchor: { x: 203, y: 752, yawDeg: 90 },
    wing: 'south',
  },
  '1808': {
    roomId: '1808',
    x: 250,
    y: 798,
    w: 76,
    h: 86,
    labelX: 288,
    labelY: 838,
    doors: [{ x: 270, y: 798, orient: 'h' }],
    corridorAnchor: { x: 288, y: 752, yawDeg: 90 },
    wing: 'south',
  },
  '1807': {
    roomId: '1807',
    x: 330,
    y: 798,
    w: 78,
    h: 86,
    labelX: 369,
    labelY: 838,
    doors: [{ x: 388, y: 798, orient: 'h' }],
    corridorAnchor: { x: 369, y: 752, yawDeg: 90 },
    wing: 'south',
  },
  '1806': {
    roomId: '1806',
    x: 412,
    y: 798,
    w: 74,
    h: 86,
    labelX: 449,
    labelY: 838,
    doors: [{ x: 432, y: 798, orient: 'h' }],
    corridorAnchor: { x: 449, y: 752, yawDeg: 90 },
    wing: 'south',
  },
  '1805': {
    roomId: '1805',
    x: 490,
    y: 798,
    w: 86,
    h: 86,
    labelX: 533,
    labelY: 838,
    doors: [{ x: 554, y: 798, orient: 'h' }],
    corridorAnchor: { x: 533, y: 752, yawDeg: 90 },
    wing: 'south',
  },
  '1804': {
    roomId: '1804',
    x: 580,
    y: 798,
    w: 86,
    h: 86,
    labelX: 623,
    labelY: 838,
    doors: [{ x: 600, y: 798, orient: 'h' }],
    corridorAnchor: { x: 623, y: 752, yawDeg: 90 },
    wing: 'south',
  },
  '1803': {
    roomId: '1803',
    x: 670,
    y: 798,
    w: 104,
    h: 86,
    labelX: 722,
    labelY: 838,
    doors: [{ x: 748, y: 798, orient: 'h' }],
    corridorAnchor: { x: 722, y: 752, yawDeg: 90 },
    wing: 'south',
  },
};

export const FLOOR_18F_ROOM_ORDER = [
  '1813',
  '1814',
  '1801',
  '1802',
  '1803',
  '1804',
  '1805',
  '1806',
  '1807',
  '1808',
  '1809',
  '1810',
  '1811',
  '1812',
] as const;

// Annular corridor loop clockwise: North(264) -> East(562) -> South(752) -> West(262)
const X_WEST = 262;
const X_EAST = 562;
const Y_NORTH = 264;
const Y_SOUTH = 752;

const CORRIDOR_CORNERS = [
  { x: X_EAST, y: Y_NORTH }, // NE corner
  { x: X_EAST, y: Y_SOUTH }, // SE corner
  { x: X_WEST, y: Y_SOUTH }, // SW corner
  { x: X_WEST, y: Y_NORTH }, // NW corner
] as const;

function corridorProgress(pt: { x: number; y: number }): number {
  // Parameterize perimeter [0, 4) clockwise starting at NW corner (X_WEST, Y_NORTH)
  if (Math.abs(pt.y - Y_NORTH) <= 2) {
    return (pt.x - X_WEST) / (X_EAST - X_WEST);
  }
  if (Math.abs(pt.x - X_EAST) <= 2) {
    return 1 + (pt.y - Y_NORTH) / (Y_SOUTH - Y_NORTH);
  }
  if (Math.abs(pt.y - Y_SOUTH) <= 2) {
    return 2 + (X_EAST - pt.x) / (X_EAST - X_WEST);
  }
  return 3 + (Y_SOUTH - pt.y) / (Y_SOUTH - Y_NORTH);
}

function snapToLoopPoint(x: number, y: number): { x: number; y: number } {
  if (Math.abs(y - Y_NORTH) <= 4) return { x: Math.max(X_WEST, Math.min(X_EAST, x)), y: Y_NORTH };
  if (Math.abs(y - Y_SOUTH) <= 4) return { x: Math.max(X_WEST, Math.min(X_EAST, x)), y: Y_SOUTH };
  if (Math.abs(x - X_EAST) <= 4) return { x: X_EAST, y: Math.max(Y_NORTH, Math.min(Y_SOUTH, y)) };
  return { x: X_WEST, y: Math.max(Y_NORTH, Math.min(Y_SOUTH, y)) };
}

/** Build corridor-following polyline points along the annular loop without cutting through the elevator core. */
export function buildAnnularRoutePoints(roomIds: string[]): string {
  const anchors = roomIds
    .map((rid) => FLOOR_18F_ROOMS[rid]?.corridorAnchor)
    .filter((pt): pt is NonNullable<typeof pt> => Boolean(pt));
  if (anchors.length === 0) return '';

  const pts: Array<{ x: number; y: number }> = [{ x: anchors[0].x, y: anchors[0].y }];
  for (let i = 1; i < anchors.length; i++) {
    const prev = anchors[i - 1];
    const curr = anchors[i];
    const pLoop = snapToLoopPoint(prev.x, prev.y);
    const cLoop = snapToLoopPoint(curr.x, curr.y);
    if (pLoop.x !== prev.x || pLoop.y !== prev.y) {
      pts.push(pLoop);
    }

    const s0 = corridorProgress(pLoop);
    const s1 = corridorProgress(cLoop);
    const cwDist = (s1 - s0 + 4) % 4;
    const ccwDist = (s0 - s1 + 4) % 4;
    const goCw = cwDist <= ccwDist;

    if (goCw) {
      for (let step = 1; step <= 4; step++) {
        const cornerIdx = (Math.floor(s0) + step - 1) % 4;
        const cornerProg = cornerIdx + 1;
        const delta = (cornerProg - s0 + 4) % 4;
        if (delta > 0.02 && delta < cwDist - 0.02) {
          pts.push({ x: CORRIDOR_CORNERS[cornerIdx].x, y: CORRIDOR_CORNERS[cornerIdx].y });
        }
      }
    } else {
      for (let step = 0; step < 4; step++) {
        const cornerIdx = (Math.floor(s0) - step + 4) % 4;
        const cornerProg = cornerIdx;
        const delta = (s0 - cornerProg + 4) % 4;
        if (delta > 0.02 && delta < ccwDist - 0.02) {
          const idx = (cornerIdx + 3) % 4;
          pts.push({ x: CORRIDOR_CORNERS[idx].x, y: CORRIDOR_CORNERS[idx].y });
        }
      }
    }

    pts.push(cLoop);
    if (cLoop.x !== curr.x || cLoop.y !== curr.y) {
      pts.push({ x: curr.x, y: curr.y });
    }
  }

  return pts.map((p) => `${Math.round(p.x)},${Math.round(p.y)}`).join(' ');
}

/** Project SLAM /odom (x, y, yaw rad) into 18F SVG map coordinates WITHOUT viewport clamping. */
function worldToMapSvgRaw(
  pose: { x: number; y: number; yaw?: number },
  calibration?: Partial<WorldToMapCalibration> | null
): { x: number; y: number; headingDeg: number } {
  const cal: WorldToMapCalibration = { ...DEFAULT_WORLD_TO_MAP, ...(calibration || {}) };
  const dx = Number(pose.x || 0) - cal.origin_x;
  const dy = Number(pose.y || 0) - cal.origin_y;
  const rotRad = (cal.rotation_deg * Math.PI) / 180.0;
  const rx = Math.cos(rotRad) * dx - Math.sin(rotRad) * dy;
  const ry = Math.sin(rotRad) * dx + Math.cos(rotRad) * dy;

  const rawX = cal.svg_origin_x + rx * cal.scale_x;
  const rawY = cal.svg_origin_y + ry * cal.scale_y;

  const yawDeg = ((Number(pose.yaw || 0) * 180.0) / Math.PI) + cal.rotation_deg;
  const headingDeg = cal.scale_y < 0 ? -yawDeg : yawDeg;
  return { x: rawX, y: rawY, headingDeg };
}

/** Inverse-project 18F SVG coordinates back into SLAM world meters (exact uniform similarity inverse). */
export function mapSvgToWorld(
  svgX: number,
  svgY: number,
  calibration?: Partial<WorldToMapCalibration> | null
): { x: number; y: number } {
  const cal: WorldToMapCalibration = { ...DEFAULT_WORLD_TO_MAP, ...(calibration || {}) };
  const sx = Math.abs(cal.scale_x) > 1e-6 ? cal.scale_x : 18.0;
  const sy = Math.abs(cal.scale_y) > 1e-6 ? cal.scale_y : -18.0;
  const rx = (svgX - cal.svg_origin_x) / sx;
  const ry = (svgY - cal.svg_origin_y) / sy;
  const rotRad = (cal.rotation_deg * Math.PI) / 180.0;
  const cosR = Math.cos(rotRad);
  const sinR = Math.sin(rotRad);
  // Inverse rotation R(-rotRad)
  const dx = cosR * rx + sinR * ry;
  const dy = -sinR * rx + cosR * ry;
  return { x: cal.origin_x + dx, y: cal.origin_y + dy };
}

/** Project SLAM /odom (x, y, yaw rad) into 18F SVG map coordinates using world_to_map calibration. */
export function worldToMapSvg(
  pose: RobotPose,
  calibration?: Partial<WorldToMapCalibration> | null
): { x: number; y: number; headingDeg: number } {
  const cal: WorldToMapCalibration = { ...DEFAULT_WORLD_TO_MAP, ...(calibration || {}) };
  const raw = worldToMapSvgRaw(pose, cal);
  const clampedX = Math.max(54, Math.min(cal.view_width - 54, raw.x));
  const clampedY = Math.max(44, Math.min(cal.view_height - 44, raw.y));
  return { x: clampedX, y: clampedY, headingDeg: raw.headingDeg };
}
