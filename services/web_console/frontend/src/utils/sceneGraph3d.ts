import type {
  SceneNode3D,
  SceneNodeLayerFilter,
  SceneNodeSafeStandpoint,
} from '../types/console';

/** Resolve normalized kind for a 3D scene graph node. */
export function getSceneNodeKind(node: SceneNode3D): 'verified_poi' | 'open_vocab_3d' {
  if (node.node_kind === 'verified_poi') return 'verified_poi';
  if (node.node_kind === 'open_vocab_3d') {
    return node.promoted_poi_id ? 'verified_poi' : 'open_vocab_3d';
  }
  if (node.promoted_poi_id || node.poi_id || node.geometry_source === 'surveyed') {
    return 'verified_poi';
  }
  return 'open_vocab_3d';
}

/** Return the preferred human-readable display name for a scene node. */
export function getSceneNodeDisplayName(node: SceneNode3D): string {
  const dn = String(node.display_name || '').trim();
  if (dn) return dn;
  const lbl = String(node.label || '').trim();
  const colorCn = String(node.color_cn || '').trim();
  if (colorCn && lbl && !lbl.includes(colorCn)) {
    return `${colorCn} ${lbl}`;
  }
  return lbl || node.canonical_label || node.node_id;
}

/** Return finite 3D coordinates and yaw for a scene node. */
export function getSceneNodeCoords(node: SceneNode3D): {
  x: number;
  y: number;
  z: number;
  yaw: number;
} {
  const x = Number.isFinite(node.world_x) ? node.world_x : 0;
  const y = Number.isFinite(node.world_y) ? node.world_y : 0;
  const z = Number.isFinite(node.world_z) ? node.world_z : 0;
  const yaw = typeof node.yaw === 'number' && Number.isFinite(node.yaw) ? node.yaw : 0;
  return { x, y, z, yaw };
}

/** Extract safe standpoint pose if defined and finite on the node. */
export function getSceneNodeSafeStandpoint(
  node: SceneNode3D
): (SceneNodeSafeStandpoint & { yaw: number }) | null {
  const sp = node.safe_standpoint;
  if (!sp || !Number.isFinite(sp.x) || !Number.isFinite(sp.y)) return null;
  return {
    x: sp.x,
    y: sp.y,
    z: typeof sp.z === 'number' && Number.isFinite(sp.z) ? sp.z : undefined,
    yaw: typeof sp.yaw === 'number' && Number.isFinite(sp.yaw) ? sp.yaw : 0,
  };
}

/** Filter scene nodes by layer pill ('all' | 'verified_poi' | 'open_vocab_3d'). */
export function filterSceneNodes3D(
  nodes: SceneNode3D[],
  filter: SceneNodeLayerFilter = 'all'
): SceneNode3D[] {
  if (filter === 'all') return nodes;
  return nodes.filter((n) => getSceneNodeKind(n) === filter);
}

/** Resolve thumbnail image src for a scene node if available. */
export function getSceneNodeThumbnailSrc(node: SceneNode3D): string | null {
  if (node.thumbnail_url) return node.thumbnail_url;
  if (node.thumbnail_b64) {
    return node.thumbnail_b64.startsWith('data:')
      ? node.thumbnail_b64
      : `data:image/jpeg;base64,${node.thumbnail_b64}`;
  }
  return null;
}

/** Format geometry source string into a concise Chinese label. */
export function formatGeometrySource(node: SceneNode3D): string {
  const raw = String(node.geometry_source || node.range_source || '').trim();
  if (raw === 'surveyed') return '测绘标定 (surveyed)';
  if (raw === 'estimate') return '视觉估算 (estimate)';
  if (raw) return raw;
  return getSceneNodeKind(node) === 'verified_poi' ? '测绘标定' : '视觉估算';
}
