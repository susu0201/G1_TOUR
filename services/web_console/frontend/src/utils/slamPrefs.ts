import type { RvizLayerFlags } from '../types/console';

export const DEFAULT_RVIZ_LAYERS: RvizLayerFlags = {
  pointCloud: true,
  liveScan: true,
  grid2d: true,
  globalCostmap: true,
  localCostmap: false,
  globalPath: true,
  localPath: true,
  trail: true,
  axes: true,
  gridHelper: true,
  annotations: true,
  semanticLabels: false,
  tf: true,
  floorPlan18F: true,
};
