/**
 * 3D Point Cloud + Navigation Scene ported from Leonhart999/slam-autonav-console
 * (PointCloudView.vue + NavScene3D.vue, MIT License) to React 19 + Three.js.
 */

import { useCallback, useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { Line2 } from 'three/examples/jsm/lines/Line2.js';
import { LineGeometry } from 'three/examples/jsm/lines/LineGeometry.js';
import { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js';
import type {
  CostmapLayerMeta,
  PoiCaptureTarget,
  RobotPose,
  RvizLayerFlags,
  SceneNode3D,
  SceneNodeLayerFilter,
  SlamCameraMode,
  SlamGridMeta,
  SlamSceneOverlay,
  SlamToolMode,
  WaypointItem,
} from '../types/console';
import { DARK_SCENE, LIGHT_SCENE, PointBuffer } from '../utils/pointCloudStream';
import { DEFAULT_RVIZ_LAYERS } from '../utils/slamPrefs';
import {
  filterSceneNodes3D,
  getSceneNodeCoords,
  getSceneNodeKind,
  getSceneNodeSafeStandpoint,
} from '../utils/sceneGraph3d';

export type PointCloudViewMode = SlamCameraMode;
export type MapPickTool = SlamToolMode;

interface PointCloud3DCanvasProps {
  darkMode: boolean;
  mapBuffer: PointBuffer;
  scanBuffer: PointBuffer;
  trajectory: Array<[number, number, number]>;
  globalPath?: Array<[number, number, number]>;
  localPath?: Array<[number, number, number]>;
  robotPose: RobotPose | null;
  targetPose?: RobotPose | null;
  waypoints: WaypointItem[];
  pois: PoiCaptureTarget[];
  sceneOverlay?: SlamSceneOverlay | null;
  gridMeta: SlamGridMeta | null;
  gridBitmap: ImageBitmap | null;
  globalCostmapMeta?: CostmapLayerMeta | null;
  globalCostmapBitmap?: ImageBitmap | null;
  localCostmapMeta?: CostmapLayerMeta | null;
  localCostmapBitmap?: ImageBitmap | null;
  extent: [number, number, number, number, number, number] | null;
  voxelSize: number;
  pointSize?: number;
  zClipMax?: number;
  viewMode: PointCloudViewMode;
  pickTool: MapPickTool;
  layers?: RvizLayerFlags;
  showMapCloud: boolean;
  showLiveScan: boolean;
  showGridOverlay: boolean;
  showTrajectory: boolean;
  sceneNodes3d?: SceneNode3D[];
  highlightedNodeIds?: string[];
  sceneNodeFilter?: SceneNodeLayerFilter;
  selectedNodeId?: string;
  onSelectSceneNode?: (node: SceneNode3D) => void;
  onPickPose?: (tool: SlamToolMode, pose: RobotPose) => void;
}

const POINT_VERT = /* glsl */ `
uniform float uSize;
uniform float uDpr;
uniform float uZMin;
uniform float uZMax;
uniform float uZClipMax;
uniform vec3 uColor;
uniform float uSolid;
uniform vec3 uRamp[4];
varying vec3 vColor;
varying float vClipped;

vec3 ramp(float t) {
  vec3 a = uRamp[0];
  vec3 b = uRamp[1];
  vec3 c = uRamp[2];
  vec3 d = uRamp[3];
  if (t < 0.33) return mix(a, b, t / 0.33);
  if (t < 0.66) return mix(b, c, (t - 0.33) / 0.33);
  return mix(c, d, (t - 0.66) / 0.34);
}

void main() {
  vClipped = position.z > uZClipMax ? 1.0 : 0.0;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  float px = uSize * max(1.0, uDpr);
  gl_PointSize = vClipped > 0.5 ? 0.0 : clamp(px, 2.0, 6.5);
  float t = clamp((position.z - uZMin) / max(uZMax - uZMin, 0.25), 0.0, 1.0);
  vColor = uSolid > 0.5 ? uColor : ramp(t);
}
`;

const POINT_FRAG = /* glsl */ `
varying vec3 vColor;
varying float vClipped;
void main() {
  if (vClipped > 0.5) discard;
  gl_FragColor = vec4(vColor, 0.95);
}
`;

const ORTHO_HALF = 15;

interface PointSync {
  obj: THREE.Points;
  version: number;
  resets: number;
  data: Float32Array | null;
  uploaded: number;
}

function makeShaderPoints(solid: boolean, color: number, rampPalette: [number, number, number][]): THREE.Points {
  const mat = new THREE.ShaderMaterial({
    vertexShader: POINT_VERT,
    fragmentShader: POINT_FRAG,
    uniforms: {
      uSize: { value: 2.6 },
      uDpr: { value: 1.0 },
      uZMin: { value: -1.19 },
      uZMax: { value: 1.61 },
      uZClipMax: { value: 2.0 },
      uColor: { value: new THREE.Color(color) },
      uSolid: { value: solid ? 1 : 0 },
      uRamp: { value: rampPalette.map((c) => new THREE.Vector3(...c)) },
    },
  });
  const pts = new THREE.Points(new THREE.BufferGeometry(), mat);
  pts.frustumCulled = false;
  return pts;
}

function syncPointBuffer(s: PointSync, buf: PointBuffer): void {
  if (buf.version === s.version) return;
  if (buf.data !== s.data) {
    const geo = new THREE.BufferGeometry();
    const attr = new THREE.BufferAttribute(buf.data, 3);
    attr.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('position', attr);
    s.obj.geometry.dispose();
    s.obj.geometry = geo;
    s.data = buf.data;
  } else {
    const attr = s.obj.geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
    if (attr) {
      const from = buf.resets !== s.resets ? 0 : s.uploaded;
      if (buf.count > from) {
        if (typeof attr.clearUpdateRanges === 'function') {
          attr.clearUpdateRanges();
          attr.addUpdateRange(from * 3, (buf.count - from) * 3);
        }
      }
      attr.needsUpdate = true;
    }
  }
  s.obj.geometry.setDrawRange(0, buf.count);
  s.uploaded = buf.count;
  s.version = buf.version;
  s.resets = buf.resets;
}

function roundedRectShape(w: number, h: number, r: number): THREE.Shape {
  const s = new THREE.Shape();
  const x = -w / 2;
  const y = -h / 2;
  s.moveTo(x + r, y);
  s.lineTo(x + w - r, y);
  s.quadraticCurveTo(x + w, y, x + w, y + r);
  s.lineTo(x + w, y + h - r);
  s.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  s.lineTo(x + r, y + h);
  s.quadraticCurveTo(x, y + h, x, y + h - r);
  s.lineTo(x, y + r);
  s.quadraticCurveTo(x, y, x + r, y);
  return s;
}

function makeHeadingArrowMesh(color: number, scale = 1.0): THREE.Group {
  const g = new THREE.Group();
  const ring = new THREE.Mesh(
    new THREE.RingGeometry(0.18 * scale, 0.28 * scale, 24),
    new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide })
  );
  const shaft = new THREE.Mesh(
    new THREE.PlaneGeometry(0.55 * scale, 0.08 * scale),
    new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide })
  );
  shaft.position.x = 0.45 * scale;
  const tipShape = new THREE.Shape();
  tipShape.moveTo(0.88 * scale, 0);
  tipShape.lineTo(0.66 * scale, 0.16 * scale);
  tipShape.lineTo(0.66 * scale, -0.16 * scale);
  tipShape.closePath();
  const tip = new THREE.Mesh(
    new THREE.ShapeGeometry(tipShape),
    new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide })
  );
  g.add(ring, shaft, tip);
  g.renderOrder = 12;
  return g;
}

function disposeThreeObject(obj: THREE.Object3D): void {
  obj.traverse((child) => {
    const anyChild = child as unknown as {
      geometry?: THREE.BufferGeometry;
      material?: THREE.Material | THREE.Material[];
    };
    anyChild.geometry?.dispose();
    const mat = anyChild.material;
    if (Array.isArray(mat)) {
      mat.forEach((m) => m.dispose());
    } else if (mat) {
      mat.dispose();
    }
  });
}

export function PointCloud3DCanvas({
  darkMode,
  mapBuffer,
  scanBuffer,
  trajectory,
  globalPath = [],
  localPath = [],
  robotPose,
  targetPose,
  waypoints,
  pois,
  sceneOverlay = null,
  gridMeta,
  gridBitmap,
  globalCostmapMeta = null,
  globalCostmapBitmap = null,
  localCostmapMeta = null,
  localCostmapBitmap = null,
  extent,
  voxelSize,
  pointSize = 0.95,
  zClipMax = 2.2,
  viewMode,
  pickTool,
  layers = DEFAULT_RVIZ_LAYERS,
  showMapCloud,
  showLiveScan,
  showGridOverlay,
  showTrajectory,
  sceneNodes3d = [],
  highlightedNodeIds = [],
  sceneNodeFilter = 'all',
  selectedNodeId,
  onSelectSceneNode,
  onPickPose,
}: PointCloud3DCanvasProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const cursorLabelRef = useRef<HTMLDivElement | null>(null);

  const propsRef = useRef({
    darkMode,
    mapBuffer,
    scanBuffer,
    trajectory,
    globalPath,
    localPath,
    robotPose,
    targetPose,
    waypoints,
    pois,
    sceneOverlay,
    extent,
    voxelSize,
    pointSize,
    zClipMax,
    viewMode,
    pickTool,
    layers,
    showMapCloud,
    showLiveScan,
    showGridOverlay,
    showTrajectory,
    onPickPose,
  });
  propsRef.current = {
    darkMode,
    mapBuffer,
    scanBuffer,
    trajectory,
    globalPath,
    localPath,
    robotPose,
    targetPose,
    waypoints,
    pois,
    sceneOverlay,
    extent,
    voxelSize,
    pointSize,
    zClipMax,
    viewMode,
    pickTool,
    layers,
    showMapCloud,
    showLiveScan,
    showGridOverlay,
    showTrajectory,
    onPickPose,
  };

  const sceneRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    persp: THREE.PerspectiveCamera;
    ortho: THREE.OrthographicCamera;
    orbit: OrbitControls;
    pan: OrbitControls;
    mapSync: PointSync;
    scanSync: PointSync;
    trajLine: Line2;
    globalPathLine: Line2;
    localPathLine: Line2;
    wpLine: Line2;
    worldAxes: THREE.AxesHelper;
    robotAxes: THREE.AxesHelper;
    gridHelper: THREE.GridHelper;
    robotGroup: THREE.Group;
    robotRing: THREE.Mesh;
    robotEdge: THREE.LineLoop;
    robotArrow: THREE.Mesh;
    goalMarker: THREE.Group;
    previewMarker: THREE.Group;
    poiGroup: THREE.Group;
    sceneNodesGroup: THREE.Group;
    floorGroup: THREE.Group;
    floorMesh: THREE.Mesh | null;
    globalCostmapGroup: THREE.Group;
    globalCostmapMesh: THREE.Mesh | null;
    localCostmapGroup: THREE.Group;
    localCostmapMesh: THREE.Mesh | null;
    resetView: () => void;
    zoomBy: (factor: number) => void;
    requestRender: () => void;
  } | null>(null);

  const placingRef = useRef<{ tool: SlamToolMode; x: number; y: number; yaw: number } | null>(null);
  const pointerDownPosRef = useRef<{ x: number; y: number } | null>(null);
  const raycastScratchRef = useRef<{
    ndc: THREE.Vector2;
    raycaster: THREE.Raycaster;
    plane: THREE.Plane;
    out: THREE.Vector3;
  } | null>(null);

  const pickSceneNode = useCallback((clientX: number, clientY: number): SceneNode3D | null => {
    const ctx = sceneRef.current;
    const host = hostRef.current;
    if (!ctx || !host || ctx.sceneNodesGroup.children.length === 0) return null;
    if (!raycastScratchRef.current) {
      raycastScratchRef.current = {
        ndc: new THREE.Vector2(),
        raycaster: new THREE.Raycaster(),
        plane: new THREE.Plane(new THREE.Vector3(0, 0, 1), 0),
        out: new THREE.Vector3(),
      };
    }
    const { ndc, raycaster } = raycastScratchRef.current;
    const rect = host.getBoundingClientRect();
    ndc.set(
      ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1,
      -((clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1
    );
    const cam = propsRef.current.viewMode === 'top' ? ctx.ortho : ctx.persp;
    raycaster.setFromCamera(ndc, cam);
    const hits = raycaster.intersectObjects(ctx.sceneNodesGroup.children, true);
    for (const h of hits) {
      let cur: THREE.Object3D | null = h.object;
      while (cur) {
        if (cur.userData?.sceneNode) {
          return cur.userData.sceneNode as SceneNode3D;
        }
        cur = cur.parent;
      }
    }
    return null;
  }, []);

  const raycastGround = useCallback((clientX: number, clientY: number): { x: number; y: number } | null => {
    const ctx = sceneRef.current;
    const host = hostRef.current;
    if (!ctx || !host) return null;
    if (!raycastScratchRef.current) {
      raycastScratchRef.current = {
        ndc: new THREE.Vector2(),
        raycaster: new THREE.Raycaster(),
        plane: new THREE.Plane(new THREE.Vector3(0, 0, 1), 0),
        out: new THREE.Vector3(),
      };
    }
    const { ndc, raycaster, plane, out } = raycastScratchRef.current;
    const ext = propsRef.current.extent;
    const floorZ = ext && ext[2] < -0.35 ? -0.94 : ext ? ext[2] : 0.0;
    plane.constant = -floorZ;
    const rect = host.getBoundingClientRect();
    ndc.set(
      ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1,
      -((clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1
    );
    const cam = propsRef.current.viewMode === 'top' ? ctx.ortho : ctx.persp;
    raycaster.setFromCamera(ndc, cam);
    if (!raycaster.ray.intersectPlane(plane, out)) return null;
    return { x: Math.round(out.x * 1000) / 1000, y: Math.round(out.y * 1000) / 1000 };
  }, []);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const palette = propsRef.current.darkMode ? DARK_SCENE : LIGHT_SCENE;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x000000, 0);
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();

    const persp = new THREE.PerspectiveCamera(50, 1, 0.05, 1500);
    persp.up.set(0, 0, 1);
    persp.position.set(-10, -14, 14);

    const orbit = new OrbitControls(persp, renderer.domElement);
    orbit.enableDamping = true;
    orbit.dampingFactor = 0.08;
    // Horizontal XY ground-plane panning (persp.up is +Z) so users can drag freely across full 50m+ building floors
    orbit.screenSpacePanning = false;
    orbit.enablePan = true;
    orbit.panSpeed = 1.45;
    orbit.zoomSpeed = 1.25;
    orbit.rotateSpeed = 0.85;
    orbit.minDistance = 0.8;
    orbit.maxDistance = 320;
    orbit.maxPolarAngle = Math.PI * 0.495;
    orbit.mouseButtons = {
      LEFT: THREE.MOUSE.ROTATE,
      MIDDLE: THREE.MOUSE.PAN,
      RIGHT: THREE.MOUSE.PAN,
    };

    const ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 1500);
    ortho.position.set(0, 0, 200);
    const pan = new OrbitControls(ortho, renderer.domElement);
    pan.enableRotate = false;
    pan.enableDamping = true;
    pan.dampingFactor = 0.08;
    pan.screenSpacePanning = true;
    pan.panSpeed = 1.35;
    pan.zoomSpeed = 1.2;
    pan.mouseButtons = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.PAN };
    pan.enabled = false;

    const mapObj = makeShaderPoints(false, 0, palette.ramp);
    const scanObj = makeShaderPoints(true, palette.scanPoint, palette.ramp);
    scanObj.renderOrder = 3;
    const mapSync: PointSync = { obj: mapObj, version: -1, resets: -1, data: null, uploaded: 0 };
    const scanSync: PointSync = { obj: scanObj, version: -1, resets: -1, data: null, uploaded: 0 };

    const trajLine = new Line2(
      new LineGeometry(),
      new LineMaterial({ color: palette.estLine, linewidth: 3, dashed: false })
    );
    trajLine.frustumCulled = false;
    trajLine.renderOrder = 4;

    const globalPathLine = new Line2(
      new LineGeometry(),
      new LineMaterial({ color: 0x10b981, linewidth: 3, dashed: false })
    );
    globalPathLine.frustumCulled = false;
    globalPathLine.renderOrder = 5;

    const localPathLine = new Line2(
      new LineGeometry(),
      new LineMaterial({ color: 0xf59e0b, linewidth: 2.5, dashed: false })
    );
    localPathLine.frustumCulled = false;
    localPathLine.renderOrder = 6;

    const wpLine = new Line2(
      new LineGeometry(),
      new LineMaterial({ color: 0x06b6d4, linewidth: 2, dashed: true, dashSize: 0.3, gapSize: 0.2 })
    );
    wpLine.frustumCulled = false;
    wpLine.renderOrder = 4;

    // Robot marker + pulsing ring (from PointCloudView.vue)
    const robotGroup = new THREE.Group();
    const bodyShape = roundedRectShape(0.6, 0.46, 0.09);
    const body = new THREE.Mesh(
      new THREE.ShapeGeometry(bodyShape),
      new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide })
    );
    const robotEdge = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints(bodyShape.getPoints(6)),
      new THREE.LineBasicMaterial({ color: palette.robotAccent })
    );
    const chevron = new THREE.Shape();
    chevron.moveTo(0.24, 0);
    chevron.lineTo(-0.06, 0.14);
    chevron.lineTo(0.02, 0);
    chevron.lineTo(-0.06, -0.14);
    chevron.closePath();
    const robotArrow = new THREE.Mesh(
      new THREE.ShapeGeometry(chevron),
      new THREE.MeshBasicMaterial({ color: palette.robotAccent, side: THREE.DoubleSide })
    );
    robotArrow.position.z = 0.01;
    const robotRing = new THREE.Mesh(
      new THREE.RingGeometry(0.85, 0.96, 64),
      new THREE.MeshBasicMaterial({ color: palette.robotRing, transparent: true, opacity: 0.4, depthWrite: false, side: THREE.DoubleSide })
    );
    const robotAxes = new THREE.AxesHelper(0.75);
    robotAxes.position.z = 0.03;
    robotGroup.add(robotRing, body, robotEdge, robotArrow, robotAxes);
    robotGroup.renderOrder = 10;

    const worldAxes = new THREE.AxesHelper(1.8);
    worldAxes.position.z = 0.01;

    const goalMarker = makeHeadingArrowMesh(0x16a34a, 1.0);
    goalMarker.visible = false;
    const previewMarker = makeHeadingArrowMesh(0xf59e0b, 1.0);
    previewMarker.visible = false;

    const poiGroup = new THREE.Group();
    const sceneNodesGroup = new THREE.Group();
    const floorGroup = new THREE.Group();
    const globalCostmapGroup = new THREE.Group();
    const localCostmapGroup = new THREE.Group();

    const gridHelper = new THREE.GridHelper(160, 80, palette.gridMajor, palette.gridMinor);
    gridHelper.rotation.x = Math.PI / 2;
    gridHelper.position.set(0, 0, -0.05);
    const gridMat = gridHelper.material as THREE.LineBasicMaterial;
    gridMat.transparent = true;
    gridMat.opacity = 0.65;
    gridMat.depthWrite = false;

    scene.add(
      gridHelper,
      worldAxes,
      floorGroup,
      globalCostmapGroup,
      localCostmapGroup,
      mapObj,
      scanObj,
      trajLine,
      globalPathLine,
      localPathLine,
      wpLine,
      poiGroup,
      sceneNodesGroup,
      robotGroup,
      goalMarker,
      previewMarker
    );

    let lastTrajSig = '';
    let lastGPathSig = '';
    let lastLPathSig = '';
    let lastWpSig = '';
    let framedOnce = false;
    let raf = 0;
    let disposed = false;
    let inControlsUpdate = false;
    const followDelta = new THREE.Vector3();
    const prevCamPos = new THREE.Vector3();
    const prevTarget = new THREE.Vector3();

    const requestRender = () => {
      if (disposed || raf) return;
      raf = requestAnimationFrame(renderFrame);
    };

    const zoomBy = (factor: number) => {
      if (propsRef.current.viewMode === 'top') {
        ortho.zoom = Math.max(0.08, Math.min(30, ortho.zoom / factor));
        ortho.updateProjectionMatrix();
        pan.update();
        requestRender();
        return;
      }
      const offset = persp.position.clone().sub(orbit.target);
      offset.multiplyScalar(factor);
      if (offset.length() < 0.8) offset.setLength(0.8);
      if (offset.length() > 320) offset.setLength(320);
      persp.position.copy(orbit.target).add(offset);
      orbit.update();
      requestRender();
    };

    const resetView = () => {
      const p = propsRef.current;
      const e = p.extent;
      const cx = e ? (e[0] + e[3]) / 2 : p.robotPose?.x ?? 0;
      const cy = e ? (e[1] + e[4]) / 2 : p.robotPose?.y ?? 0;
      const cz = e ? e[2] : 0;
      const span = e ? Math.max(e[3] - e[0], e[4] - e[1], 8) : 14;
      if (p.viewMode === 'top') {
        pan.target.set(cx, cy, 0);
        ortho.position.set(cx, cy, 200);
        ortho.zoom = (2 * ORTHO_HALF) / (span * 1.15);
        ortho.updateProjectionMatrix();
        pan.update();
        requestRender();
        return;
      }
      if (p.viewMode === 'follow' && p.robotPose) {
        orbit.target.set(p.robotPose.x, p.robotPose.y, 0.3);
        persp.position.set(
          p.robotPose.x - Math.cos(p.robotPose.yaw) * 7.5,
          p.robotPose.y - Math.sin(p.robotPose.yaw) * 7.5,
          6.0
        );
      } else {
        orbit.target.set(cx, cy, cz + 0.3);
        persp.position.set(cx - span * 0.55, cy - span * 0.65, cz + span * 0.55);
      }
      orbit.update();
      requestRender();
    };

    const resize = () => {
      const w = Math.max(1, host.clientWidth);
      const h = Math.max(1, host.clientHeight);
      renderer.setSize(w, h);
      persp.aspect = w / h;
      persp.updateProjectionMatrix();
      const a = w / h;
      ortho.left = -ORTHO_HALF * a;
      ortho.right = ORTHO_HALF * a;
      ortho.top = ORTHO_HALF;
      ortho.bottom = -ORTHO_HALF;
      ortho.updateProjectionMatrix();
      (trajLine.material as LineMaterial).resolution.set(w, h);
      (globalPathLine.material as LineMaterial).resolution.set(w, h);
      (localPathLine.material as LineMaterial).resolution.set(w, h);
      (wpLine.material as LineMaterial).resolution.set(w, h);
      requestRender();
    };

    const onControlChange = () => {
      if (!inControlsUpdate) {
        requestRender();
      }
    };
    orbit.addEventListener('change', onControlChange);
    pan.addEventListener('change', onControlChange);

    const resizeObs = new ResizeObserver(resize);
    resizeObs.observe(host);

    sceneRef.current = {
      renderer,
      scene,
      persp,
      ortho,
      orbit,
      pan,
      mapSync,
      scanSync,
      trajLine,
      globalPathLine,
      localPathLine,
      wpLine,
      worldAxes,
      robotAxes,
      gridHelper,
      robotGroup,
      robotRing,
      robotEdge,
      robotArrow,
      goalMarker,
      previewMarker,
      poiGroup,
      sceneNodesGroup,
      floorGroup,
      floorMesh: null,
      globalCostmapGroup,
      globalCostmapMesh: null,
      localCostmapGroup,
      localCostmapMesh: null,
      resetView,
      zoomBy,
      requestRender,
    };

    function renderFrame() {
      raf = 0;
      if (disposed) return;
      const p = propsRef.current;

      syncPointBuffer(mapSync, p.mapBuffer);
      syncPointBuffer(scanSync, p.scanBuffer);

      if (!framedOnce && p.mapBuffer.count > 0) {
        framedOnce = true;
        resetView();
      }

      mapObj.visible = p.showMapCloud;
      scanObj.visible = p.showLiveScan;
      floorGroup.visible = p.showGridOverlay;
      globalCostmapGroup.visible = Boolean(p.layers.globalCostmap);
      localCostmapGroup.visible = Boolean(p.layers.localCostmap);
      gridHelper.visible = p.layers.gridHelper;
      worldAxes.visible = p.layers.axes;
      robotAxes.visible = p.layers.axes || p.layers.tf;
      poiGroup.visible = p.layers.annotations;

      // Ground grid/paths and Turbo elevation ramp robustly onto actual ground level
      // (supports both base_link Z≈0 leveled replay/official clouds and FAST-LIO2 camera_init Z≈-0.94 clouds).
      const e = p.extent;
      let floorZ = 0.0;
      if (e && e[2] < -0.55) {
        floorZ = -0.94;
      } else if (e) {
        floorZ = Math.max(-1.2, Math.min(0.25, e[2]));
      }
      const floorSig = floorZ.toFixed(2);
      floorGroup.position.z = floorZ + 0.005;
      globalCostmapGroup.position.z = floorZ + 0.015;
      localCostmapGroup.position.z = floorZ + 0.025;
      poiGroup.position.z = floorZ;
      sceneNodesGroup.position.z = floorZ;
      worldAxes.position.z = floorZ + 0.01;

      // Update trajectory line whenever length or endpoint shifts (handles 1500-pt rolling window)
      const tLast = p.trajectory.length > 0 ? p.trajectory[p.trajectory.length - 1] : null;
      const trajSig = `${p.trajectory.length}:${tLast ? `${tLast[0]},${tLast[1]}` : ''}:${p.showTrajectory}:${floorSig}`;
      if (trajSig !== lastTrajSig) {
        lastTrajSig = trajSig;
        if (p.showTrajectory && p.trajectory.length >= 2) {
          const flat: number[] = [];
          for (const pt of p.trajectory) {
            flat.push(pt[0], pt[1], floorZ + 0.04);
          }
          trajLine.geometry.dispose();
          const geo = new LineGeometry();
          geo.setPositions(flat);
          trajLine.geometry = geo;
          trajLine.visible = true;
        } else {
          trajLine.visible = false;
        }
      }

      const gLast = p.globalPath.length > 0 ? p.globalPath[p.globalPath.length - 1] : null;
      const gSig = `${p.globalPath.length}:${gLast ? `${gLast[0]},${gLast[1]}` : ''}:${p.layers.globalPath}:${floorSig}`;
      if (gSig !== lastGPathSig) {
        lastGPathSig = gSig;
        if (p.layers.globalPath && p.globalPath.length >= 2) {
          const flat: number[] = [];
          for (const pt of p.globalPath) flat.push(pt[0], pt[1], floorZ + 0.06);
          globalPathLine.geometry.dispose();
          const geo = new LineGeometry();
          geo.setPositions(flat);
          globalPathLine.geometry = geo;
          globalPathLine.visible = true;
        } else {
          globalPathLine.visible = false;
        }
      }

      const lLast = p.localPath.length > 0 ? p.localPath[p.localPath.length - 1] : null;
      const lSig = `${p.localPath.length}:${lLast ? `${lLast[0]},${lLast[1]}` : ''}:${p.layers.localPath}:${floorSig}`;
      if (lSig !== lastLPathSig) {
        lastLPathSig = lSig;
        if (p.layers.localPath && p.localPath.length >= 2) {
          const flat: number[] = [];
          for (const pt of p.localPath) flat.push(pt[0], pt[1], floorZ + 0.08);
          localPathLine.geometry.dispose();
          const geo = new LineGeometry();
          geo.setPositions(flat);
          localPathLine.geometry = geo;
          localPathLine.visible = true;
        } else {
          localPathLine.visible = false;
        }
      }

      const wpPts = p.waypoints.filter((w) => typeof w.x === 'number' && typeof w.y === 'number');
      const wpSig = `${wpPts.map((w) => `${w.x?.toFixed(2)},${w.y?.toFixed(2)}`).join('|')}:${floorSig}`;
      if (wpSig !== lastWpSig) {
        lastWpSig = wpSig;
        if (wpPts.length >= 2) {
          const flat: number[] = [];
          for (const wp of wpPts) {
            flat.push(wp.x!, wp.y!, floorZ + 0.07);
          }
          wpLine.geometry.dispose();
          const geo = new LineGeometry();
          geo.setPositions(flat);
          wpLine.geometry = geo;
          wpLine.computeLineDistances();
          wpLine.visible = true;
        } else {
          wpLine.visible = false;
        }
      }

      gridHelper.position.set(
        e ? Math.round((e[0] + e[3]) / 2 / 5) * 5 : 0,
        e ? Math.round((e[1] + e[4]) / 2 / 5) * 5 : 0,
        floorZ - 0.03
      );

      // Shader uniforms: crisp constant screen-space point size + fixed ground-relative Turbo colormap (2.8m span)
      const ortho1 = p.viewMode === 'top';
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const mult = Math.max(0.45, Math.min(2.0, p.pointSize || 0.85));
      const scanRampMode = !p.showMapCloud || p.mapBuffer.count === 0 ? 0 : 1;

      const mapUni = (mapObj.material as THREE.ShaderMaterial).uniforms;
      const effClip = Number.isFinite(p.zClipMax) ? p.zClipMax : 2.0;
      const zColorMin = floorZ - 0.25;
      const zColorMax = floorZ + 2.55;
      mapUni.uSize.value = 2.6 * mult;
      mapUni.uDpr.value = dpr;
      mapUni.uZMin.value = zColorMin;
      mapUni.uZMax.value = zColorMax;
      mapUni.uZClipMax.value = effClip;

      const scanUni = (scanObj.material as THREE.ShaderMaterial).uniforms;
      scanUni.uSize.value = 3.2 * mult;
      scanUni.uDpr.value = dpr;
      scanUni.uZMin.value = zColorMin;
      scanUni.uZMax.value = zColorMax;
      scanUni.uZClipMax.value = effClip;
      scanUni.uSolid.value = scanRampMode;

      // Robot pose & crisp static radar halo (avoids spinning WebGL at 60 FPS while idle)
      let needsFollowUp = false;
      if (p.robotPose) {
        robotGroup.visible = true;
        robotGroup.position.set(p.robotPose.x, p.robotPose.y, floorZ + 0.05);
        robotGroup.rotation.z = p.robotPose.yaw;
        robotRing.scale.setScalar(1.0);
        (robotRing.material as THREE.MeshBasicMaterial).opacity = 0.38;
        if (p.viewMode === 'follow') {
          followDelta.set(p.robotPose.x, p.robotPose.y, floorZ).sub(orbit.target);
          if (followDelta.lengthSq() > 1e-4) {
            followDelta.multiplyScalar(0.14);
            orbit.target.add(followDelta);
            persp.position.add(followDelta);
            needsFollowUp = true;
          }
        }
      } else {
        robotGroup.visible = false;
      }

      // Target goal marker
      if (p.targetPose) {
        goalMarker.visible = true;
        goalMarker.position.set(p.targetPose.x, p.targetPose.y, floorZ + 0.08);
        goalMarker.rotation.z = p.targetPose.yaw;
      } else {
        goalMarker.visible = false;
      }

      // Interactive picking preview
      const placing = placingRef.current;
      if (placing) {
        previewMarker.visible = true;
        previewMarker.position.set(placing.x, placing.y, floorZ + 0.09);
        previewMarker.rotation.z = placing.yaw;
      } else {
        previewMarker.visible = false;
      }

      // Update OrbitControls and detect whether damping is still settling
      const activeCam = ortho1 ? ortho : persp;
      const activeCtrl = ortho1 ? pan : orbit;
      prevCamPos.copy(activeCam.position);
      prevTarget.copy(activeCtrl.target);
      const prevZoom = ortho.zoom;
      inControlsUpdate = true;
      activeCtrl.update();
      inControlsUpdate = false;

      if (
        prevCamPos.distanceToSquared(activeCam.position) > 1e-7 ||
        prevTarget.distanceToSquared(activeCtrl.target) > 1e-7 ||
        Math.abs(prevZoom - ortho.zoom) > 1e-6
      ) {
        needsFollowUp = true;
      }

      renderer.render(scene, activeCam);
      if (needsFollowUp) {
        requestRender();
      }
    }

    resize();

    return () => {
      disposed = true;
      if (raf) cancelAnimationFrame(raf);
      resizeObs.disconnect();
      orbit.removeEventListener('change', onControlChange);
      pan.removeEventListener('change', onControlChange);
      orbit.dispose();
      pan.dispose();
      scene.traverse((o) => {
        const m = o as unknown as {
          geometry?: THREE.BufferGeometry;
          material?: THREE.Material | THREE.Material[];
        };
        m.geometry?.dispose();
        const mat = m.material;
        if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
        else mat?.dispose();
      });
      renderer.dispose();
      renderer.domElement.remove();
      sceneRef.current = null;
    };
  }, []);

  // Re-render whenever mutable PointBuffer instances receive new data
  useEffect(() => {
    const trigger = () => sceneRef.current?.requestRender();
    const u1 = mapBuffer.subscribe(trigger);
    const u2 = scanBuffer.subscribe(trigger);
    trigger();
    return () => {
      u1();
      u2();
    };
  }, [mapBuffer, scanBuffer]);

  // Re-render on any scene data or visibility prop change
  useEffect(() => {
    sceneRef.current?.requestRender();
  }, [
    trajectory,
    globalPath,
    localPath,
    robotPose,
    targetPose,
    waypoints,
    extent,
    voxelSize,
    pointSize,
    zClipMax,
    layers,
    showMapCloud,
    showLiveScan,
    showGridOverlay,
    showTrajectory,
  ]);

  // Sync palette changes on darkMode toggle
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    const p = darkMode ? DARK_SCENE : LIGHT_SCENE;
    const ramp = (ctx.mapSync.obj.material as THREE.ShaderMaterial).uniforms.uRamp.value as THREE.Vector3[];
    p.ramp.forEach((c, i) => ramp[i].set(...c));
    ((ctx.scanSync.obj.material as THREE.ShaderMaterial).uniforms.uColor.value as THREE.Color).set(p.scanPoint);
    (ctx.trajLine.material as LineMaterial).color.set(p.estLine);
    (ctx.robotEdge.material as THREE.LineBasicMaterial).color.set(p.robotAccent);
    (ctx.robotArrow.material as THREE.MeshBasicMaterial).color.set(p.robotAccent);
    (ctx.robotRing.material as THREE.MeshBasicMaterial).color.set(p.robotRing);
    if (ctx.floorMesh) {
      ((ctx.floorMesh.material as THREE.MeshBasicMaterial).color).set(p.floorTint);
    }
    ctx.requestRender();
  }, [darkMode]);

  // Sync OrbitControls (rotate vs pan) vs Pick tool
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    const isNavOrPan = pickTool === 'rotate' || pickTool === 'pan';
    ctx.orbit.enabled = isNavOrPan && viewMode !== 'top';
    ctx.pan.enabled = isNavOrPan && viewMode === 'top';
    ctx.orbit.mouseButtons = {
      LEFT: pickTool === 'pan' ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE,
      MIDDLE: THREE.MOUSE.PAN,
      RIGHT: THREE.MOUSE.PAN,
    };
  }, [pickTool, viewMode]);

  useEffect(() => {
    sceneRef.current?.resetView();
  }, [viewMode]);

  // Sync 2D floor grid texture plane (from NavScene3D.vue:setFloor)
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    if (ctx.floorMesh) {
      ctx.floorGroup.remove(ctx.floorMesh);
      ctx.floorMesh.geometry.dispose();
      const mat = ctx.floorMesh.material as THREE.MeshBasicMaterial;
      mat.map?.dispose();
      mat.dispose();
      ctx.floorMesh = null;
    }
    if (!gridMeta || !gridBitmap || gridBitmap.width === 0 || gridBitmap.height === 0) {
      ctx.requestRender();
      return;
    }
    const res = gridMeta.resolution;
    const [ox, oy, yaw] = gridMeta.origin;
    const w = gridMeta.width * res;
    const h = gridMeta.height * res;
    const cv = document.createElement('canvas');
    cv.width = gridBitmap.width;
    cv.height = gridBitmap.height;
    try {
      cv.getContext('2d')?.drawImage(gridBitmap, 0, 0);
    } catch {
      return;
    }
    const tex = new THREE.CanvasTexture(cv);
    tex.magFilter = THREE.NearestFilter;
    tex.colorSpace = THREE.SRGBColorSpace;
    const pal = propsRef.current.darkMode ? DARK_SCENE : LIGHT_SCENE;
    const mat = new THREE.MeshBasicMaterial({
      map: tex,
      color: 0x64748b,
      transparent: true,
      opacity: 0.3,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
    mesh.position.set(w / 2, h / 2, 0);
    ctx.floorGroup.add(mesh);
    ctx.floorGroup.position.set(ox, oy, -0.02);
    ctx.floorGroup.rotation.z = yaw;
    ctx.floorMesh = mesh;
    ctx.requestRender();
  }, [gridMeta, gridBitmap]);

  // Sync 3D Global Costmap overlay plane
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    if (ctx.globalCostmapMesh) {
      ctx.globalCostmapGroup.remove(ctx.globalCostmapMesh);
      ctx.globalCostmapMesh.geometry.dispose();
      const mat = ctx.globalCostmapMesh.material as THREE.MeshBasicMaterial;
      mat.map?.dispose();
      mat.dispose();
      ctx.globalCostmapMesh = null;
    }
    if (!globalCostmapMeta || !globalCostmapBitmap || globalCostmapBitmap.width === 0 || globalCostmapBitmap.height === 0) {
      ctx.requestRender();
      return;
    }
    const res = globalCostmapMeta.resolution;
    const [ox, oy, yaw] = globalCostmapMeta.origin;
    const w = globalCostmapMeta.width * res;
    const h = globalCostmapMeta.height * res;
    const cv = document.createElement('canvas');
    cv.width = globalCostmapBitmap.width;
    cv.height = globalCostmapBitmap.height;
    try {
      cv.getContext('2d')?.drawImage(globalCostmapBitmap, 0, 0);
    } catch {
      return;
    }
    const tex = new THREE.CanvasTexture(cv);
    tex.magFilter = THREE.NearestFilter;
    tex.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.MeshBasicMaterial({
      map: tex,
      transparent: true,
      opacity: 0.78,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
    mesh.position.set(w / 2, h / 2, 0);
    ctx.globalCostmapGroup.add(mesh);
    ctx.globalCostmapGroup.position.set(ox, oy, -0.012);
    ctx.globalCostmapGroup.rotation.z = yaw;
    ctx.globalCostmapMesh = mesh;
    ctx.requestRender();
  }, [globalCostmapMeta, globalCostmapBitmap]);

  // Sync 3D Local Costmap overlay plane
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    if (ctx.localCostmapMesh) {
      ctx.localCostmapGroup.remove(ctx.localCostmapMesh);
      ctx.localCostmapMesh.geometry.dispose();
      const mat = ctx.localCostmapMesh.material as THREE.MeshBasicMaterial;
      mat.map?.dispose();
      mat.dispose();
      ctx.localCostmapMesh = null;
    }
    if (!localCostmapMeta || !localCostmapBitmap || localCostmapBitmap.width === 0 || localCostmapBitmap.height === 0) {
      ctx.requestRender();
      return;
    }
    const res = localCostmapMeta.resolution;
    const [ox, oy, yaw] = localCostmapMeta.origin;
    const w = localCostmapMeta.width * res;
    const h = localCostmapMeta.height * res;
    const cv = document.createElement('canvas');
    cv.width = localCostmapBitmap.width;
    cv.height = localCostmapBitmap.height;
    try {
      cv.getContext('2d')?.drawImage(localCostmapBitmap, 0, 0);
    } catch {
      return;
    }
    const tex = new THREE.CanvasTexture(cv);
    tex.magFilter = THREE.NearestFilter;
    tex.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.MeshBasicMaterial({
      map: tex,
      transparent: true,
      opacity: 0.86,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
    mesh.position.set(w / 2, h / 2, 0);
    ctx.localCostmapGroup.add(mesh);
    ctx.localCostmapGroup.position.set(ox, oy, -0.006);
    ctx.localCostmapGroup.rotation.z = yaw;
    ctx.localCostmapMesh = mesh;
    ctx.requestRender();
  }, [localCostmapMeta, localCostmapBitmap]);

  // Sync 18F POI markers
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    for (const child of [...ctx.poiGroup.children]) {
      ctx.poiGroup.remove(child);
      const m = child as THREE.Mesh;
      m.geometry?.dispose();
      (m.material as THREE.Material | undefined)?.dispose();
    }
    for (const poi of pois.slice(0, 32)) {
      if (poi.kind === 'room_door') continue;
      const dot = new THREE.Mesh(
        new THREE.CircleGeometry(0.16, 16),
        new THREE.MeshBasicMaterial({
          color: poi.id === 'standby_point' ? 0xf59e0b : poi.kind === 'device' ? 0x10b981 : 0x38bdf8,
          side: THREE.DoubleSide,
        })
      );
      dot.position.set(poi.pose.x, poi.pose.y, 0.04);
      ctx.poiGroup.add(dot);
    }
    if (sceneOverlay?.standby_point) {
      const sb = new THREE.Mesh(
        new THREE.RingGeometry(0.24, 0.34, 24),
        new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide })
      );
      sb.position.set(sceneOverlay.standby_point.x, sceneOverlay.standby_point.y, 0.05);
      ctx.poiGroup.add(sb);
    }
    ctx.requestRender();
  }, [pois, sceneOverlay]);

  // Sync M2 3D Scene Graph markers (verified_poi + open_vocab_3d + search highlights)
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    for (const child of [...ctx.sceneNodesGroup.children]) {
      ctx.sceneNodesGroup.remove(child);
      disposeThreeObject(child);
    }
    const visibleNodes = filterSceneNodes3D(sceneNodes3d, sceneNodeFilter);
    const highlightedSet = new Set(highlightedNodeIds);

    for (const node of visibleNodes) {
      const kind = getSceneNodeKind(node);
      const { x, y, z, yaw } = getSceneNodeCoords(node);
      const isHighlighted = highlightedSet.has(node.node_id);
      const isSelected = selectedNodeId === node.node_id;
      const scaleFactor = isHighlighted ? 1.25 : isSelected ? 1.15 : 1.0;

      const g = new THREE.Group();
      g.position.set(x, y, 0);
      g.userData.sceneNode = node;

      if (kind === 'verified_poi') {
        const cyl = new THREE.Mesh(
          new THREE.CylinderGeometry(0.16 * scaleFactor, 0.22 * scaleFactor, 0.44 * scaleFactor, 18),
          new THREE.MeshBasicMaterial({
            color: isHighlighted ? 0x22d3ee : 0x10b981,
            transparent: true,
            opacity: 0.88,
          })
        );
        cyl.rotation.x = Math.PI / 2;
        cyl.position.z = 0.24 * scaleFactor;
        cyl.userData.sceneNode = node;
        g.add(cyl);

        const baseRing = new THREE.Mesh(
          new THREE.RingGeometry(0.23 * scaleFactor, 0.31 * scaleFactor, 24),
          new THREE.MeshBasicMaterial({ color: 0x06b6d4, side: THREE.DoubleSide })
        );
        baseRing.position.z = 0.04;
        g.add(baseRing);

        const arrow = makeHeadingArrowMesh(0x10b981, 0.65 * scaleFactor);
        arrow.position.z = 0.05;
        arrow.rotation.z = yaw;
        g.add(arrow);
      } else {
        const bSize = node.bbox_3d?.size;
        const sx = bSize && bSize[0] > 0.08 ? Math.min(2.4, Math.max(0.28, bSize[0])) : 0.42;
        const sy = bSize && bSize[1] > 0.08 ? Math.min(2.4, Math.max(0.28, bSize[1])) : 0.42;
        const sz = bSize && bSize[2] > 0.08 ? Math.min(2.0, Math.max(0.28, bSize[2])) : 0.42;
        const centerZ = Math.max(sz * 0.5 + 0.05, Math.min(2.0, z > 0.05 ? z : 0.55));

        const boxGeo = new THREE.BoxGeometry(sx * scaleFactor, sy * scaleFactor, sz * scaleFactor);
        const edges = new THREE.LineSegments(
          new THREE.EdgesGeometry(boxGeo),
          new THREE.LineBasicMaterial({ color: isHighlighted ? 0xfacc15 : 0xf59e0b })
        );
        edges.position.z = centerZ;
        edges.rotation.z = yaw;

        const core = new THREE.Mesh(
          boxGeo,
          new THREE.MeshBasicMaterial({
            color: isHighlighted ? 0xfacc15 : 0xf59e0b,
            transparent: true,
            opacity: isHighlighted ? 0.38 : 0.22,
            depthWrite: false,
          })
        );
        core.position.z = centerZ;
        core.rotation.z = yaw;
        core.userData.sceneNode = node;
        g.add(edges, core);

        const stemGeo = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(0, 0, 0.04),
          new THREE.Vector3(0, 0, Math.max(0.05, centerZ - (sz * scaleFactor) / 2)),
        ]);
        const stem = new THREE.Line(
          stemGeo,
          new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.7 })
        );
        g.add(stem);

        const standpoint = getSceneNodeSafeStandpoint(node);
        if (standpoint) {
          const dx = standpoint.x - x;
          const dy = standpoint.y - y;
          const linkGeo = new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(0, 0, 0.04),
            new THREE.Vector3(dx, dy, 0.04),
          ]);
          const link = new THREE.Line(
            linkGeo,
            new THREE.LineBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.85 })
          );
          const spRing = new THREE.Mesh(
            new THREE.RingGeometry(0.14, 0.22, 18),
            new THREE.MeshBasicMaterial({ color: 0xfbbf24, side: THREE.DoubleSide })
          );
          spRing.position.set(dx, dy, 0.045);
          spRing.userData.sceneNode = node;
          g.add(link, spRing);
        }
      }

      if (isHighlighted || isSelected) {
        const hiRing = new THREE.Mesh(
          new THREE.RingGeometry(0.42 * scaleFactor, 0.56 * scaleFactor, 28),
          new THREE.MeshBasicMaterial({
            color: isSelected ? 0xffffff : kind === 'verified_poi' ? 0x22d3ee : 0xfacc15,
            side: THREE.DoubleSide,
          })
        );
        hiRing.position.z = 0.055;
        const glowRing = new THREE.Mesh(
          new THREE.RingGeometry(0.56 * scaleFactor, 0.78 * scaleFactor, 28),
          new THREE.MeshBasicMaterial({
            color: kind === 'verified_poi' ? 0x22d3ee : 0xfacc15,
            transparent: true,
            opacity: 0.35,
            depthWrite: false,
            side: THREE.DoubleSide,
          })
        );
        glowRing.position.z = 0.05;
        g.add(hiRing, glowRing);
      }

      ctx.sceneNodesGroup.add(g);
    }
    ctx.requestRender();
  }, [sceneNodes3d, highlightedNodeIds, sceneNodeFilter, selectedNodeId]);

  const isViewNavTool = pickTool === 'rotate' || pickTool === 'pan';

  return (
    <div
      data-testid="pointcloud-3d-stage"
      className="relative w-full h-full min-h-[300px] bg-[#070c16]"
      onContextMenu={(e) => e.preventDefault()}
      onPointerDown={(e) => {
        pointerDownPosRef.current = { x: e.clientX, y: e.clientY };
        if (isViewNavTool || e.button !== 0) return;
        const pt = raycastGround(e.clientX, e.clientY);
        if (!pt) return;
        (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
        placingRef.current = { tool: pickTool, x: pt.x, y: pt.y, yaw: robotPose?.yaw ?? 0 };
        sceneRef.current?.requestRender();
      }}
      onPointerMove={(e) => {
        const pt = raycastGround(e.clientX, e.clientY);
        if (pt && cursorLabelRef.current) {
          cursorLabelRef.current.textContent = `光标 x=${pt.x.toFixed(2)}m, y=${pt.y.toFixed(2)}m`;
        }
        if (placingRef.current && pt) {
          if (Math.hypot(pt.x - placingRef.current.x, pt.y - placingRef.current.y) > 0.12) {
            placingRef.current.yaw = Math.atan2(pt.y - placingRef.current.y, pt.x - placingRef.current.x);
          }
          sceneRef.current?.requestRender();
        }
      }}
      onPointerUp={(e) => {
        const downPos = pointerDownPosRef.current;
        pointerDownPosRef.current = null;
        const placing = placingRef.current;
        if (!placing) {
          if (
            isViewNavTool &&
            onSelectSceneNode &&
            e.button === 0 &&
            downPos &&
            Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) < 5
          ) {
            const hitNode = pickSceneNode(e.clientX, e.clientY);
            if (hitNode) {
              onSelectSceneNode(hitNode);
            }
          }
          return;
        }
        placingRef.current = null;
        sceneRef.current?.requestRender();
        onPickPose?.(placing.tool, {
          x: Math.round(placing.x * 1000) / 1000,
          y: Math.round(placing.y * 1000) / 1000,
          yaw: Math.round(placing.yaw * 1000) / 1000,
        });
      }}
      onPointerCancel={() => {
        pointerDownPosRef.current = null;
        placingRef.current = null;
        sceneRef.current?.requestRender();
      }}
    >
      <div
        ref={hostRef}
        className={`w-full h-full ${isViewNavTool ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'}`}
      />
      <div className="pointer-events-none absolute left-2.5 bottom-2.5 max-w-[calc(100%-175px)] flex flex-col gap-1">
        <div className="px-2 py-0.5 rounded bg-slate-950/75 text-slate-200 text-[10px] font-mono border border-slate-700/70 flex items-center gap-2 w-fit max-w-full overflow-hidden">
          <span className="shrink-0">低</span>
          <span
            className="w-12 h-1.5 rounded-full inline-block shrink-0"
            style={{ background: 'linear-gradient(90deg, #2e73f2, #1fd9b8, #fac72e, #f54747)' }}
          />
          <span className="shrink-0">高(Z)</span>
          <span className="text-slate-400 truncate">· 红/绿/蓝=XYZ</span>
        </div>
        <div
          ref={cursorLabelRef}
          className="px-2.5 py-1 rounded-lg bg-slate-950/75 text-slate-200 text-[10.5px] font-mono tabular-nums border border-slate-700/70 truncate"
        >
          右键/中键/Shift+左键水平拖图
        </div>
      </div>
      <div className="absolute right-2.5 bottom-2.5 flex items-center gap-1">
        <button
          type="button"
          onClick={() => sceneRef.current?.zoomBy(0.8)}
          title="放大"
          className="px-2 py-1 rounded-lg bg-slate-900/80 hover:bg-slate-800 text-slate-100 text-xs font-mono border border-slate-700/80 cursor-pointer"
        >
          +
        </button>
        <button
          type="button"
          onClick={() => sceneRef.current?.zoomBy(1.25)}
          title="缩小"
          className="px-2 py-1 rounded-lg bg-slate-900/80 hover:bg-slate-800 text-slate-100 text-xs font-mono border border-slate-700/80 cursor-pointer"
        >
          -
        </button>
        <button
          type="button"
          onClick={() => sceneRef.current?.resetView()}
          className="px-2.5 py-1 rounded-lg bg-slate-900/80 hover:bg-slate-800 text-slate-100 text-[11px] font-medium border border-slate-700/80 cursor-pointer"
        >
          重置视角
        </button>
      </div>
    </div>
  );
}
