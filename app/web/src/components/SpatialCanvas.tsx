import React, {
  Component,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import * as THREE from "three";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Html, Line, OrbitControls } from "@react-three/drei";
import { easing } from "maath";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import { ArrowLeft, AlertTriangle, Crosshair } from "lucide-react";
import type {
  ActiveQueryDescriptor,
  CatalogResponse,
  DecisionCube,
  DiseasePole,
  GeneConstellationNode,
  MatchResult,
  ThemeMode,
} from "../types/api";
import { formatNumber, getModalityCenteringNote } from "../lib/presets";

export type PlateMode = "atlas" | "constellation";

export interface HoveredNodeInfo {
  perturbation_id: string;
  name: string;
  modality: string;
  moa: string | null;
  tau_score: number | null;
  viability_stress_score: number;
  screenX: number;
  screenY: number;
  isGene?: boolean;
  geneRole?: string;
  stage1Weight?: number;
  stage2Lfc?: number;
}

interface SpatialCanvasProps {
  catalog: CatalogResponse | null;
  activeQuery: ActiveQueryDescriptor;
  results: MatchResult[];
  queryCoords: [number, number, number] | null;
  queryRowIndex: number | null;
  diseasePole: DiseasePole | null;
  decisionCube: DecisionCube | null;
  selectedId: string | null;
  onSelectPerturbation: (perturbationId: string) => void;
  safeOnly: boolean;
  theme: ThemeMode;
  plateMode: PlateMode;
  onExitConstellation: () => void;
  constellationCandidate: MatchResult | null;
  constellationNodes: GeneConstellationNode[];
  elapsedMs: number | null;
  loading: boolean;
}

// ---------------------------------------------------------------------------
// Custom GLSL Matte Porcelain Shader (Zero Glow, Overhead Key + Subtle Fresnel)
// ---------------------------------------------------------------------------

const NODE_VERTEX_SHADER = /* glsl */ `
  attribute vec3 aPosUmap;
  attribute vec3 aPosCube;
  attribute vec3 aColor;
  attribute float aScale;
  attribute float aAlpha;
  attribute float aStress;
  attribute float aEligible;
  attribute float aHighlight;

  uniform float uMorph;
  uniform float uSafeOnly;

  varying vec3 vColor;
  varying vec3 vNormalView;
  varying vec3 vViewDir;
  varying float vAlpha;
  varying float vDepth;
  varying float vHighlight;

  void main() {
    vec3 instPos = mix(aPosUmap, aPosCube, uMorph);

    float isHighTox = step(3.0001, aStress);
    float toxScaleMul = mix(1.0, 0.35, uSafeOnly * isHighTox);
    float toxAlphaMul = mix(1.0, 0.12, uSafeOnly * isHighTox);

    // Hide ineligible modality rows smoothly as cube morphs in (A2 decoder purity)
    float eligVis = mix(1.0, aEligible, smoothstep(0.02, 0.35, uMorph));

    float finalScale = aScale * toxScaleMul * eligVis;
    vec3 transformed = position * finalScale + instPos;

    vec4 mvPosition = modelViewMatrix * vec4(transformed, 1.0);
    gl_Position = projectionMatrix * mvPosition;

    vNormalView = normalize(normalMatrix * normal);
    vViewDir = normalize(-mvPosition.xyz);
    vColor = aColor;
    vAlpha = aAlpha * toxAlphaMul * eligVis;
    vDepth = -mvPosition.z;
    vHighlight = aHighlight;
  }
`;

const NODE_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uBgColor;
  uniform float uFogDensity;

  varying vec3 vColor;
  varying vec3 vNormalView;
  varying vec3 vViewDir;
  varying float vAlpha;
  varying float vDepth;
  varying float vHighlight;

  void main() {
    if (vAlpha < 0.02) discard;

    vec3 n = normalize(vNormalView);
    vec3 v = normalize(vViewDir);

    // Soft overhead optical microscope key light + fill
    vec3 keyDir = normalize(vec3(0.30, 0.86, 0.42));
    vec3 fillDir = normalize(vec3(-0.50, -0.35, 0.65));

    float keyDiff = max(dot(n, keyDir), 0.0);
    float fillDiff = max(dot(n, fillDir), 0.0);
    float diffuse = 0.42 + 0.48 * keyDiff + 0.14 * fillDiff;

    // Subtle porcelain Fresnel rim (strictly capped at 0.16 — zero neon glow)
    float fresnel = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.16;

    vec3 shaded = vColor * diffuse + vec3(fresnel * (0.65 + 0.35 * vHighlight));

    // Theme-coupled exponential depth cueing
    float fogFactor = 1.0 - exp(-pow(max(vDepth - 1.2, 0.0) * uFogDensity, 1.65));
    fogFactor = clamp(fogFactor, 0.0, 0.72);
    vec3 finalCol = mix(shaded, uBgColor, fogFactor * (1.0 - 0.55 * vHighlight));

    gl_FragColor = vec4(finalCol, clamp(vAlpha, 0.0, 1.0));
  }
`;

// ---------------------------------------------------------------------------
// Palette Helpers (Strictly Monochrome + Chlorophyll Bio + Clinical Vermilion)
// ---------------------------------------------------------------------------

function getScenePalette(theme: ThemeMode) {
  if (theme === "obsidian") {
    return {
      bg: "#0A0A0B",
      baseDrug: "#6E6E78",
      baseCrispr: "#A6A6B0",
      bio: "#2DD4A0",
      danger: "#F25C54",
      warn: "#E5A035",
      anchor: "#F3F3EF",
      wire: "#2F2F35",
      wireStrong: "#52525B",
    };
  }
  return {
    bg: "#F7F7F4",
    baseDrug: "#9C9C97",
    baseCrispr: "#52525B",
    bio: "#0A7F5A",
    danger: "#D12E26",
    warn: "#B45309",
    anchor: "#0F0F10",
    wire: "#D4D4CE",
    wireStrong: "#8C8C94",
  };
}

// ---------------------------------------------------------------------------
// Instanced Modality Layer (Spheres for Drugs, Octahedra for CRISPRi)
// ---------------------------------------------------------------------------

interface ModalityLayerProps {
  catalog: CatalogResponse;
  rowIndices: number[];
  geometryType: "drug" | "crispr";
  decisionCube: DecisionCube | null;
  topRankById: Map<string, { rank: number; match: MatchResult }>;
  selectedId: string | null;
  queryRowIndex: number | null;
  safeOnly: boolean;
  isCubeMode: boolean;
  theme: ThemeMode;
  onSelect: (perturbationId: string) => void;
  onHover: (info: HoveredNodeInfo | null) => void;
}

const ModalityInstancedLayer: React.FC<ModalityLayerProps> = ({
  catalog,
  rowIndices,
  geometryType,
  decisionCube,
  topRankById,
  selectedId,
  queryRowIndex,
  safeOnly,
  isCubeMode,
  theme,
  onSelect,
  onHover,
}) => {
  const count = rowIndices.length;
  const meshRef = useRef<THREE.InstancedMesh | null>(null);
  const materialRef = useRef<THREE.ShaderMaterial | null>(null);
  const morphRef = useRef(isCubeMode ? 1 : 0);
  const safeRef = useRef(safeOnly ? 1 : 0);
  const { camera, size } = useThree();

  const palette = useMemo(() => getScenePalette(theme), [theme]);

  const geometry = useMemo(() => {
    const base =
      geometryType === "drug"
        ? new THREE.IcosahedronGeometry(1, 2)
        : new THREE.OctahedronGeometry(1.22, 0);
    return base;
  }, [geometryType]);

  useEffect(() => {
    return () => {
      geometry.dispose();
    };
  }, [geometry]);

  const shaderMaterial = useMemo(() => {
    const mat = new THREE.ShaderMaterial({
      vertexShader: NODE_VERTEX_SHADER,
      fragmentShader: NODE_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: true,
      uniforms: {
        uMorph: { value: isCubeMode ? 1.0 : 0.0 },
        uSafeOnly: { value: safeOnly ? 1.0 : 0.0 },
        uBgColor: { value: new THREE.Color(palette.bg) },
        uFogDensity: { value: 0.145 },
      },
    });
    return mat;
    // Create shader material once; uniforms updated cleanly below
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    materialRef.current = shaderMaterial;
    return () => {
      shaderMaterial.dispose();
    };
  }, [shaderMaterial]);

  useEffect(() => {
    if (materialRef.current) {
      materialRef.current.uniforms.uBgColor.value.set(palette.bg);
    }
  }, [palette.bg]);

  // Build / update per-instance buffer attributes and raycast matrices
  useEffect(() => {
    if (count === 0) return;

    const posUmap = new Float32Array(count * 3);
    const posCube = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const scales = new Float32Array(count);
    const alphas = new Float32Array(count);
    const stresses = new Float32Array(count);
    const eligibles = new Float32Array(count);
    const highlights = new Float32Array(count);

    const cBase = new THREE.Color(
      geometryType === "drug" ? palette.baseDrug : palette.baseCrispr,
    );
    const cBio = new THREE.Color(palette.bio);
    const cDanger = new THREE.Color(palette.danger);
    const cAnchor = new THREE.Color(palette.anchor);
    const tmpCol = new THREE.Color();
    const dummy = new THREE.Object3D();

    const hasCube =
      decisionCube !== null && decisionCube.x_norm.length === catalog.n_points;

    for (let i = 0; i < count; i++) {
      const row = rowIndices[i];
      const pid = catalog.perturbation_id[row];
      const ux = catalog.x[row];
      const uy = catalog.y[row];
      const uz = catalog.z[row];

      posUmap[i * 3] = ux;
      posUmap[i * 3 + 1] = uy;
      posUmap[i * 3 + 2] = uz;

      const cx = hasCube ? decisionCube.x_norm[row] : ux;
      const cy = hasCube ? decisionCube.y_norm[row] : uy;
      const cz = hasCube ? decisionCube.z_norm[row] : uz;
      posCube[i * 3] = cx;
      posCube[i * 3 + 1] = cy;
      posCube[i * 3 + 2] = cz;

      const stress = catalog.viability_stress_score[row];
      stresses[i] = stress;

      const isElig = hasCube
        ? decisionCube.is_eligible_modality[row]
          ? 1.0
          : 0.0
        : 1.0;
      eligibles[i] = isElig;

      const ranked = topRankById.get(pid);
      const isSelected = pid === selectedId;
      const isQueryAnchor = row === queryRowIndex;

      let scale = geometryType === "drug" ? 0.0155 : 0.0175;
      let alpha = 0.56;
      let hi = 0.0;

      if (isQueryAnchor) {
        tmpCol.copy(cAnchor);
        scale = 0.044;
        alpha = 1.0;
        hi = 1.0;
      } else if (isSelected) {
        tmpCol.copy(stress > 3.0 ? cDanger : cBio);
        scale = 0.042;
        alpha = 1.0;
        hi = 1.0;
      } else if (ranked) {
        const isTop5 = ranked.rank <= 5;
        const isTop15 = ranked.rank <= 15;
        if (stress > 3.0) {
          tmpCol.copy(cDanger);
        } else {
          tmpCol.copy(cBio);
        }
        scale = isTop5 ? 0.032 : isTop15 ? 0.025 : 0.02;
        alpha = isTop5 ? 0.96 : isTop15 ? 0.88 : 0.76;
        hi = isTop15 ? 0.85 : 0.45;
      } else {
        if (stress > 3.0) {
          tmpCol.copy(cBase).lerp(cDanger, 0.35);
          alpha = 0.45;
        } else {
          tmpCol.copy(cBase);
          alpha = geometryType === "crispr" ? 0.48 : 0.42;
        }
      }

      colors[i * 3] = tmpCol.r;
      colors[i * 3 + 1] = tmpCol.g;
      colors[i * 3 + 2] = tmpCol.b;
      scales[i] = scale;
      alphas[i] = alpha;
      highlights[i] = hi;

      // Sync raycasting hitboxes with active layout
      if (isCubeMode && isElig < 0.5) {
        dummy.position.set(999, 999, 999);
        dummy.scale.setScalar(0.0001);
      } else {
        const hitX = isCubeMode ? cx : ux;
        const hitY = isCubeMode ? cy : uy;
        const hitZ = isCubeMode ? cz : uz;
        const hitScale =
          safeOnly && stress > 3.0 ? scale * 0.45 : Math.max(scale * 1.35, 0.024);
        dummy.position.set(hitX, hitY, hitZ);
        dummy.scale.setScalar(hitScale);
      }
      dummy.updateMatrix();
      meshRef.current?.setMatrixAt(i, dummy.matrix);
    }

    geometry.setAttribute("aPosUmap", new THREE.InstancedBufferAttribute(posUmap, 3));
    geometry.setAttribute("aPosCube", new THREE.InstancedBufferAttribute(posCube, 3));
    geometry.setAttribute("aColor", new THREE.InstancedBufferAttribute(colors, 3));
    geometry.setAttribute("aScale", new THREE.InstancedBufferAttribute(scales, 1));
    geometry.setAttribute("aAlpha", new THREE.InstancedBufferAttribute(alphas, 1));
    geometry.setAttribute("aStress", new THREE.InstancedBufferAttribute(stresses, 1));
    geometry.setAttribute(
      "aEligible",
      new THREE.InstancedBufferAttribute(eligibles, 1),
    );
    geometry.setAttribute(
      "aHighlight",
      new THREE.InstancedBufferAttribute(highlights, 1),
    );

    if (meshRef.current) {
      meshRef.current.instanceMatrix.needsUpdate = true;
      meshRef.current.computeBoundingSphere();
    }
  }, [
    catalog,
    count,
    decisionCube,
    geometry,
    geometryType,
    isCubeMode,
    palette,
    queryRowIndex,
    rowIndices,
    safeOnly,
    selectedId,
    topRankById,
  ]);

  // Smooth ~700 ms GPU morph & Safe-Only shader damping
  useFrame((_state, delta) => {
    const dt = Math.min(delta, 0.05);
    const targetMorph = isCubeMode ? 1.0 : 0.0;
    const targetSafe = safeOnly ? 1.0 : 0.0;
    easing.damp(morphRef, "current", targetMorph, 0.22, dt);
    easing.damp(safeRef, "current", targetSafe, 0.16, dt);

    if (materialRef.current) {
      materialRef.current.uniforms.uMorph.value = morphRef.current;
      materialRef.current.uniforms.uSafeOnly.value = safeRef.current;
    }
  });

  if (count === 0) return null;

  return (
    <instancedMesh
      ref={meshRef}
      args={[geometry, shaderMaterial, count]}
      frustumCulled={false}
      onPointerMove={(ev) => {
        ev.stopPropagation();
        if (ev.instanceId === undefined) return;
        const row = rowIndices[ev.instanceId];
        if (row === undefined) return;
        const pid = catalog.perturbation_id[row];
        const ranked = topRankById.get(pid);

        const wx =
          isCubeMode && decisionCube ? decisionCube.x_norm[row] : catalog.x[row];
        const wy =
          isCubeMode && decisionCube ? decisionCube.y_norm[row] : catalog.y[row];
        const wz =
          isCubeMode && decisionCube ? decisionCube.z_norm[row] : catalog.z[row];
        const projected = new THREE.Vector3(wx, wy, wz).project(camera);
        const screenX = (projected.x * 0.5 + 0.5) * size.width;
        const screenY = (-projected.y * 0.5 + 0.5) * size.height;

        onHover({
          perturbation_id: pid,
          name: catalog.name[row],
          modality: catalog.modality[row],
          moa: catalog.moa[row],
          tau_score: ranked ? ranked.match.tau_score : null,
          viability_stress_score: catalog.viability_stress_score[row],
          screenX,
          screenY,
        });
      }}
      onPointerOut={() => onHover(null)}
      onClick={(ev) => {
        ev.stopPropagation();
        if (ev.instanceId === undefined) return;
        const row = rowIndices[ev.instanceId];
        if (row === undefined) return;
        onSelect(catalog.perturbation_id[row]);
      }}
    />
  );
};

// ---------------------------------------------------------------------------
// Mode A / Mode B Connectivity Arcs + Traveling Pulse Sphere
// ---------------------------------------------------------------------------

interface ConnectivityArcsProps {
  origin: [number, number, number];
  targets: {
    id: string;
    coords: [number, number, number];
    isToxic: boolean;
    isSelected: boolean;
  }[];
  theme: ThemeMode;
  isDiseaseReversal: boolean;
}

const ConnectivityArcs: React.FC<ConnectivityArcsProps> = ({
  origin,
  targets,
  theme,
  isDiseaseReversal,
}) => {
  const palette = useMemo(() => getScenePalette(theme), [theme]);
  const pulseRef = useRef<THREE.Mesh | null>(null);
  const tRef = useRef(0);

  const curves = useMemo(() => {
    const vStart = new THREE.Vector3(...origin);
    return targets.map((t) => {
      const vEnd = new THREE.Vector3(...t.coords);
      const mid = vStart.clone().add(vEnd).multiplyScalar(0.5);
      // Gentle outward radial arch so arcs never pass linearly through dense center
      const liftDir = mid.lengthSq() > 1e-4 ? mid.clone().normalize() : new THREE.Vector3(0, 1, 0);
      const dist = vStart.distanceTo(vEnd);
      mid.addScaledVector(liftDir, Math.min(0.28, dist * 0.18));
      const curve = new THREE.CatmullRomCurve3([vStart, mid, vEnd]);
      const pts = curve.getPoints(28).map((p) => [p.x, p.y, p.z] as [number, number, number]);
      return { ...t, curve, pts };
    });
  }, [origin, targets]);

  const activeCurve = useMemo(() => {
    return curves.find((c) => c.isSelected) ?? curves[0] ?? null;
  }, [curves]);

  useFrame((_state, delta) => {
    if (!pulseRef.current || !activeCurve) return;
    tRef.current = (tRef.current + Math.min(delta, 0.05) * 0.36) % 1.0;
    const pt = activeCurve.curve.getPointAt(tRef.current);
    pulseRef.current.position.copy(pt);
  });

  if (curves.length === 0) return null;

  return (
    <group>
      {curves.map((c, idx) => {
        const color = c.isToxic
          ? palette.danger
          : c.isSelected
            ? palette.bio
            : isDiseaseReversal
              ? palette.bio
              : palette.bio;
        const opacity = c.isSelected ? 0.85 : idx < 5 ? 0.38 : 0.16;
        const lineWidth = c.isSelected ? 1.8 : idx < 5 ? 1.15 : 0.8;
        return (
          <Line
            key={c.id}
            points={c.pts}
            color={color}
            lineWidth={lineWidth}
            transparent
            opacity={opacity}
          />
        );
      })}
      {activeCurve && (
        <mesh ref={pulseRef}>
          <sphereGeometry args={[0.017, 14, 14]} />
          <meshBasicMaterial
            color={activeCurve.isToxic ? palette.danger : palette.bio}
          />
        </mesh>
      )}
    </group>
  );
};

// ---------------------------------------------------------------------------
// Mode B Disease Pole Marker
// ---------------------------------------------------------------------------

const DiseasePoleMarker: React.FC<{
  pole: DiseasePole;
  theme: ThemeMode;
  label: string;
}> = ({ pole, theme, label }) => {
  const palette = getScenePalette(theme);
  const meshRef = useRef<THREE.Mesh | null>(null);

  useFrame((_s, delta) => {
    if (meshRef.current) {
      meshRef.current.rotation.y += Math.min(delta, 0.05) * 0.45;
    }
  });

  return (
    <group position={pole.coords}>
      <mesh ref={meshRef}>
        <octahedronGeometry args={[0.068, 0]} />
        <meshStandardMaterial
          color={palette.danger}
          roughness={0.55}
          metalness={0.05}
        />
      </mesh>
      <Html
        position={[0, 0.11, 0]}
        center
        zIndexRange={[10, 0]}
        style={{ pointerEvents: "none" }}
      >
        <div
          className="font-mono-tabular whitespace-nowrap rounded px-1.5 py-0.5 text-[9.5px] font-semibold tracking-wide"
          style={{
            backgroundColor: "var(--surface)",
            border: "1px solid var(--accent-danger)",
            color: "var(--accent-danger)",
          }}
        >
          DISEASE POLE · {label}
        </div>
      </Html>
    </group>
  );
};

// ---------------------------------------------------------------------------
// Mode C Architectural 3D Decision Cube Frame + X=0 Plane + Z=2/3 Thresholds
// ---------------------------------------------------------------------------

const DecisionCubeFrame: React.FC<{
  cube: DecisionCube;
  theme: ThemeMode;
}> = ({ cube, theme }) => {
  const palette = getScenePalette(theme);
  const boxEdges = useMemo(() => {
    const geom = new THREE.BoxGeometry(2, 2, 2);
    const edges = new THREE.EdgesGeometry(geom);
    geom.dispose();
    return edges;
  }, []);

  useEffect(() => {
    return () => {
      boxEdges.dispose();
    };
  }, [boxEdges]);

  const x0 = Math.max(-1, Math.min(1, cube.x_zero_norm));
  const z2 = Math.max(-1, Math.min(1, cube.z_alert_norm));
  const z3 = Math.max(-1, Math.min(1, cube.z_high_norm));

  const xPlaneBorder: [number, number, number][] = [
    [x0, -1, -1],
    [x0, 1, -1],
    [x0, 1, 1],
    [x0, -1, 1],
    [x0, -1, -1],
  ];

  const z2Ring: [number, number, number][] = [
    [-1, -1, z2],
    [1, -1, z2],
    [1, 1, z2],
    [-1, 1, z2],
    [-1, -1, z2],
  ];

  const z3Ring: [number, number, number][] = [
    [-1, -1, z3],
    [1, -1, z3],
    [1, 1, z3],
    [-1, 1, z3],
    [-1, -1, z3],
  ];

  return (
    <group>
      {/* Outer hairline [-1, 1]^3 architectural cube */}
      <lineSegments geometry={boxEdges}>
        <lineBasicMaterial color={palette.wireStrong} transparent opacity={0.45} />
      </lineSegments>

      {/* X = 0 Reference Vertical Plane (makes soft-clamp immediately legible) */}
      <mesh position={[x0, 0, 0]} rotation={[0, Math.PI / 2, 0]}>
        <planeGeometry args={[2, 2]} />
        <meshBasicMaterial
          color={cube.soft_clamp_blocked ? palette.danger : palette.wireStrong}
          transparent
          opacity={cube.soft_clamp_blocked ? 0.08 : 0.045}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
      <Line
        points={xPlaneBorder}
        color={cube.soft_clamp_blocked ? palette.danger : palette.wireStrong}
        lineWidth={1.1}
        transparent
        opacity={0.55}
      />

      {/* Szalai Z = 2.0 moderate threshold ring */}
      <Line
        points={z2Ring}
        color={palette.warn}
        lineWidth={0.9}
        dashed
        dashSize={0.08}
        gapSize={0.06}
        transparent
        opacity={0.48}
      />

      {/* Szalai Z = 3.0 high toxicity threshold ring */}
      <Line
        points={z3Ring}
        color={palette.danger}
        lineWidth={1.1}
        dashed
        dashSize={0.08}
        gapSize={0.05}
        transparent
        opacity={0.62}
      />

      {/* Crisp Axis Labels */}
      <Html position={[0, -1.09, 1.02]} center zIndexRange={[10, 0]} style={{ pointerEvents: "none" }}>
        <div
          className="font-mono-tabular whitespace-nowrap rounded px-1.5 py-0.5 text-[9.5px]"
          style={{
            backgroundColor: "var(--surface)",
            border: "1px solid var(--border)",
            color: "var(--ink-muted)",
          }}
        >
          X · {cube.x_axis_label} [{formatNumber(cube.axis_ranges.x[0], 2)},{" "}
          {formatNumber(cube.axis_ranges.x[1], 2)}]
        </div>
      </Html>

      <Html position={[-1.06, 0.08, 1.02]} center zIndexRange={[10, 0]} style={{ pointerEvents: "none" }}>
        <div
          className="font-mono-tabular whitespace-nowrap rounded px-1.5 py-0.5 text-[9.5px]"
          style={{
            backgroundColor: "var(--surface)",
            border: "1px solid var(--border)",
            color: "var(--ink-muted)",
          }}
        >
          Y · Off-Target Specificity
        </div>
      </Html>

      <Html position={[1.08, -1.02, 0]} center zIndexRange={[10, 0]} style={{ pointerEvents: "none" }}>
        <div
          className="font-mono-tabular whitespace-nowrap rounded px-1.5 py-0.5 text-[9.5px]"
          style={{
            backgroundColor: "var(--surface)",
            border: "1px solid var(--border)",
            color: "var(--ink-muted)",
          }}
        >
          Z · Szalai Stress Z
        </div>
      </Html>

      <Html position={[x0, 1.07, 0]} center zIndexRange={[10, 0]} style={{ pointerEvents: "none" }}>
        <div
          className="font-mono-tabular whitespace-nowrap rounded px-1.5 py-0.5 text-[9px] font-semibold"
          style={{
            backgroundColor: "var(--surface)",
            border: `1px solid ${
              cube.soft_clamp_blocked ? "var(--accent-danger)" : "var(--border-strong)"
            }`,
            color: cube.soft_clamp_blocked
              ? "var(--accent-danger)"
              : "var(--ink-muted)",
          }}
        >
          LFC = 0.0{cube.soft_clamp_blocked ? " (Soft-Clamp Wall)" : ""}
        </div>
      </Html>

      <Html position={[1.08, 1.02, z3]} center zIndexRange={[10, 0]} style={{ pointerEvents: "none" }}>
        <div
          className="font-mono-tabular whitespace-nowrap text-[9px]"
          style={{ color: "var(--accent-danger)" }}
        >
          Z = 3.0
        </div>
      </Html>
    </group>
  );
};

// ---------------------------------------------------------------------------
// PLATE 02: 3D Leading-Edge Gene Constellation (Fibonacci Sphere)
// ---------------------------------------------------------------------------

interface GeneConstellationSceneProps {
  candidate: MatchResult;
  nodes: GeneConstellationNode[];
  theme: ThemeMode;
  onHover: (info: HoveredNodeInfo | null) => void;
}

const GeneConstellationScene: React.FC<GeneConstellationSceneProps> = ({
  candidate,
  nodes,
  theme,
  onHover,
}) => {
  const palette = useMemo(() => getScenePalette(theme), [theme]);
  const { camera, size } = useThree();

  const placedNodes = useMemo(() => {
    const n = nodes.length;
    if (n === 0) return [];
    const maxAbsW = Math.max(
      0.01,
      ...nodes.map((g) => Math.abs(g.stage1_weight)),
    );
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    const rawPlaced = nodes.map((node, idx) => {
      // Fibonacci sphere stratified gently by role hemisphere
      const yBase = 1 - ((idx + 0.5) / Math.max(n, 1)) * 2;
      const rRing = Math.sqrt(Math.max(0, 1 - yBase * yBase));
      const theta = goldenAngle * idx;
      const normW = Math.abs(node.stage1_weight) / maxAbsW;
      // Stronger drivers sit closer to the compound nucleus
      const radius = 0.72 + (1.0 - normW) * 0.56;
      const x = Math.cos(theta) * rRing * radius;
      const y = yBase * radius;
      const z = Math.sin(theta) * rRing * radius;
      const dir = new THREE.Vector3(x, y, z).normalize();

      const isStress = node.is_szalai_stress || node.role === "szalai_stress";
      const isAggravated =
        node.role === "aggravated_up" || node.role === "aggravated_down";
      const color = isStress
        ? palette.danger
        : isAggravated
          ? palette.warn
          : palette.bio;

      return {
        idx,
        node,
        pos: [x, y, z] as [number, number, number],
        dir,
        color,
        sphereRadius: 0.024 + normW * 0.026,
        absW: Math.abs(node.stage1_weight),
      };
    });

    // Greedily pick up to 10 highest-weight genes with angular spacing to avoid label overlap
    const rankedByWeight = [...rawPlaced].sort((a, b) => b.absW - a.absW);
    const chosenLabelIdx = new Set<number>();
    const chosenDirs: THREE.Vector3[] = [];
    for (const item of rankedByWeight) {
      if (chosenLabelIdx.size >= 10) break;
      const tooClose = chosenDirs.some((d) => d.dot(item.dir) > 0.84);
      if (!tooClose) {
        chosenLabelIdx.add(item.idx);
        chosenDirs.push(item.dir);
      }
    }

    return rawPlaced.map((item) => ({
      node: item.node,
      pos: item.pos,
      color: item.color,
      sphereRadius: item.sphereRadius,
      showLabel: chosenLabelIdx.has(item.idx),
    }));
  }, [nodes, palette]);

  // Equatorial optical ring
  const ringPts = useMemo(() => {
    const pts: [number, number, number][] = [];
    for (let i = 0; i <= 64; i++) {
      const a = (i / 64) * Math.PI * 2;
      pts.push([Math.cos(a) * 1.12, 0, Math.sin(a) * 1.12]);
    }
    return pts;
  }, []);

  return (
    <group>
      {/* Compound Nucleus */}
      <mesh position={[0, 0, 0]}>
        <icosahedronGeometry args={[0.11, 3]} />
        <meshStandardMaterial
          color={
            candidate.toxicity_alert.severity === "high"
              ? palette.danger
              : palette.bio
          }
          roughness={0.48}
          metalness={0.05}
        />
      </mesh>

      <Html position={[0, 0.17, 0]} center zIndexRange={[10, 0]} style={{ pointerEvents: "none" }}>
        <div
          className="font-serif-editorial whitespace-nowrap rounded px-2 py-0.5 text-[15px]"
          style={{
            backgroundColor: "var(--surface)",
            border: "1px solid var(--border-strong)",
            color: "var(--ink)",
          }}
        >
          {candidate.name}
        </div>
      </Html>

      <Line
        points={ringPts}
        color={palette.wireStrong}
        lineWidth={0.75}
        transparent
        opacity={0.35}
      />

      {/* Top-50 Genes */}
      {placedNodes.map(({ node, pos, color, sphereRadius, showLabel }) => (
        <group key={node.gene}>
          <Line
            points={[[0, 0, 0], pos]}
            color={color}
            lineWidth={showLabel ? 1.0 : 0.55}
            transparent
            opacity={showLabel ? 0.42 : 0.16}
          />
          <mesh
            position={pos}
            onPointerMove={(ev) => {
              ev.stopPropagation();
              const projected = new THREE.Vector3(...pos).project(camera);
              onHover({
                perturbation_id: node.gene,
                name: node.gene,
                modality: node.role.replace(/_/g, " "),
                moa: node.is_szalai_stress ? "Szalai Stress Panel" : "Leading-Edge Gene",
                tau_score: null,
                viability_stress_score: 0,
                screenX: (projected.x * 0.5 + 0.5) * size.width,
                screenY: (-projected.y * 0.5 + 0.5) * size.height,
                isGene: true,
                geneRole: node.role,
                stage1Weight: node.stage1_weight,
                stage2Lfc: node.stage2_lfc,
              });
            }}
            onPointerOut={() => onHover(null)}
          >
            {node.is_szalai_stress ? (
              <octahedronGeometry args={[sphereRadius * 1.15, 0]} />
            ) : (
              <icosahedronGeometry args={[sphereRadius, 2]} />
            )}
            <meshStandardMaterial color={color} roughness={0.5} metalness={0.05} />
          </mesh>
          {showLabel && (
            <Html
              position={[pos[0], pos[1] + sphereRadius + 0.055, pos[2]]}
              center
              zIndexRange={[10, 0]}
              style={{ pointerEvents: "none" }}
            >
              <span
                className="font-mono-tabular whitespace-nowrap rounded px-1 py-0.5 text-[9px] font-medium"
                style={{
                  backgroundColor: "var(--surface)",
                  border: `1px solid ${
                    node.is_szalai_stress
                      ? "var(--accent-danger)"
                      : "var(--border)"
                  }`,
                  color: node.is_szalai_stress
                    ? "var(--accent-danger)"
                    : "var(--ink)",
                }}
              >
                {node.gene}
              </span>
            </Html>
          )}
        </group>
      ))}
    </group>
  );
};

// ---------------------------------------------------------------------------
// Camera Choreography (Smooth-damp Fly-to + Idle Micro-Orbit yielding on drag)
// ---------------------------------------------------------------------------

interface CameraRigProps {
  focusPoint: [number, number, number];
  isCubeMode: boolean;
  plateMode: PlateMode;
}

const CameraRig: React.FC<CameraRigProps> = ({
  focusPoint,
  isCubeMode,
  plateMode,
}) => {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const { camera } = useThree();
  const userInteractingRef = useRef(false);
  const flyTimerRef = useRef(1.1);
  const targetGoalRef = useRef(new THREE.Vector3(0, 0, 0));
  const cameraGoalRef = useRef(new THREE.Vector3(0.4, 0.35, 3.1));

  useEffect(() => {
    flyTimerRef.current = 1.15;
    if (plateMode === "constellation") {
      targetGoalRef.current.set(0.18, 0, 0);
      cameraGoalRef.current.set(0.35, 0.45, 2.85);
    } else if (isCubeMode) {
      targetGoalRef.current.set(-0.08, 0.08, 0);
      cameraGoalRef.current.set(3.65, 2.2, 4.45);
    } else {
      // Shift OrbitControls target slightly right (+0.22 X) so focal cluster sits left of right rail
      const fx = focusPoint[0];
      const fy = focusPoint[1];
      const fz = focusPoint[2];
      targetGoalRef.current.set(fx * 0.42 + 0.18, fy * 0.42, fz * 0.42);
      const dir = new THREE.Vector3(fx + 0.3, fy + 0.25, fz + 1.0).normalize();
      cameraGoalRef.current
        .copy(targetGoalRef.current)
        .addScaledVector(dir, 2.75);
    }
  }, [focusPoint, isCubeMode, plateMode]);

  useFrame((_state, delta) => {
    const dt = Math.min(delta, 0.05);
    if (!controlsRef.current) return;

    if (!userInteractingRef.current && flyTimerRef.current > 0) {
      flyTimerRef.current = Math.max(0, flyTimerRef.current - dt);
      easing.damp3(controlsRef.current.target, targetGoalRef.current, 0.28, dt);
      easing.damp3(camera.position, cameraGoalRef.current, 0.32, dt);
    }
    controlsRef.current.update();
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.06}
      autoRotate={!userInteractingRef.current && flyTimerRef.current <= 0}
      autoRotateSpeed={0.28}
      minDistance={1.1}
      maxDistance={7.0}
      onStart={() => {
        userInteractingRef.current = true;
        flyTimerRef.current = 0;
      }}
      onEnd={() => {
        userInteractingRef.current = false;
      }}
    />
  );
};

// ---------------------------------------------------------------------------
// 2D SVG Fallback Scatter (Zero Crash on WebGL unavailable / context lost)
// ---------------------------------------------------------------------------

const FallbackScatter2D: React.FC<{
  catalog: CatalogResponse;
  decisionCube: DecisionCube | null;
  isCubeMode: boolean;
  topRankById: Map<string, { rank: number; match: MatchResult }>;
  selectedId: string | null;
  safeOnly: boolean;
  onSelect: (pid: string) => void;
  reason: string;
}> = ({
  catalog,
  decisionCube,
  isCubeMode,
  topRankById,
  selectedId,
  safeOnly,
  onSelect,
  reason,
}) => {
  const pts = useMemo(() => {
    const out: {
      pid: string;
      name: string;
      x: number;
      y: number;
      isTop: boolean;
      isSelected: boolean;
      isTox: boolean;
      isCrispr: boolean;
    }[] = [];
    for (let i = 0; i < catalog.n_points; i++) {
      if (isCubeMode && decisionCube && !decisionCube.is_eligible_modality[i]) {
        continue;
      }
      const pid = catalog.perturbation_id[i];
      const stress = catalog.viability_stress_score[i];
      if (safeOnly && stress > 3.0 && !topRankById.has(pid)) continue;
      const rawX = isCubeMode && decisionCube ? decisionCube.x_norm[i] : catalog.x[i];
      const rawY = isCubeMode && decisionCube ? decisionCube.y_norm[i] : catalog.y[i];
      out.push({
        pid,
        name: catalog.name[i],
        x: 300 + rawX * 220,
        y: 220 - rawY * 170,
        isTop: topRankById.has(pid),
        isSelected: pid === selectedId,
        isTox: stress > 3.0,
        isCrispr: catalog.modality[i] === "crispr_knockdown",
      });
    }
    return out;
  }, [catalog, decisionCube, isCubeMode, safeOnly, selectedId, topRankById]);

  return (
    <div className="flex h-full w-full flex-col items-center justify-center p-6">
      <div
        className="mb-3 flex items-center gap-2 rounded px-3 py-1.5 text-[11px]"
        style={{
          backgroundColor: "var(--surface)",
          border: "1px solid var(--border)",
          color: "var(--ink-muted)",
        }}
      >
        <AlertTriangle className="h-3.5 w-3.5" style={{ color: "var(--accent-warn)" }} />
        <span>2D Optical Projection Fallback active ({reason})</span>
      </div>
      <svg
        viewBox="0 0 600 440"
        className="h-full max-h-[520px] w-full max-w-[740px]"
        role="img"
        aria-label="2D PhenoCel Spatial Atlas Projection Fallback"
      >
        <rect
          x="40"
          y="25"
          width="520"
          height="390"
          fill="none"
          stroke="var(--border)"
          strokeWidth="1"
        />
        {isCubeMode && decisionCube && (
          <line
            x1={300 + decisionCube.x_zero_norm * 220}
            y1="25"
            x2={300 + decisionCube.x_zero_norm * 220}
            y2="415"
            stroke="var(--accent-danger)"
            strokeWidth="1"
            strokeDasharray="4 3"
          />
        )}
        {pts.map((p) => (
          <circle
            key={p.pid}
            cx={p.x}
            cy={p.y}
            r={p.isSelected ? 5.5 : p.isTop ? 3.8 : 1.9}
            fill={
              p.isTox
                ? "var(--accent-danger)"
                : p.isTop || p.isSelected
                  ? "var(--accent-bio)"
                  : p.isCrispr
                    ? "var(--ink-muted)"
                    : "var(--ink-subtle)"
            }
            fillOpacity={p.isSelected ? 1 : p.isTop ? 0.9 : 0.35}
            className="cursor-pointer"
            onClick={() => onSelect(p.pid)}
          >
            <title>{p.name}</title>
          </circle>
        ))}
      </svg>
    </div>
  );
};

// ---------------------------------------------------------------------------
// WebGL Error Boundary
// ---------------------------------------------------------------------------

interface ErrorBoundaryProps {
  fallback: (errMsg: string) => React.ReactNode;
  children: React.ReactNode;
}

interface ErrorBoundaryState {
  errorMessage: string | null;
}

class WebGLErrorBoundary extends Component<
  ErrorBoundaryProps,
  ErrorBoundaryState
> {
  state: ErrorBoundaryState = { errorMessage: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { errorMessage: error.message || "WebGL rendering error" };
  }

  render() {
    if (this.state.errorMessage) {
      return this.props.fallback(this.state.errorMessage);
    }
    return this.props.children;
  }
}

// ---------------------------------------------------------------------------
// Main SpatialCanvas Export
// ---------------------------------------------------------------------------

export const SpatialCanvas: React.FC<SpatialCanvasProps> = ({
  catalog,
  activeQuery,
  results,
  queryCoords,
  queryRowIndex,
  diseasePole,
  decisionCube,
  selectedId,
  onSelectPerturbation,
  safeOnly,
  theme,
  plateMode,
  onExitConstellation,
  constellationCandidate,
  constellationNodes,
  elapsedMs,
  loading,
}) => {
  const [hovered, setHovered] = useState<HoveredNodeInfo | null>(null);
  const [contextLost, setContextLost] = useState(false);
  const canvasContainerRef = useRef<HTMLDivElement | null>(null);

  const isCubeMode =
    plateMode === "atlas" &&
    activeQuery.kind === "mode_c" &&
    decisionCube !== null &&
    !decisionCube.all_targets_missing;

  const palette = useMemo(() => getScenePalette(theme), [theme]);

  const { drugRows, crisprRows, idToRow } = useMemo(() => {
    const drugs: number[] = [];
    const crisprs: number[] = [];
    const map = new Map<string, number>();
    if (!catalog) return { drugRows: drugs, crisprRows: crisprs, idToRow: map };
    for (let i = 0; i < catalog.n_points; i++) {
      map.set(catalog.perturbation_id[i], i);
      if (catalog.modality[i] === "crispr_knockdown") {
        crisprs.push(i);
      } else {
        drugs.push(i);
      }
    }
    return { drugRows: drugs, crisprRows: crisprs, idToRow: map };
  }, [catalog]);

  const topRankById = useMemo(() => {
    const map = new Map<string, { rank: number; match: MatchResult }>();
    results.forEach((m, idx) => {
      map.set(m.perturbation_id, { rank: idx + 1, match: m });
    });
    return map;
  }, [results]);

  const arcTargets = useMemo(() => {
    if (!catalog || isCubeMode || plateMode !== "atlas") return [];
    return results
      .slice(0, 15)
      .map((m) => {
        const row = idToRow.get(m.perturbation_id);
        if (row === undefined) return null;
        return {
          id: m.perturbation_id,
          coords: [catalog.x[row], catalog.y[row], catalog.z[row]] as [
            number,
            number,
            number,
          ],
          isToxic: m.toxicity_alert.severity === "high",
          isSelected: m.perturbation_id === selectedId,
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
  }, [catalog, idToRow, isCubeMode, plateMode, results, selectedId]);

  const focusPoint = useMemo<[number, number, number]>(() => {
    if (plateMode === "constellation") return [0, 0, 0];
    if (isCubeMode) return [0, 0, 0];
    if (activeQuery.kind === "mode_a" && queryCoords) return queryCoords;
    if (activeQuery.kind === "mode_b" && diseasePole) return diseasePole.coords;
    return [0, 0, 0];
  }, [activeQuery.kind, diseasePole, isCubeMode, plateMode, queryCoords]);

  const handleCreated = useCallback(
    ({ gl }: { gl: THREE.WebGLRenderer }) => {
      const dom = gl.domElement;
      const onLost = (e: Event) => {
        e.preventDefault();
        setContextLost(true);
      };
      const onRestored = () => {
        setContextLost(false);
      };
      dom.addEventListener("webglcontextlost", onLost, false);
      dom.addEventListener("webglcontextrestored", onRestored, false);
    },
    [],
  );

  const centeringNote = getModalityCenteringNote(catalog?.spatial_meta?.params);
  const plateLabel =
    plateMode === "constellation"
      ? "PLATE 02 · GENE CONSTELLATION"
      : isCubeMode
        ? "PLATE 01 · 3D DECISION CUBE"
        : "PLATE 01 · SPATIAL ATLAS";

  return (
    <div
      ref={canvasContainerRef}
      className="relative h-full w-full select-none overflow-hidden"
      style={{ backgroundColor: "var(--bg)" }}
    >
      {/* Corner Optical Crosshairs (+) — Signature Editorial Plate Framing */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-3 z-10"
      >
        {/* Top-left reticle + plate number */}
        <div
          className="font-mono-tabular absolute top-0 left-0 flex items-center gap-2 text-[9.5px] tracking-widest uppercase"
          style={{ color: "var(--ink-subtle)" }}
        >
          <span>+</span>
          <span>{plateLabel}</span>
          {catalog && (
            <span className="hidden sm:inline">
              · {catalog.context_id}
            </span>
          )}
        </div>

        {/* Top-right reticle + live latency */}
        <div
          className="font-mono-tabular absolute top-0 right-0 flex items-center gap-2 text-[9.5px]"
          style={{ color: "var(--ink-subtle)" }}
        >
          {catalog && (
            <span className="hidden md:inline">
              {catalog.manifest_summary.n_genes.toLocaleString()} genes ·{" "}
              {catalog.context_id === "k562_aligned"
                ? "12,142→1,543 UMI"
                : "1,543 UMI"}
            </span>
          )}
          {elapsedMs !== null && (
            <span style={{ color: "var(--accent-bio)" }}>
              {elapsedMs.toFixed(1)} ms CPU
            </span>
          )}
          <span>+</span>
        </div>

        {/* Bottom-right reticle + shape legend */}
        <div
          className="font-mono-tabular absolute right-0 bottom-0 flex items-center gap-3 text-[9.5px]"
          style={{ color: "var(--ink-subtle)" }}
        >
          {plateMode === "atlas" ? (
            <>
              <span className="hidden items-center gap-1 sm:inline-flex">
                <span
                  className="inline-block h-2 w-2 rounded-full"
                  style={{ backgroundColor: "var(--ink-subtle)" }}
                />
                Small molecule
              </span>
              {catalog && catalog.manifest_summary.n_crispr > 0 && !isCubeMode && (
                <span className="hidden items-center gap-1 sm:inline-flex">
                  <span
                    className="inline-block h-2 w-2 rotate-45"
                    style={{ backgroundColor: "var(--ink-muted)" }}
                  />
                  CRISPRi ({catalog.manifest_summary.n_crispr})
                </span>
              )}
              <span className="hidden items-center gap-1 md:inline-flex">
                <span
                  className="inline-block h-2 w-2 rounded-full"
                  style={{ backgroundColor: "var(--accent-danger)" }}
                />
                Szalai Z&gt;3
              </span>
            </>
          ) : (
            <span className="hidden sm:inline">
              Top-50 leading-edge genes · Fibonacci geodesic sphere
            </span>
          )}
          <span>+</span>
        </div>
      </div>

      {/* PLATE 02 Back Banner */}
      {plateMode === "constellation" && constellationCandidate && (
        <div className="absolute top-12 left-4 z-20 flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onExitConstellation}
            className="flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[11.5px] font-medium transition-colors hover:border-[var(--border-strong)]"
            style={{
              backgroundColor: "var(--surface)",
              border: "1px solid var(--border-strong)",
              color: "var(--ink)",
              boxShadow: "var(--shadow-editorial)",
            }}
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>Back to PLATE 01 Spatial Atlas</span>
          </button>
          <span
            className="font-mono-tabular rounded-md px-2.5 py-1.5 text-[10.5px]"
            style={{
              backgroundColor: "var(--surface)",
              border: "1px solid var(--border)",
              color: "var(--ink-muted)",
            }}
          >
            {constellationCandidate.name} · {constellationNodes.length} genes ·
            Top-10 labeled
          </span>
        </div>
      )}

      {/* Mode B Approximate Projection Disclosure Pill */}
      {plateMode === "atlas" && activeQuery.kind === "mode_b" && diseasePole && (
        <div
          className="font-mono-tabular pointer-events-none absolute top-22 left-4 z-10 hidden max-w-md rounded px-2 py-1 text-[9.5px] sm:block"
          style={{
            backgroundColor: "var(--surface)",
            border: "1px solid var(--border)",
            color: "var(--ink-subtle)",
          }}
        >
          {diseasePole.disclosure}
        </div>
      )}

      {/* Main 3D WebGL Viewport (or Graceful 2D Fallback) */}
      {!catalog ? (
        <div
          className="flex h-full w-full flex-col items-center justify-center gap-2 text-[12px]"
          style={{ color: "var(--ink-muted)" }}
        >
          <span className="font-mono-tabular animate-pulse">
            Loading Spatial Atlas coordinates…
          </span>
        </div>
      ) : contextLost ? (
        <FallbackScatter2D
          catalog={catalog}
          decisionCube={decisionCube}
          isCubeMode={isCubeMode}
          topRankById={topRankById}
          selectedId={selectedId}
          safeOnly={safeOnly}
          onSelect={onSelectPerturbation}
          reason="WebGL context lost"
        />
      ) : (
        <WebGLErrorBoundary
          fallback={(errMsg) => (
            <FallbackScatter2D
              catalog={catalog}
              decisionCube={decisionCube}
              isCubeMode={isCubeMode}
              topRankById={topRankById}
              selectedId={selectedId}
              safeOnly={safeOnly}
              onSelect={onSelectPerturbation}
              reason={errMsg}
            />
          )}
        >
          <Canvas
            dpr={[1, 2]}
            camera={{ position: [0.4, 0.35, 3.0], fov: 42, near: 0.05, far: 50 }}
            gl={{ antialias: true, alpha: false, powerPreference: "high-performance" }}
            onCreated={handleCreated}
            onPointerMissed={() => setHovered(null)}
          >
            <color attach="background" args={[palette.bg]} />
            <ambientLight intensity={0.68} />
            <directionalLight position={[3, 6, 4]} intensity={0.85} />
            <directionalLight position={[-3, -2, -3]} intensity={0.25} />

            <CameraRig
              focusPoint={focusPoint}
              isCubeMode={isCubeMode}
              plateMode={plateMode}
            />

            {plateMode === "constellation" && constellationCandidate ? (
              <GeneConstellationScene
                candidate={constellationCandidate}
                nodes={constellationNodes}
                theme={theme}
                onHover={setHovered}
              />
            ) : (
              <>
                <ModalityInstancedLayer
                  catalog={catalog}
                  rowIndices={drugRows}
                  geometryType="drug"
                  decisionCube={decisionCube}
                  topRankById={topRankById}
                  selectedId={selectedId}
                  queryRowIndex={queryRowIndex}
                  safeOnly={safeOnly}
                  isCubeMode={isCubeMode}
                  theme={theme}
                  onSelect={onSelectPerturbation}
                  onHover={setHovered}
                />
                <ModalityInstancedLayer
                  catalog={catalog}
                  rowIndices={crisprRows}
                  geometryType="crispr"
                  decisionCube={decisionCube}
                  topRankById={topRankById}
                  selectedId={selectedId}
                  queryRowIndex={queryRowIndex}
                  safeOnly={safeOnly}
                  isCubeMode={isCubeMode}
                  theme={theme}
                  onSelect={onSelectPerturbation}
                  onHover={setHovered}
                />

                {/* Mode A Connectivity Arcs */}
                {activeQuery.kind === "mode_a" && queryCoords && !isCubeMode && (
                  <ConnectivityArcs
                    origin={queryCoords}
                    targets={arcTargets}
                    theme={theme}
                    isDiseaseReversal={false}
                  />
                )}

                {/* Mode B Disease Pole + Antiparallel Reversal Arcs */}
                {activeQuery.kind === "mode_b" && diseasePole && !isCubeMode && (
                  <>
                    <DiseasePoleMarker
                      pole={diseasePole}
                      theme={theme}
                      label={activeQuery.label}
                    />
                    <ConnectivityArcs
                      origin={diseasePole.coords}
                      targets={arcTargets}
                      theme={theme}
                      isDiseaseReversal
                    />
                  </>
                )}

                {/* Mode C Architectural Decision Cube */}
                {isCubeMode && decisionCube && (
                  <DecisionCubeFrame cube={decisionCube} theme={theme} />
                )}
              </>
            )}
          </Canvas>
        </WebGLErrorBoundary>
      )}

      {/* Subtle Loading Indicator */}
      {loading && (
        <div
          className="font-mono-tabular pointer-events-none absolute top-11 right-4 z-20 rounded px-2 py-0.5 text-[10px]"
          style={{
            backgroundColor: "var(--surface)",
            border: "1px solid var(--border)",
            color: "var(--accent-bio)",
          }}
        >
          Scoring dual space…
        </div>
      )}

      {/* A6b Hover Optical Crosshair + Hairline Leader Callout */}
      {hovered && (() => {
        const containerWidth =
          canvasContainerRef.current?.clientWidth ?? window.innerWidth;
        const containerHeight =
          canvasContainerRef.current?.clientHeight ?? window.innerHeight;
        const tooltipLeft = Math.max(
          12,
          Math.min(hovered.screenX, Math.max(12, containerWidth - 252)),
        );
        const tooltipTop = Math.max(
          12,
          Math.min(hovered.screenY, Math.max(12, containerHeight - 140)),
        );
        return (
        <div
          className="pointer-events-none absolute z-30"
          style={{
            left: `${tooltipLeft}px`,
            top: `${tooltipTop}px`,
          }}
        >
          <div className="relative -translate-x-2 -translate-y-2">
            <Crosshair
              className="h-4 w-4"
              style={{ color: "var(--accent-bio)" }}
              strokeWidth={1.25}
            />
            <div
              className="mt-1 ml-3 w-56 rounded-md p-2 text-[11px]"
              style={{
                backgroundColor: "var(--surface)",
                border: "1px solid var(--border-strong)",
                boxShadow: "var(--shadow-editorial)",
              }}
            >
              <div className="flex items-baseline justify-between gap-2">
                <span className="truncate font-semibold">{hovered.name}</span>
                <span
                  className="font-mono-tabular shrink-0 text-[9.5px] uppercase"
                  style={{ color: "var(--ink-subtle)" }}
                >
                  {hovered.modality === "crispr_knockdown"
                    ? "CRISPRi"
                    : hovered.modality === "small_molecule"
                      ? "Drug"
                      : hovered.modality}
                </span>
              </div>
              {hovered.moa && (
                <div
                  className="mt-0.5 truncate text-[10px]"
                  style={{ color: "var(--ink-muted)" }}
                >
                  {hovered.moa}
                </div>
              )}
              <div
                className="font-mono-tabular mt-1.5 flex items-center gap-3 border-t pt-1 text-[10px]"
                style={{ borderColor: "var(--border)" }}
              >
                {hovered.isGene ? (
                  <>
                    <span>w₁={formatNumber(hovered.stage1Weight, 3)}</span>
                    <span>LFC={formatNumber(hovered.stage2Lfc, 2)}</span>
                  </>
                ) : (
                  <>
                    <span>
                      τ={hovered.tau_score !== null ? formatNumber(hovered.tau_score, 1) : "—"}
                    </span>
                    <span
                      style={{
                        color:
                          hovered.viability_stress_score > 3.0
                            ? "var(--accent-danger)"
                            : hovered.viability_stress_score > 2.0
                              ? "var(--accent-warn)"
                              : "var(--ink-muted)",
                      }}
                    >
                      Z={formatNumber(hovered.viability_stress_score, 2)}
                    </span>
                  </>
                )}
              </div>
            </div>
          </div>
        </div>
        );
      })()}

      {/* Subtle modality_centering Legend Micro-Note (A4 — non-overlapping top-right) */}
      {centeringNote && plateMode === "atlas" && !isCubeMode && (
        <div
          className="font-mono-tabular pointer-events-none absolute top-[46px] right-4 z-10 hidden max-w-[330px] rounded px-2 py-0.5 text-right text-[9px] leading-snug xl:block"
          style={{
            backgroundColor: "var(--surface)",
            border: "1px solid var(--border)",
            color: "var(--ink-subtle)",
          }}
        >
          {centeringNote}
        </div>
      )}
    </div>
  );
};
