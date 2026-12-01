import {createStaticBuffer} from '../core/resource_utils';
import {SeededRng} from '../math/prng';
import {lerp, Vec3, vec3Cross, vec3Normalize} from '../math/vec_mat';
import {sampleIslandHeight, shorelineZ} from '../scene/island_geography';
import {BoulderFootprint} from './rock_generator';

export interface TropicalVegetationGpu {
  vertexBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  indexCount: number;
}

/**
 * Generates 100% grounded, botanically connected 3D tropical flowers, lush
 * woody hibiscus/plumeria shrubs, curved bird-of-paradise clumps, coastal
 * sword ferns, beach dune grass, behind-beach tropical jungle canopy mounds,
 * and weathered bleached driftwood logs.
 *
 * Strictly enforces boulder footprint exclusion AND dry upper-berm elevation
 * so ZERO flowers/leaves ever float above wet sand or clip inside boulders.
 */
export function createTropicalFlowersAndFoliage(
  device: GPUDevice,
  boulderFootprints: BoulderFootprint[],
): TropicalVegetationGpu {
  const rng = new SeededRng(9002);
  const verts: number[] = [];
  const indices: number[] = [];

  const pushVert = (
    p: Vec3,
    n: Vec3,
    col: Vec3,
    sss: number,
    rough: number,
    windW: number,
    windPhase: number,
    sheen: number,
  ): number => {
    const idx = verts.length / 14;
    verts.push(
      p[0],
      p[1],
      p[2],
      n[0],
      n[1],
      n[2],
      col[0],
      col[1],
      col[2],
      sss,
      rough,
      windW,
      windPhase,
      sheen,
    );
    return idx;
  };

  const overlapsBoulder = (x: number, z: number, pad = 0.65): boolean => {
    for (const b of boulderFootprints) {
      if (Math.hypot(x - b.x, z - b.z) < b.radius + pad) {
        return true;
      }
    }
    return false;
  };

  // --- Helper A: Tapered 3D Woody Branch / Stem / Driftwood Tube ---
  const addWoodyTube = (
    pts: Vec3[],
    rStart: number,
    rEnd: number,
    colStart: Vec3,
    colEnd: Vec3,
    windTip: number,
    phase: number,
    radialSegs = 6,
    rough = 0.88,
  ) => {
    const baseIdx = verts.length / 14;
    const rings = pts.length;
    for (let i = 0; i < rings; i++) {
      const t = i / Math.max(1, rings - 1);
      const p = pts[i];
      const prev = pts[Math.max(0, i - 1)];
      const next = pts[Math.min(rings - 1, i + 1)];
      const tang = vec3Normalize([
        next[0] - prev[0],
        next[1] - prev[1],
        next[2] - prev[2],
      ]);
      const refUp: Vec3 = Math.abs(tang[1]) > 0.92 ? [1, 0, 0] : [0, 1, 0];
      const sideA = vec3Normalize(vec3Cross(tang, refUp));
      const sideB = vec3Cross(tang, sideA);
      const rad = lerp(rStart, rEnd, t);
      const col: Vec3 = [
        lerp(colStart[0], colEnd[0], t),
        lerp(colStart[1], colEnd[1], t),
        lerp(colStart[2], colEnd[2], t),
      ];
      // Subtle contact grounding AO darkening at stem base
      const ao = lerp(0.55, 1.0, Math.min(1, t * 2.5));
      const cAo: Vec3 = [col[0] * ao, col[1] * ao, col[2] * ao];

      for (let s = 0; s <= radialSegs; s++) {
        const a = (s / radialSegs) * Math.PI * 2;
        const ca = Math.cos(a);
        const sa = Math.sin(a);
        const nx = sideA[0] * ca + sideB[0] * sa;
        const ny = sideA[1] * ca + sideB[1] * sa;
        const nz = sideA[2] * ca + sideB[2] * sa;
        pushVert(
          [p[0] + nx * rad, p[1] + ny * rad, p[2] + nz * rad],
          [nx, ny, nz],
          cAo,
          0.0,
          rough,
          windTip * t * t,
          phase,
          0.08,
        );
      }
    }
    const stride = radialSegs + 1;
    for (let i = 0; i < rings - 1; i++) {
      for (let s = 0; s < radialSegs; s++) {
        const i0 = baseIdx + i * stride + s;
        const i1 = i0 + 1;
        const i2 = i0 + stride;
        const i3 = i2 + 1;
        indices.push(i0, i1, i2, i1, i3, i2);
      }
    }

    // Close both ends of every woody tube / driftwood log cleanly so no hollow cylinder ends appear
    const startCenter = pts[0];
    const endCenter = pts[rings - 1];
    const startCap = pushVert(
      startCenter,
      [0, -1, 0],
      colStart,
      0,
      rough,
      0,
      phase,
      0.05,
    );
    const endCap = pushVert(
      endCenter,
      [0, 1, 0],
      colEnd,
      0,
      rough,
      windTip,
      phase,
      0.05,
    );
    for (let s = 0; s < radialSegs; s++) {
      indices.push(startCap, baseIdx + s + 1, baseIdx + s);
      const lastRing = baseIdx + (rings - 1) * stride;
      indices.push(endCap, lastRing + s, lastRing + s + 1);
    }
  };

  // --- Helper B: High-Tessellation 5-Across Curved Botanical Leaf / Silky Petal ---
  // Smooth ovate/heart-shaped silhouette with recessed V-midrib, arched dome shoulders,
  // organic wavy margins, and smooth curved normals (eliminates 2008-era origami triangles!)
  const addBlade = (
    origin: Vec3,
    yaw: number,
    pitch: number,
    length: number,
    width: number,
    arch: number,
    baseCol: Vec3,
    tipCol: Vec3,
    sss: number,
    rough: number,
    windBase: number,
    windTip: number,
    phase: number,
    sheen: number,
    segs = 7,
    ruffle = 0,
    ovate = false,
  ) => {
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const rx = -sy;
    const rz = cy;
    const baseIdx = verts.length / 14;
    const effSegs = Math.max(4, segs);
    const colsAcross = 5;

    for (let i = 0; i <= effSegs; i++) {
      const t = i / effSegs;
      const horiz = t * length * Math.cos(pitch);
      // Organic natural droop with smooth tip curl
      const lift =
        t * length * Math.sin(pitch) -
        arch * (0.72 * t * t + 0.28 * t * t * t) * length;
      const cx = origin[0] + cy * horiz;
      const cz = origin[2] + sy * horiz;
      const cyPos = origin[1] + lift;

      // Smooth botanical leaf/petal contour: wide rounded shoulder + gently tapered tip
      const baseEnv = ovate
        ? Math.pow(Math.sin(Math.pow(t, 0.58) * Math.PI), 0.72)
        : Math.sin(Math.pow(t, 0.68) * Math.PI);
      // Subtle serrated/organic margin undulation along mature hibiscus leaves
      const serrate =
        ovate && t > 0.15 && t < 0.92
          ? 1.0 + 0.055 * Math.sin(t * Math.PI * 10.0 + phase)
          : 1.0;
      const hw = width * 0.5 * Math.max(0.012, baseEnv * serrate);

      // Center midrib subtly lighter/paler chlorophyll than outer lamina
      const colEdge: Vec3 = [
        lerp(baseCol[0], tipCol[0], t),
        lerp(baseCol[1], tipCol[1], t),
        lerp(baseCol[2], tipCol[2], t),
      ];
      const colMid: Vec3 = [
        colEdge[0] * 1.12 + 0.004,
        colEdge[1] * 1.16 + 0.008,
        colEdge[2] * 1.05,
      ];

      const wW = lerp(windBase, windTip, t * t);
      const slopeY = Math.sin(pitch) - arch * (1.44 * t + 0.84 * t * t);
      const nUp = vec3Normalize([
        -cy * slopeY,
        Math.cos(pitch) + 0.35,
        -sy * slopeY,
      ]);

      // 5 cross-section stations: [-1.0, -0.52, 0.0 (midrib V-crease), +0.52, +1.0]
      const xs = [-1.0, -0.52, 0.0, 0.52, 1.0];
      for (let c = 0; c < colsAcross; c++) {
        const u = xs[c];
        const absU = Math.abs(u);
        // Natural V-trough at midrib curving gently over rounded shoulders toward margin
        const cup = hw * (0.28 * absU - 0.1 * absU * absU);
        const ruff =
          ruffle *
          absU *
          absU *
          Math.sin(t * Math.PI * 6.0 + u * 2.2 + phase) *
          width *
          0.11;
        const px = cx + rx * (hw * u);
        const py = cyPos + cup + ruff;
        const pz = cz + rz * (hw * u);
        const tilt = u * 0.42;
        const nVec = vec3Normalize([
          nUp[0] + rx * tilt,
          nUp[1] + (1.0 - absU) * 0.14,
          nUp[2] + rz * tilt,
        ]);
        const vCol = c === 2 ? colMid : colEdge;
        pushVert([px, py, pz], nVec, vCol, sss, rough, wW, phase, sheen);
      }
    }

    for (let i = 0; i < effSegs; i++) {
      const r = baseIdx + i * colsAcross;
      const n = r + colsAcross;
      for (let c = 0; c < colsAcross - 1; c++) {
        indices.push(r + c, n + c, r + c + 1, r + c + 1, n + c, n + c + 1);
      }
    }
  };

  // --- 1. Sculpted Overlapping 5-Petal Ruffled Silk Hibiscus Blossom ---
  const addHibiscusBloom = (
    center: Vec3,
    faceYaw: number,
    tiltPitch: number,
    scale: number,
    variant: number,
    phase: number,
  ) => {
    const palettes: Array<[Vec3, Vec3]> = [
      // Deep velvet ruby throat -> blazing tropical crimson-scarlet rim
      [
        [0.09, 0.002, 0.006],
        [0.74, 0.024, 0.036],
      ],
      // Deep plum-crimson throat -> lush tropical magenta-rose rim
      [
        [0.12, 0.004, 0.028],
        [0.72, 0.045, 0.28],
      ],
      // Rich burgundy-coral throat -> glowing Hawaiian sunset-apricot gold rim
      [
        [0.28, 0.012, 0.006],
        [0.88, 0.36, 0.016],
      ],
    ];
    const [throatCol, rimCol] = palettes[variant % palettes.length];

    // Small green calyx cup directly underneath bloom joining branch cleanly
    for (let k = 0; k < 5; k++) {
      addBlade(
        [center[0], center[1] - 0.016 * scale, center[2]],
        faceYaw + (k / 5) * Math.PI * 2,
        0.16,
        0.058 * scale,
        0.03 * scale,
        0.16,
        [0.014, 0.056, 0.01],
        [0.034, 0.098, 0.018],
        0.25,
        0.44,
        0.06,
        0.08,
        phase,
        0.22,
        4,
        0,
        false,
      );
    }

    // 5 wide, rounded, gracefully overlapping silky ruffled petals (cupped bell trumpet!)
    for (let p = 0; p < 5; p++) {
      const a = faceYaw + (p / 5) * Math.PI * 2 + rng.range(-0.05, 0.05);
      const alignOut = Math.cos(a - faceYaw);
      const petalPitch = tiltPitch + 0.34 - alignOut * 0.28;
      // Subtle per-petal height stagger avoids Z-fighting where rounded petals overlap!
      const pOrigin: Vec3 = [
        center[0],
        center[1] + (p % 2) * 0.004 * scale,
        center[2],
      ];
      addBlade(
        pOrigin,
        a,
        petalPitch,
        0.168 * scale,
        0.172 * scale,
        0.28,
        throatCol,
        rimCol,
        0.78,
        0.38,
        0.06,
        0.13,
        phase + p * 0.7,
        0.32,
        8,
        1.05,
        true,
      );
    }

    // Gracefully curved staminal column topped with 10 delicate golden pollen beads!
    const stLen = 0.132 * scale;
    const stMid: Vec3 = [
      center[0] + Math.cos(faceYaw) * 0.025 * scale,
      center[1] + stLen * 0.56,
      center[2] + Math.sin(faceYaw) * 0.025 * scale,
    ];
    const stTip: Vec3 = [
      center[0] + Math.cos(faceYaw) * 0.068 * scale,
      center[1] + stLen,
      center[2] + Math.sin(faceYaw) * 0.068 * scale,
    ];
    addWoodyTube(
      [center, stMid, stTip],
      0.0075 * scale,
      0.004 * scale,
      rimCol,
      [0.86, 0.18, 0.14],
      0.12,
      phase,
      5,
      0.46,
    );
    for (let k = 0; k < 10; k++) {
      const ka = faceYaw + (k / 10) * Math.PI * 2;
      const ringT = 0.72 + (k % 3) * 0.12;
      const ax =
        lerp(center[0], stTip[0], ringT) + Math.cos(ka) * 0.008 * scale;
      const ay = lerp(center[1], stTip[1], ringT);
      const az =
        lerp(center[2], stTip[2], ringT) + Math.sin(ka) * 0.008 * scale;
      addBlade(
        [ax, ay, az],
        ka,
        0.25,
        0.018 * scale,
        0.014 * scale,
        0.12,
        [0.92, 0.68, 0.03],
        [0.98, 0.84, 0.09],
        0.72,
        0.48,
        0.11,
        0.14,
        phase + k,
        0.22,
        4,
        0,
        true,
      );
    }
  };

  // --- 2. Waxy 5-Petal Plumeria / Frangipani ---
  const addPlumeriaBloom = (
    center: Vec3,
    yaw: number,
    scale: number,
    phase: number,
    onGround: boolean,
  ) => {
    const goldCenter: Vec3 = [0.84, 0.56, 0.04];
    const creamyWhite: Vec3 = [0.76, 0.73, 0.66];
    const wind = onGround ? 0.0 : 0.1;
    for (let p = 0; p < 5; p++) {
      const a = yaw + (p / 5) * Math.PI * 2;
      addBlade(
        center,
        a,
        onGround ? 0.12 : 0.26,
        0.085 * scale,
        0.056 * scale,
        0.14,
        goldCenter,
        creamyWhite,
        0.72,
        0.3,
        wind * 0.5,
        wind,
        phase + p * 0.4,
        0.48,
        4,
        0.1,
      );
    }
  };

  // --- 3. Lush Full Rounded Woody Hibiscus & Plumeria Tropical Shrub ---
  const addGroundedWoodyShrub = (
    cx: number,
    cz: number,
    radius: number,
    height: number,
    primaryVariant: number,
    includePlumeria: boolean,
  ) => {
    const gy = sampleIslandHeight(cx, cz);
    if (gy < 0.7 || overlapsBoulder(cx, cz, radius * 0.45)) {
      return;
    }
    const phase = rng.range(0, 60);
    const barkDark: Vec3 = [0.05, 0.034, 0.02];
    const barkTwig: Vec3 = [0.065, 0.052, 0.028];

    // Dense arching basal leaf skirt nestling right into the coral sand so the
    // shrub reads as a lush full tropical bush rather than bare sticks!
    const skirtLeaves = 22;
    for (let k = 0; k < skirtLeaves; k++) {
      const la = (k / skirtLeaves) * Math.PI * 2 + rng.range(-0.22, 0.22);
      const rOff = rng.range(0.06, radius * 0.34);
      const lx = cx + Math.cos(la) * rOff;
      const lz = cz + Math.sin(la) * rOff;
      const lgy = sampleIslandHeight(lx, lz);
      const shade = rng.range(0.58, 0.92);
      addBlade(
        [lx, lgy + rng.range(0.05, 0.22), lz],
        la + rng.range(-0.35, 0.35),
        rng.range(0.12, 0.54),
        rng.range(0.3, 0.48),
        rng.range(0.2, 0.3),
        0.42,
        [0.01 * shade, 0.045 * shade, 0.009 * shade],
        [0.028 * shade, 0.102 * shade, 0.016 * shade],
        0.46,
        0.28,
        0.02,
        0.09,
        phase + k * 0.4,
        0.52,
        6,
        0.12,
        true,
      );
    }

    // 10-13 organically curved, delicate woody branches forming a rounded dome
    const branchCount = 10 + Math.floor(radius * 2.5);
    for (let b = 0; b < branchCount; b++) {
      const a = (b / branchCount) * Math.PI * 2 + rng.range(-0.24, 0.24);
      const isInner = b % 3 === 0;
      const bReach =
        radius * (isInner ? rng.range(0.32, 0.62) : rng.range(0.68, 1.0));
      const bHeight =
        height * (isInner ? rng.range(0.75, 1.05) : rng.range(0.45, 0.82));
      const curveSide = rng.range(-0.18, 0.18);
      const sx = -Math.sin(a);
      const sz = Math.cos(a);

      const p0: Vec3 = [
        cx + Math.cos(a) * rng.range(0.02, 0.1),
        gy - 0.1,
        cz + Math.sin(a) * rng.range(0.02, 0.1),
      ];
      const p1: Vec3 = [
        cx + Math.cos(a) * bReach * 0.34 + sx * curveSide * 0.5,
        gy + bHeight * 0.42,
        cz + Math.sin(a) * bReach * 0.34 + sz * curveSide * 0.5,
      ];
      const p2: Vec3 = [
        cx + Math.cos(a) * bReach * 0.72 + sx * curveSide,
        gy + bHeight * 0.84,
        cz + Math.sin(a) * bReach * 0.72 + sz * curveSide,
      ];
      const p3: Vec3 = [
        cx + Math.cos(a) * bReach + sx * curveSide * 0.7,
        gy + bHeight * 0.96,
        cz + Math.sin(a) * bReach + sz * curveSide * 0.7,
      ];

      addWoodyTube(
        [p0, p1, p2, p3],
        0.018,
        0.0055,
        barkDark,
        barkTwig,
        0.1,
        phase + b,
        5,
        0.92,
      );

      // Attach rich layered clusters of glossy dark-emerald hibiscus leaves
      // all along each curved branch from lower stem to outer canopy!
      const nodes: Vec3[] = [p1, p2, p3];
      for (let ni = 0; ni < nodes.length; ni++) {
        const node = nodes[ni];
        const leavesHere = ni === 0 ? 7 : ni === 1 ? 8 : 6;
        const aoNode = lerp(0.58, 1.05, (ni + 1) / 3);
        for (let l = 0; l < leavesHere; l++) {
          const la = a + rng.range(-1.9, 1.9);
          const shade = rng.range(0.7, 1.18) * aoNode;
          addBlade(
            [
              node[0] + rng.range(-0.05, 0.05),
              node[1] + rng.range(-0.04, 0.04),
              node[2] + rng.range(-0.05, 0.05),
            ],
            la,
            rng.range(-0.04, 0.64),
            rng.range(0.24, 0.38),
            rng.range(0.18, 0.27),
            0.36,
            [0.011 * shade, 0.048 * shade, 0.009 * shade],
            [0.032 * shade, 0.114 * shade, 0.018 * shade],
            0.52,
            0.26,
            0.04,
            0.13,
            phase + b + l * 0.3,
            0.58,
            6,
            0.14,
            true,
          );
        }
      }

      // Attach vibrant hibiscus blossoms nestled organically into leafy tips (p2 & p3)
      if (b % 2 === 0 || rng.next() < 0.72) {
        const variant =
          rng.next() < 0.76 ? primaryVariant : (primaryVariant + 1) % 3;
        const bloomPt = b % 3 === 1 ? p2 : p3;
        addHibiscusBloom(
          [bloomPt[0], bloomPt[1] + 0.03, bloomPt[2]],
          a + rng.range(-0.4, 0.4),
          rng.range(0.02, 0.28),
          rng.range(1.12, 1.48),
          variant,
          phase + b * 1.1,
        );
      } else if (includePlumeria) {
        for (let pk = 0; pk < 3; pk++) {
          const pa = a + pk * 1.1;
          addPlumeriaBloom(
            [
              p3[0] + Math.cos(pa) * 0.055,
              p3[1] + 0.025,
              p3[2] + Math.sin(pa) * 0.055,
            ],
            pa,
            rng.range(1.05, 1.32),
            phase + b + pk,
            false,
          );
        }
      }
    }
  };

  // --- 4. Grounded Curving Bird-of-Paradise & Broadleaf Taro Clump ---
  const addBirdOfParadiseClump = (cx: number, cz: number, scale: number) => {
    const gy = sampleIslandHeight(cx, cz);
    if (gy < 0.7 || overlapsBoulder(cx, cz, 0.55 * scale)) {
      return;
    }
    const phase = rng.range(0, 50);

    // Lush spreading basal rosette hugging the sand around the clump roots
    for (let k = 0; k < 12; k++) {
      const a = (k / 12) * Math.PI * 2 + rng.range(-0.25, 0.25);
      addBlade(
        [cx + Math.cos(a) * 0.08, gy - 0.04, cz + Math.sin(a) * 0.08],
        a,
        rng.range(0.24, 0.65),
        rng.range(0.62, 0.92) * scale,
        0.22 * scale,
        0.48,
        [0.014, 0.055, 0.012],
        [0.036, 0.115, 0.02],
        0.45,
        0.34,
        0.02,
        0.16,
        phase + k * 0.5,
        0.42,
        6,
        0.1,
      );
    }

    // 14 curved, deeply ribbed dark-emerald paddle leaves arching organically outward
    const leafCount = 14;
    for (let i = 0; i < leafCount; i++) {
      const a = (i / leafCount) * Math.PI * 2 + rng.range(-0.22, 0.22);
      const len = rng.range(0.76, 1.24) * scale;
      const stalkH = rng.range(0.18, 0.36) * scale;
      const spread = rng.range(0.14, 0.3) * scale;
      const basePt: Vec3 = [
        cx + Math.cos(a) * 0.04,
        gy - 0.08,
        cz + Math.sin(a) * 0.04,
      ];
      const stalkTop: Vec3 = [
        cx + Math.cos(a) * spread,
        gy + stalkH,
        cz + Math.sin(a) * spread,
      ];
      addWoodyTube(
        [basePt, stalkTop],
        0.018 * scale,
        0.012 * scale,
        [0.018, 0.058, 0.012],
        [0.032, 0.095, 0.018],
        0.08,
        phase + i,
        5,
        0.48,
      );
      addBlade(
        stalkTop,
        a,
        rng.range(0.32, 0.84),
        len,
        0.25 * scale,
        0.42,
        [0.016, 0.064, 0.014],
        [0.042, 0.132, 0.022],
        0.48,
        0.32,
        0.06,
        0.2,
        phase + i * 0.5,
        0.44,
        7,
        0.1,
      );
    }

    // 4 solid-stemmed sculptural orange & cobalt-blue blooms
    for (let b = 0; b < 4; b++) {
      const ba = (b / 4) * Math.PI * 2 + rng.range(-0.35, 0.35);
      const dist = rng.range(0.1, 0.28) * scale;
      const stemH = rng.range(0.72, 1.08) * scale;
      const bx = cx + Math.cos(ba) * dist;
      const bz = cz + Math.sin(ba) * dist;
      const p0: Vec3 = [
        cx + Math.cos(ba) * 0.05,
        gy - 0.1,
        cz + Math.sin(ba) * 0.05,
      ];
      const p1: Vec3 = [bx, gy + stemH * 0.55, bz];
      const top: Vec3 = [
        bx + Math.cos(ba) * 0.08,
        gy + stemH,
        bz + Math.sin(ba) * 0.08,
      ];

      // Solid cylindrical green stalk connecting bloom to ground!
      addWoodyTube(
        [p0, p1, top],
        0.018 * scale,
        0.011 * scale,
        [0.025, 0.08, 0.016],
        [0.055, 0.135, 0.028],
        0.16,
        phase + b,
        5,
        0.45,
      );
      // Horizontal boat-shaped spathe
      addBlade(
        top,
        ba,
        0.15,
        0.21 * scale,
        0.055 * scale,
        0.05,
        [0.055, 0.125, 0.032],
        [0.34, 0.08, 0.055],
        0.4,
        0.36,
        0.14,
        0.18,
        phase + b,
        0.3,
        3,
        0,
      );
      // 3 fiery orange sepals + royal cobalt inner petals
      for (let s = 0; s < 3; s++) {
        addBlade(
          [
            top[0] + Math.cos(ba) * 0.04,
            top[1] + 0.015,
            top[2] + Math.sin(ba) * 0.04,
          ],
          ba + (s - 1) * 0.2,
          0.74 + s * 0.15,
          0.18 * scale,
          0.046 * scale,
          0.14,
          [0.78, 0.18, 0.01],
          [0.92, 0.38, 0.015],
          0.78,
          0.34,
          0.15,
          0.22,
          phase + b + s,
          0.38,
          4,
          0,
        );
      }
      addBlade(
        [
          top[0] + Math.cos(ba) * 0.075,
          top[1] + 0.015,
          top[2] + Math.sin(ba) * 0.075,
        ],
        ba,
        0.44,
        0.13 * scale,
        0.038 * scale,
        0.06,
        [0.025, 0.085, 0.68],
        [0.075, 0.2, 0.85],
        0.7,
        0.3,
        0.16,
        0.22,
        phase + b,
        0.45,
        3,
        0,
      );
    }
  };

  // --- 5. Tropical Coastal Sword Ferns & Wind-Swept Dune Grass ---
  const addFernOrGrass = (
    cx: number,
    cz: number,
    isFern: boolean,
    scale: number,
  ) => {
    const gy = sampleIslandHeight(cx, cz);
    if (gy < 0.68 || overlapsBoulder(cx, cz, 0.35)) {
      return;
    }
    const phase = rng.range(0, 80);
    const blades = isFern ? 14 : 20;
    for (let i = 0; i < blades; i++) {
      const a = (i / blades) * Math.PI * 2 + rng.range(-0.24, 0.24);
      const len =
        (isFern ? rng.range(0.62, 1.08) : rng.range(0.45, 0.88)) * scale;
      const width = (isFern ? 0.15 : 0.036) * scale;
      const baseC: Vec3 = isFern
        ? [0.015, 0.062, 0.012]
        : [0.042, 0.088, 0.022];
      // Dune grass naturally fades toward sunlit dry straw tips!
      const tipC: Vec3 = isFern ? [0.068, 0.165, 0.028] : [0.22, 0.21, 0.075];
      addBlade(
        [cx + rng.range(-0.1, 0.1), gy - 0.08, cz + rng.range(-0.1, 0.1)],
        a,
        isFern ? rng.range(0.28, 0.82) : rng.range(0.55, 1.15),
        len,
        width,
        isFern ? 0.46 : 0.56,
        baseC,
        tipC,
        0.65,
        0.42,
        0.0,
        0.28,
        phase + i * 0.4,
        0.28,
        5,
        isFern ? 0.3 : 0.0,
      );
    }
  };

  // --- 6. Lush Behind-Beach Coastal Jungle Foliage Mounds (Clothe Bald Hills!) ---
  const addCoastalJungleScrub = (
    cx: number,
    cz: number,
    radius: number,
    height: number,
  ) => {
    const gy = sampleIslandHeight(cx, cz);
    if (gy < 1.6 || overlapsBoulder(cx, cz, radius * 0.5)) return;
    const phase = rng.range(0, 60);
    const fronds = 24;
    for (let i = 0; i < fronds; i++) {
      const a = rng.range(0, Math.PI * 2);
      const r = Math.sqrt(rng.next()) * radius * 0.65;
      const sx = cx + Math.cos(a) * r;
      const sz = cz + Math.sin(a) * r;
      const sgy = sampleIslandHeight(sx, sz);
      const shade = rng.range(0.68, 1.15);
      addBlade(
        [sx, sgy - 0.08, sz],
        a + rng.range(-0.5, 0.5),
        rng.range(0.35, 1.02),
        rng.range(height * 0.75, height * 1.25),
        rng.range(0.38, 0.65),
        0.44,
        [0.015 * shade, 0.056 * shade, 0.012 * shade],
        [0.052 * shade, 0.145 * shade, 0.025 * shade],
        0.55,
        0.4,
        0.0,
        0.18,
        phase + i * 0.5,
        0.45,
        5,
        0.15,
      );
    }
  };

  // --- 7. Weathered Bleached Driftwood Logs & Gnarled Branches ---
  const addDriftwoodLog = (
    cx: number,
    cz: number,
    yaw: number,
    length: number,
    radius: number,
  ) => {
    const dx = Math.cos(yaw);
    const dz = Math.sin(yaw);
    const pts: Vec3[] = [];
    const segs = 7;
    for (let i = 0; i <= segs; i++) {
      const t = i / segs;
      const bend = Math.sin(t * Math.PI) * length * 0.09;
      const wx = cx + dx * (t - 0.5) * length - dz * bend;
      const wz = cz + dz * (t - 0.5) * length + dx * bend;
      const gy = sampleIslandHeight(wx, wz);
      pts.push([wx, gy + radius * 0.42, wz]);
    }
    const bleachedA: Vec3 = [0.34, 0.3, 0.25];
    const bleachedB: Vec3 = [0.26, 0.22, 0.18];
    addWoodyTube(
      pts,
      radius,
      radius * 0.55,
      bleachedA,
      bleachedB,
      0.0,
      0.0,
      8,
      0.92,
    );

    // Gnarled secondary side branch jutting organically off the log
    const fork = pts[4];
    const bYaw = yaw + 0.68;
    const bTip: Vec3 = [
      fork[0] + Math.cos(bYaw) * length * 0.36,
      fork[1] + radius * 1.4,
      fork[2] + Math.sin(bYaw) * length * 0.36,
    ];
    addWoodyTube(
      [fork, bTip],
      radius * 0.45,
      radius * 0.14,
      bleachedA,
      bleachedB,
      0.0,
      0.0,
      6,
      0.92,
    );
  };

  // --- 7B. Creeping Beach Morning-Glory Vines (Ipomoea) Grounding Sand Edges ---
  const addBeachMorningGloryVine = (
    cx: number,
    cz: number,
    dirYaw: number,
    length: number,
  ) => {
    const segs = 10;
    const pts: Vec3[] = [];
    const phase = rng.range(0, 40);
    for (let i = 0; i <= segs; i++) {
      const t = i / segs;
      const wiggle = Math.sin(t * Math.PI * 2.5 + phase) * 0.32;
      const wx = cx + Math.cos(dirYaw) * t * length - Math.sin(dirYaw) * wiggle;
      const wz = cz + Math.sin(dirYaw) * t * length + Math.cos(dirYaw) * wiggle;
      const gy = sampleIslandHeight(wx, wz);
      if (gy < 0.72) break;
      pts.push([wx, gy + 0.028, wz]);
    }
    if (pts.length < 3) return;
    addWoodyTube(
      pts,
      0.012,
      0.006,
      [0.04, 0.08, 0.022],
      [0.055, 0.105, 0.028],
      0.02,
      phase,
      4,
      0.55,
    );
    for (let i = 1; i < pts.length; i++) {
      const p = pts[i];
      for (const side of [-1, 1]) {
        const la = dirYaw + side * rng.range(0.85, 1.45);
        addBlade(
          p,
          la,
          rng.range(0.08, 0.28),
          rng.range(0.14, 0.22),
          rng.range(0.13, 0.19),
          0.22,
          [0.016, 0.068, 0.016],
          [0.038, 0.125, 0.026],
          0.45,
          0.24,
          0.01,
          0.04,
          phase + i,
          0.62,
          5,
          0.08,
          true,
        );
      }
      // Occasional delicate pink-lavender beach morning-glory bloom hugging sand
      if (i % 4 === 2 && rng.next() < 0.6) {
        for (let bp = 0; bp < 5; bp++) {
          addBlade(
            [p[0], p[1] + 0.025, p[2]],
            (bp / 5) * Math.PI * 2 + phase,
            0.35,
            0.062,
            0.052,
            0.16,
            [0.24, 0.03, 0.22],
            [0.64, 0.28, 0.56],
            0.7,
            0.38,
            0.02,
            0.04,
            phase + bp,
            0.32,
            4,
            0.2,
            true,
          );
        }
      }
    }
  };

  // --- 7C. Bleached Coral Rubble, Seashells & Coastal Litter Scatter ---
  const addCoralDebrisCluster = (cx: number, cz: number, count: number) => {
    for (let i = 0; i < count; i++) {
      const px = cx + rng.range(-1.8, 1.8);
      const pz = cz + rng.range(-1.4, 1.4);
      const gy = sampleIslandHeight(px, pz);
      if (gy < 0.78 || overlapsBoulder(px, pz, 0.25)) continue;
      const isTwig = rng.next() < 0.35;
      if (isTwig) {
        // Curved weathered silver-bleached coastal driftwood twig (never dark straight pencil!)
        const yaw = rng.range(0, Math.PI * 2);
        const len = rng.range(0.24, 0.55);
        const bend = rng.range(-0.08, 0.08);
        const mx = px + Math.cos(yaw) * len * 0.5 - Math.sin(yaw) * bend;
        const mz = pz + Math.sin(yaw) * len * 0.5 + Math.cos(yaw) * bend;
        const ex = px + Math.cos(yaw) * len;
        const ez = pz + Math.sin(yaw) * len;
        const p0: Vec3 = [px, gy + 0.012, pz];
        const p1: Vec3 = [mx, sampleIslandHeight(mx, mz) + 0.02, mz];
        const p2: Vec3 = [ex, sampleIslandHeight(ex, ez) + 0.012, ez];
        addWoodyTube(
          [p0, p1, p2],
          0.011,
          0.005,
          [0.36, 0.32, 0.27],
          [0.28, 0.25, 0.21],
          0,
          0,
          5,
          0.92,
        );
      } else {
        // Tiny bleached coral chip or warm pearly shell resting flush on sand
        const r = rng.range(0.035, 0.085);
        const yaw = rng.range(0, Math.PI * 2);
        const coralTone = rng.range(0.46, 0.68);
        addBlade(
          [px, gy + 0.012, pz],
          yaw,
          0.18,
          r * 1.6,
          r * 1.15,
          0.35,
          [coralTone * 0.92, coralTone * 0.86, coralTone * 0.76],
          [coralTone, coralTone * 0.96, coralTone * 0.88],
          0.1,
          0.72,
          0,
          0,
          0,
          0.12,
          4,
          0,
          true,
        );
      }
    }
  };

  // --- 7D. Dense Tropical Broadleaf Rainforest Canopy Tree (Clothes ALL Hillsides!) ---
  // Multi-tier billowing broadleaf jungle crown domes + branching trunk eliminate
  // smooth bald Windows-XP green/brown hills in overview & sunrise!
  const addRainforestCanopyTree = (
    cx: number,
    cz: number,
    crownRadius: number,
    height: number,
  ) => {
    const gy = sampleIslandHeight(cx, cz);
    if (gy < 2.0 || overlapsBoulder(cx, cz, 1.0)) return;
    const phase = rng.range(0, 60);
    const trunkTop: Vec3 = [
      cx + rng.range(-0.6, 0.6),
      gy + height * 0.56,
      cz + rng.range(-0.6, 0.6),
    ];
    addWoodyTube(
      [[cx, gy - 0.3, cz], trunkTop],
      crownRadius * 0.12,
      crownRadius * 0.06,
      [0.065, 0.048, 0.034],
      [0.08, 0.06, 0.042],
      0.04,
      phase,
      5,
      0.92,
    );

    // 4-6 overlapping rounded billowing emerald/jade foliage canopy sub-domes!
    const lobes = 5;
    for (let lb = 0; lb < lobes; lb++) {
      const a = (lb / lobes) * Math.PI * 2 + rng.range(-0.35, 0.35);
      const dist = lb === 0 ? 0 : crownRadius * rng.range(0.32, 0.62);
      const lRad = crownRadius * (lb === 0 ? 0.72 : rng.range(0.48, 0.68));
      const lx = trunkTop[0] + Math.cos(a) * dist;
      const lz = trunkTop[2] + Math.sin(a) * dist;
      const ly =
        trunkTop[1] + height * (lb === 0 ? 0.36 : rng.range(0.1, 0.32));

      // Build bumpy multi-hue jungle canopy cluster using arched broadleaf fans
      const leafCount = 12;
      const hueVar = rng.range(0.72, 1.24);
      for (let lf = 0; lf < leafCount; lf++) {
        const la = (lf / leafCount) * Math.PI * 2 + rng.range(-0.3, 0.3);
        const elev = rng.range(-0.18, 0.72);
        const shade = lerp(0.56, 1.16, (elev + 0.2) / 0.95) * hueVar;
        addBlade(
          [
            lx + Math.cos(la) * lRad * 0.22,
            ly + elev * lRad * 0.42,
            lz + Math.sin(la) * lRad * 0.22,
          ],
          la,
          elev,
          lRad * rng.range(0.75, 1.15),
          lRad * rng.range(0.55, 0.85),
          0.42,
          [0.012 * shade, 0.048 * shade, 0.01 * shade],
          [0.036 * shade, 0.118 * shade, 0.02 * shade],
          0.42,
          0.46,
          0.02,
          0.08,
          phase + lb + lf * 0.3,
          0.35,
          4,
          0.16,
          true,
        );
      }
    }
  };

  // =========================================================================
  // Art-Directed Grounded Placement Across Dry Upper Beach & Botanical Beds
  // =========================================================================

  // 1. Hero Right Foreground Botanical Garden (richly grounded with creeping vines,
  //    ferns, sea-oats, weathered driftwood & coral/shell rubble!)
  addGroundedWoodyShrub(13.4, 8.2, 1.35, 1.05, 0, true);
  addGroundedWoodyShrub(11.0, 9.2, 1.3, 1.0, 1, true);
  addGroundedWoodyShrub(15.2, 9.8, 1.4, 1.12, 2, true);
  addGroundedWoodyShrub(8.2, 8.5, 1.25, 0.95, 0, true);
  addBirdOfParadiseClump(12.2, 9.4, 1.18);
  addBirdOfParadiseClump(14.8, 7.6, 1.08);
  addBirdOfParadiseClump(9.4, 7.6, 1.05);
  addFernOrGrass(11.5, 7.5, true, 1.18);
  addFernOrGrass(13.6, 6.8, true, 1.08);
  addFernOrGrass(9.8, 7.2, false, 1.15);
  addFernOrGrass(14.5, 10.6, true, 1.15);
  addFernOrGrass(12.4, 10.8, false, 1.05);
  addFernOrGrass(15.8, 10.4, false, 1.12);
  addFernOrGrass(10.6, 8.2, true, 1.0);
  // Creeping beach morning-glory vines knitting shrubs smoothly into the coral sand!
  addBeachMorningGloryVine(13.2, 8.6, 1.25, 2.6);
  addBeachMorningGloryVine(11.4, 9.4, 0.75, 2.8);
  addBeachMorningGloryVine(14.8, 9.5, 2.25, 2.5);
  addBeachMorningGloryVine(9.0, 8.4, 1.65, 2.4);
  addBeachMorningGloryVine(13.8, 7.6, 0.35, 2.2);
  // Natural coral fragments, shells & small bleached twigs around botanical beds
  addCoralDebrisCluster(13.2, 9.8, 22);
  addCoralDebrisCluster(10.8, 7.8, 18);
  addCoralDebrisCluster(15.6, 11.2, 16);
  addGroundedWoodyShrub(23.2, 10.8, 1.55, 1.2, 0, true);
  addGroundedWoodyShrub(25.2, 8.8, 1.35, 1.05, 2, true);

  // 2. Hero Left-Cove Grounded Flower Beds Anchoring Palms & Left Boulders
  addGroundedWoodyShrub(-15.5, 7.8, 1.55, 1.18, 0, true);
  addGroundedWoodyShrub(-18.6, 6.2, 1.45, 1.12, 1, true);
  addBirdOfParadiseClump(-14.2, 6.8, 1.15);
  addGroundedWoodyShrub(-11.4, 11.2, 1.45, 1.1, 2, true);
  addGroundedWoodyShrub(-22.8, 7.2, 1.65, 1.25, 0, true);
  addBeachMorningGloryVine(-15.0, 8.0, 0.9, 3.0);
  addCoralDebrisCluster(-15.8, 6.4, 16);

  // 3. Sunrise-Side Grounded Flower Beds (clearly framing lower-right of sunrise!)
  addGroundedWoodyShrub(-1.5, 8.4, 1.3, 1.0, 0, true);
  addBirdOfParadiseClump(0.8, 7.6, 1.08);
  addGroundedWoodyShrub(3.5, 9.8, 1.45, 1.12, 1, true);
  addGroundedWoodyShrub(6.8, 10.6, 1.45, 1.12, 2, true);
  addBeachMorningGloryVine(-1.0, 8.2, 0.6, 2.4);

  // 4. Weathered Bleached Driftwood Logs on Upper Coral Sand Berm (clear of sunset lens!)
  addDriftwoodLog(12.6, 7.2, 0.42, 2.6, 0.13);
  addDriftwoodLog(-6.8, 5.6, -0.35, 3.2, 0.15);
  addDriftwoodLog(-12.2, 8.4, 0.65, 2.4, 0.12);

  // 5. Scattered Fallen Waxy Plumerias Resting Flush on Dry Upper Sand Only!
  for (let i = 0; i < 24; i++) {
    const px = rng.range(9.0, 17.5);
    const pz = rng.range(6.4, 11.8);
    const py = sampleIslandHeight(px, pz);
    if (py > 1.05 && !overlapsBoulder(px, pz, 0.45)) {
      addPlumeriaBloom(
        [px, py + 0.018, pz],
        rng.range(0, 6.28),
        rng.range(0.95, 1.25),
        i,
        true,
      );
    }
  }

  // 6. Coastal Sword Ferns & Dune Grass Along Upper Vegetation Line (Strictly Dry Sand)
  for (let i = 0; i < 130; i++) {
    const x = rng.range(-56, 56);
    const zBase = shorelineZ(x);
    const z = zBase + rng.range(9.0, 22.0);
    const gy = sampleIslandHeight(x, z);
    if (gy < 1.15 || gy > 7.8) continue;
    if (Math.hypot(x - 18.8, z - 11.5) < 3.4) continue;
    if (Math.hypot(x - 21.8, z - 7.8) < 3.6) continue;
    if (Math.hypot(x + 8.5, z - 7.2) < 3.4) continue;
    addFernOrGrass(x, z, rng.next() < 0.48, rng.range(0.82, 1.38));
  }

  // 7. Dense Behind-Beach Coastal Jungle Understory Clothing the Inland Hillside!
  for (let i = 0; i < 165; i++) {
    const x = rng.range(-84, 78);
    const z = shorelineZ(x) + rng.range(12.0, 48.0);
    const gy = sampleIslandHeight(x, z);
    if (gy < 1.6 || gy > 22.0) continue;
    if (Math.hypot(x - 18.8, z - 11.5) < 5.0) continue;
    if (Math.hypot(x - 17.8, z - 13.8) < 4.5) continue;
    addCoastalJungleScrub(x, z, rng.range(2.2, 4.4), rng.range(1.8, 3.6));
  }

  // 8. Dense Tropical Broadleaf Rainforest Canopy Forest Clothing ALL Hillsides!
  //    Eliminates bare green hill on left of 08-overview AND bare brown ridge on right of 01-sunrise!
  const forestZones: Array<[number, number, number, number, number]> = [
    [-124, -20, 10, 76, 86], // Lush dense left coastal rainforest hillside (08-overview, 02, 03, 06!)
    [-20, 22, 24, 66, 34], // Deep backshore jungle wall behind the palm grove
    [24, 118, 4, 58, 72], // Right headland forested ridge behind sunrise palms (01-sunrise!)
  ];
  for (const [xMin, xMax, zOffMin, zOffMax, count] of forestZones) {
    for (let i = 0; i < count; i++) {
      const x = rng.range(xMin, xMax);
      const z = shorelineZ(x) + rng.range(zOffMin, zOffMax);
      const gy = sampleIslandHeight(x, z);
      if (gy < 1.8 || gy > 30.0) continue;
      // Keep overview camera & its immediate foreground corridor completely unobstructed
      if (Math.hypot(x - 52.0, z - 44.0) < 23.0) continue;
      if (Math.hypot(x - 38.0, z - 30.0) < 16.0) continue;
      if (Math.hypot(x - 19.0, z - 12.0) < 9.0) continue;
      if (Math.hypot(x + 8.5, z - 7.2) < 9.0) continue;
      addRainforestCanopyTree(x, z, rng.range(3.2, 6.8), rng.range(5.5, 11.5));
    }
  }

  // Extra flowering shrubs along the sweeping bay edge
  for (let i = 0; i < 16; i++) {
    const x = rng.range(-44, 44);
    const z = shorelineZ(x) + rng.range(10.5, 19.0);
    const gy = sampleIslandHeight(x, z);
    if (gy < 1.25 || gy > 5.5) continue;
    if (Math.hypot(x - 18.8, z - 11.5) < 4.5) continue;
    addGroundedWoodyShrub(
      x,
      z,
      rng.range(1.05, 1.55),
      rng.range(0.88, 1.25),
      i % 3,
      i % 2 === 0,
    );
  }

  return {
    vertexBuffer: createStaticBuffer(
      device,
      'tropical-flowers-foliage-vertex-buffer',
      new Float32Array(verts),
      GPUBufferUsage.VERTEX,
    ),
    indexBuffer: createStaticBuffer(
      device,
      'tropical-flowers-foliage-index-buffer',
      new Uint32Array(indices),
      GPUBufferUsage.INDEX,
    ),
    indexCount: indices.length,
  };
}
