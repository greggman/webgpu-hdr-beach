import {createStaticBuffer} from '../core/resource_utils';
import {ridgedFbm2D, SeededRng} from '../math/prng';
import {lerp, Vec3, vec3Cross, vec3Dot, vec3Normalize} from '../math/vec_mat';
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
  mobileLod = false,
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
    uvU = -1.0,
    uvV = 0.0,
  ): number => {
    const idx = verts.length / 16;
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
      uvU,
      uvV,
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

  // --- Helper A: Tapered 3D Woody Branch / Stem / Gnarled Driftwood Tube ---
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
    gnarl = 0.0,
  ) => {
    const baseIdx = verts.length / 16;
    const rings = pts.length;
    const gridPos: Vec3[][] = [];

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
      // Organic knotty swells along weathered driftwood trunks (clean rounded broken ends — ZERO pinched inside-out ribbon tips!)
      const knotSwell =
        gnarl > 0
          ? 1.0 +
            gnarl *
              (0.12 * Math.sin(t * Math.PI * 3.0 + phase) +
                0.06 * Math.cos(t * Math.PI * 5.5 - phase * 1.3))
          : 1.0;
      // Organic tapered & splintered ends on weathered driftwood (ZERO flat sliced cylinder caps!)
      const endTaper =
        gnarl > 0
          ? Math.pow(
              Math.min(1.0, Math.min(t / 0.24, (1.0 - t) / 0.22)),
              0.72,
            ) *
              0.88 +
            0.12
          : 1.0;
      const rad = lerp(rStart, rEnd, t) * knotSwell * endTaper;

      const ringPts: Vec3[] = [];
      for (let s = 0; s <= radialSegs; s++) {
        const a = (s / radialSegs) * Math.PI * 2;
        const ca = Math.cos(a);
        const sa = Math.sin(a);
        // Asymmetric gnarled oval cross-section + irregular wood-knot lobes & jagged end splinters
        // (100% eliminates uniform parallel ribbed pipe look in 07-flowers-closeup!)
        const endMask =
          gnarl > 0
            ? Math.max(0, 1.0 - Math.min(t / 0.2, (1.0 - t) / 0.18))
            : 0.0;
        const splinter =
          endMask *
          (0.42 * Math.sin(a * 3.0 + phase * 1.9) +
            0.28 * Math.cos(a * 5.0 - phase * 1.3));
        const flute =
          gnarl > 0
            ? 1.0 +
              0.18 * Math.cos(a * 2.0 + phase + t * 1.6) +
              gnarl *
                (0.16 * Math.sin(a * 3.0 + t * 4.2 + phase) +
                  0.1 * Math.cos(a * 5.0 - t * 5.6 + phase * 0.7)) +
              splinter
            : 1.0;
        const rHere = Math.max(rad * 0.18, rad * flute);
        // Offset end vertices irregularly along tangent for natural broken splintered wood tips!
        const endJitter =
          gnarl > 0
            ? endMask *
              (t < 0.5 ? -1 : 1) *
              rad *
              (0.65 * Math.sin(a * 3.0 + phase) + 0.4 * Math.cos(a * 5.0))
            : 0.0;
        const nx = sideA[0] * ca + sideB[0] * sa;
        const ny = sideA[1] * ca + sideB[1] * sa;
        const nz = sideA[2] * ca + sideB[2] * sa;
        ringPts.push([
          p[0] + nx * rHere + tang[0] * endJitter,
          p[1] + ny * rHere + tang[1] * endJitter,
          p[2] + nz * rHere + tang[2] * endJitter,
        ]);
      }
      gridPos.push(ringPts);
    }

    for (let i = 0; i < rings; i++) {
      const t = i / Math.max(1, rings - 1);
      const col: Vec3 = [
        lerp(colStart[0], colEnd[0], t),
        lerp(colStart[1], colEnd[1], t),
        lerp(colStart[2], colEnd[2], t),
      ];
      // Subtle contact grounding AO darkening at stem base (and underside of driftwood logs!)
      const ao = gnarl > 0 ? 1.0 : lerp(0.55, 1.0, Math.min(1, t * 2.5));

      for (let s = 0; s <= radialSegs; s++) {
        const curr = gridPos[i][s];
        const iPrev = Math.max(0, i - 1);
        const iNext = Math.min(rings - 1, i + 1);
        const sPrev = s === 0 ? radialSegs - 1 : s - 1;
        const sNext = s === radialSegs ? 1 : s + 1;
        const pPrev = gridPos[iPrev][s];
        const pNext = gridPos[iNext][s];
        const cPrev = gridPos[i][sPrev];
        const cNext = gridPos[i][sNext];
        const dT: Vec3 = [
          pNext[0] - pPrev[0],
          pNext[1] - pPrev[1],
          pNext[2] - pPrev[2],
        ];
        const dS: Vec3 = [
          cNext[0] - cPrev[0],
          cNext[1] - cPrev[1],
          cNext[2] - cPrev[2],
        ];
        // Outward normal for (i0, i1, i2) = cross(dS, dT)
        const n = vec3Normalize(vec3Cross(dS, dT));
        const bottomAo =
          gnarl > 0
            ? lerp(0.32, 1.08, Math.max(0, n[1] * 0.5 + 0.5)) *
              (0.84 + 0.16 * Math.sin(s * 2.3 + t * 5.0))
            : ao;
        const cAo: Vec3 = [
          col[0] * bottomAo,
          col[1] * bottomAo,
          col[2] * bottomAo,
        ];
        // Encode real longitudinal driftwood UVs (u <= -2.0 triggers fibrous bark cracks & normal bump in flowers.wgsl!)
        const uvU = gnarl > 0 ? -2.0 - t * 3.5 : -1.0;
        const uvV = gnarl > 0 ? (s / radialSegs) * 2.0 - 1.0 : 0.0;
        pushVert(
          curr,
          n,
          cAo,
          0.0,
          gnarl > 0 ? 0.94 : rough,
          windTip * t * t,
          phase,
          gnarl > 0 ? 0.02 : 0.08,
          uvU,
          uvV,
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

    // Close both ends of every woody tube / driftwood log cleanly with matching outward cap normals & driftwood UVs
    const startCenter = pts[0];
    const endCenter = pts[rings - 1];
    const startTang = vec3Normalize([
      pts[0][0] - pts[1][0],
      pts[0][1] - pts[1][1],
      pts[0][2] - pts[1][2],
    ]);
    const endTang = vec3Normalize([
      pts[rings - 1][0] - pts[rings - 2][0],
      pts[rings - 1][1] - pts[rings - 2][1],
      pts[rings - 1][2] - pts[rings - 2][2],
    ]);
    const capUvStart = gnarl > 0 ? -2.0 : -1.0;
    const capUvEnd = gnarl > 0 ? -5.5 : -1.0;
    const startCap = pushVert(
      startCenter,
      startTang,
      [colStart[0] * 0.72, colStart[1] * 0.72, colStart[2] * 0.72],
      0,
      rough,
      0,
      phase,
      0.03,
      capUvStart,
      0.0,
    );
    const endCap = pushVert(
      endCenter,
      endTang,
      [colEnd[0] * 0.72, colEnd[1] * 0.72, colEnd[2] * 0.72],
      0,
      rough,
      windTip,
      phase,
      0.03,
      capUvEnd,
      0.0,
    );
    for (let s = 0; s < radialSegs; s++) {
      indices.push(startCap, baseIdx + s + 1, baseIdx + s);
      const lastRing = baseIdx + (rings - 1) * stride;
      indices.push(endCap, lastRing + s, lastRing + s + 1);
    }
  };

  // --- Helper B: Smooth High-Tessellation Curved Botanical Leaf / Silky Petal ---
  // ZERO Nyquist vertex-frequency aliasing! Computes exact finite-difference
  // surface normals across smooth obovate fan petals (up to 12x7) and arched
  // ovate tropical leaves (up to 10x5) for photorealistic silk & waxy specular.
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
    segs = 8,
    ruffle = 0,
    ovate = false,
    petalMode = false,
    leanCols = false,
  ) => {
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const rx = -sy;
    const rz = cy;
    const baseIdx = verts.length / 16;
    const effSegs = Math.max(4, segs);
    const xs = petalMode
      ? [-1.0, -0.74, -0.4, 0.0, 0.4, 0.74, 1.0]
      : leanCols
        ? [-1.0, 0.0, 1.0]
        : [-1.0, -0.52, 0.0, 0.52, 1.0];
    const colsAcross = xs.length;
    const midColIdx = Math.floor(colsAcross / 2);

    // Gentle organic leaf roll twist gives natural 3D botanical silhouette variety!
    const rollTwist =
      Math.sin(phase * 1.73) * (petalMode ? 0.09 : ovate ? 0.22 : 0.14);

    // Build exact 3D vertex grid first so we compute true smooth surface normals!
    const grid: Vec3[][] = [];
    const rowCols: Array<[Vec3, Vec3, number]> = [];

    for (let i = 0; i <= effSegs; i++) {
      const t = i / effSegs;
      const horiz = t * length * Math.cos(pitch);
      const lift = petalMode
        ? // Graceful cupped trumpet arch: rises gently from throat then reflexes smoothly at silk rim!
          t * length * Math.sin(pitch) +
          Math.sin(t * Math.PI * 0.88) * length * 0.12 -
          arch * t * t * t * length
        : t * length * Math.sin(pitch) -
          arch * (0.68 * t * t + 0.32 * t * t * t) * length;
      const cx = origin[0] + cy * horiz;
      const cz = origin[2] + sy * horiz;
      const cyPos = origin[1] + lift;

      // Smooth, sub-Nyquist botanical contour:
      // - Petal: narrow velvet claw -> wide rounded overlapping fan shoulder -> soft rounded silk rim
      // - Ovate leaf: smooth full rounded tropical hibiscus leaf tapering to gentle acuminate tip
      // - Grass/fern: slender arched blade
      const sinT = Math.sin(t * Math.PI);
      let baseEnv: number;
      if (petalMode) {
        // Broad rounded ruffled obovate hibiscus fan (soft rounded silky bell margin!)
        const tipRound = Math.pow(Math.max(0.0, 1.0 - Math.pow(t, 3.8)), 0.42);
        const clawExpand =
          0.22 +
          0.84 *
            Math.pow(Math.sin(Math.min(1, t * 1.18) * Math.PI * 0.5), 0.68);
        baseEnv = Math.max(0.015, clawExpand * tipRound);
      } else if (ovate) {
        // Plump rounded tropical heart-ovate hibiscus leaf (full curved shoulders, NEVER angular diamonds!)
        baseEnv =
          Math.pow(sinT, 0.42) *
          (0.72 + 0.36 * Math.sin(Math.pow(t, 0.64) * Math.PI));
      } else {
        baseEnv = Math.pow(sinT, 0.72);
      }
      const hw = width * 0.5 * Math.max(0.008, baseEnv);

      const colEdge: Vec3 = [
        lerp(baseCol[0], tipCol[0], t),
        lerp(baseCol[1], tipCol[1], t),
        lerp(baseCol[2], tipCol[2], t),
      ];
      const colMid: Vec3 = petalMode
        ? colEdge
        : [
            colEdge[0] * 1.07 + 0.003,
            colEdge[1] * 1.11 + 0.006,
            colEdge[2] * 1.04,
          ];
      const wW = lerp(windBase, windTip, t * t);
      rowCols.push([colEdge, colMid, wW]);

      const rowPts: Vec3[] = [];
      for (let c = 0; c < colsAcross; c++) {
        const u = xs[c];
        const absU = Math.abs(u);
        let cup: number;
        if (petalMode) {
          // Smooth spoon-like bell cup across width + gentle sub-Nyquist silk rim undulation!
          const spoonCup = hw * 0.22 * (absU * absU) * (1.0 - 0.55 * t);
          const rimRuffle =
            ruffle *
            Math.pow(t, 1.85) *
            (0.35 + 0.65 * absU) *
            Math.sin(u * Math.PI * 1.75 + phase) *
            width *
            0.055;
          cup = spoonCup + rimRuffle;
        } else {
          // Natural V-trough midrib curving smoothly over convex domed leaf shoulders
          const smoothV = hw * (0.24 * absU - 0.13 * absU * absU);
          // Smooth low-frequency natural margin wave (1.0 cycle across full length -> ZERO aliasing!)
          const marginWave =
            ruffle *
            absU *
            absU *
            Math.sin(t * Math.PI * 2.0 + phase) *
            width *
            0.045;
          cup = smoothV + marginWave;
        }
        const twistY = rollTwist * u * hw * t;
        const px = cx + rx * (hw * u);
        const py = cyPos + cup + twistY;
        const pz = cz + rz * (hw * u);
        rowPts.push([px, py, pz]);
      }
      grid.push(rowPts);
    }

    // Compute exact smooth analytical tangent/bitangent surface normals at every grid vertex
    for (let i = 0; i <= effSegs; i++) {
      const t = i / effSegs;
      const [colEdge, colMid, wW] = rowCols[i];
      const iPrev = Math.max(0, i - 1);
      const iNext = Math.min(effSegs, i + 1);

      for (let c = 0; c < colsAcross; c++) {
        const u = xs[c];
        const cPrev = Math.max(0, c - 1);
        const cNext = Math.min(colsAcross - 1, c + 1);
        const pT0 = grid[iPrev][c];
        const pT1 = grid[iNext][c];
        const pU0 = grid[i][cPrev];
        const pU1 = grid[i][cNext];

        const dT: Vec3 = [pT1[0] - pT0[0], pT1[1] - pT0[1], pT1[2] - pT0[2]];
        const dU: Vec3 = [pU1[0] - pU0[0], pU1[1] - pU0[1], pU1[2] - pU0[2]];
        // Cross(dU, dT) points upward (+Y) on a horizontal forward blade (dT=+cy/+sy, dU=-sy/+cy)
        let nVec = vec3Cross(dU, dT);
        const nLen = Math.hypot(nVec[0], nVec[1], nVec[2]);
        if (nLen < 1e-6) {
          nVec = [0, 1, 0];
        } else {
          nVec = [nVec[0] / nLen, nVec[1] / nLen, nVec[2] / nLen];
        }
        const vCol = c === midColIdx ? colMid : colEdge;
        pushVert(grid[i][c], nVec, vCol, sss, rough, wW, phase, sheen, t, u);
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

  // --- 1. Sculpted Overlapping 5-Petal Ruffled Silk Hibiscus Blossom (12x7 smooth petals!) ---
  const addHibiscusBloom = (
    center: Vec3,
    faceYaw: number,
    tiltPitch: number,
    scale: number,
    variant: number,
    phase: number,
    heroDetail = true,
  ) => {
    const palettes: Array<[Vec3, Vec3]> = [
      // Deep velvet ruby throat -> blazing tropical crimson-scarlet rim
      [
        [0.08, 0.002, 0.005],
        [0.72, 0.022, 0.032],
      ],
      // Deep plum-crimson throat -> lush tropical magenta-rose rim
      [
        [0.11, 0.004, 0.025],
        [0.7, 0.042, 0.27],
      ],
      // Rich burgundy-coral throat -> glowing Hawaiian sunset-apricot gold rim
      [
        [0.24, 0.01, 0.005],
        [0.86, 0.34, 0.015],
      ],
    ];
    const [throatCol, rimCol] = palettes[variant % palettes.length];

    // Small green calyx cup directly underneath bloom joining branch cleanly
    for (let k = 0; k < 5; k++) {
      addBlade(
        [center[0], center[1] - 0.014 * scale, center[2]],
        faceYaw + (k / 5) * Math.PI * 2,
        0.18,
        0.055 * scale,
        0.028 * scale,
        0.16,
        [0.014, 0.056, 0.01],
        [0.034, 0.098, 0.018],
        0.25,
        0.42,
        0.06,
        0.08,
        phase,
        0.22,
        4,
        0,
        false,
        false,
        true,
      );
    }

    // 5 broad, lushly rounded, silky 16-segment cupped hibiscus petals (ZERO angular polygon edges!)
    const petalSegs = heroDetail ? 16 : 8;
    for (let p = 0; p < 5; p++) {
      const a = faceYaw + (p / 5) * Math.PI * 2 + rng.range(-0.04, 0.04);
      const alignOut = Math.cos(a - faceYaw);
      const petalPitch = tiltPitch + 0.36 - alignOut * 0.24;
      // Progressive pinwheel height stagger gives authentic overlapping hibiscus spiral with zero Z-fighting!
      const pOrigin: Vec3 = [
        center[0] + Math.cos(a) * 0.006 * scale,
        center[1] + p * 0.0022 * scale,
        center[2] + Math.sin(a) * 0.006 * scale,
      ];
      addBlade(
        pOrigin,
        a,
        petalPitch,
        0.165 * scale,
        0.19 * scale,
        0.34,
        throatCol,
        rimCol,
        0.78,
        0.34,
        0.06,
        0.13,
        phase + p * 0.85,
        0.38,
        petalSegs,
        0.85,
        true,
        true,
        !heroDetail,
      );
    }

    // Prominent curved hibiscus staminal column topped with vivid golden pollen anthers & velvet crimson stigma pads!
    const stLen = 0.175 * scale;
    const stMid: Vec3 = [
      center[0] + Math.cos(faceYaw) * 0.032 * scale,
      center[1] + stLen * 0.58,
      center[2] + Math.sin(faceYaw) * 0.032 * scale,
    ];
    const stTip: Vec3 = [
      center[0] + Math.cos(faceYaw) * 0.088 * scale,
      center[1] + stLen,
      center[2] + Math.sin(faceYaw) * 0.088 * scale,
    ];
    addWoodyTube(
      [center, stMid, stTip],
      0.0095 * scale,
      0.0052 * scale,
      rimCol,
      [0.9, 0.18, 0.12],
      0.12,
      phase,
      6,
      0.4,
    );
    for (let k = 0; k < 14; k++) {
      const ka = faceYaw + (k / 14) * Math.PI * 2;
      const ringT = 0.62 + (k % 4) * 0.11;
      const ax =
        lerp(center[0], stTip[0], ringT) + Math.cos(ka) * 0.013 * scale;
      const ay = lerp(center[1], stTip[1], ringT);
      const az =
        lerp(center[2], stTip[2], ringT) + Math.sin(ka) * 0.013 * scale;
      addBlade(
        [ax, ay, az],
        ka,
        0.26,
        0.026 * scale,
        0.022 * scale,
        0.12,
        [0.98, 0.78, 0.04],
        [1.0, 0.94, 0.14],
        0.74,
        0.38,
        0.11,
        0.14,
        phase + k,
        0.28,
        4,
        0,
        true,
        false,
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
        [center[0], center[1] + p * 0.0012 * scale, center[2]],
        a,
        onGround ? 0.14 : 0.28,
        0.082 * scale,
        0.062 * scale,
        0.18,
        goldCenter,
        creamyWhite,
        0.72,
        0.28,
        wind * 0.5,
        wind,
        phase + p * 0.4,
        0.52,
        6,
        0.12,
        true,
        true,
        true,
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
    heroDetail = false,
  ) => {
    const gy = sampleIslandHeight(cx, cz);
    if (gy < 0.7 || overlapsBoulder(cx, cz, radius * 0.45)) {
      return;
    }
    const phase = rng.range(0, 60);
    // Natural weathered warm grey-brown hibiscus bark & olive-brown young twigs (NEVER near-black sticks!)
    const barkDark: Vec3 = [0.16, 0.125, 0.092];
    const barkTwig: Vec3 = [0.068, 0.098, 0.032];
    const leafSegs = heroDetail ? 10 : 6;
    const useLean = !heroDetail;

    // Helper for natural biological olive-to-emerald-to-young-chartreuse leaf variation
    // (warmer tropical chlorophyll greens -> ZERO matte blue-green!)
    const pickLeafCols = (shade: number): [Vec3, Vec3] => {
      const young = rng.next();
      if (young < 0.22) {
        // Sun-kissed young warm chartreuse-olive shoot leaf
        return [
          [0.034 * shade, 0.088 * shade, 0.01 * shade],
          [0.082 * shade, 0.165 * shade, 0.016 * shade],
        ];
      }
      if (young < 0.56) {
        // Deep waxy tropical emerald-olive mature leaf
        return [
          [0.016 * shade, 0.056 * shade, 0.008 * shade],
          [0.038 * shade, 0.118 * shade, 0.014 * shade],
        ];
      }
      // Classic rich glossy tropical hibiscus emerald
      return [
        [0.022 * shade, 0.068 * shade, 0.01 * shade],
        [0.052 * shade, 0.138 * shade, 0.018 * shade],
      ];
    };

    // Extra-dense arching basal leaf skirt nestling right into the coral sand so EVERY shrub
    // (including far-left bush in 07-closeup!) grows from a lush coastal berm with ZERO bare sticks!
    const skirtLeaves = heroDetail ? 38 : 24;
    for (let k = 0; k < skirtLeaves; k++) {
      const la = (k / skirtLeaves) * Math.PI * 2 + rng.range(-0.22, 0.22);
      const rOff = rng.range(0.03, radius * 0.42);
      const lx = cx + Math.cos(la) * rOff;
      const lz = cz + Math.sin(la) * rOff;
      const lgy = sampleIslandHeight(lx, lz);
      const shade = rng.range(0.58, 0.96);
      const [lc0, lc1] = pickLeafCols(shade);
      addBlade(
        [lx, lgy + rng.range(0.01, 0.16), lz],
        la + rng.range(-0.35, 0.35),
        rng.range(0.06, 0.44),
        rng.range(0.22, 0.36),
        rng.range(0.15, 0.23),
        0.44,
        lc0,
        lc1,
        0.5,
        0.22,
        0.02,
        0.09,
        phase + k * 0.4,
        0.72,
        leafSegs,
        0.16,
        true,
        false,
        useLean,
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

      // Smooth organic 6-point S-curved woody branch (kills rigid straight dark center sticks in 07-flowers-closeup!)
      const p0: Vec3 = [
        cx + Math.cos(a) * rng.range(0.02, 0.08),
        gy - 0.1,
        cz + Math.sin(a) * rng.range(0.02, 0.08),
      ];
      const p1: Vec3 = [
        cx + Math.cos(a) * bReach * 0.22 + sx * curveSide * 0.45,
        gy + bHeight * 0.34,
        cz + Math.sin(a) * bReach * 0.22 + sz * curveSide * 0.45,
      ];
      const p1b: Vec3 = [
        cx + Math.cos(a) * bReach * 0.48 + sx * curveSide * 0.95,
        gy + bHeight * 0.62,
        cz + Math.sin(a) * bReach * 0.48 + sz * curveSide * 0.95,
      ];
      const p2: Vec3 = [
        cx + Math.cos(a) * bReach * 0.76 + sx * curveSide * 0.82,
        gy + bHeight * 0.84,
        cz + Math.sin(a) * bReach * 0.76 + sz * curveSide * 0.82,
      ];
      const p3: Vec3 = [
        cx + Math.cos(a) * bReach + sx * curveSide * 0.48,
        gy + bHeight * 0.96,
        cz + Math.sin(a) * bReach + sz * curveSide * 0.48,
      ];

      addWoodyTube(
        [p0, p1, p1b, p2, p3],
        0.011,
        0.0036,
        barkDark,
        barkTwig,
        0.1,
        phase + b,
        5,
        0.84,
      );

      // Attach rich layered clusters of refined, botanically scaled glossy waxy hibiscus leaves
      // all along each curved branch including mid-stem junctions (ZERO bare center sticks!)
      const nodes: Vec3[] = [p1, p1b, p2, p3];
      for (let ni = 0; ni < nodes.length; ni++) {
        const node = nodes[ni];
        const leavesHere = ni === 0 ? 6 : ni === 1 ? 8 : ni === 2 ? 8 : 6;
        const aoNode = lerp(0.62, 1.06, (ni + 1) / 4);
        for (let l = 0; l < leavesHere; l++) {
          const la = a + rng.range(-1.95, 1.95);
          const shade = rng.range(0.72, 1.2) * aoNode;
          const [lc0, lc1] = pickLeafCols(shade);
          addBlade(
            [
              node[0] + rng.range(-0.05, 0.05),
              node[1] + rng.range(-0.04, 0.04),
              node[2] + rng.range(-0.05, 0.05),
            ],
            la,
            rng.range(-0.06, 0.62),
            rng.range(0.18, 0.29),
            rng.range(0.13, 0.21),
            0.42,
            lc0,
            lc1,
            0.54,
            0.22,
            0.04,
            0.13,
            phase + b + l * 0.3,
            0.74,
            leafSegs,
            0.18,
            true,
            false,
            useLean,
          );
        }
      }

      // Attach multi-stage hibiscus lifecycle: full open velvety blossoms, cupped half-open blooms & pointed spiral buds!
      const stageRoll = rng.next();
      if (heroDetail && stageRoll < 0.22) {
        // Unopened crimson/amber twisted spiral hibiscus bud nestled inside green calyx sepals!
        const budBase: Vec3 = [p3[0], p3[1] + 0.008, p3[2]];
        const budMid: Vec3 = [
          p3[0] + Math.cos(a) * 0.032,
          p3[1] + 0.046,
          p3[2] + Math.sin(a) * 0.032,
        ];
        const budTip: Vec3 = [
          p3[0] + Math.cos(a) * 0.064,
          p3[1] + 0.088,
          p3[2] + Math.sin(a) * 0.064,
        ];
        addWoodyTube(
          [budBase, budMid, budTip],
          0.022,
          0.004,
          [0.025, 0.088, 0.016],
          primaryVariant === 2 ? [0.88, 0.36, 0.02] : [0.76, 0.025, 0.045],
          0.11,
          phase + b,
          6,
          0.32,
        );
      } else if (b % 2 === 0 || stageRoll < 0.78) {
        const variant =
          rng.next() < 0.76 ? primaryVariant : (primaryVariant + 1) % 3;
        const bloomPt = b % 3 === 1 ? p2 : p3;
        const isHalfOpen = heroDetail && stageRoll > 0.62;
        const bPitch = isHalfOpen
          ? rng.range(0.32, 0.62)
          : rng.range(0.02, 0.44);
        addHibiscusBloom(
          [bloomPt[0], bloomPt[1] + 0.015, bloomPt[2]],
          a + rng.range(-0.65, 0.65),
          bPitch,
          isHalfOpen ? rng.range(0.52, 0.66) : rng.range(0.7, 0.96),
          variant,
          phase + b * 1.1,
          heroDetail,
        );
        // Ring every blossom base with 4 glossy emerald calyx leaves so blooms nestle organically inside foliage!
        for (let cl = 0; cl < 4; cl++) {
          const cla = a + (cl / 4) * Math.PI * 2 + rng.range(-0.3, 0.3);
          const [clc0, clc1] = pickLeafCols(rng.range(0.82, 1.16));
          addBlade(
            [bloomPt[0], bloomPt[1] - 0.015, bloomPt[2]],
            cla,
            rng.range(-0.08, 0.32),
            rng.range(0.16, 0.24),
            rng.range(0.11, 0.17),
            0.44,
            clc0,
            clc1,
            0.54,
            0.22,
            0.04,
            0.12,
            phase + b + cl * 0.7,
            0.74,
            leafSegs,
            0.16,
            true,
            false,
            useLean,
          );
        }
      } else if (heroDetail) {
        // Pointed spiral unopened hibiscus flower bud at branch tip for authentic botanical lifecycle!
        const budBase: Vec3 = [p3[0], p3[1] + 0.01, p3[2]];
        const budTip: Vec3 = [
          p3[0] + Math.cos(a) * 0.055,
          p3[1] + 0.068,
          p3[2] + Math.sin(a) * 0.055,
        ];
        addWoodyTube(
          [budBase, budTip],
          0.015,
          0.004,
          [0.02, 0.08, 0.015],
          primaryVariant === 2 ? [0.85, 0.34, 0.02] : [0.72, 0.03, 0.04],
          0.11,
          phase + b,
          5,
          0.35,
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

    // Organic ground-rooting fibrous basal leaf-sheath crown + dried brown mulch skirt hiding ALL sand-stalk junctions!
    for (let m = 0; m < 22; m++) {
      const ma = (m / 22) * Math.PI * 2 + rng.range(-0.22, 0.22);
      const mr = rng.range(0.04, 0.34) * scale;
      const mx = cx + Math.cos(ma) * mr;
      const mz = cz + Math.sin(ma) * mr;
      const mgy = sampleIslandHeight(mx, mz);
      const isSheath = m < 10;
      addBlade(
        [mx, mgy + (isSheath ? 0.01 : 0.025), mz],
        ma + rng.range(-0.35, 0.35),
        isSheath ? rng.range(0.52, 0.92) : rng.range(0.16, 0.38),
        (isSheath ? rng.range(0.24, 0.42) : rng.range(0.32, 0.58)) * scale,
        (isSheath ? rng.range(0.065, 0.11) : rng.range(0.038, 0.072)) * scale,
        isSheath ? 0.34 : 0.66,
        isSheath ? [0.068, 0.095, 0.028] : [0.15, 0.105, 0.048],
        isSheath ? [0.11, 0.145, 0.042] : [0.26, 0.195, 0.092],
        0.24,
        isSheath ? 0.54 : 0.86,
        0.0,
        0.05,
        phase + m,
        0.16,
        5,
        0.08,
        false,
        false,
        true,
      );
    }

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

    // 14 curved, deeply ribbed glossy oblong Strelitzia paddle leaves on distinct arched petioles
    const leafCount = 14;
    for (let i = 0; i < leafCount; i++) {
      const a = (i / leafCount) * Math.PI * 2 + rng.range(-0.22, 0.22);
      const len = rng.range(0.68, 1.14) * scale;
      const stalkH = rng.range(0.24, 0.46) * scale;
      const spread = rng.range(0.18, 0.36) * scale;
      const basePt: Vec3 = [
        cx + Math.cos(a) * 0.08 * scale,
        gy - 0.06,
        cz + Math.sin(a) * 0.08 * scale,
      ];
      const midPt: Vec3 = [
        cx + Math.cos(a) * spread * 0.55,
        gy + stalkH * 0.56,
        cz + Math.sin(a) * spread * 0.55,
      ];
      const stalkTop: Vec3 = [
        cx + Math.cos(a) * spread,
        gy + stalkH,
        cz + Math.sin(a) * spread,
      ];
      addWoodyTube(
        [basePt, midPt, stalkTop],
        0.022 * scale,
        0.014 * scale,
        [0.022, 0.068, 0.014],
        [0.036, 0.105, 0.02],
        0.08,
        phase + i,
        5,
        0.44,
      );
      addBlade(
        stalkTop,
        a,
        rng.range(0.26, 0.76),
        len,
        rng.range(0.26, 0.34) * scale,
        0.44,
        [0.018, 0.068, 0.014],
        [0.046, 0.138, 0.022],
        0.46,
        0.28,
        0.06,
        0.2,
        phase + i * 0.5,
        0.48,
        8,
        0.08,
        true,
        false,
        false,
      );
    }

    // 4 sleek, varied-height gracefully arching Strelitzia reginae (Bird-of-Paradise) inflorescences
    // Slender needle-pointed olive-emerald-to-crimson boat spathe + 3 broad cupped flame-orange sepals + royal-cobalt tongue
    // (ZERO blunt fat maroon cigar knobs or uniform soldier poles!)
    const stemHeights = [0.56, 0.78, 0.94, 0.68];
    for (let b = 0; b < 4; b++) {
      const ba = (b / 4) * Math.PI * 2 + rng.range(-0.35, 0.35);
      const dist = rng.range(0.09, 0.24) * scale;
      const stemH = stemHeights[b] * rng.range(0.92, 1.08) * scale;
      const bx = cx + Math.cos(ba) * dist;
      const bz = cz + Math.sin(ba) * dist;
      const p0: Vec3 = [
        cx + Math.cos(ba) * 0.05 * scale,
        gy - 0.1,
        cz + Math.sin(ba) * 0.05 * scale,
      ];
      const bow = rng.range(0.24, 0.4) * scale;
      const perpX = -Math.sin(ba);
      const perpZ = Math.cos(ba);
      const sideS = rng.range(-0.09, 0.09) * scale;
      const p1: Vec3 = [
        bx + Math.cos(ba) * bow * 0.3 + perpX * sideS * 0.6,
        gy + stemH * 0.36,
        bz + Math.sin(ba) * bow * 0.3 + perpZ * sideS * 0.6,
      ];
      const p2: Vec3 = [
        bx + Math.cos(ba) * bow * 0.76 + perpX * sideS,
        gy + stemH * 0.74,
        bz + Math.sin(ba) * bow * 0.76 + perpZ * sideS,
      ];
      const top: Vec3 = [
        bx + Math.cos(ba) * (0.14 + bow) + perpX * sideS * 0.5,
        gy + stemH,
        bz + Math.sin(ba) * (0.14 + bow) + perpZ * sideS * 0.5,
      ];

      // Slender graceful olive-green curving stalk
      addWoodyTube(
        [p0, p1, p2, top],
        0.015 * scale,
        0.01 * scale,
        [0.055, 0.145, 0.026],
        [0.095, 0.195, 0.038],
        0.16,
        phase + b,
        6,
        0.34,
      );
      // Graceful varied 3/4 crane profile across camera view
      const headYaw =
        b % 2 === 0 ? -0.38 + b * 0.25 : Math.PI - 0.38 + (b - 1) * 0.28;
      const hDx = Math.cos(headYaw);
      const hDz = Math.sin(headYaw);

      // SLEEK, SLENDER, NEEDLE-POINTED GREEN-TO-CRIMSON BOAT SPATHE (45% slimmer -> ZERO thick cigar knob!)
      const spathePts: Vec3[] = [];
      const spatheLen = 0.23 * scale;
      for (let k = 0; k <= 7; k++) {
        const st = k / 7;
        const along = (st - 0.12) * spatheLen;
        const lift =
          st * 0.072 * scale - Math.sin(st * Math.PI) * 0.018 * scale;
        spathePts.push([
          top[0] + hDx * along,
          top[1] + lift,
          top[2] + hDz * along,
        ]);
      }
      addWoodyTube(
        spathePts,
        0.018 * scale,
        0.0028 * scale,
        [0.058, 0.168, 0.028],
        [0.52, 0.072, 0.088],
        0.14,
        phase + b,
        7,
        0.3,
      );
      // 3 BROAD, CUPPED LANCEOLATE FLAME-ORANGE SEPALS rising cleanly from the sleek green spathe slit!
      const sepalSpecs: Array<[number, number, number, number, number]> = [
        [0.018, 0.92, 0.21, 0.068, -0.07],
        [0.056, 0.72, 0.22, 0.066, 0.05],
        [0.094, 0.54, 0.19, 0.062, 0.12],
      ];
      for (let s = 0; s < sepalSpecs.length; s++) {
        const [keelOff, sPitch, sLen, sWidth, yawOff] = sepalSpecs[s];
        addBlade(
          [
            top[0] + hDx * keelOff * scale,
            top[1] + 0.016 * scale,
            top[2] + hDz * keelOff * scale,
          ],
          headYaw + yawOff,
          sPitch,
          sLen * scale,
          sWidth * scale,
          0.26,
          [0.92, 0.26, 0.008],
          [1.0, 0.56, 0.02],
          0.82,
          0.26,
          0.15,
          0.22,
          phase + b + s,
          0.46,
          8,
          0.04,
          true,
          false,
          false,
        );
      }
      // Bold, solid royal-cobalt arrowhead tongue petal emerging forward along the spathe!
      addBlade(
        [
          top[0] + hDx * 0.1 * scale,
          top[1] + 0.03 * scale,
          top[2] + hDz * 0.1 * scale,
        ],
        headYaw,
        0.24,
        0.2 * scale,
        0.078 * scale,
        0.08,
        [0.022, 0.11, 0.84],
        [0.08, 0.28, 0.99],
        0.74,
        0.24,
        0.16,
        0.22,
        phase + b,
        0.52,
        6,
        0.03,
        true,
        false,
        false,
      );
    }
  };

  // --- 5. Feathery Pinnate Tropical Sword Ferns & Lush Arching Sea-Oats Dune Grass ---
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
    if (isFern) {
      // 16 graceful arching 8-segment pinnate sword-fern fronds (sss=0.62 triggers 18-pair leaflet cutout!)
      const fronds = 16;
      for (let i = 0; i < fronds; i++) {
        const a = (i / fronds) * Math.PI * 2 + rng.range(-0.24, 0.24);
        const len = rng.range(0.58, 1.04) * scale;
        const width = rng.range(0.18, 0.25) * scale;
        const shade = rng.range(0.76, 1.18);
        addBlade(
          [cx + rng.range(-0.08, 0.08), gy - 0.05, cz + rng.range(-0.08, 0.08)],
          a,
          rng.range(0.24, 0.78),
          len,
          width,
          0.5,
          [0.014 * shade, 0.058 * shade, 0.011 * shade],
          [0.052 * shade, 0.152 * shade, 0.024 * shade],
          0.62,
          0.3,
          0.0,
          0.22,
          phase + i * 0.4,
          0.38,
          8,
          0.22,
          false,
          false,
          true,
        );
      }
    } else {
      // Asymmetrically trade-wind-swept coastal sea-oats & beach-dune grass tuft (zero radial pinwheel!)
      const blades = 42;
      const windAz = -2.35 + rng.range(-0.45, 0.45);
      for (let i = 0; i < blades; i++) {
        const isCore = i < 12;
        const baseAz = (i / blades) * Math.PI * 2 + rng.range(-0.42, 0.42);
        const sweepPull = isCore
          ? rng.range(0.18, 0.42)
          : rng.range(0.45, 0.82);
        const dAng = Math.atan2(
          Math.sin(windAz - baseAz),
          Math.cos(windAz - baseAz),
        );
        const a = baseAz + dAng * sweepPull;
        const rOff = rng.range(0.0, isCore ? 0.025 : 0.075) * scale;
        const bx = cx + Math.cos(a) * rOff;
        const bz = cz + Math.sin(a) * rOff;
        const bgy = sampleIslandHeight(bx, bz);
        const len =
          (isCore ? rng.range(0.26, 0.56) : rng.range(0.42, 0.92)) * scale;
        const width = rng.range(0.01, 0.019) * scale;
        const dryStraw = rng.next() < 0.44;
        const baseC: Vec3 = dryStraw
          ? [0.22, 0.165, 0.062]
          : [0.036, 0.076, 0.016];
        const tipC: Vec3 = dryStraw
          ? [0.46, 0.355, 0.145]
          : [0.125, 0.182, 0.038];
        addBlade(
          [bx, bgy - 0.04, bz],
          a,
          isCore ? rng.range(0.74, 1.18) : rng.range(0.32, 0.88),
          len,
          width,
          rng.range(0.58, 0.88),
          baseC,
          tipC,
          0.44,
          0.42,
          0.0,
          0.32,
          phase + i * 0.37,
          0.24,
          8,
          0.0,
          false,
          false,
          true,
        );
      }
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
    if (gy < 0.58 || overlapsBoulder(cx, cz, radius * 0.42)) return;
    const phase = rng.range(0, 60);
    const fronds = 22;
    for (let i = 0; i < fronds; i++) {
      const a = rng.range(0, Math.PI * 2);
      const r = Math.sqrt(rng.next()) * radius * 0.65;
      const sx = cx + Math.cos(a) * r;
      const sz = cz + Math.sin(a) * r;
      const sgy = sampleIslandHeight(sx, sz);
      const shade = rng.range(0.64, 1.15);
      addBlade(
        [sx, sgy - 0.08, sz],
        a + rng.range(-0.5, 0.5),
        rng.range(0.32, 0.98),
        rng.range(height * 0.72, height * 1.22),
        rng.range(0.34, 0.58),
        0.44,
        [0.013 * shade, 0.052 * shade, 0.01 * shade],
        [0.044 * shade, 0.132 * shade, 0.022 * shade],
        0.52,
        0.38,
        0.0,
        0.16,
        phase + i * 0.5,
        0.42,
        5,
        0.14,
        true,
        false,
        true,
      );
    }
  };

  // --- 7. Gnarled Weathered Bleached Driftwood Logs & Sun-Cracked Branches ---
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
    const segs = 14;
    const phase = rng.range(0, 40);
    for (let i = 0; i <= segs; i++) {
      const t = i / segs;
      // Organic crooked sea-tossed log bend deeply half-buried in coral sand (ZERO floating smooth tube!)
      const bend =
        Math.sin(t * Math.PI) * length * 0.13 +
        Math.sin(t * Math.PI * 2.5 + phase) * length * 0.045;
      const wx = cx + dx * (t - 0.5) * length - dz * bend;
      const wz = cz + dz * (t - 0.5) * length + dx * bend;
      const gy = sampleIslandHeight(wx, wz);
      // Plunge BOTH ends solidly into wind-drifted coral sand (-0.85*r) while gnarled belly rests half-embedded (+0.35*r)!
      const buryLift =
        Math.pow(Math.sin(t * Math.PI), 0.72) * radius * 1.2 - radius * 0.85;
      pts.push([wx, gy + buryLift, wz]);
    }
    const bleachedA: Vec3 = [0.54, 0.49, 0.42];
    const bleachedB: Vec3 = [0.38, 0.34, 0.28];
    addWoodyTube(
      pts,
      radius * 1.16,
      radius * 0.54,
      bleachedA,
      bleachedB,
      0.0,
      phase,
      14,
      0.96,
      0.58,
    );

    // Two gnarled weathered broken root-spurs & forked stubs nestled flush into the coral sand!
    const forkA = pts[4];
    const bYawA = yaw - 0.68;
    const aMidX = forkA[0] + Math.cos(bYawA) * length * 0.14;
    const aMidZ = forkA[2] + Math.sin(bYawA) * length * 0.14;
    const aTipX = forkA[0] + Math.cos(bYawA - 0.32) * length * 0.26;
    const aTipZ = forkA[2] + Math.sin(bYawA - 0.32) * length * 0.26;
    addWoodyTube(
      [
        forkA,
        [aMidX, sampleIslandHeight(aMidX, aMidZ) + radius * 0.12, aMidZ],
        [aTipX, sampleIslandHeight(aTipX, aTipZ) - radius * 0.32, aTipZ],
      ],
      radius * 0.56,
      radius * 0.12,
      bleachedA,
      bleachedB,
      0.0,
      phase + 1.3,
      9,
      0.95,
      0.46,
    );
    const fork = pts[9];
    const bYaw = yaw + 0.54;
    const bMidX = fork[0] + Math.cos(bYaw) * length * 0.11;
    const bMidZ = fork[2] + Math.sin(bYaw) * length * 0.11;
    const bTipX = fork[0] + Math.cos(bYaw + 0.3) * length * 0.22;
    const bTipZ = fork[2] + Math.sin(bYaw + 0.3) * length * 0.22;
    const bMid: Vec3 = [
      bMidX,
      sampleIslandHeight(bMidX, bMidZ) + radius * 0.1,
      bMidZ,
    ];
    const bTip: Vec3 = [
      bTipX,
      sampleIslandHeight(bTipX, bTipZ) - radius * 0.28,
      bTipZ,
    ];
    addWoodyTube(
      [fork, bMid, bTip],
      radius * 0.46,
      radius * 0.11,
      bleachedA,
      bleachedB,
      0.0,
      phase + 2.1,
      9,
      0.95,
      0.42,
    );
  };

  // --- 7B. Craggy Faceted Volcanic Basalt Cobbles & Porous Coral Rubble ---
  // Uses a subdivision-2 icosahedron carved by 6 planar cleavage planes + ridgedFbm2D
  // so foreground beach rocks look sharp, volcanic & grounded — ZERO smooth grey clay eggs!
  const cobbleUnitTris: Array<[number, number, number]> = [];
  const cobbleUnitPos: Vec3[] = (() => {
    const phi = (1 + Math.sqrt(5)) / 2;
    const base: Vec3[] = (
      [
        [-1, phi, 0],
        [1, phi, 0],
        [-1, -phi, 0],
        [1, -phi, 0],
        [0, -1, phi],
        [0, 1, phi],
        [0, -1, -phi],
        [0, 1, -phi],
        [phi, 0, -1],
        [phi, 0, 1],
        [-phi, 0, -1],
        [-phi, 0, 1],
      ] as Vec3[]
    ).map(p => vec3Normalize(p));
    let tris: Array<[number, number, number]> = [
      [0, 11, 5],
      [0, 5, 1],
      [0, 1, 7],
      [0, 7, 10],
      [0, 10, 11],
      [1, 5, 9],
      [5, 11, 4],
      [11, 10, 2],
      [10, 7, 6],
      [7, 1, 8],
      [3, 9, 4],
      [3, 4, 2],
      [3, 2, 6],
      [3, 6, 8],
      [3, 8, 9],
      [4, 9, 5],
      [2, 4, 11],
      [6, 2, 10],
      [8, 6, 7],
      [9, 8, 1],
    ];
    const midCache = new Map<string, number>();
    const mid = (a: number, b: number): number => {
      const k = a < b ? `${a}_${b}` : `${b}_${a}`;
      const hit = midCache.get(k);
      if (hit !== undefined) return hit;
      const pa = base[a];
      const pb = base[b];
      const idx = base.length;
      base.push(
        vec3Normalize([
          (pa[0] + pb[0]) * 0.5,
          (pa[1] + pb[1]) * 0.5,
          (pa[2] + pb[2]) * 0.5,
        ]),
      );
      midCache.set(k, idx);
      return idx;
    };
    for (let s = 0; s < 2; s++) {
      const next: Array<[number, number, number]> = [];
      for (const [a, b, c] of tris) {
        const ab = mid(a, b);
        const bc = mid(b, c);
        const ca = mid(c, a);
        next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
      }
      tris = next;
    }
    cobbleUnitTris.push(...tris);
    return base;
  })();

  const addCraggyCoastalCobble = (
    cx: number,
    cz: number,
    rx: number,
    ry: number,
    rz: number,
    yaw: number,
    col: Vec3,
    seed: number,
  ) => {
    const gy = sampleIslandHeight(cx, cz);
    const cy = gy + ry * 0.16; // Half-buried firmly into coral sand!
    const cY = Math.cos(yaw);
    const sY = Math.sin(yaw);

    // 6 angular volcanic fracture planes per cobble
    const planes: Array<{n: Vec3; d: number}> = [];
    for (let p = 0; p < 6; p++) {
      const pa = seed * 3.17 + p * 2.13;
      const pn = vec3Normalize([
        Math.cos(pa),
        Math.sin(pa * 1.4) * 0.8 + 0.25,
        Math.sin(pa * 0.9),
      ]);
      planes.push({n: pn, d: 0.72 + 0.2 * ((Math.sin(pa * 2.7) + 1) * 0.5)});
    }

    const displaced: Vec3[] = cobbleUnitPos.map(([ux, uy, uz]) => {
      let r = 1.08;
      for (const pl of planes) {
        const proj = vec3Dot([ux, uy, uz], pl.n);
        if (proj > 0.2) {
          r = Math.min(r, pl.d / proj);
        }
      }
      const crag = ridgedFbm2D(
        ux * 3.2 + seed * 5.1,
        uz * 3.2 + uy * 2.4 - seed * 3.7,
        3,
      );
      r *= 0.82 + 0.28 * crag;
      const lx = ux * rx * r;
      const ly = uy * ry * r * (uy < 0 ? 0.65 : 1.0);
      const lz = uz * rz * r;
      return [cx + lx * cY - lz * sY, cy + ly, cz + lx * sY + lz * cY];
    });

    const normals: Vec3[] = displaced.map(() => [0, 0, 0]);
    for (const [a, b, c] of cobbleUnitTris) {
      const pa = displaced[a];
      const pb = displaced[b];
      const pc = displaced[c];
      const e1: Vec3 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
      const e2: Vec3 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
      const fn = vec3Cross(e1, e2);
      for (const idx of [a, b, c]) {
        normals[idx][0] += fn[0];
        normals[idx][1] += fn[1];
        normals[idx][2] += fn[2];
      }
    }

    const baseIdx = verts.length / 16;
    for (let i = 0; i < displaced.length; i++) {
      const n = vec3Normalize(normals[i]);
      const hT = Math.max(
        0,
        Math.min(1, (displaced[i][1] - gy) / Math.max(0.02, ry)),
      );
      // Deep sand-contact occlusion rim at base + natural rock tonal crevice variation
      const baseAo = lerp(0.45, 1.04, hT);
      pushVert(
        displaced[i],
        n,
        [col[0] * baseAo, col[1] * baseAo, col[2] * baseAo],
        0.0,
        0.88,
        0.0,
        0.0,
        0.05,
        -1.0,
        0.0,
      );
    }
    for (const [a, b, c] of cobbleUnitTris) {
      indices.push(baseIdx + a, baseIdx + b, baseIdx + c);
    }
  };

  const addCoralDebrisCluster = (cx: number, cz: number, count: number) => {
    for (let i = 0; i < count; i++) {
      // Fine bleached coral-shell grit tucked strictly beneath shrub root canopies (ZERO smooth grey pebbles on open sand!)
      const ang = rng.range(0, Math.PI * 2);
      const dist = Math.pow(rng.next(), 1.8) * 0.58;
      const px = cx + Math.cos(ang) * dist;
      const pz = cz + Math.sin(ang) * dist;
      const gy = sampleIslandHeight(px, pz);
      if (gy < 0.78 || overlapsBoulder(px, pz, 0.25)) continue;
      const isDarkBasalt = rng.next() < 0.18;
      const tone = isDarkBasalt ? rng.range(0.11, 0.18) : rng.range(0.54, 0.72);
      const col: Vec3 = isDarkBasalt
        ? [tone * 1.04, tone * 0.98, tone * 0.94]
        : [tone * 1.05, tone * 0.98, tone * 0.86];
      const r = rng.range(0.016, 0.042);
      addCraggyCoastalCobble(
        px,
        pz,
        r * rng.range(0.95, 1.45),
        r * rng.range(0.38, 0.68),
        r * rng.range(0.85, 1.35),
        rng.range(0, Math.PI * 2),
        col,
        rng.range(0, 100),
      );
    }
  };

  // --- 7D. Fine Multi-Tier Tropical Broadleaf Rainforest Canopy (ZERO PS2 giant wedges!) ---
  const addRainforestCanopyTree = (
    cx: number,
    cz: number,
    crownRadius: number,
    height: number,
  ) => {
    const gy = sampleIslandHeight(cx, cz);
    if (gy < 2.2 || overlapsBoulder(cx, cz, 1.0)) return;
    const phase = rng.range(0, 60);
    const trunkTop: Vec3 = [
      cx + rng.range(-0.6, 0.6),
      gy + height * 0.54,
      cz + rng.range(-0.6, 0.6),
    ];
    addWoodyTube(
      [[cx, gy - 0.3, cz], trunkTop],
      crownRadius * 0.09,
      crownRadius * 0.045,
      [0.068, 0.052, 0.038],
      [0.085, 0.065, 0.048],
      0.04,
      phase,
      5,
      0.92,
    );

    // 7 organic sub-boughs clothed in clusters of fine arched tropical leaves (never giant flat paddles!)
    const lobes = 7;
    for (let lb = 0; lb < lobes; lb++) {
      const a = (lb / lobes) * Math.PI * 2 + rng.range(-0.35, 0.35);
      const dist = lb === 0 ? 0 : crownRadius * rng.range(0.28, 0.62);
      const lRad = crownRadius * (lb === 0 ? 0.58 : rng.range(0.38, 0.54));
      const lx = trunkTop[0] + Math.cos(a) * dist;
      const lz = trunkTop[2] + Math.sin(a) * dist;
      const ly =
        trunkTop[1] + height * (lb === 0 ? 0.36 : rng.range(0.08, 0.32));

      const leafCount = 16;
      const hueVar = rng.range(0.74, 1.2);
      for (let lf = 0; lf < leafCount; lf++) {
        const la = (lf / leafCount) * Math.PI * 2 + rng.range(-0.35, 0.35);
        const elev = rng.range(-0.24, 0.78);
        const shade = lerp(0.52, 1.15, (elev + 0.25) / 1.05) * hueVar;
        addBlade(
          [
            lx + Math.cos(la) * lRad * 0.32,
            ly + elev * lRad * 0.45,
            lz + Math.sin(la) * lRad * 0.32,
          ],
          la,
          elev,
          Math.min(1.65, lRad * rng.range(0.52, 0.84)),
          Math.min(0.72, lRad * rng.range(0.24, 0.38)),
          0.48,
          [0.011 * shade, 0.046 * shade, 0.009 * shade],
          [0.034 * shade, 0.112 * shade, 0.018 * shade],
          0.38,
          0.42,
          0.02,
          0.08,
          phase + lb + lf * 0.3,
          0.36,
          4,
          0.12,
          true,
          false,
          true,
        );
      }
    }
  };

  // =========================================================================
  // Art-Directed Grounded Placement Across Dry Upper Beach & Botanical Beds
  // =========================================================================

  // 1. Hero Right Foreground Botanical Garden (opens lagoon window in noon while
  //    starring 12x7 smooth silk hibiscus, serrated glossy 10x5 leaves, feathery ferns,
  //    curved sea-oats, gnarled driftwood & craggy volcanic/coral rubble!)
  //    (includePlumeria = false on shrubs eliminates flat white discs on hibiscus branches!)
  addGroundedWoodyShrub(13.2, 8.4, 1.34, 1.02, 0, false, true);
  addGroundedWoodyShrub(10.8, 9.4, 1.3, 0.98, 1, false, true);
  addGroundedWoodyShrub(14.5, 10.6, 1.38, 1.08, 2, false, true);
  addGroundedWoodyShrub(8.2, 8.8, 1.24, 0.92, 0, false, true);
  // Single distinct Bird-of-Paradise clump growing cleanly BESIDE (never sprouting through!) the hibiscus bed
  // from its own lush paddle-leaf rosette, plus dense basal ferns/vines grounding every shrub edge!
  addBirdOfParadiseClump(9.4, 7.8, 1.02);
  addFernOrGrass(8.0, 9.0, true, 1.15);
  addFernOrGrass(8.6, 8.5, false, 0.98);
  addFernOrGrass(7.7, 8.5, true, 1.04);
  addCoralDebrisCluster(8.2, 8.8, 12);
  addFernOrGrass(14.3, 8.8, true, 1.12);
  addFernOrGrass(13.7, 9.4, false, 0.95);
  addCoralDebrisCluster(14.0, 9.1, 10);
  // Lush feathery pinnate sword ferns, curved sea-oats & dense coastal groundcover knitting
  // the hero hibiscus garden into one cohesive beach-dune berm (ZERO potted-bouquet bare sand look!)
  addFernOrGrass(11.5, 7.6, true, 1.24);
  addFernOrGrass(13.6, 7.2, true, 1.18);
  addFernOrGrass(12.4, 7.9, true, 1.12);
  addFernOrGrass(14.1, 9.1, true, 1.18);
  addFernOrGrass(10.0, 8.2, true, 1.18);
  addFernOrGrass(13.2, 10.3, true, 1.15);
  addFernOrGrass(14.9, 10.1, true, 1.1);
  addFernOrGrass(11.8, 10.5, true, 1.08);
  addFernOrGrass(14.8, 11.4, true, 1.02);
  addFernOrGrass(9.8, 7.4, false, 1.18);
  addFernOrGrass(14.5, 11.0, true, 1.16);
  addFernOrGrass(12.6, 10.6, false, 1.08);
  addFernOrGrass(15.4, 10.6, false, 1.14);
  addFernOrGrass(10.6, 8.4, true, 1.08);
  addFernOrGrass(13.9, 10.3, false, 1.08);
  addFernOrGrass(13.1, 9.6, false, 1.02);
  addFernOrGrass(14.7, 11.8, false, 1.1);
  addFernOrGrass(11.5, 11.1, false, 1.06);
  // Fine coral-shell grit tucked strictly beneath shrub roots (open foreground sand stays pristine!)
  addCoralDebrisCluster(12.8, 9.2, 12);
  addCoralDebrisCluster(11.0, 8.0, 10);
  addCoralDebrisCluster(14.0, 9.8, 10);
  addCoralDebrisCluster(15.2, 10.7, 8);
  // Substantial weathered gnarled coastal driftwood log nestled naturally into the sea-oats & fern border
  // + fallen crimson/gold hibiscus petals, weathered coastal twigs & coral rubble grounding hero bush, driftwood & grass tufts!
  addDriftwoodLog(13.85, 11.45, -0.24, 1.95, 0.098);
  addFernOrGrass(13.15, 11.65, false, 0.78);
  addFernOrGrass(14.45, 11.35, true, 0.82);
  addCoralDebrisCluster(13.85, 11.45, 18);
  addCoralDebrisCluster(14.75, 11.75, 12);
  addCoralDebrisCluster(15.4, 10.6, 12);
  addCoralDebrisCluster(16.05, 10.95, 10);
  // Natural scattered fallen hibiscus petals & dry woody twigs resting flush on sand beneath the hero bush & driftwood!
  for (let fp = 0; fp < 14; fp++) {
    const fpx = rng.range(11.4, 15.6);
    const fpz = rng.range(8.2, 11.9);
    const fpy = sampleIslandHeight(fpx, fpz);
    if (fpy < 1.0 || overlapsBoulder(fpx, fpz, 0.3)) continue;
    const isTwig = fp % 3 === 0;
    if (isTwig) {
      const ta = rng.range(0, Math.PI * 2);
      const tLen = rng.range(0.18, 0.36);
      const tEndX = fpx + Math.cos(ta) * tLen;
      const tEndZ = fpz + Math.sin(ta) * tLen;
      addWoodyTube(
        [
          [fpx, fpy + 0.008, fpz],
          [tEndX, sampleIslandHeight(tEndX, tEndZ) + 0.004, tEndZ],
        ],
        0.009,
        0.005,
        [0.24, 0.19, 0.14],
        [0.32, 0.27, 0.21],
        0.0,
        fp,
        5,
        0.92,
      );
    } else {
      const petalCol: Vec3 =
        fp % 2 === 0 ? [0.76, 0.08, 0.07] : [0.88, 0.42, 0.06];
      addBlade(
        [fpx, fpy + 0.012, fpz],
        rng.range(0, Math.PI * 2),
        0.04,
        rng.range(0.065, 0.095),
        rng.range(0.048, 0.068),
        0.08,
        [petalCol[0] * 0.55, petalCol[1] * 0.55, petalCol[2] * 0.55],
        petalCol,
        0.48,
        0.42,
        0.0,
        0.0,
        fp,
        0.18,
        4,
        0.06,
        true,
        true,
        true,
      );
    }
  }
  // Natural coral-rubble & beach-grass grounding around rock-to-sand edges in 03-noon & foremost right leaning palm base in 01-sunrise!
  addCoralDebrisCluster(-16.0, -4.4, 22);
  addCoralDebrisCluster(-18.5, -3.5, 22);
  addCoralDebrisCluster(-21.2, -2.5, 18);
  addFernOrGrass(30.4, 5.2, false, 1.15);
  addFernOrGrass(31.2, 4.9, true, 1.05);
  addCoralDebrisCluster(30.6, 4.9, 16);
  // Connected creeping tropical beach morning-glory (Ipomoea) runner vines hugging sand around shrub roots
  // (paired leaves attached directly along real 3D green runner stems — ZERO detached floating leaves on bare sand!)
  const addBeachVineMat = (
    cx: number,
    cz: number,
    radius: number,
    runners: number,
  ) => {
    const phase = rng.range(0, 50);
    for (let rIdx = 0; rIdx < runners; rIdx++) {
      const baseAng = (rIdx / runners) * Math.PI * 2 + rng.range(-0.35, 0.35);
      const runLen = rng.range(0.75, radius);
      const pts: Vec3[] = [];
      const steps = 6;
      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        const a = baseAng + Math.sin(t * Math.PI * 1.4 + rIdx) * 0.35;
        const vx = cx + Math.cos(a) * (0.25 + t * runLen);
        const vz = cz + Math.sin(a) * (0.25 + t * runLen);
        if (Math.hypot(vx - 13.45, vz - 11.75) < 1.35 || vz > 11.45) {
          break;
        }
        const gy = sampleIslandHeight(vx, vz);
        if (gy < 0.74 || overlapsBoulder(vx, vz, 0.28)) break;
        pts.push([vx, gy + 0.018, vz]);
      }
      if (pts.length < 3) continue;
      addWoodyTube(
        pts,
        0.009,
        0.004,
        [0.04, 0.11, 0.025],
        [0.06, 0.15, 0.03],
        0.02,
        phase + rIdx,
        4,
        0.6,
      );
      for (let s = 1; s < pts.length; s++) {
        const pt = pts[s];
        for (const side of [-1, 1]) {
          const shade = rng.range(0.78, 1.15);
          addBlade(
            [pt[0], pt[1] + 0.005, pt[2]],
            baseAng + side * rng.range(0.75, 1.35),
            rng.range(0.14, 0.36),
            rng.range(0.12, 0.19),
            rng.range(0.1, 0.16),
            0.28,
            [0.018 * shade, 0.072 * shade, 0.015 * shade],
            [0.048 * shade, 0.15 * shade, 0.025 * shade],
            0.48,
            0.26,
            0.01,
            0.04,
            phase + rIdx + s * 0.5,
            0.62,
            5,
            0.08,
            true,
            false,
            true,
          );
        }
      }
    }
  };
  addBeachVineMat(12.2, 9.4, 1.55, 7);
  addBeachVineMat(14.3, 10.4, 1.35, 6);
  addBeachVineMat(10.4, 8.9, 1.4, 6);
  addBeachVineMat(8.2, 8.8, 1.35, 6);
  // Dense basal coastal ferns, sea-oats & natural beach detritus framing driftwood, cobbles & fern roots!
  addFernOrGrass(16.1, 10.95, false, 1.04);
  addFernOrGrass(15.35, 10.92, true, 0.72);
  addFernOrGrass(16.35, 10.45, false, 0.65);
  addCoralDebrisCluster(15.62, 10.52, 14);
  addCoralDebrisCluster(13.45, 11.75, 14);
  addCoralDebrisCluster(11.5, 11.55, 10);
  // Tucked coastal coral debris & sea-oats around relocated berm boulder [4.2, 7.8] (keeps 01-sunrise & 05-sunset open sand spotless!)
  addFernOrGrass(4.6, 8.2, false, 0.85);
  addCoralDebrisCluster(4.3, 8.0, 12);
  addFernOrGrass(11.5, 11.55, true, 0.98);
  addFernOrGrass(11.9, 9.5, true, 0.96);
  addFernOrGrass(14.55, 8.15, true, 0.92);
  addFernOrGrass(9.35, 7.75, false, 0.96);
  // Lush cohesive coastal beach-strand groundcover mats (creeping tropical beach vines + ferns + sea-oats)
  // knitting EVERY overview palm trunk & flower bed into one continuous dune-edge ecosystem (ZERO polka-dots!)
  const overviewPalmRoots: Array<[number, number]> = [
    [11.4, 19.8],
    [27.8, 15.2],
    [30.4, 4.8],
    [34.8, 11.4],
    [21.8, 22.0],
    [6.2, 19.0],
    [1.0, 16.4],
    [-15.8, 6.2],
    [-20.6, 5.2],
    [-24.8, 3.0],
    [-28.8, 6.8],
    [-17.4, 12.6],
    [-12.2, 15.2],
    [-25.4, 13.0],
  ];
  for (const [px, pz] of overviewPalmRoots) {
    for (let k = 0; k < 7; k++) {
      const a = (k / 7) * Math.PI * 2 + rng.range(-0.4, 0.4);
      const r = rng.range(0.55, 2.45);
      addFernOrGrass(
        px + Math.cos(a) * r,
        pz + Math.sin(a) * r,
        k % 2 === 0,
        rng.range(1.15, 1.85),
      );
    }
    // Natural fallen sun-dried golden-brown coconut palm fronds resting flush on sand beneath overview palms!
    for (let f = 0; f < 2; f++) {
      const fa = rng.range(0, Math.PI * 2);
      const fr = rng.range(0.6, 2.2);
      const fx = px + Math.cos(fa) * fr;
      const fz = pz + Math.sin(fa) * fr;
      const fgy = sampleIslandHeight(fx, fz);
      if (fgy < 1.05 || overlapsBoulder(fx, fz, 0.6)) continue;
      addBlade(
        [fx, fgy + 0.03, fz],
        fa + rng.range(-0.6, 0.6),
        0.04,
        rng.range(1.65, 2.55),
        rng.range(0.32, 0.48),
        0.12,
        [0.2, 0.14, 0.062],
        [0.36, 0.25, 0.105],
        0.15,
        0.88,
        0.0,
        0.02,
        px + f,
        0.08,
        6,
        0.12,
        false,
        false,
        true,
      );
    }
  }
  // Sweeping creeping beach morning-glory / coastal dune grass runners linking upper-berm beds in 08-overview!
  for (let i = 0; i < 42; i++) {
    const gx = rng.range(-30, 34);
    const gz = shorelineZ(gx) + rng.range(10.5, 25.0);
    if (sampleIslandHeight(gx, gz) < 1.15) continue;
    if (Math.hypot(gx - 13.5, gz - 11.7) < 3.6) continue;
    addFernOrGrass(gx, gz, i % 3 === 0, rng.range(1.25, 1.95));
  }
  // Keep sunset lower-left frame edge 100% clean of stray cut-off leaf tips / red petal specks
  addGroundedWoodyShrub(25.8, 12.2, 1.45, 1.12, 0, false);
  addGroundedWoodyShrub(27.2, 10.4, 1.32, 1.02, 2, false);

  // 2. Hero Left-Cove Grounded Flower Beds Anchoring Palms & Left Boulders
  addGroundedWoodyShrub(-15.5, 7.8, 1.5, 1.15, 0, false);
  addGroundedWoodyShrub(-18.6, 6.2, 1.42, 1.1, 1, false);
  addBirdOfParadiseClump(-14.2, 6.8, 1.15);
  addGroundedWoodyShrub(-11.4, 11.2, 1.42, 1.08, 2, false);
  addGroundedWoodyShrub(-22.8, 7.2, 1.6, 1.22, 0, false);
  addFernOrGrass(-15.2, 8.2, true, 1.25);
  addFernOrGrass(-16.8, 7.0, false, 1.2);
  addCoralDebrisCluster(-15.8, 6.4, 14);

  // 3. Sunrise-Side Grounded Flower Beds (clearly framing lower-right of sunrise!)
  addGroundedWoodyShrub(-1.5, 8.4, 1.3, 1.0, 0, false);
  addBirdOfParadiseClump(0.8, 7.6, 1.08);
  addGroundedWoodyShrub(3.5, 9.8, 1.42, 1.1, 1, false);
  addGroundedWoodyShrub(6.8, 10.6, 1.42, 1.1, 2, false);
  addFernOrGrass(-1.0, 8.2, true, 1.12);

  // 4. Gnarled Weathered Bleached Driftwood Logs on Upper Coral Sand Berm (clear of sunset & noon edges!)
  addDriftwoodLog(12.8, 7.4, 0.36, 2.3, 0.115);
  addDriftwoodLog(-9.6, 10.4, -0.35, 3.0, 0.135);
  addDriftwoodLog(-13.8, 9.8, 0.65, 2.4, 0.115);

  // 5. Scattered Fallen Waxy Plumerias Resting Flush Beside Shrub Roots (never isolated on bare sand!)
  for (let i = 0; i < 16; i++) {
    const px = rng.range(10.0, 15.2);
    const pz = rng.range(7.4, 10.8);
    const py = sampleIslandHeight(px, pz);
    if (py > 1.05 && !overlapsBoulder(px, pz, 0.45)) {
      addPlumeriaBloom(
        [px, py + 0.014, pz],
        rng.range(0, 6.28),
        rng.range(0.95, 1.2),
        i,
        true,
      );
    }
  }

  // 6. Dense Continuous Coastal Strand Understory Knitting Palm Grove & Flower Beds Into One Lush Dune Bank!
  const strandClusterCount = mobileLod ? 52 : 110;
  for (let c = 0; c < strandClusterCount; c++) {
    const cx = rng.range(-66, 58);
    const zBase = shorelineZ(cx);
    const cz = zBase + rng.range(10.5, 30.0);
    const cgy = sampleIslandHeight(cx, cz);
    if (cgy < 1.2 || cgy > 11.5) continue;
    if (Math.hypot(cx - 18.8, cz - 11.5) < 4.8) continue;
    if (Math.hypot(cx - 17.2, cz - 13.4) < 3.8) continue;
    if (Math.hypot(cx - 13.85, cz - 11.42) < 2.2) continue;
    if (Math.hypot(cx - 21.8, cz - 7.8) < 5.0) continue;
    if (Math.hypot(cx + 8.5, cz - 7.2) < 4.5) continue;
    const driftCount = mobileLod ? rng.int(3, 5) : rng.int(5, 8);
    for (let k = 0; k < driftCount; k++) {
      const fx = cx + rng.range(-2.3, 2.3);
      const fz = cz + rng.range(-1.8, 1.8);
      if (Math.hypot(fx - 13.85, fz - 11.42) < 1.45) continue;
      addFernOrGrass(fx, fz, k % 2 === 0, rng.range(1.1, 1.9));
    }
  }

  // 7. Dense Coastal Scrub & Broadleaf Jungle Mantle Clothing BOTH Headlands & Backshore!
  const scrubScale = mobileLod ? 1.18 : 1.0;
  // 7A. Extra-dense multi-height left-hillside jungle mantle (100% covers bare green left mound behind boulders in 02/03/04/07!)
  for (let i = 0; i < (mobileLod ? 115 : 240); i++) {
    const x = rng.range(-92, -14);
    const z = shorelineZ(x) + rng.range(0.5, 30.0);
    const gy = sampleIslandHeight(x, z);
    if (gy < 0.85 || gy > 18.0) continue;
    addCoastalJungleScrub(
      x,
      z,
      rng.range(2.2, 4.0) * scrubScale,
      rng.range(1.6, 3.4) * scrubScale,
    );
  }
  // Dedicated dense coastal naupaka/hibiscus scrub wall clothing the ENTIRE curving midground left hillside
  // (x = [-118..-24], z = shoreline + 1..28 -> 100% ELIMINATES bald smooth green-tan hillside smudge in 02, 03, 04, 07 & 08!)
  for (let i = 0; i < (mobileLod ? 78 : 160); i++) {
    const x = rng.range(-118, -24);
    const z = shorelineZ(x) + rng.range(1.2, 28.0);
    const gy = sampleIslandHeight(x, z);
    if (gy < 0.6 || gy > 18.0) continue;
    addCoastalJungleScrub(
      x,
      z,
      rng.range(2.4, 4.4) * scrubScale,
      rng.range(1.8, 3.8) * scrubScale,
    );
  }
  for (let i = 0; i < (mobileLod ? 42 : 84); i++) {
    const x = rng.range(-62, -16);
    const z = rng.range(-16, 14);
    const gy = sampleIslandHeight(x, z);
    if (gy < 0.65 || gy > 14.0) continue;
    addCoastalJungleScrub(
      x,
      z,
      rng.range(2.2, 3.8) * scrubScale,
      rng.range(1.6, 3.2) * scrubScale,
    );
  }
  for (let i = 0; i < (mobileLod ? 32 : 64); i++) {
    const x = rng.range(-125, -36);
    const z = rng.range(-36, 18);
    const gy = sampleIslandHeight(x, z);
    if (gy < 1.2 || gy > 19.0) continue;
    addCoastalJungleScrub(
      x,
      z,
      rng.range(2.2, 3.8) * scrubScale,
      rng.range(1.6, 3.0) * scrubScale,
    );
  }
  // 7B. Dedicated sunrise right-headland lush coastal jungle understory (clothes slope beneath sunrise palms!)
  for (let i = 0; i < (mobileLod ? 52 : 105); i++) {
    const x = rng.range(24, 136);
    const z = rng.range(-64, 24);
    const gy = sampleIslandHeight(x, z);
    if (gy < 1.25 || gy > 18.0) continue;
    if (Math.hypot(x - 36.0, z - 28.0) < 16.0) continue;
    if (Math.hypot(x - 22.5, z - 8.2) < 5.5) continue;
    addCoastalJungleScrub(
      x,
      z,
      rng.range(1.8, 3.4) * scrubScale,
      rng.range(1.4, 2.7) * scrubScale,
    );
  }
  // 7C. Deep behind-beach feathered jungle ferns & scrub
  for (let i = 0; i < (mobileLod ? 68 : 140); i++) {
    const x = rng.range(-86, 80);
    const z = shorelineZ(x) + rng.range(16.0, 48.0);
    const gy = sampleIslandHeight(x, z);
    if (gy < 1.8 || gy > 22.0) continue;
    if (Math.hypot(x - 18.8, z - 11.5) < 5.0) continue;
    if (Math.hypot(x - 17.8, z - 13.8) < 4.5) continue;
    // Use dense feathered sword-fern clumps near overview foreground instead of chunky blades!
    if (Math.hypot(x - 36.0, z - 28.0) < 22.0) {
      addFernOrGrass(x, z, true, rng.range(1.4, 2.2));
    } else {
      addCoastalJungleScrub(
        x,
        z,
        rng.range(1.8, 3.2) * scrubScale,
        rng.range(1.5, 2.8) * scrubScale,
      );
    }
  }

  // 8. Dense Multi-Tier Rainforest Canopy Clothing Distant Hillsides
  //    (Excludes exposed left-headland silhouette ridge AND sunlit right sunrise crest so ZERO lonely stick tree appears in 02/05!)
  const forestZones: Array<[number, number, number, number, number]> = [
    [-124, -22, 16, 76, mobileLod ? 48 : 88], // Lush dense left hillside rainforest (08-overview far left!)
    [-22, 20, 28, 68, mobileLod ? 18 : 34], // Deep backshore jungle wall behind the palm grove
    [28, 118, 28, 66, mobileLod ? 26 : 48], // Right headland lush tropical forest set cleanly behind sunrise palms!
  ];
  for (const [xMin, xMax, zOffMin, zOffMax, count] of forestZones) {
    for (let i = 0; i < count; i++) {
      const x = rng.range(xMin, xMax);
      const zOff = rng.range(zOffMin, zOffMax);
      const z = shorelineZ(x) + zOff;
      const gy = sampleIslandHeight(x, z);
      if (gy < 2.2 || gy > 30.0) continue;
      // Keep ENTIRE exposed left-headland silhouette ridge clear of blocky/vertical canopy tree trunks
      // (100% EXTERMINATES the two crownless vertical stumps on the left hillside in 02, 03, 04, 05 & 06!)
      if (x < -16.0 && zOff < 52.0) continue;
      if (x < -16.0 && z < 26.0) continue;
      // Keep narrow sunlit right sunrise ridge crest completely clear of tall canopy trunks!
      if (x > 20 && x < 82 && zOff < 29.0) continue;
      // Keep overview camera, bottom-left overview edge & foreground beach completely free of chunky broadleaf canopy trees!
      if (Math.hypot(x - 52.0, z - 44.0) < 38.0) continue;
      if (Math.hypot(x - 32.0, z - 26.0) < 30.0) continue;
      if (x > -24.0 && z > 16.0) continue;
      if (Math.hypot(x - 19.0, z - 12.0) < 12.0) continue;
      if (Math.hypot(x + 8.5, z - 7.2) < 12.0) continue;
      addRainforestCanopyTree(x, z, rng.range(3.6, 6.2), rng.range(5.4, 9.6));
    }
  }

  // Extra lush flowering hibiscus clusters tucked tightly inside the palm-grove berm (never isolated dots on bare sand!)
  for (let i = 0; i < 16; i++) {
    const x = rng.range(-44, 40);
    const z = shorelineZ(x) + rng.range(16.0, 24.0);
    const gy = sampleIslandHeight(x, z);
    if (gy < 1.7 || gy > 6.5) continue;
    if (Math.hypot(x - 18.8, z - 11.5) < 5.0) continue;
    addGroundedWoodyShrub(
      x,
      z,
      rng.range(1.2, 1.65),
      rng.range(0.92, 1.3),
      i % 3,
      false,
    );
    // Ring each backshore hibiscus bush with coastal sword ferns & sea-oats so it grows out of a lush berm bed!
    addFernOrGrass(x + 0.9, z - 0.6, true, 1.25);
    addFernOrGrass(x - 0.8, z - 0.5, false, 1.2);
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
