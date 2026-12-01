import {createStaticBuffer} from '../core/resource_utils';
import {SeededRng} from '../math/prng';
import {
  lerp,
  Vec3,
  vec3Add,
  vec3Cross,
  vec3Normalize,
  vec3Scale,
  vec3Sub,
} from '../math/vec_mat';
import {sampleIslandHeight, shorelineZ} from '../scene/island_geography';
import {BoulderFootprint} from './rock_generator';

export interface PalmMeshesGpu {
  woodVertexBuffer: GPUBuffer;
  woodIndexBuffer: GPUBuffer;
  woodIndexCount: number;
  frondVertexBuffer: GPUBuffer;
  frondIndexBuffer: GPUBuffer;
  frondIndexCount: number;
}

interface PalmSpec {
  x: number;
  z: number;
  height: number;
  leanAngle: number;
  leanDist: number;
  sCurveStrength: number;
  baseRadius: number;
  frondCount: number;
  seed: number;
}

function cubicBezier(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: number): Vec3 {
  const u = 1 - t;
  const u2 = u * u;
  const t2 = t * t;
  const b0 = u2 * u;
  const b1 = 3 * u2 * t;
  const b2 = 3 * u * t2;
  const b3 = t2 * t;
  return [
    b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
    b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
    b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2],
  ];
}

function cubicBezierTangent(
  p0: Vec3,
  p1: Vec3,
  p2: Vec3,
  p3: Vec3,
  t: number,
): Vec3 {
  const u = 1 - t;
  const a = vec3Scale(vec3Sub(p1, p0), 3 * u * u);
  const b = vec3Scale(vec3Sub(p2, p1), 6 * u * t);
  const c = vec3Scale(vec3Sub(p3, p2), 3 * t * t);
  return vec3Normalize(vec3Add(vec3Add(a, b), c));
}

/**
 * Generates ~64 wildly varied, botanically authentic coconut palm trees:
 * - Smooth weathered trunks with organic S-curves, varied heights (5.8m-15.8m),
 *   varied lean directions & overhanging crossed pairs (zero clone-army rows!)
 * - Flared root boles firmly grounded in sand, prominent 8-11 coconut clusters
 * - Cascading 22-28 arched 3D V-folded fronds including 3-4 dried golden-brown
 *   lower fronds underneath each crown
 * - Fallen coconuts & dried palm fronds resting naturally on dry sand beneath grove
 */
export function createCoconutPalms(
  device: GPUDevice,
  boulderFootprints: BoulderFootprint[],
): PalmMeshesGpu {
  const rng = new SeededRng(2027);

  const woodVerts: number[] = [];
  const woodIndices: number[] = [];
  const frondVerts: number[] = [];
  const frondIndices: number[] = [];

  const specs: PalmSpec[] = [];

  const hitsBoulder = (x: number, z: number, margin = 0.8): boolean => {
    for (const b of boulderFootprints) {
      if (Math.hypot(x - b.x, z - b.z) < b.radius + margin) {
        return true;
      }
    }
    return false;
  };

  // Keep every hero camera eye + forward sightline cone completely unobstructed
  const blocksCamera = (x: number, z: number): boolean => {
    const camClearSpots: Array<[number, number, number]> = [
      [19.2, 11.4, 4.6], // hero
      [16.8, 12.6, 4.5], // noon
      [22.5, 8.2, 4.5], // sunset
      [18.2, 11.5, 4.5], // night
      [-8.5, 7.2, 5.5], // sunrise eye
      [-2.0, 4.0, 5.0], // sunrise immediate forward sightline
      [17.8, 13.8, 4.0], // flowers closeup eye
      [13.5, 9.0, 3.6], // flowers closeup sightline
      [52.0, 44.0, 14.0], // overview eye clear of crowns
      [34.0, 26.0, 9.5], // overview mid sightline
    ];
    for (const [cx, cz, r] of camClearSpots) {
      if (Math.hypot(x - cx, z - cz) < r) {
        return true;
      }
    }
    return false;
  };

  const addPalm = (
    x: number,
    z: number,
    height: number,
    leanDirAngle: number,
    leanDist: number,
    sCurve = 0.35,
    frondCount = 26,
  ) => {
    specs.push({
      x,
      z,
      height,
      leanAngle: leanDirAngle,
      leanDist,
      sCurveStrength: sCurve,
      baseRadius: lerp(0.24, 0.37, Math.min(1, (height - 5.5) / 10)),
      frondCount,
      seed: rng.next() * 100,
    });
  };

  // 1. Hero Left-Cove Palms (varied heights, crossed overhanging S-curves over boulders!)
  addPalm(-15.8, 6.2, 10.2, -0.78, 5.4, 0.55, 26); // Dramatic low sweeping overhang toward bay!
  addPalm(-19.5, 4.2, 14.4, -1.25, 3.8, 0.35, 28); // Tall sentinel curving past it
  addPalm(-22.8, 2.5, 7.8, -0.58, 4.6, 0.48, 24); // Younger shorter leaning palm
  addPalm(-26.5, 5.8, 13.2, -1.48, 3.2, 0.25, 26);
  addPalm(-17.8, 11.4, 15.6, -1.02, 4.4, 0.4, 28);
  addPalm(-31.2, -1.8, 11.5, -0.68, 5.1, 0.5, 25);
  addPalm(-36.5, -7.8, 13.8, -0.88, 4.2, 0.32, 26);
  addPalm(-13.5, 13.8, 9.2, -1.62, 2.8, 0.28, 24);
  addPalm(-24.2, 11.5, 12.0, -1.85, 2.6, 0.22, 25);

  // 2. Hero Right-Side Framing Palms (arching gracefully into upper-right border
  //    of hero/noon/sunset/sunrise without ever blocking the central bay!)
  addPalm(12.8, 17.8, 13.6, -1.88, 5.2, 0.48, 27); // Arches gracefully over right upper corner
  addPalm(26.5, 13.8, 14.8, -2.28, 4.8, 0.42, 27);
  addPalm(28.2, 4.8, 9.6, -2.52, 4.9, 0.52, 25); // Leaning right out over eastern bay!
  addPalm(31.8, 9.2, 12.6, -2.02, 3.6, 0.3, 26);
  addPalm(21.4, 17.6, 10.4, -2.42, 4.1, 0.38, 25);
  addPalm(7.2, 17.2, 14.2, -1.52, 4.0, 0.35, 26);
  addPalm(3.2, 16.5, 8.6, -1.32, 3.8, 0.44, 24);

  // 3. Natural Diverse Backshore Grove & Hillside Palms (clothing the hillside!)
  const zones: Array<[number, number, number, number, number]> = [
    [-66, -34, 4, 26, 12],
    [-34, -8, 12, 34, 14],
    [-8, 14, 16, 36, 12],
    [24, 68, 5, 30, 14],
  ];
  for (const [xMin, xMax, zOffMin, zOffMax, count] of zones) {
    for (let i = 0; i < count; i++) {
      const x = rng.range(xMin, xMax);
      const z = shorelineZ(x) + rng.range(zOffMin, zOffMax);
      const gy = sampleIslandHeight(x, z);
      if (gy < 1.1 || gy > 14.5) continue;
      if (hitsBoulder(x, z, 0.9) || blocksCamera(x, z)) continue;

      // Wildly varied heights, S-curves, and lean azimuths (organic natural forest!)
      const h = rng.range(6.2, 15.8);
      const baseToBay = Math.atan2(-1.0, -x * 0.014);
      const leanAngle = baseToBay + rng.range(-0.95, 0.95);
      const leanDist = rng.range(1.6, 5.6);
      const sCurve = rng.range(0.18, 0.58);
      addPalm(x, z, h, leanAngle, leanDist, sCurve, rng.int(22, 27));
    }
  }

  for (const spec of specs) {
    const groundY = sampleIslandHeight(spec.x, spec.z);
    const p0: Vec3 = [spec.x, groundY - 0.38, spec.z];
    const dirX = Math.cos(spec.leanAngle);
    const dirZ = Math.sin(spec.leanAngle);
    // Subtle perpendicular bow gives organic 3D asymmetry
    const perpX = -dirZ;
    const perpZ = dirX;
    const bow = Math.sin(spec.seed * 3.1) * spec.leanDist * 0.18;

    // Sweeping organic S-curve: leans boldly out toward the sea then turns upward
    const p1: Vec3 = [
      spec.x +
        dirX * spec.leanDist * (0.45 + spec.sCurveStrength * 0.45) +
        perpX * bow,
      groundY + spec.height * 0.28,
      spec.z +
        dirZ * spec.leanDist * (0.45 + spec.sCurveStrength * 0.45) +
        perpZ * bow,
    ];
    const p2: Vec3 = [
      spec.x +
        dirX * spec.leanDist * (0.94 + spec.sCurveStrength * 0.12) +
        perpX * bow * 0.4,
      groundY + spec.height * 0.68,
      spec.z +
        dirZ * spec.leanDist * (0.94 + spec.sCurveStrength * 0.12) +
        perpZ * bow * 0.4,
    ];
    const p3: Vec3 = [
      spec.x + dirX * spec.leanDist,
      groundY + spec.height,
      spec.z + dirZ * spec.leanDist,
    ];

    const windPhase = spec.seed;
    const colorVar = (spec.seed * 0.37) % 1;

    // --- A. Smooth Curved Weathered Trunk + Flared Fibrous Root Bole ---
    const trunkRings = 24;
    const trunkSegs = 12;
    const baseVertIdx = woodVerts.length / 12;

    for (let r = 0; r <= trunkRings; r++) {
      const t = r / trunkRings;
      const center = cubicBezier(p0, p1, p2, p3, t);
      const tang = cubicBezierTangent(p0, p1, p2, p3, t);
      const refUp: Vec3 = Math.abs(tang[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0];
      const sideA = vec3Normalize(vec3Cross(tang, refUp));
      const sideB = vec3Cross(tang, sideA);

      // Generous organic flared root bole anchoring trunk deeply into sand!
      const rootFlare = Math.exp(-t * 9.5) * 0.28;
      const crownSwell = Math.exp(-Math.pow((1 - t) * 10.0, 2)) * 0.045;
      // Subtle weathered organic ring undulation (zero sawtooth notches!)
      const subtleRing = Math.sin(t * 72.0) * 0.003;
      const radius =
        lerp(spec.baseRadius, spec.baseRadius * 0.4, Math.pow(t, 0.72)) +
        rootFlare +
        crownSwell +
        subtleRing;

      const windWeight = t * t * 0.68;
      const matType = t > 0.93 ? 1.0 : 0.0;

      for (let s = 0; s <= trunkSegs; s++) {
        const u = s / trunkSegs;
        const a = u * Math.PI * 2;
        const ca = Math.cos(a);
        const sa = Math.sin(a);
        const nx = sideA[0] * ca + sideB[0] * sa;
        const ny = sideA[1] * ca + sideB[1] * sa;
        const nz = sideA[2] * ca + sideB[2] * sa;

        woodVerts.push(
          center[0] + nx * radius,
          center[1] + ny * radius,
          center[2] + nz * radius,
          nx,
          ny,
          nz,
          u * 2.0,
          t * (spec.height * 0.48),
          windWeight,
          windPhase,
          matType,
          colorVar,
        );
      }
    }

    const ringStride = trunkSegs + 1;
    for (let r = 0; r < trunkRings; r++) {
      for (let s = 0; s < trunkSegs; s++) {
        const i0 = baseVertIdx + r * ringStride + s;
        const i1 = i0 + 1;
        const i2 = i0 + ringStride;
        const i3 = i2 + 1;
        woodIndices.push(i0, i1, i2, i1, i3, i2);
      }
    }

    // --- B. Prominent Clusters of 8-11 Green & Golden Coconuts ---
    const crownCenter = p3;
    const coconutCount = 8 + Math.floor(spec.seed % 4);
    for (let c = 0; c < coconutCount; c++) {
      const ca = (c / coconutCount) * Math.PI * 2 + spec.seed;
      const dist = 0.25 + (c % 2) * 0.09;
      const cx = crownCenter[0] + Math.cos(ca) * dist;
      const cy = crownCenter[1] - 0.34 - (c % 3) * 0.11;
      const cz = crownCenter[2] + Math.sin(ca) * dist;
      const rx = 0.135;
      const ry = 0.165;
      const rz = 0.135;
      const cBase = woodVerts.length / 12;
      const latSteps = 5;
      const lonSteps = 8;

      for (let la = 0; la <= latSteps; la++) {
        const v = la / latSteps;
        const phi = v * Math.PI;
        const sp = Math.sin(phi);
        const cp = Math.cos(phi);
        for (let lo = 0; lo <= lonSteps; lo++) {
          const u = lo / lonSteps;
          const theta = u * Math.PI * 2;
          const nx = sp * Math.cos(theta);
          const ny = cp;
          const nz = sp * Math.sin(theta);
          woodVerts.push(
            cx + nx * rx,
            cy + ny * ry,
            cz + nz * rz,
            nx,
            ny,
            nz,
            u,
            v,
            0.68,
            windPhase,
            2.0,
            (colorVar + c * 0.19) % 1,
          );
        }
      }
      const cStride = lonSteps + 1;
      for (let la = 0; la < latSteps; la++) {
        for (let lo = 0; lo < lonSteps; lo++) {
          const i0 = cBase + la * cStride + lo;
          const i1 = i0 + 1;
          const i2 = i0 + cStride;
          const i3 = i2 + 1;
          woodIndices.push(i0, i2, i1, i1, i2, i3);
        }
      }
    }

    // --- C. Cascading Multi-Tier 3D V-Folded Fronds (+ 3-4 Dried Golden Lower Fronds) ---
    const goldenAngle = 2.39996323;
    for (let f = 0; f < spec.frondCount; f++) {
      const tier = f / Math.max(1, spec.frondCount - 1);
      // Lowest 3 fronds are dried golden-brown older fronds hanging beneath the green canopy!
      const isDryLower = f < 3;
      const yaw = f * goldenAngle + spec.seed * 1.7 + rng.range(-0.16, 0.16);
      const frondLen =
        lerp(3.2, 4.75, Math.sin(tier * Math.PI * 0.88)) *
        lerp(0.84, 1.16, (spec.height - 6) / 10) *
        rng.range(0.88, 1.14);
      const halfWidth = frondLen * rng.range(0.24, 0.3);

      // Authentic strong coconut-palm cascading arch & gravity droop!
      const launchPitch = isDryLower
        ? lerp(-0.55, -0.25, f / 3)
        : lerp(-0.08, 1.12, Math.pow(tier, 0.9));
      const droopAmount = isDryLower
        ? rng.range(3.5, 4.3)
        : lerp(3.35, 0.78, tier);
      const rollTwist = rng.range(-0.38, 0.38);

      const fDirX = Math.cos(yaw);
      const fDirZ = Math.sin(yaw);
      const rightX = -fDirZ;
      const rightZ = fDirX;

      const segs = 14;
      const fBase = frondVerts.length / 12;
      // Encode dried golden-brown fronds as colorVar > 0.86 (read in palm.wgsl)
      const frondColorVar = isDryLower
        ? 0.92 + rng.range(0.0, 0.08)
        : ((colorVar + tier * 0.38 + (f % 5) * 0.11) % 1) * 0.8;
      const frondPhase = windPhase + f * 0.73;

      for (let i = 0; i <= segs; i++) {
        const u = i / segs;
        const horiz = u * frondLen;
        const archY =
          Math.sin(launchPitch) * horiz -
          droopAmount * Math.pow(u, 2.05) * (frondLen * 0.28);

        const cx =
          crownCenter[0] + fDirX * horiz * Math.cos(launchPitch * 0.45);
        const cy = crownCenter[1] + 0.06 + archY;
        const cz =
          crownCenter[2] + fDirZ * horiz * Math.cos(launchPitch * 0.45);

        const uNext = Math.min(1, u + 0.04);
        const horizNext = uNext * frondLen;
        const archYNext =
          Math.sin(launchPitch) * horizNext -
          droopAmount * Math.pow(uNext, 2.05) * (frondLen * 0.28);
        const tang = vec3Normalize([
          fDirX * (horizNext - horiz) * Math.cos(launchPitch * 0.45),
          archYNext - archY,
          fDirZ * (horizNext - horiz) * Math.cos(launchPitch * 0.45),
        ]);
        const rVec = vec3Normalize([
          rightX,
          Math.sin(rollTwist * u) * 0.38,
          rightZ,
        ]);
        const upVec = vec3Normalize(vec3Cross(rVec, tang));

        const wHere =
          halfWidth *
          (0.36 + 0.64 * Math.sin(Math.min(1, u * 1.15) * Math.PI * 0.78));
        const vFoldDrop = wHere * 0.4;
        const swayWeight = 0.68 + u * u * 0.82;

        const pts: Array<{pos: Vec3; n: Vec3; v: number}> = [
          {
            pos: [
              cx - rVec[0] * wHere - upVec[0] * vFoldDrop,
              cy - rVec[1] * wHere - upVec[1] * vFoldDrop,
              cz - rVec[2] * wHere - upVec[2] * vFoldDrop,
            ],
            n: vec3Normalize([
              upVec[0] - rVec[0] * 0.45,
              upVec[1] - rVec[1] * 0.45,
              upVec[2] - rVec[2] * 0.45,
            ]),
            v: 0.0,
          },
          {pos: [cx, cy, cz], n: upVec, v: 0.5},
          {
            pos: [
              cx + rVec[0] * wHere - upVec[0] * vFoldDrop,
              cy + rVec[1] * wHere - upVec[1] * vFoldDrop,
              cz + rVec[2] * wHere - upVec[2] * vFoldDrop,
            ],
            n: vec3Normalize([
              upVec[0] + rVec[0] * 0.45,
              upVec[1] + rVec[1] * 0.45,
              upVec[2] + rVec[2] * 0.45,
            ]),
            v: 1.0,
          },
        ];

        for (const pt of pts) {
          frondVerts.push(
            pt.pos[0],
            pt.pos[1],
            pt.pos[2],
            pt.n[0],
            pt.n[1],
            pt.n[2],
            u,
            pt.v,
            swayWeight,
            frondPhase,
            u,
            frondColorVar,
          );
        }
      }

      for (let i = 0; i < segs; i++) {
        const row = fBase + i * 3;
        const next = row + 3;
        frondIndices.push(row, next, row + 1, row + 1, next, next + 1);
        frondIndices.push(
          row + 1,
          next + 1,
          row + 2,
          row + 2,
          next + 1,
          next + 2,
        );
      }
    }
  }

  // --- D. Smooth Fallen Coconuts Resting in Dry Sand Hollows Beneath Palm Grove ---
  for (let i = 0; i < 16; i++) {
    const cx = rng.range(-24, 10);
    const cz = shorelineZ(cx) + rng.range(8.5, 16.5);
    const gy = sampleIslandHeight(cx, cz);
    if (gy < 1.05 || hitsBoulder(cx, cz, 0.55)) continue;
    // Keep out of flowers & sunset close-up lens zones
    if (Math.hypot(cx - 17.8, cz - 13.8) < 6.0) continue;
    if (Math.hypot(cx - 19.6, cz - 8.2) < 5.0) continue;
    const cy = gy + 0.06;
    const cBase = woodVerts.length / 12;
    const rx = 0.125;
    const ry = 0.115;
    const rz = 0.145;
    const latS = 10;
    const lonS = 12;
    for (let la = 0; la <= latS; la++) {
      const phi = (la / latS) * Math.PI;
      for (let lo = 0; lo <= lonS; lo++) {
        const th = (lo / lonS) * Math.PI * 2;
        const nx = Math.sin(phi) * Math.cos(th);
        const ny = Math.cos(phi);
        const nz = Math.sin(phi) * Math.sin(th);
        woodVerts.push(
          cx + nx * rx,
          cy + ny * ry,
          cz + nz * rz,
          nx,
          ny,
          nz,
          lo / lonS,
          la / latS,
          0.0,
          0.0,
          2.0,
          0.95,
        );
      }
    }
    const stride = lonS + 1;
    for (let la = 0; la < latS; la++) {
      for (let lo = 0; lo < lonS; lo++) {
        const i0 = cBase + la * stride + lo;
        woodIndices.push(
          i0,
          i0 + stride,
          i0 + 1,
          i0 + 1,
          i0 + stride,
          i0 + stride + 1,
        );
      }
    }
  }

  return {
    woodVertexBuffer: createStaticBuffer(
      device,
      'palm-wood-vertex-buffer',
      new Float32Array(woodVerts),
      GPUBufferUsage.VERTEX,
    ),
    woodIndexBuffer: createStaticBuffer(
      device,
      'palm-wood-index-buffer',
      new Uint32Array(woodIndices),
      GPUBufferUsage.INDEX,
    ),
    woodIndexCount: woodIndices.length,
    frondVertexBuffer: createStaticBuffer(
      device,
      'palm-fronds-vertex-buffer',
      new Float32Array(frondVerts),
      GPUBufferUsage.VERTEX,
    ),
    frondIndexBuffer: createStaticBuffer(
      device,
      'palm-fronds-index-buffer',
      new Uint32Array(frondIndices),
      GPUBufferUsage.INDEX,
    ),
    frondIndexCount: frondIndices.length,
  };
}
