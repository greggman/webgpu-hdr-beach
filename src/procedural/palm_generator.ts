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
 * Generates ~52 botanically rich, individually unique coconut palm trees:
 * - Organic S-curved leaning trunks with flared root boles, geometric ring
 *   scars, and tapered crown shafts
 * - Clusters of green/amber coconuts tucked directly under the crown
 * - 22-26 arched 3D V-folded fronds per tree at multi-tier crown angles
 *
 * Vertex layout (12 floats = 48 bytes):
 *   pos.xyz (3), normal.xyz (3), uv.xy (2), meta.xyzw (4)
 *   Wood meta:  x = windWeight, y = windPhase, z = materialType (0=bark, 1=crown, 2=coconut), w = colorVar
 *   Frond meta: x = windWeight, y = windPhase, z = frondFracU, w = colorVar
 */
export function createCoconutPalms(device: GPUDevice): PalmMeshesGpu {
  const rng = new SeededRng(2026);

  const woodVerts: number[] = [];
  const woodIndices: number[] = [];
  const frondVerts: number[] = [];
  const frondIndices: number[] = [];

  const specs: PalmSpec[] = [];

  const addPalm = (
    x: number,
    z: number,
    height: number,
    leanDirAngle: number,
    leanDist: number,
    frondCount = 24,
  ) => {
    specs.push({
      x,
      z,
      height,
      leanAngle: leanDirAngle,
      leanDist,
      baseRadius: lerp(0.26, 0.36, Math.min(1, (height - 7) / 9)),
      frondCount,
      seed: rng.next() * 100,
    });
  };

  // Angle convention: -PI/2 points straight toward -Z (out over the ocean!)
  const oceanLean = (x: number, jitter = 0.35): number => {
    // Lean gently toward the center of the turquoise bay
    const toBayX = -x * 0.015;
    const toBayZ = -1.0;
    return Math.atan2(toBayZ, toBayX) + rng.range(-jitter, jitter);
  };

  // 1. Hero Right Foreground Framing Palms (arching over the right beach & sand,
  //    carefully offset so camera eye [16..21, 2.5, 10..12] has an unobstructed vista!)
  addPalm(13.8, 13.8, 12.6, -2.05, 4.4, 26); // Iconic tall palm curving into upper-right sky
  addPalm(23.5, 6.2, 10.8, -2.35, 3.8, 24); // Leaning dramatically toward the ocean
  addPalm(26.8, 10.5, 13.8, -2.18, 4.2, 26);
  addPalm(16.2, 18.6, 11.2, -1.85, 3.2, 24);
  addPalm(29.5, 3.5, 9.6, -2.5, 4.1, 24);
  addPalm(32.0, 9.5, 14.2, -2.1, 3.9, 25);
  addPalm(8.4, 15.2, 11.8, -1.65, 3.5, 24);

  // 2. Hero Left-Cove Palms leaning gracefully over the Seychelles-style boulders
  addPalm(-16.5, 5.2, 11.4, -1.05, 4.5, 26); // Iconic leaning palm over wet sand & surf!
  addPalm(-21.2, 1.8, 13.2, -0.92, 4.8, 26);
  addPalm(-24.8, -1.5, 9.8, -0.85, 4.2, 24);
  addPalm(-19.5, 8.8, 14.0, -1.25, 3.8, 25);
  addPalm(-28.5, 4.5, 12.2, -1.1, 4.1, 24);
  addPalm(-33.0, -4.5, 10.6, -0.78, 4.6, 24);
  addPalm(-37.5, -10.0, 12.8, -0.72, 4.4, 24);
  addPalm(-11.8, 11.5, 10.2, -1.42, 3.3, 24);

  // 3. Midground Sweeping Crescent Backshore Palm Grove (organic clusters along beach)
  const groveZones: Array<[number, number, number, number]> = [
    [-62, -32, 4, 22],
    [-32, -6, 10, 26],
    [-6, 10, 14, 28],
    [28, 62, 4, 26],
  ];
  for (const [xMin, xMax, zOffMin, zOffMax] of groveZones) {
    const count = 9;
    for (let i = 0; i < count; i++) {
      const x = rng.range(xMin, xMax);
      const z = shorelineZ(x) + rng.range(zOffMin, zOffMax);
      const groundY = sampleIslandHeight(x, z);
      if (groundY < 0.85 || groundY > 12.0) {
        continue;
      }
      // Keep camera corridor clean
      if (Math.hypot(x - 18.5, z - 11.0) < 4.5) {
        continue;
      }
      if (Math.hypot(x + 14.0, z - 11.5) < 4.5) {
        continue;
      }
      const h = rng.range(8.5, 15.2);
      const lean = oceanLean(x, 0.42);
      const leanDist = rng.range(2.2, 5.2);
      addPalm(x, z, h, lean, leanDist, rng.int(21, 25));
    }
  }

  for (const spec of specs) {
    const groundY = sampleIslandHeight(spec.x, spec.z);
    const p0: Vec3 = [spec.x, groundY - 0.35, spec.z];
    const dirX = Math.cos(spec.leanAngle);
    const dirZ = Math.sin(spec.leanAngle);

    // Classic graceful coconut-palm S-sweep: rises with strong ocean lean then
    // curves gently back upward toward the tropical sunlight at the crown!
    const p1: Vec3 = [
      spec.x + dirX * spec.leanDist * 0.48,
      groundY + spec.height * 0.34,
      spec.z + dirZ * spec.leanDist * 0.48,
    ];
    const p2: Vec3 = [
      spec.x + dirX * spec.leanDist * 0.92,
      groundY + spec.height * 0.72,
      spec.z + dirZ * spec.leanDist * 0.92,
    ];
    const p3: Vec3 = [
      spec.x + dirX * spec.leanDist,
      groundY + spec.height,
      spec.z + dirZ * spec.leanDist,
    ];

    const windPhase = spec.seed;
    const colorVar = (spec.seed * 0.37) % 1;

    // --- A. Curved Ring-Scarred Trunk + Flared Root Bole ---
    const trunkRings = 20;
    const trunkSegs = 10;
    const baseVertIdx = woodVerts.length / 12;

    for (let r = 0; r <= trunkRings; r++) {
      const t = r / trunkRings;
      const center = cubicBezier(p0, p1, p2, p3, t);
      const tang = cubicBezierTangent(p0, p1, p2, p3, t);
      const refUp: Vec3 = Math.abs(tang[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0];
      const sideA = vec3Normalize(vec3Cross(tang, refUp));
      const sideB = vec3Cross(tang, sideA);

      // Flared fibrous root bole at bottom, slender graceful waist, slight swell at crown
      const rootFlare = Math.exp(-t * 11.0) * 0.24;
      const crownSwell = Math.exp(-Math.pow((1 - t) * 9.0, 2)) * 0.04;
      // Subtle geometric leaf-scar ring ridges along the trunk
      const scarRidge = Math.sin(t * 96.0) * 0.011 * (1 - t * 0.3);
      const radius =
        lerp(spec.baseRadius, spec.baseRadius * 0.42, Math.pow(t, 0.75)) +
        rootFlare +
        crownSwell +
        scarRidge;

      const windWeight = t * t * 0.72;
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
          t * (spec.height * 0.55),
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

    // --- B. Clustered Coconuts Nestled Under the Crown ---
    const crownCenter = p3;
    const coconutCount = 6 + Math.floor(spec.seed % 4);
    for (let c = 0; c < coconutCount; c++) {
      const ca = (c / coconutCount) * Math.PI * 2 + spec.seed;
      const dist = 0.24 + (c % 2) * 0.08;
      const cx = crownCenter[0] + Math.cos(ca) * dist;
      const cy = crownCenter[1] - 0.36 - (c % 3) * 0.09;
      const cz = crownCenter[2] + Math.sin(ca) * dist;
      const rx = 0.125;
      const ry = 0.155;
      const rz = 0.125;
      const cBase = woodVerts.length / 12;
      const latSteps = 5;
      const lonSteps = 7;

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
            0.72,
            windPhase,
            2.0,
            (colorVar + c * 0.17) % 1,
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

    // --- C. Multi-Tier Arched 3D V-Folded Palm Fronds ---
    const goldenAngle = 2.39996323;
    for (let f = 0; f < spec.frondCount; f++) {
      // Tier 0 = lowest older drooping fronds, Tier 1 = full lush mid canopy, Tier 2 = young upper spears
      const tier = f / Math.max(1, spec.frondCount - 1);
      const yaw = f * goldenAngle + spec.seed * 1.7 + rng.range(-0.14, 0.14);
      const frondLen =
        lerp(3.1, 4.35, Math.sin(tier * Math.PI * 0.85)) *
        lerp(0.86, 1.15, (spec.height - 8) / 7) *
        rng.range(0.9, 1.12);
      const halfWidth = frondLen * rng.range(0.24, 0.3);

      // Elevation launch angle + gravity droop
      const launchPitch = lerp(-0.18, 1.05, Math.pow(tier, 0.92));
      const droopAmount = lerp(2.55, 0.72, tier);
      const rollTwist = rng.range(-0.32, 0.32);

      const fDirX = Math.cos(yaw);
      const fDirZ = Math.sin(yaw);
      const rightX = -fDirZ;
      const rightZ = fDirX;

      const segs = 13;
      const fBase = frondVerts.length / 12;
      const frondColorVar = (colorVar + tier * 0.45 + (f % 5) * 0.11) % 1;
      const frondPhase = windPhase + f * 0.73;

      for (let i = 0; i <= segs; i++) {
        const u = i / segs;
        // Parabolic gravity arch along rachis
        const horiz = u * frondLen;
        const archY =
          Math.sin(launchPitch) * horiz -
          droopAmount * Math.pow(u, 1.95) * (frondLen * 0.28);

        const cx =
          crownCenter[0] + fDirX * horiz * Math.cos(launchPitch * 0.45);
        const cy = crownCenter[1] + 0.08 + archY;
        const cz =
          crownCenter[2] + fDirZ * horiz * Math.cos(launchPitch * 0.45);

        // Compute tangent along arch for clean upward normal
        const uNext = Math.min(1, u + 0.04);
        const horizNext = uNext * frondLen;
        const archYNext =
          Math.sin(launchPitch) * horizNext -
          droopAmount * Math.pow(uNext, 1.95) * (frondLen * 0.28);
        const tang = vec3Normalize([
          fDirX * (horizNext - horiz) * Math.cos(launchPitch * 0.45),
          archYNext - archY,
          fDirZ * (horizNext - horiz) * Math.cos(launchPitch * 0.45),
        ]);
        const rVec = vec3Normalize([
          rightX,
          Math.sin(rollTwist * u) * 0.35,
          rightZ,
        ]);
        const upVec = vec3Normalize(vec3Cross(rVec, tang));

        // 3 crosswise vertices: left droplet edge (v=0), central spine (v=0.5), right edge (v=1)
        // Outer leaflet edges droop slightly below central rachis forming authentic 3D V-arch!
        const wHere =
          halfWidth *
          (0.38 + 0.62 * Math.sin(Math.min(1, u * 1.15) * Math.PI * 0.78));
        const vFoldDrop = wHere * 0.34;
        const swayWeight = 0.72 + u * u * 0.85;

        const pts: Array<{pos: Vec3; n: Vec3; v: number}> = [
          {
            pos: [
              cx - rVec[0] * wHere - upVec[0] * vFoldDrop,
              cy - rVec[1] * wHere - upVec[1] * vFoldDrop,
              cz - rVec[2] * wHere - upVec[2] * vFoldDrop,
            ],
            n: vec3Normalize([
              upVec[0] - rVec[0] * 0.42,
              upVec[1] - rVec[1] * 0.42,
              upVec[2] - rVec[2] * 0.42,
            ]),
            v: 0.0,
          },
          {
            pos: [cx, cy, cz],
            n: upVec,
            v: 0.5,
          },
          {
            pos: [
              cx + rVec[0] * wHere - upVec[0] * vFoldDrop,
              cy + rVec[1] * wHere - upVec[1] * vFoldDrop,
              cz + rVec[2] * wHere - upVec[2] * vFoldDrop,
            ],
            n: vec3Normalize([
              upVec[0] + rVec[0] * 0.42,
              upVec[1] + rVec[1] * 0.42,
              upVec[2] + rVec[2] * 0.42,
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
        // Left half of V-frond
        frondIndices.push(row, next, row + 1, row + 1, next, next + 1);
        // Right half of V-frond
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
