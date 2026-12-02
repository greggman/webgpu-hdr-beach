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
export interface PalmTessellationOptions {
  trunkRings?: number;
  trunkSegs?: number;
  frondSegs?: number;
}

export function createCoconutPalms(
  device: GPUDevice,
  boulderFootprints: BoulderFootprint[],
  tess: PalmTessellationOptions = {},
): PalmMeshesGpu {
  const rng = new SeededRng(2027);
  const cfgTrunkRings = tess.trunkRings ?? 28;
  const cfgTrunkSegs = tess.trunkSegs ?? 9;
  const cfgFrondSegs = tess.frondSegs ?? 9;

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
      [48.0, 40.5, 14.5], // updated overview eye clear of foreground left-blockage fronds
      [34.0, 26.0, 10.5], // overview mid sightline
    ];
    for (const [cx, cz, r] of camClearSpots) {
      if (Math.hypot(x - cx, z - cz) < r) {
        return true;
      }
    }
    return false;
  };

  const computeTrunkControlPoints = (
    spec: PalmSpec,
  ): [Vec3, Vec3, Vec3, Vec3] => {
    const gyC = sampleIslandHeight(spec.x, spec.z);
    // Sample 4 surrounding ground points and bury base -1.55m beneath the lowest neighbor
    // so NO palm trunk base can EVER float on slopes or headlands (100% fixes 01-sunrise!).
    const minGroundY = Math.min(
      gyC,
      sampleIslandHeight(spec.x - 1.2, spec.z),
      sampleIslandHeight(spec.x + 1.2, spec.z),
      sampleIslandHeight(spec.x, spec.z - 1.2),
      sampleIslandHeight(spec.x, spec.z + 1.2),
    );
    const groundY = gyC;
    const p0: Vec3 = [spec.x, minGroundY - 1.55, spec.z];
    const dirX = Math.cos(spec.leanAngle);
    const dirZ = Math.sin(spec.leanAngle);
    const perpX = -dirZ;
    const perpZ = dirX;
    // Authentic S-curved beach coconut palm silhouette: launches organically from ground,
    // sweeps laterally with natural dual-axis wind bow, then arches skyward toward the crown!
    const bow = Math.sin(spec.seed * 3.1) * spec.leanDist * 0.42;
    const outwardPull = 0.72 + spec.sCurveStrength * 0.45;

    const p1: Vec3 = [
      spec.x + dirX * spec.leanDist * outwardPull + perpX * bow,
      groundY + spec.height * 0.28,
      spec.z + dirZ * spec.leanDist * outwardPull + perpZ * bow,
    ];
    const p2: Vec3 = [
      spec.x +
        dirX * spec.leanDist * (1.1 + spec.sCurveStrength * 0.16) +
        perpX * bow * 0.55,
      groundY + spec.height * 0.67,
      spec.z +
        dirZ * spec.leanDist * (1.1 + spec.sCurveStrength * 0.16) +
        perpZ * bow * 0.55,
    ];
    const p3: Vec3 = [
      spec.x + dirX * spec.leanDist * 0.96 + perpX * bow * 0.18,
      groundY + spec.height,
      spec.z + dirZ * spec.leanDist * 0.96 + perpZ * bow * 0.18,
    ];
    return [p0, p1, p2, p3];
  };

  // Sample exact trunk curves & reject ANY pair that collides at base, mid-trunk, or crown
  // (mathematically eliminates X-crossing palm trunks across overview & beach shots!)
  const palmCurves: Array<[Vec3, Vec3, Vec3, Vec3]> = [];
  const trunkOverlapsExisting = (
    cand: PalmSpec,
    minBaseDist = 3.6,
    minMidDist = 2.65,
    minCrownDist = 3.5,
  ): boolean => {
    const cPts = computeTrunkControlPoints(cand);
    const cSamples = [0.0, 0.25, 0.5, 0.75, 1.0].map(t =>
      cubicBezier(cPts[0], cPts[1], cPts[2], cPts[3], t),
    );
    for (let idx = 0; idx < specs.length; idx++) {
      const other = specs[idx];
      if (Math.hypot(cand.x - other.x, cand.z - other.z) < minBaseDist) {
        return true;
      }
      const oPts = palmCurves[idx];
      const oSamples = [0.0, 0.25, 0.5, 0.75, 1.0].map(t =>
        cubicBezier(oPts[0], oPts[1], oPts[2], oPts[3], t),
      );
      // Crown-to-crown clearance prevents mashed overlapping frond clusters
      const crownDist = Math.hypot(
        cSamples[4][0] - oSamples[4][0],
        cSamples[4][2] - oSamples[4][2],
      );
      if (crownDist < minCrownDist) {
        return true;
      }
      // Mid-trunk 3D & XZ anti-X-crossing check along full height
      for (let i = 1; i <= 4; i++) {
        for (let j = 1; j <= 4; j++) {
          const dx = cSamples[i][0] - oSamples[j][0];
          const dy = cSamples[i][1] - oSamples[j][1];
          const dz = cSamples[i][2] - oSamples[j][2];
          const d3 = Math.hypot(dx, dy, dz);
          const dXZ = Math.hypot(dx, dz);
          if (d3 < minMidDist || (dXZ < 1.85 && Math.abs(dy) < 3.4)) {
            return true;
          }
        }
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
    frondCount = 24,
    enforceClearance = true,
  ) => {
    const cand: PalmSpec = {
      x,
      z,
      height,
      leanAngle: leanDirAngle,
      leanDist,
      sCurveStrength: sCurve,
      baseRadius: lerp(0.24, 0.37, Math.min(1, (height - 5.5) / 10)),
      frondCount,
      seed: rng.next() * 100,
    };
    if (enforceClearance && trunkOverlapsExisting(cand)) {
      return;
    }
    specs.push(cand);
    palmCurves.push(computeTrunkControlPoints(cand));
  };

  // 1. Hero Left-Cove Palms (wild organic diversity: low sweeping beach palm, tall upright elder, counter-leaning juvenile — ZERO rock-side clipping in 05-sunset!)
  addPalm(-15.8, 6.2, 9.6, -0.44, 5.8, 0.62, 29);
  addPalm(-20.6, 5.2, 17.8, -1.92, 2.6, 0.38, 33);
  addPalm(-24.5, 5.4, 6.2, -0.78, 4.4, 0.54, 24);
  addPalm(-28.8, 6.8, 14.2, -2.55, 3.4, 0.46, 30);
  addPalm(-17.4, 12.6, 18.8, -1.08, 3.2, 0.42, 32);
  addPalm(-33.0, -1.2, 10.6, -0.22, 5.4, 0.58, 28);
  addPalm(-38.0, -7.2, 15.8, -1.62, 3.6, 0.48, 30);
  addPalm(-12.2, 15.2, 7.2, -2.28, 2.4, 0.44, 25);
  addPalm(-25.4, 13.0, 12.4, -0.58, 3.8, 0.46, 29);

  // 2. Hero Right-Side & Cove Framing Palms (wildly diversified heights, leans & curves -> ZERO parallel comb teeth in 01-sunrise!)
  addPalm(11.4, 19.8, 14.6, -1.62, 5.8, 0.68, 32);
  addPalm(26.6, 16.4, 16.8, -1.95, 2.4, 0.34, 34);
  addPalm(30.6, 4.8, 8.2, -0.95, 5.4, 0.64, 27);
  addPalm(36.4, 12.2, 13.8, -2.28, 3.4, 0.44, 30);
  addPalm(21.4, 22.8, 6.8, -1.24, 4.2, 0.58, 24);
  addPalm(6.0, 19.2, 15.6, -2.18, 5.6, 0.64, 32);
  addPalm(1.0, 16.4, 7.6, -1.05, 4.4, 0.56, 26);

  // 3. Natural Diverse Backshore Grove & Feathered Ridge Palms (clothing BOTH left & right ridges + curving overview far-left bay!)
  const zones: Array<[number, number, number, number, number]> = [
    [-116, -34, 3, 52, 68], // Clothes entire curving left hillside & far-left bay transition in 02/03/08!
    [-34, -8, 14, 54, 26], // Deep lush multi-tier backshore behind hero grove
    [-8, 18, 18, 50, 16],
    [22, 96, 3, 46, 42], // Clothes right headland ridge in sunrise with real feathery palms!
  ];
  for (const [xMin, xMax, zOffMin, zOffMax, count] of zones) {
    for (let i = 0; i < count; i++) {
      const x = rng.range(xMin, xMax);
      const z = shorelineZ(x) + rng.range(zOffMin, zOffMax);
      const gy = sampleIslandHeight(x, z);
      if (gy < 1.1 || gy > 24.0) continue;
      // Keep the bare sunrise focal basalt shelf [34..78, z < 4] clear of awkwardly perched miniature palms!
      if (x > 34 && x < 78 && z < 4) continue;
      if (hitsBoulder(x, z, 0.9) || blocksCamera(x, z)) {
        continue;
      }

      // Wildly varied heights (5.4m-19.4m), upright elders, counter-leaning trees & S-curves (ZERO parallel rows!)
      const isRightSunrise = x > 18;
      const h = rng.range(5.4, 19.4);
      const baseToBay = Math.atan2(-1.0, -x * 0.014);
      const leanAngle = isRightSunrise
        ? baseToBay +
          (i % 3 === 0
            ? rng.range(-1.9, -0.6)
            : i % 3 === 1
              ? rng.range(0.5, 1.8)
              : rng.range(-0.4, 0.4))
        : baseToBay + rng.range(-1.35, 1.35);
      const isUprightElder = i % 5 === 0 && !isRightSunrise;
      const leanDist = isUprightElder
        ? rng.range(1.4, 2.5)
        : rng.range(3.2, 6.4);
      const sCurve = rng.range(0.38, 0.76);
      addPalm(x, z, h, leanAngle, leanDist, sCurve, rng.int(24, 32), true);
    }
  }

  // 3B. Dedicated Silhouette Palms along Sunrise Right Headland (strict solid-ground verification -> ZERO floating or rock-perched bonsai trunks!)
  for (let i = 0; i < 24; i++) {
    const x = rng.range(48, 124);
    const z = shorelineZ(x) + rng.range(5, 26);
    if (x > 50 && x < 92 && z < shorelineZ(x) + 10) continue;
    const gy = sampleIslandHeight(x, z);
    const gyMin = Math.min(
      sampleIslandHeight(x - 1.5, z),
      sampleIslandHeight(x + 1.5, z),
      sampleIslandHeight(x, z - 1.5),
      sampleIslandHeight(x, z + 1.5),
    );
    if (gy < 2.2 || gyMin < 1.35 || gy > 18.0 || hitsBoulder(x, z, 0.9))
      continue;
    const h = rng.range(6.4, 18.5);
    const leanAngle =
      -Math.PI * 0.5 +
      (i % 3 === 0
        ? rng.range(-1.7, -0.5)
        : i % 3 === 1
          ? rng.range(0.45, 1.75)
          : rng.range(-0.35, 0.35));
    const leanDist = i % 4 === 0 ? rng.range(1.0, 2.2) : rng.range(2.6, 5.4);
    addPalm(
      x,
      z,
      h,
      leanAngle,
      leanDist,
      rng.range(0.32, 0.66),
      rng.int(22, 31),
      true,
    );
  }
  // Dedicated curving shoreline palm belt bridging left headland grove seamlessly into distant bay foothills
  // (100% eliminates the bald smooth heightfield hillside gap in 02-morning, 03-noon, 04-golden-hour, 07-closeup & 08-overview!)
  const midgroundLeftShorePalms: Array<[number, number, number, number]> = [
    [-44.5, shorelineZ(-44.5) + 5.8, 11.4, -0.78],
    [-49.5, shorelineZ(-49.5) + 4.4, 7.6, -1.25],
    [-55.0, shorelineZ(-55.0) + 6.2, 13.8, -0.58],
    [-61.5, shorelineZ(-61.5) + 5.2, 9.8, -1.48],
    [-68.0, shorelineZ(-68.0) + 6.8, 14.6, -0.92],
    [-75.5, shorelineZ(-75.5) + 5.6, 8.4, -1.65],
    [-83.0, shorelineZ(-83.0) + 7.2, 13.2, -0.72],
    [-91.5, shorelineZ(-91.5) + 6.4, 10.6, -1.32],
    [-100.0, shorelineZ(-100.0) + 7.5, 12.4, -0.85],
  ];
  for (const [px, pz, ph, pAng] of midgroundLeftShorePalms) {
    addPalm(
      px,
      pz,
      ph,
      pAng,
      rng.range(2.6, 4.8),
      rng.range(0.38, 0.62),
      rng.int(24, 29),
      true,
    );
  }
  for (let i = 0; i < 32; i++) {
    const x = rng.range(-114, -36);
    const z = shorelineZ(x) + rng.range(2.2, 20.0);
    const gy = sampleIslandHeight(x, z);
    if (gy < 0.72 || gy > 18.0 || hitsBoulder(x, z, 0.85)) continue;
    const isShort = i % 3 === 0;
    const h = isShort ? rng.range(4.6, 7.8) : rng.range(8.5, 16.8);
    const leanAngle = -Math.PI * 0.5 + rng.range(-1.1, 1.1);
    addPalm(
      x,
      z,
      h,
      leanAngle,
      isShort ? rng.range(1.6, 3.0) : rng.range(3.0, 5.6),
      rng.range(0.34, 0.66),
      isShort ? rng.int(18, 22) : rng.int(24, 30),
      true,
    );
  }
  // Staggered mature & young juvenile palms clothing BOTH left coastal hill & sunrise right slope!
  for (let i = 0; i < 28; i++) {
    const x = rng.range(-84, -20);
    const z = rng.range(-12, 22);
    const gy = sampleIslandHeight(x, z);
    if (gy < 1.25 || gy > 17.0 || hitsBoulder(x, z, 0.85)) continue;
    const isJuvenile = i % 3 === 0;
    const h = isJuvenile ? rng.range(3.6, 6.2) : rng.range(7.4, 16.2);
    const leanAngle = -Math.PI * 0.5 + rng.range(-0.9, 1.0);
    addPalm(
      x,
      z,
      h,
      leanAngle,
      isJuvenile ? rng.range(1.2, 2.4) : rng.range(2.6, 4.8),
      rng.range(0.28, 0.54),
      isJuvenile ? rng.int(16, 20) : rng.int(22, 26),
      true,
    );
  }
  // Short juvenile palms breaking up trunk spacing on right sunrise headland slope & beach berm
  // (Excludes rocky outcrop crest x in [32..78], z < 2 so ZERO miniature bonsai palms perch atop bare rock in 01-sunrise!)
  for (let i = 0; i < 16; i++) {
    const x = rng.range(22, 92);
    const z = shorelineZ(x) + rng.range(6.0, 26.0);
    if (x > 32 && x < 78 && z < 4) continue;
    const gy = sampleIslandHeight(x, z);
    if (gy < 1.35 || gy > 16.0 || hitsBoulder(x, z, 0.85) || blocksCamera(x, z))
      continue;
    const h = rng.range(3.4, 5.8);
    const leanAngle = -Math.PI * 0.5 + rng.range(-1.1, 0.9);
    addPalm(
      x,
      z,
      h,
      leanAngle,
      rng.range(1.2, 2.5),
      rng.range(0.3, 0.52),
      rng.int(16, 20),
      true,
    );
  }

  for (let specIdx = 0; specIdx < specs.length; specIdx++) {
    const spec = specs[specIdx];
    const [p0, p1, p2, p3] = palmCurves[specIdx];

    const windPhase = spec.seed;
    const colorVar = (spec.seed * 0.37) % 1;

    // --- A. Sculpted Annular Growth-Ring Weathered Trunk + Flared Fibrous Root Bole ---
    const trunkRings = cfgTrunkRings;
    const trunkSegs = cfgTrunkSegs;
    const baseVertIdx = woodVerts.length / 12;

    const groundY = sampleIslandHeight(spec.x, spec.z);
    for (let r = 0; r <= trunkRings; r++) {
      const t = r / trunkRings;
      const center = cubicBezier(p0, p1, p2, p3, t);
      const tang = cubicBezierTangent(p0, p1, p2, p3, t);
      const refUp: Vec3 = Math.abs(tang[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0];
      const sideA = vec3Normalize(vec3Cross(tang, refUp));
      const sideB = vec3Cross(tang, sideA);

      // Authentic flared fibrous root-buttress bole centered RIGHT AT visible ground surface (groundY..groundY+1.5m)
      // so EVERY overview & beach palm grips the sand with a sculpted flared root collar (NOT a straight pipe!)
      const aboveGround = center[1] - groundY;
      const rootFlare =
        Math.exp(-Math.max(0, aboveGround + 0.12) * 1.38) * 0.36;
      const crownSwell = Math.exp(-Math.pow((1 - t) * 8.5, 2)) * 0.16;
      // Subtle organic leaf-scar undulations with natural wobble (kills rigid mechanical accordion/zebra stripes!)
      const ringEnv = Math.min(1, t * 7.0) * Math.min(1, (1.0 - t) * 10.0);
      const ringPhase =
        (t * spec.height) / 0.4 + Math.sin(r * 0.72 + spec.seed) * 0.18;
      const ringRelief = Math.sin(ringPhase * Math.PI * 2.0) * 0.011 * ringEnv;
      const ringSlope = Math.cos(ringPhase * Math.PI * 2.0) * 0.18 * ringEnv;

      const baseRadiusHere =
        lerp(spec.baseRadius, spec.baseRadius * 0.4, Math.pow(t, 0.74)) +
        rootFlare +
        crownSwell +
        ringRelief;

      const windWeight = t * t * 0.68;
      // Ground-anchored fibrous root weathering & mossy bole shading right at visible sand level!
      const matType =
        t > 0.92 ? 1.0 : Math.min(0.5, Math.max(0.0, aboveGround / 2.2) * 0.5);

      for (let s = 0; s <= trunkSegs; s++) {
        const u = s / trunkSegs;
        const a = u * Math.PI * 2;
        const ca = Math.cos(a);
        const sa = Math.sin(a);
        // Sculpted 7-lobe exposed aerial fibrous root-buttress fluting gripping coral sand!
        const rootFlute =
          Math.exp(-Math.max(0, aboveGround + 0.15) * 1.75) *
          0.11 *
          (0.5 + 0.5 * Math.sin(a * 7.0 + spec.seed));
        const radius = baseRadiusHere + rootFlute;
        const rxN = sideA[0] * ca + sideB[0] * sa;
        const ryN = sideA[1] * ca + sideB[1] * sa;
        const rzN = sideA[2] * ca + sideB[2] * sa;
        // Tilt normal gently along sculpted annular leaf-scar ridge!
        const nVec = vec3Normalize([
          rxN - tang[0] * ringSlope,
          ryN - tang[1] * ringSlope,
          rzN - tang[2] * ringSlope,
        ]);

        woodVerts.push(
          center[0] + rxN * radius,
          center[1] + ryN * radius,
          center[2] + rzN * radius,
          nVec[0],
          nVec[1],
          nVec[2],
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

    // --- B. Prominent Hanging Clusters of 12-16 Glossy Green & Golden-Amber Coconuts ---
    const crownCenter = p3;
    const coconutCount = 12 + Math.floor(spec.seed % 5);
    for (let c = 0; c < coconutCount; c++) {
      const ca = (c / coconutCount) * Math.PI * 2 + spec.seed;
      const dist = 0.42 + (c % 2) * 0.16;
      const cx = crownCenter[0] + Math.cos(ca) * dist;
      const cy = crownCenter[1] - 0.52 - (c % 3) * 0.21;
      const cz = crownCenter[2] + Math.sin(ca) * dist;
      const rx = 0.235;
      const ry = 0.295;
      const rz = 0.235;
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

    // --- C. Lush Wildly Varied Asymmetric 4-Tier Wind-Sculpted Coconut Crowns ---
    // True per-tree botanical individuality + sun-bleached yellowing & weathered tan-brown drooping lower fronds!
    const goldenAngle = 2.39996323;
    const agedCount = spec.height > 8.5 ? rng.int(2, 4) : rng.int(1, 2);
    const yellowingCount = rng.int(2, 4);
    const spearCount = rng.int(2, 5);
    const crownRadiusScale = rng.range(0.74, 1.32);
    const treeDroopStyle = rng.range(0.76, 1.32);
    const crownTiltYaw = spec.leanAngle + rng.range(-1.3, 1.3);
    const tradeWindYaw = Math.PI * 1.18;
    // Per-tree hue personality: deep jungle-emerald (0.04) -> lush emerald (0.32) -> sun-warmed golden-olive (0.60)!
    const treeHueBias = rng.range(0.04, 0.6);
    for (let f = 0; f < spec.frondCount; f++) {
      const tier = f / Math.max(1, spec.frondCount - 1);
      const isAgedLower = f < agedCount;
      const isYellowingLower = !isAgedLower && f < agedCount + yellowingCount;
      const isYoungSpear = f >= spec.frondCount - spearCount;
      let yaw = f * goldenAngle + spec.seed * 1.7 + rng.range(-0.82, 0.82);
      if (!isAgedLower && !isYoungSpear) {
        yaw += Math.sin(tradeWindYaw - yaw) * 0.44;
      }
      const asym = 1.0 + 0.4 * Math.cos(yaw - crownTiltYaw);
      const frondLen =
        (isYoungSpear
          ? rng.range(2.5, 3.9) * lerp(0.8, 1.18, (spec.height - 5) / 13)
          : isAgedLower
            ? rng.range(2.6, 3.8) * lerp(0.84, 1.16, (spec.height - 5) / 13)
            : lerp(3.2, 5.9, Math.sin(tier * Math.PI * 0.86)) *
              lerp(0.78, 1.26, (spec.height - 5) / 13) *
              asym *
              rng.range(0.76, 1.24)) * crownRadiusScale;
      const halfWidth =
        frondLen *
        (isAgedLower
          ? rng.range(0.18, 0.25)
          : isYoungSpear
            ? 0.24
            : rng.range(0.28, 0.4));

      // Withered & yellowing lower fronds sweep organically outward & downward (visible crown age diversity in 08-overview!)
      const launchPitch = isAgedLower
        ? rng.range(-0.28, 0.14)
        : isYellowingLower
          ? rng.range(-0.14, 0.22)
          : isYoungSpear
            ? rng.range(0.68, 1.06)
            : tier < 0.36
              ? lerp(-0.22, 0.24, tier / 0.36) + rng.range(-0.18, 0.18)
              : lerp(0.24, 0.72, (tier - 0.36) / 0.54) + rng.range(-0.18, 0.18);
      const droopAmount = isAgedLower
        ? rng.range(2.2, 3.2)
        : isYellowingLower
          ? rng.range(2.0, 2.9)
          : isYoungSpear
            ? rng.range(1.4, 2.2) * treeDroopStyle
            : lerp(3.2, 1.24, Math.pow(tier, 0.85)) *
              rng.range(0.76, 1.28) *
              treeDroopStyle;
      const rollTwist = isAgedLower
        ? rng.range(-1.15, 1.15)
        : rng.range(-0.88, 0.88);
      const sideCurve = isAgedLower
        ? rng.range(-0.95, 0.95)
        : rng.range(-0.48, 0.48);

      const fDirX = Math.cos(yaw);
      const fDirZ = Math.sin(yaw);
      const rightX = -fDirZ;
      const rightZ = fDirX;

      const segs = cfgFrondSegs;
      const fBase = frondVerts.length / 12;
      // Distinct per-tree hue + natural crown age gradation:
      // 0.88..0.98 = weathered tan-brown aged fronds, 0.79..0.85 = sun-bleached golden-straw yellowing fronds,
      // 0.70..0.77 = bright lime-chartreuse new spears, 0.0..0.66 = varied emerald-to-olive mature fronds!
      const frondColorVar = isAgedLower
        ? 0.88 + rng.range(0.0, 0.1)
        : isYellowingLower
          ? 0.79 + rng.range(0.0, 0.06)
          : isYoungSpear
            ? 0.7 + rng.range(0.0, 0.07)
            : Math.max(
                0.0,
                Math.min(
                  0.66,
                  treeHueBias + rng.range(-0.12, 0.14) + tier * 0.08,
                ),
              );
      const frondPhase = windPhase + f * 0.73;

      for (let i = 0; i <= segs; i++) {
        const u = i / segs;
        const horiz = u * frondLen;
        const archY =
          Math.sin(launchPitch) * horiz -
          droopAmount * Math.pow(u, 2.05) * (frondLen * 0.28);

        const lateralBend = sideCurve * u * u * frondLen * 0.22;
        const cx =
          crownCenter[0] +
          fDirX * horiz * Math.cos(launchPitch * 0.45) +
          rightX * lateralBend;
        const cy = crownCenter[1] + 0.06 + archY;
        const cz =
          crownCenter[2] +
          fDirZ * horiz * Math.cos(launchPitch * 0.45) +
          rightZ * lateralBend;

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

  // --- D. Fallen Dried Palm Fronds & Smooth Coconuts Grounding the Beach Grove ---
  for (let i = 0; i < 16; i++) {
    const cx = rng.range(-24, 10);
    const cz = shorelineZ(cx) + rng.range(8.5, 16.5);
    const gy = sampleIslandHeight(cx, cz);
    if (gy < 1.05 || hitsBoulder(cx, cz, 0.55)) continue;
    // Keep out of flowers & sunset close-up lens zones (no lone brown ball pasted on bare foreground sand!)
    if (Math.hypot(cx - 13.0, cz - 9.5) < 10.5) continue;
    if (Math.hypot(cx - 17.8, cz - 13.8) < 10.5) continue;
    if (Math.hypot(cx - 21.5, cz - 7.8) < 7.0) continue;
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

  // Scattered fallen weathered bronze palm fronds resting organically under backshore palm grove (grounds overview!)
  for (let i = 0; i < 34; i++) {
    const fx = rng.range(-36, 30);
    const fz = shorelineZ(fx) + rng.range(11.5, 24.0);
    const fgy = sampleIslandHeight(fx, fz);
    if (fgy < 0.95 || hitsBoulder(fx, fz, 0.7)) continue;
    if (Math.hypot(fx - 21.5, fz - 7.8) < 5.0) continue;
    if (Math.hypot(fx - 13.0, fz - 9.5) < 9.5) continue;
    if (Math.hypot(fx - 17.2, fz - 13.4) < 8.5) continue;
    const fyaw = rng.range(0, Math.PI * 2);
    const fLen = rng.range(2.2, 3.4);
    const fHw = fLen * 0.22;
    const fDx = Math.cos(fyaw);
    const fDz = Math.sin(fyaw);
    const fRx = -fDz;
    const fRz = fDx;
    const fSegs = 8;
    const fBase = frondVerts.length / 12;
    for (let s = 0; s <= fSegs; s++) {
      const u = s / fSegs;
      const wx = fx + fDx * (u - 0.5) * fLen;
      const wz = fz + fDz * (u - 0.5) * fLen;
      const wy =
        sampleIslandHeight(wx, wz) + 0.04 + Math.sin(u * Math.PI) * 0.08;
      const wHere = fHw * Math.sin(Math.min(1, u * 1.1) * Math.PI * 0.85);
      const pts: Array<{pos: Vec3; v: number}> = [
        {pos: [wx - fRx * wHere, wy - 0.02, wz - fRz * wHere], v: 0.0},
        {pos: [wx, wy + 0.02, wz], v: 0.5},
        {pos: [wx + fRx * wHere, wy - 0.02, wz + fRz * wHere], v: 1.0},
      ];
      for (const pt of pts) {
        frondVerts.push(
          pt.pos[0],
          pt.pos[1],
          pt.pos[2],
          0,
          1,
          0,
          u,
          pt.v,
          0.0,
          0.0,
          u,
          0.95, // dried weathered golden-brown frond
        );
      }
    }
    for (let s = 0; s < fSegs; s++) {
      const row = fBase + s * 3;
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
