import {fbm2D, ridgedFbm2D} from '../math/prng';
import {clamp, smoothstep} from '../math/vec_mat';

/**
 * Shared tropical island cove geography.
 *
 * World extents for the baked heightfield texture:
 *   X in [-750, +750] meters (width 1500m)
 *   Z in [-1250, +250] meters (depth 1500m)
 *
 * Mirrored identically in src/shaders/bake/world_textures.wgsl so every palm
 * trunk, grounded shrub, driftwood log, coastal boulder, and camera sits with
 * exact ground contact.
 */
export const TERRAIN_MIN_X = -750;
export const TERRAIN_MAX_X = 750;
export const TERRAIN_MIN_Z = -1250;
export const TERRAIN_MAX_Z = 250;
export const TERRAIN_SIZE = 1500;

/**
 * Z position of the crescent bay shoreline (sea level y = 0) for a given X.
 */
export function shorelineZ(x: number): number {
  const bayCurve = -0.004 * x * x;
  const gentleWave =
    2.4 * Math.sin(x * 0.036 + 0.4) + 1.1 * Math.cos(x * 0.082 - 0.3);
  return clamp(bayCurve + gentleWave, -110, 20);
}

/**
 * Evaluates macro tropical island elevation (meters relative to sea level 0).
 */
export function sampleIslandHeight(x: number, z: number): number {
  const zShore = shorelineZ(x);
  const dInland = z - zShore;

  // 1. Base white-sand beach & shallow turquoise lagoon bathymetry
  let h = 0;
  if (dInland >= 0) {
    const foreshore = Math.min(dInland, 22) * 0.115;
    const backshore =
      Math.max(0, dInland - 22) * 0.08 + smoothstep(20, 105, dInland) * 12.0;
    const duneUndulation =
      (fbm2D(x * 0.018 + 3.1, z * 0.018 - 1.7, 4) - 0.45) *
      2.2 *
      smoothstep(5, 28, dInland);
    h = foreshore + backshore + duneUndulation;
  } else {
    const seaDist = -dInland;
    const shallow = -Math.min(seaDist, 55) * 0.056;
    const dropOff = -Math.max(0, seaDist - 55) * 0.18;
    const sandBar =
      0.34 *
      Math.sin(seaDist * 0.11 + x * 0.04) *
      smoothstep(4, 24, seaDist) *
      (1 - smoothstep(28, 65, seaDist));
    h = Math.max(-42, shallow + dropOff + sandBar);
  }

  // 2. Gentle rocky headlands framing far sides of the cove (kept low enough
  //    that sunrise & sunset shine cleanly over the water horizon)
  const leftHeadland =
    Math.exp(-((x + 112) * (x + 112)) / 2400 - ((z + 24) * (z + 24)) / 1800) *
    9.2;
  const rightHeadland =
    Math.exp(-((x - 122) * (x - 122)) / 2600 - ((z + 40) * (z + 40)) / 2000) *
    8.5;
  const headlandTotal = leftHeadland + rightHeadland;
  if (headlandTotal > 0.001) {
    const rockyNoise = 0.72 + 0.48 * ridgedFbm2D(x * 0.045, z * 0.045, 4);
    h += headlandTotal * rockyNoise;
  }

  // 3. Low jagged volcanic sea-stack reef islet in the sunrise/overview bay (craggy twin spires, ZERO smooth turtle-shell dome!)
  const stackDx = (x - 118) / 28;
  const stackDz = (z + 245) / 22;
  const stackR2 = stackDx * stackDx + stackDz * stackDz;
  if (stackR2 < 4.2) {
    const stackEnv = Math.exp(-stackR2 * 1.55) * smoothstep(4.2, 1.4, stackR2);
    const spireProfile = Math.pow(Math.max(0, stackEnv), 1.75);
    const twinRidge =
      0.56 + 0.44 * Math.abs(Math.sin(stackDx * 2.6 + stackDz * 1.9 + 0.5));
    const stackCrag =
      0.44 + 0.74 * ridgedFbm2D(x * 0.052 + 1.3, z * 0.052 - 0.8, 4);
    h += 21.0 * spireProfile * stackCrag * twinRidge;
  }

  // 4. Iconic Moorea / Mount Otemanu / Na Pali Fluted Volcanic Caldera Massif across the bay
  //    + Craggy basalt coastal promontories, layered mid-bay foothills & recessed emerald coves!
  const coveMask = smoothstep(95, 225, Math.hypot(x, z));
  // 3 asymmetrical, broad-based organic coastal basalt islets & wave-cut rock shelves
  // (100% replaces repetitive sawtooth row of low-poly cones in 08-overview, 02, 03 & 07!)
  const islAx = (x + 128) / 36;
  const islAz = (z + 258) / 24;
  const islA =
    Math.exp(-(islAx * islAx + islAz * islAz) * 1.35) *
    16.5 *
    (0.62 + 0.52 * ridgedFbm2D(x * 0.022 + 1.1, z * 0.022 - 0.7, 3));
  const islBx = (x + 48) / 26;
  const islBz = (z + 235) / 18;
  const islB =
    Math.exp(-(islBx * islBx + islBz * islBz) * 1.45) *
    11.5 *
    (0.58 + 0.54 * ridgedFbm2D(x * 0.025 - 2.3, z * 0.025 + 1.4, 3));
  const islCx = (x - 55) / 42;
  const islCz = (z + 215) / 26;
  const islC =
    Math.exp(-(islCx * islCx + islCz * islCz) * 1.25) *
    20.0 *
    (0.64 + 0.48 * ridgedFbm2D(x * 0.02 + 3.4, z * 0.02 - 1.9, 3));
  const farSpurs = Math.max(islA, islB, islC);
  // Staggered foreground foothill ridges (z = -300..-460) giving true layered depth in front of rear massifs
  const foothillZ = (z + 390 - Math.sin(x * 0.0075 + 0.9) * 65) / 105;
  const foothillEnv = Math.exp(-(foothillZ * foothillZ * 1.15));
  let foothillRange = 0;
  if (foothillEnv > 0.004) {
    const fRib = ridgedFbm2D(x * 0.011 + 4.2, z * 0.011 - 1.8, 4);
    const fBreak = 0.48 + 0.52 * Math.sin(x * 0.013 - 0.7);
    foothillRange = 76 * foothillEnv * (0.42 + 0.68 * fRib) * fBreak;
  }

  const ridgeDistZ = (z + 655 - Math.sin(x * 0.0034 + 0.4) * 110) / 235;
  const ridgeSpanX = Math.max(0, Math.abs(x + 135) - 540) / 280;
  const ridgeEnv = Math.exp(
    -(ridgeDistZ * ridgeDistZ * 1.05 + ridgeSpanX * ridgeSpanX * 1.25),
  );
  let calderaSaddle = 0;
  if (ridgeEnv > 0.002) {
    const sw = fbm2D(x * 0.0038 + 1.2, z * 0.0038 - 2.1, 3);
    const sc = ridgedFbm2D(x * 0.0062 + sw * 0.45, z * 0.0062 - sw * 0.35, 4);
    const undul = 0.58 + 0.42 * Math.sin(x * 0.0085 + sw * 2.2);
    calderaSaddle = 152 * ridgeEnv * (0.46 + 0.54 * sc) * undul;
  }

  // Broad multi-shoulder fluted basalt massifs (ALL hero & right-flank massifs craggily fluted like Moorea/Bora Bora!)
  const pHero = volcanoMassif(x, z, -305, -600, 290, 205, 264, 0.28, true);
  const pWest = volcanoMassif(x, z, -625, -520, 315, 225, 198, -0.22, false);
  const pEast = volcanoMassif(x, z, 30, -765, 310, 200, 242, -0.35, true);
  const pFarRight = volcanoMassif(x, z, 415, -815, 300, 205, 184, 0.18, true);
  const pRear = volcanoMassif(x, z, -240, 225, 185, 92, 74, 0.05, false);

  const peaks =
    Math.max(
      calderaSaddle,
      foothillRange,
      pHero,
      pWest,
      pEast,
      pFarRight,
      pRear,
    ) * coveMask;
  h += peaks + farSpurs * coveMask;

  return h;
}

function volcanoMassif(
  x: number,
  z: number,
  cx: number,
  cz: number,
  rx: number,
  rz: number,
  maxHeight: number,
  ridgeYaw: number,
  isMonolith: boolean,
): number {
  const cY = Math.cos(ridgeYaw);
  const sY = Math.sin(ridgeYaw);
  const rawDx = x - cx;
  const rawDz = z - cz;
  // Rotate into elongated volcanic ridge-arête local frame so summits form serrated basalt crests, NOT circular cones!
  const rotX = (rawDx * cY - rawDz * sY) / rx;
  const rotZ = (rawDx * sY + rawDz * cY) / rz;
  const warpX = (fbm2D(x * 0.0036 + 1.1, z * 0.0036 - 2.2, 3) - 0.5) * 0.52;
  const warpZ = (fbm2D(x * 0.0036 - 3.3, z * 0.0036 + 1.9, 3) - 0.5) * 0.48;
  const u = rotX + warpX;
  const v = rotZ + warpZ;

  // Elongated ridge spine distance (soft flat-crested spine along u ∈ [-0.42, +0.42] -> natural broad volcanic crest!)
  const spineU = Math.max(0, Math.abs(u) - (isMonolith ? 0.28 : 0.36));
  const r2 = spineU * spineU * 1.15 + v * v * 1.18 + u * u * 0.22;
  if (r2 > 7.5) {
    return 0;
  }
  const envelope = Math.exp(-r2 * 0.82) * smoothstep(7.5, 3.8, r2);
  const r = Math.sqrt(r2);
  const angle = Math.atan2(v, u);

  // Bold Na Pali / Moorea cathedral-like radial V-erosion valleys & knife-edge buttress ribs!
  const gWarp = (fbm2D(x * 0.0062 + 2.1, z * 0.0062 - 1.4, 3) - 0.5) * 0.72;
  const ribPrimary = Math.abs(Math.sin((angle + gWarp) * 4.5 + cx * 0.013));
  const ribSecondary = Math.abs(
    Math.sin((angle + gWarp * 1.25) * 8.5 - cx * 0.021),
  );
  // Sharp crests with deeply carved V-ravines along mid/lower flanks (mesh-safe wavelengths -> ZERO triangular facets!)
  const fluteZone = smoothstep(0.1, 0.44, r) * (1 - smoothstep(1.35, 2.2, r));
  const valleyCut =
    1.0 -
    fluteZone *
      (0.35 * Math.pow(1.0 - ribPrimary, 1.52) +
        0.17 * Math.pow(1.0 - ribSecondary, 1.68));

  // Mesh-safe macro/mid volcanic ridges (razor basalt strata & erosion gullies resolved per-pixel in fs_terrain!)
  const ridgeMacro = ridgedFbm2D(x * 0.0062 + 1.7, z * 0.0062 - 2.3, 4);
  const ridgeMid = ridgedFbm2D(x * 0.0125 - 3.2, z * 0.0125 + 2.7, 3);
  // Soft-shouldered profile: broad muscular volcanic massif with stepped craggy basalt summit teeth!
  const softEnv = Math.pow(envelope, isMonolith ? 0.72 : 0.84);
  const shoulder = softEnv / (0.68 + 0.62 * softEnv * softEnv);
  // Secondary asymmetric basalt tooth/crag along the ridge crest for authentic Bora Bora / Moorea twin-shoulder silhouette
  const crestUndul =
    0.84 +
    0.22 * Math.cos(u * 4.6 + cx * 0.017) +
    0.1 * Math.sin(u * 8.8 - cz * 0.011);
  const baseH =
    maxHeight *
    (isMonolith ? 1.06 : 1.08) *
    shoulder *
    valleyCut *
    crestUndul *
    (0.56 + 0.33 * ridgeMacro + 0.13 * ridgeMid);
  return Math.max(0, baseH);
}

export function sampleIslandNormal(
  x: number,
  z: number,
  eps = 0.5,
): [number, number, number] {
  const hL = sampleIslandHeight(x - eps, z);
  const hR = sampleIslandHeight(x + eps, z);
  const hD = sampleIslandHeight(x, z - eps);
  const hU = sampleIslandHeight(x, z + eps);
  const nx = hL - hR;
  const ny = 2 * eps;
  const nz = hD - hU;
  const len = Math.hypot(nx, ny, nz) || 1;
  return [nx / len, ny / len, nz / len];
}
