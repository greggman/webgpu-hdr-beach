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

  // 3. Scenic weathered coastal sea-stack islet in the sunrise mid-distance (broad craggy plateau + cliff shoulder)
  const stackDx = (x - 118) / 34;
  const stackDz = (z + 245) / 26;
  const stackR2 = stackDx * stackDx + stackDz * stackDz;
  if (stackR2 < 5.5) {
    const stackEnv = Math.exp(-stackR2 * 1.25) * smoothstep(5.5, 2.2, stackR2);
    const flatStep = stackEnv / (1.0 + 0.72 * stackEnv * stackEnv);
    const stackCrag =
      0.58 + 0.56 * ridgedFbm2D(x * 0.048 + 1.3, z * 0.048 - 0.8, 4);
    h += 42.0 * flatStep * stackCrag;
  }

  // 4. Iconic Asymmetric Moorea / Mount Otemanu / Na Pali Volcanic Massif across the bay
  //    + Organic undulating rocky coastal headlands & recessed emerald coves along the far bay shoreline!
  const coveMask = smoothstep(95, 225, Math.hypot(x, z));
  const coastWarp = fbm2D(x * 0.009 + 1.3, z * 0.009 - 2.4, 3) * 4.2;
  const farHeadlandWave =
    0.5 + 0.5 * Math.sin(x * 0.017 + coastWarp) * Math.cos(x * 0.007 - 0.8);
  const farSpurs =
    smoothstep(-90, -210, z - (farHeadlandWave - 0.5) * 95) *
    (1 - smoothstep(-320, -470, z)) *
    (0.35 + 0.65 * farHeadlandWave) *
    24.0 *
    (0.65 + 0.45 * fbm2D(x * 0.022, z * 0.022, 3));
  const ridgeDistZ = (z + 650 - Math.sin(x * 0.0034 + 0.4) * 120) / 230;
  const ridgeSpanX = Math.max(0, Math.abs(x + 140) - 520) / 280;
  const ridgeEnv = Math.exp(
    -(ridgeDistZ * ridgeDistZ * 1.05 + ridgeSpanX * ridgeSpanX * 1.25),
  );
  let calderaSaddle = 0;
  if (ridgeEnv > 0.002) {
    const sw = fbm2D(x * 0.0038 + 1.2, z * 0.0038 - 2.1, 3);
    const sc = ridgedFbm2D(x * 0.0052 + sw * 0.45, z * 0.0052 - sw * 0.35, 4);
    const undul = 0.62 + 0.38 * Math.sin(x * 0.009 + sw * 2.2);
    calderaSaddle = 148 * ridgeEnv * (0.48 + 0.52 * sc) * undul;
  }

  const pHero = volcanoMassif(x, z, -305, -595, 265, 215, 315, true);
  const pWest = volcanoMassif(x, z, -635, -525, 290, 225, 195, false);
  const pEast = volcanoMassif(x, z, 25, -775, 295, 220, 218, false);
  const pFarRight = volcanoMassif(x, z, 435, -830, 295, 215, 155, false);
  const pRear = volcanoMassif(x, z, -240, 225, 185, 92, 74, false);

  const peaks =
    Math.max(calderaSaddle, pHero, pWest, pEast, pFarRight, pRear) * coveMask;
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
  isMonolith: boolean,
): number {
  const dx = (x - cx) / rx;
  const dz = (z - cz) / rz;
  const asymX =
    dx * 0.88 +
    dz * 0.22 +
    (fbm2D(x * 0.0038 + 1.1, z * 0.0038 - 2.2, 3) - 0.5) * 0.56;
  const asymZ =
    dz * 1.12 -
    dx * 0.18 +
    (fbm2D(x * 0.0038 - 3.3, z * 0.0038 + 1.9, 3) - 0.5) * 0.52;
  const r2 = asymX * asymX + asymZ * asymZ;
  if (r2 > 7.5) {
    return 0;
  }
  const envelope = Math.exp(-r2 * 0.88) * smoothstep(7.5, 4.0, r2);
  const angle = Math.atan2(asymZ, asymX);
  const r = Math.sqrt(r2);

  const warp = (fbm2D(x * 0.0056 + 2.1, z * 0.0056 - 1.4, 3) - 0.5) * 0.86;
  // Bold Moorea / Na Pali radial volcanic knife-edge ribs & deep shadowed amphitheater chutes!
  const s2 = Math.sin((angle + warp) * 2.0 + cx * 0.011);
  const s6 = Math.sin((angle + warp * 1.25) * 6.0 + cx * 0.019);
  const s11 = Math.sin((angle + warp * 1.4) * 11.0 - cx * 0.027);
  const mainSpine = Math.sqrt(s2 * s2 + 0.016);
  const amphitheaterGully = Math.sqrt(s6 * s6 + 0.02);
  const fineChute = Math.sqrt(s11 * s11 + 0.03);
  const gullies =
    0.44 +
    0.28 * Math.pow(mainSpine, 0.62) * smoothstep(0.08, 0.44, r) +
    0.2 * Math.pow(amphitheaterGully, 0.68) * smoothstep(0.14, 0.58, r) +
    0.1 * Math.pow(fineChute, 0.78) * smoothstep(0.2, 0.68, r);

  const ridgeMacro = ridgedFbm2D(x * 0.0052 + 1.7, z * 0.0052 - 2.3, 4);
  // Crisp volcanic cliff-ridge undulation (soft-ridged, ZERO 1-vertex spiky low-poly warts!)
  const ridgeDetail = fbm2D(x * 0.0135 - 4.1, z * 0.0135 + 3.7, 3);
  const rawProfile = Math.pow(envelope, isMonolith ? 0.64 : 0.76);
  const shoulder = isMonolith
    ? rawProfile / (1.0 + 0.55 * rawProfile * rawProfile)
    : rawProfile / (1.0 + 0.8 * rawProfile * rawProfile);
  const escBias = 0.82 + 0.28 * smoothstep(-0.6, 0.7, asymX + warp * 0.5);
  const baseH =
    maxHeight *
    (isMonolith ? 1.32 : 1.36) *
    shoulder *
    escBias *
    gullies *
    (0.42 + 0.46 * ridgeMacro + 0.16 * ridgeDetail);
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
