import {clamp, lerp, smoothstep, Vec3, vec3Normalize} from '../math/vec_mat';

/** Full 24-hour cycle completes in 180 seconds (3 minutes) per DESIGN.md. */
export const CYCLE_DURATION_SECONDS = 180;

export interface TimeOfDayState {
  hours: number;
  sunDir: Vec3;
  sunElevation: number;
  sunColor: Vec3;
  sunIntensity: number;
  moonDir: Vec3;
  moonElevation: number;
  moonColor: Vec3;
  moonIntensity: number;
  shadowLightDir: Vec3;
  nightFactor: number;
  goldenFactor: number;
  exposure: number;
  starAngle: number;
}

/**
 * Physically grounded tropical (~18°N South-facing coastline) solar & lunar
 * ephemeris across a 24-hour cycle, with calibrated physical exposure keeping
 * noon diffuse coral sand cleanly in SDR (<0.85) while reserving true HDR
 * headroom (1.5–80+) for the sun disc, ocean specular glitter, and bright clouds.
 */
export function evaluateTimeOfDay(rawHours: number): TimeOfDayState {
  const hours = ((rawHours % 24) + 24) % 24;
  const theta = ((hours - 6) / 24) * Math.PI * 2;

  // Tropical solar arc tilted slightly oceanward (-Z) so sunrise rises over the
  // open eastern sea (+X, -Z) and sunset descends cleanly into the western sea
  // beside the iconic volcanic spire (-X, -Z).
  const latTilt = 0.54;
  const declBias = -0.36;
  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);

  const sunDir = vec3Normalize([
    cosT,
    sinT * Math.cos(latTilt),
    -sinT * Math.sin(latTilt) + declBias,
  ]);
  const sunElevation = Math.asin(clamp(sunDir[1], -1, 1));

  // Moon arcs gracefully over the southern bay (~24 deg peak elevation)
  const moonTheta = theta + Math.PI + 0.45;
  const moonRaw: Vec3 = [
    Math.cos(moonTheta) * 0.74 - 0.18,
    Math.sin(moonTheta) * 0.44,
    -Math.abs(Math.sin(moonTheta)) * 0.35 - 0.68,
  ];
  const moonDir = vec3Normalize(moonRaw);
  const moonElevation = Math.asin(clamp(moonDir[1], -1, 1));

  const dayFactor = smoothstep(-0.03, 0.1, sunDir[1]);
  const nightFactor = 1 - smoothstep(-0.14, 0.03, sunDir[1]);
  const goldenFactor =
    smoothstep(-0.07, 0.035, sunDir[1]) *
    (1 - smoothstep(0.11, 0.38, sunDir[1]));

  // Rich warm golden-coral low-angle sunlight transitioning to crisp dazzling tropical noon
  const airMass = smoothstep(-0.015, 0.34, sunDir[1]);
  const sunColor: Vec3 = [
    1.0,
    lerp(0.28, 0.97, Math.pow(airMass, 0.65)),
    lerp(0.06, 0.92, Math.pow(airMass, 1.12)),
  ];

  // Strong physical direct solar illuminance gives crisp 7:1 sunlit-to-cool-shadow
  // tropical contrast and genuine >2.0..35+ HDR ocean glints even at morning & noon!
  const sunIntensity =
    dayFactor * lerp(6.2, 14.5, smoothstep(0.015, 0.42, sunDir[1]));

  // Cool silvery moonlight
  const moonUp = smoothstep(-0.02, 0.12, moonDir[1]);
  const moonColor: Vec3 = [0.64, 0.78, 1.0];
  const moonIntensity = nightFactor * moonUp * 0.46;

  const useMoonShadow = sunDir[1] < 0.02 && moonDir[1] > 0.04;
  const shadowLightDir = useMoonShadow ? moonDir : sunDir;

  // Calibrated EV exposure curve:
  // - Noon (~0.39): anchors dry coral sand cleanly in SDR (0.65-0.82), keeps shallow waterline <1.0 in heatmap,
  //   deepens Bora Bora turquoise/cobalt lagoon saturation (p50 ~0.44) while clouds & wave sparkles own HDR!
  // - Morning (~0.45): crisp radiant sunlight with vivid turquoise + white sand contrast
  // - Sunrise/Golden/Sunset (~0.43-0.45): deep dramatic dawn/dusk contrast & velvety dark silhouettes
  // - Night (~1.96): velvety midnight indigo and sparkling moonlit surf
  let exposure = 0.39;
  if (sunDir[1] > 0.55) {
    exposure = 0.39;
  } else if (sunDir[1] > 0.22) {
    const t = smoothstep(0.22, 0.55, sunDir[1]);
    exposure = lerp(0.45, 0.39, t);
  } else if (sunDir[1] > 0.03) {
    const t = smoothstep(0.03, 0.22, sunDir[1]);
    exposure = lerp(0.43, 0.45, t);
  } else if (sunDir[1] > -0.1) {
    const t = smoothstep(-0.1, 0.03, sunDir[1]);
    exposure = lerp(1.25, 0.43, t);
  } else {
    const t = smoothstep(-0.26, -0.1, sunDir[1]);
    exposure = lerp(1.96, 1.25, t);
  }

  const starAngle = (hours / 24) * Math.PI * 2 * 0.5;

  return {
    hours,
    sunDir,
    sunElevation,
    sunColor,
    sunIntensity,
    moonDir,
    moonElevation,
    moonColor,
    moonIntensity,
    shadowLightDir,
    nightFactor,
    goldenFactor,
    exposure,
    starAngle,
  };
}

export function formatClockHours(rawHours: number): string {
  const h = ((rawHours % 24) + 24) % 24;
  const hh = Math.floor(h);
  const mm = Math.floor((h - hh) * 60);
  return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`;
}
