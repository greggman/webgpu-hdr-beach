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

  // Rich warm golden-coral low-angle sunlight transitioning to crisp tropical noon
  const airMass = smoothstep(-0.015, 0.36, sunDir[1]);
  const sunColor: Vec3 = [
    1.0,
    lerp(0.32, 0.96, Math.pow(airMass, 0.68)),
    lerp(0.08, 0.9, Math.pow(airMass, 1.15)),
  ];

  // Calibrated direct illuminance
  const sunIntensity =
    dayFactor * lerp(3.8, 7.6, smoothstep(0.015, 0.45, sunDir[1]));

  // Cool silvery moonlight
  const moonUp = smoothstep(-0.02, 0.12, moonDir[1]);
  const moonColor: Vec3 = [0.62, 0.76, 1.0];
  const moonIntensity = nightFactor * moonUp * 0.42;

  const useMoonShadow = sunDir[1] < 0.02 && moonDir[1] > 0.04;
  const shadowLightDir = useMoonShadow ? moonDir : sunDir;

  // Calibrated EV exposure curve:
  // Noon ~0.46 keeps white sand crisp (~0.32-0.76 linear) and midday sky deep cerulean;
  // Golden hour & sunset lift cleanly to ~0.72 for saturated coral-gold & twilight drama;
  // Night sits at ~1.92 for deep sapphire starry skies and crisp moonlit contrast.
  let exposure = 0.46;
  if (sunDir[1] > 0.3) {
    exposure = 0.46;
  } else if (sunDir[1] > 0.03) {
    const t = smoothstep(0.03, 0.3, sunDir[1]);
    exposure = lerp(0.72, 0.46, t);
  } else if (sunDir[1] > -0.1) {
    const t = smoothstep(-0.1, 0.03, sunDir[1]);
    exposure = lerp(1.38, 0.72, t);
  } else {
    const t = smoothstep(-0.26, -0.1, sunDir[1]);
    exposure = lerp(1.92, 1.38, t);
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
