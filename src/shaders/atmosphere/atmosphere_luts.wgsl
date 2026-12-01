// Physically-based Hillaire (2020) Production Sky & Atmosphere LUT Compute Shaders
// Tuned for rich Caribbean cerulean midday skies, dramatic Ozone-driven
// cobalt-violet/coral/amber tropical sunsets & sunrises, and velvety nights.

struct FrameUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  view: mat4x4<f32>,
  proj: mat4x4<f32>,
  reflViewProj: mat4x4<f32>,
  shadowViewProj0: mat4x4<f32>,
  shadowViewProj1: mat4x4<f32>,

  cameraPosTime: vec4<f32>,
  sunDirElev: vec4<f32>,
  sunColorInt: vec4<f32>,
  moonDirInt: vec4<f32>,
  moonColorNight: vec4<f32>,
  resolution: vec4<f32>,
  exposureParams: vec4<f32>,
  clipHdrSplit: vec4<f32>,
  windParams: vec4<f32>,
  terrainBounds: vec4<f32>,
};

const PI: f32 = 3.14159265359;
const EARTH_RADIUS_KM: f32 = 6360.0;
const ATMOS_RADIUS_KM: f32 = 6460.0;
const CAMERA_ALT_KM: f32 = 0.15;

// Vibrant South Pacific marine atmosphere: dazzling tropical azure Rayleigh sky,
// crystal-clean marine air at noon, and rich Ozone Chappuis band for dramatic
// violet-cobalt / crimson-coral / fiery tangerine sunsets & sunrises.
const RAYLEIGH_SCAT: vec3<f32> = vec3<f32>(3.95e-3, 12.6e-3, 42.0e-3);
const MIE_SCAT: f32 = 1.45e-3;
const MIE_ABS: f32 = 1.65e-3;
const OZONE_ABS: vec3<f32> = vec3<f32>(1.50e-3, 3.10e-3, 0.075e-3);

const RAYLEIGH_H: f32 = 8.0;
const MIE_H: f32 = 1.25;

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var transmittanceIn: texture_2d<f32>;
@group(0) @binding(3) var multiScatterIn: texture_2d<f32>;
@group(0) @binding(4) var skyViewIn: texture_2d<f32>;
@group(0) @binding(5) var weatherTex: texture_2d<f32>;
@group(0) @binding(6) var outTex: texture_storage_2d<rgba16float, write>;

fn raySphereIntersect(ro: vec3<f32>, rd: vec3<f32>, radius: f32) -> f32 {
  let b = dot(ro, rd);
  let c = dot(ro, ro) - radius * radius;
  let d = b * b - c;
  if (d < 0.0) {
    return -1.0;
  }
  let sq = sqrt(d);
  let t0 = -b - sq;
  let t1 = -b + sq;
  if (t0 > 0.0) {
    return t0;
  }
  return t1;
}

struct MediumSample {
  rayleigh: vec3<f32>,
  mie: vec3<f32>,
  extinction: vec3<f32>,
};

fn sampleMedium(altKm: f32) -> MediumSample {
  let h = max(0.0, altKm);
  let dR = exp(-h / RAYLEIGH_H);
  let dM = exp(-h / MIE_H);
  let dO = max(0.0, 1.0 - abs(h - 25.0) / 15.0);

  let rayleigh = RAYLEIGH_SCAT * dR;
  let mie = vec3<f32>(MIE_SCAT * dM);
  let extinction = rayleigh + vec3<f32>((MIE_SCAT + MIE_ABS) * dM) + OZONE_ABS * dO;

  var m: MediumSample;
  m.rayleigh = rayleigh;
  m.mie = mie;
  m.extinction = extinction;
  return m;
}

fn rayleighPhase(cosTheta: f32) -> f32 {
  return (3.0 / (16.0 * PI)) * (1.0 + cosTheta * cosTheta);
}

fn miePhaseHG(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(1e-4, 1.0 + g2 - 2.0 * g * cosTheta);
  return (1.0 / (4.0 * PI)) * ((1.0 - g2) / pow(denom, 1.5));
}

fn sampleTransmittanceLut(altKm: f32, cosZenith: f32) -> vec3<f32> {
  let u = clamp(cosZenith * 0.5 + 0.5, 0.0, 1.0);
  let v = clamp(altKm / (ATMOS_RADIUS_KM - EARTH_RADIUS_KM), 0.0, 1.0);
  return textureSampleLevel(transmittanceIn, linearSampler, vec2<f32>(u, v), 0.0).rgb;
}

fn sampleMultiScatterLut(altKm: f32, cosZenith: f32) -> vec3<f32> {
  let u = clamp(cosZenith * 0.5 + 0.5, 0.0, 1.0);
  let v = clamp(altKm / (ATMOS_RADIUS_KM - EARTH_RADIUS_KM), 0.0, 1.0);
  return textureSampleLevel(multiScatterIn, linearSampler, vec2<f32>(u, v), 0.0).rgb;
}

@compute @workgroup_size(8, 8, 1)
fn cs_transmittance(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outTex);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
  let cosTheta = uv.x * 2.0 - 1.0;
  let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  let altKm = uv.y * (ATMOS_RADIUS_KM - EARTH_RADIUS_KM);

  let ro = vec3<f32>(0.0, EARTH_RADIUS_KM + altKm, 0.0);
  let rd = vec3<f32>(sinTheta, cosTheta, 0.0);

  let hitGround = raySphereIntersect(ro, rd, EARTH_RADIUS_KM);
  let hitAtmos = raySphereIntersect(ro, rd, ATMOS_RADIUS_KM);
  if (hitAtmos <= 0.0) {
    textureStore(outTex, vec2<i32>(id.xy), vec4<f32>(1.0));
    return;
  }
  let maxDist = select(hitAtmos, min(hitAtmos, hitGround), hitGround > 0.0);

  let steps = 40;
  let dt = maxDist / f32(steps);
  var optDepth = vec3<f32>(0.0);
  for (var i = 0; i < steps; i++) {
    let t = (f32(i) + 0.5) * dt;
    let pos = ro + rd * t;
    let h = length(pos) - EARTH_RADIUS_KM;
    optDepth += sampleMedium(h).extinction * dt;
  }
  let trans = exp(-optDepth);
  textureStore(outTex, vec2<i32>(id.xy), vec4<f32>(trans, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_multiscatter(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outTex);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
  let cosSun = uv.x * 2.0 - 1.0;
  let sinSun = sqrt(max(0.0, 1.0 - cosSun * cosSun));
  let sunDir = vec3<f32>(sinSun, cosSun, 0.0);
  let altKm = uv.y * (ATMOS_RADIUS_KM - EARTH_RADIUS_KM);
  let ro = vec3<f32>(0.0, EARTH_RADIUS_KM + max(0.05, altKm), 0.0);

  let dirCount = 48;
  let isoPhase = 1.0 / (4.0 * PI);
  var lumTotal = vec3<f32>(0.0);
  var fmsTotal = vec3<f32>(0.0);
  let goldenAngle = 2.39996323;

  for (var s = 0; s < dirCount; s++) {
    let y = 1.0 - (f32(s) + 0.5) * (2.0 / f32(dirCount));
    let r = sqrt(max(0.0, 1.0 - y * y));
    let phi = f32(s) * goldenAngle;
    let rd = vec3<f32>(cos(phi) * r, y, sin(phi) * r);

    let hitGround = raySphereIntersect(ro, rd, EARTH_RADIUS_KM);
    let hitAtmos = raySphereIntersect(ro, rd, ATMOS_RADIUS_KM);
    let maxDist = select(hitAtmos, min(hitAtmos, hitGround), hitGround > 0.0);

    let steps = 20;
    let dt = maxDist / f32(steps);
    var T = vec3<f32>(1.0);
    var L = vec3<f32>(0.0);
    var fms = vec3<f32>(0.0);

    for (var i = 0; i < steps; i++) {
      let t = (f32(i) + 0.5) * dt;
      let pos = ro + rd * t;
      let up = normalize(pos);
      let h = length(pos) - EARTH_RADIUS_KM;
      let med = sampleMedium(h);
      let scat = med.rayleigh + med.mie;
      let stepT = exp(-med.extinction * dt);
      let integ = (vec3<f32>(1.0) - stepT) / max(med.extinction, vec3<f32>(1e-6));

      let sunShadow = select(1.0, 0.0, raySphereIntersect(pos, sunDir, EARTH_RADIUS_KM) > 0.0);
      let sunTrans = sampleTransmittanceLut(h, dot(up, sunDir));
      L += T * scat * sunTrans * sunShadow * isoPhase * integ;
      fms += T * scat * integ;
      T *= stepT;
    }

    if (hitGround > 0.0) {
      let gp = ro + rd * hitGround;
      let gUp = normalize(gp);
      let gNdotL = max(0.0, dot(gUp, sunDir));
      let gTrans = sampleTransmittanceLut(0.0, gNdotL);
      L += T * vec3<f32>(0.10, 0.15, 0.19) * gTrans * gNdotL / PI;
    }

    lumTotal += L;
    fmsTotal += fms;
  }

  let invN = 1.0 / f32(dirCount);
  let L2 = lumTotal * invN;
  let fmsAvg = fmsTotal * invN;
  let psi = L2 / max(vec3<f32>(0.05), vec3<f32>(1.0) - fmsAvg);
  textureStore(outTex, vec2<i32>(id.xy), vec4<f32>(psi, 1.0));
}

fn skyViewUvToDir(uv: vec2<f32>) -> vec3<f32> {
  let azimuth = (uv.x - 0.5) * 2.0 * PI;
  let vSigned = uv.y * 2.0 - 1.0;
  let lat = sign(vSigned) * vSigned * vSigned * (PI * 0.5);
  let cosLat = cos(lat);
  return vec3<f32>(cosLat * sin(azimuth), sin(lat), -cosLat * cos(azimuth));
}

@compute @workgroup_size(8, 8, 1)
fn cs_sky_view(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outTex);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
  let rd = skyViewUvToDir(uv);
  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);

  let ro = vec3<f32>(0.0, EARTH_RADIUS_KM + CAMERA_ALT_KM, 0.0);
  let hitGround = raySphereIntersect(ro, rd, EARTH_RADIUS_KM);
  let hitAtmos = raySphereIntersect(ro, rd, ATMOS_RADIUS_KM);
  let maxDist = select(hitAtmos, min(hitAtmos, hitGround), hitGround > 0.0);

  let cosSun = dot(rd, sunDir);
  let phaseR = rayleighPhase(cosSun);
  // Smooth dual-lobe Mie phase avoids sharp concentric bullseye ring around low sun
  let phaseM = mix(miePhaseHG(cosSun, 0.72), miePhaseHG(cosSun, 0.35), 0.35);

  let steps = 32;
  var T = vec3<f32>(1.0);
  var L = vec3<f32>(0.0);

  // Calibrated solar irradiance: clear Bora Bora blue sky stays in clean rich SDR (0.50-0.88)
  // so sunlit white cumulus tops (1.8-4.0+) and ocean sparkles own 100% of HDR headroom!
  let solarIrradiance = vec3<f32>(12.2, 12.8, 14.8);

  for (var i = 0; i < steps; i++) {
    let t0 = f32(i) / f32(steps);
    let t1 = f32(i + 1) / f32(steps);
    let d0 = maxDist * t0 * t0;
    let d1 = maxDist * t1 * t1;
    let dt = max(1e-4, d1 - d0);
    let mid = 0.5 * (d0 + d1);

    let pos = ro + rd * mid;
    let up = normalize(pos);
    let h = max(0.0, length(pos) - EARTH_RADIUS_KM);
    let med = sampleMedium(h);

    let stepT = exp(-med.extinction * dt);
    let integ = (vec3<f32>(1.0) - stepT) / max(med.extinction, vec3<f32>(1e-6));

    let sunCosZ = dot(up, sunDir);
    let earthShadow = smoothstep(-0.045, 0.015, sunCosZ);
    let sunTrans = sampleTransmittanceLut(h, sunCosZ);
    let multiScat = sampleMultiScatterLut(h, sunCosZ);

    let singleScat = (med.rayleigh * phaseR + med.mie * phaseM) * sunTrans * earthShadow;
    let multiTerm = (med.rayleigh + med.mie) * multiScat * 1.05;

    L += T * (singleScat + multiTerm) * solarIrradiance * integ;
    T *= stepT;
  }

  // Multi-band tropical twilight spectrum: molten gold horizon -> crimson-coral belt -> deep cobalt-violet zenith!
  let golden = frame.exposureParams.y;
  if (golden > 0.01) {
    let horizBelt = exp(-abs(rd.y) * 5.2) * smoothstep(-0.1, 0.015, rd.y);
    let midBelt = exp(-pow((rd.y - 0.16) / 0.14, 2.0));
    let sunSide = pow(clamp(cosSun * 0.5 + 0.5, 0.0, 1.0), 2.4);
    let coralGlow = mix(vec3<f32>(0.18, 0.09, 0.38), vec3<f32>(1.75, 0.36, 0.10), sunSide);
    let roseBand = mix(vec3<f32>(0.06, 0.07, 0.24), vec3<f32>(0.52, 0.12, 0.28), sunSide);
    L += (coralGlow * horizBelt * 0.96 + roseBand * midBelt * 0.42) * golden;
  }

  // Deep velvety tropical night airglow + subtle moonlight scatter
  let night = frame.moonColorNight.w;
  if (night > 0.001) {
    let cosMoon = dot(rd, moonDir);
    let moonUp = smoothstep(-0.05, 0.15, moonDir.y);
    let horiz = pow(1.0 - clamp(abs(rd.y), 0.0, 1.0), 4.0);
    let nightBase = mix(vec3<f32>(0.0010, 0.0024, 0.0075), vec3<f32>(0.0048, 0.010, 0.022), horiz);
    let moonGlow = frame.moonColorNight.rgb * miePhaseHG(cosMoon, 0.78) * 0.016 * moonUp;
    L += (nightBase + moonGlow) * night;
  }

  textureStore(outTex, vec2<i32>(id.xy), vec4<f32>(max(L, vec3<f32>(0.0)), 1.0));
}

fn dirToSkyViewUv(dir: vec3<f32>) -> vec2<f32> {
  let d = normalize(dir);
  let azimuth = atan2(d.x, -d.z);
  let u = azimuth / (2.0 * PI) + 0.5;
  let lat = asin(clamp(d.y, -1.0, 1.0));
  let v = 0.5 + 0.5 * sign(lat) * sqrt(abs(lat) / (PI * 0.5));
  return vec2<f32>(u, clamp(v, 0.001, 0.999));
}

@compute @workgroup_size(8, 8, 1)
fn cs_sky_refl_lut(@builtin(global_invocation_id) id: vec3<u32>) {
  let dims = textureDimensions(outTex);
  if (id.x >= dims.x || id.y >= dims.y) {
    return;
  }
  let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
  let rd = skyViewUvToDir(uv);
  var col = textureSampleLevel(skyViewIn, linearSampler, uv, 0.0).rgb;

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let night = frame.moonColorNight.w;
  let golden = frame.exposureParams.y;

  // Project cumulus & cirrus onto reflection LUT so ocean & wet sand reflect
  // glowing sunset-lit clouds and bright daytime cumulus!
  if (rd.y > 0.015) {
    let cloudAlt = 1850.0;
    let dist = cloudAlt / max(rd.y, 0.045);
    let windShift = frame.windParams.xy * frame.cameraPosTime.w * 14.0;
    let cloudPos = rd.xz * dist + windShift;
    let wUv = fract(cloudPos * 0.000032 + 0.5);
    let wSample = textureSampleLevel(weatherTex, linearSampler, wUv, 0.0);
    let cov = smoothstep(0.18, 0.78, wSample.r) * smoothstep(0.015, 0.12, rd.y);
    let distFade = exp(-dist * 0.000026);
    let alpha = cov * distFade * 0.85;

    let sunTrans = sampleTransmittanceLut(2.0, max(-0.02, sunDir.y));
    let zenithCol = textureSampleLevel(skyViewIn, linearSampler, dirToSkyViewUv(vec3<f32>(0.0, 0.85, -0.52)), 0.0).rgb;
    let cosSun = dot(rd, sunDir);
    let hg = mix(miePhaseHG(cosSun, 0.65), miePhaseHG(cosSun, -0.2), 0.35);
    let warmTint = mix(vec3<f32>(1.0), vec3<f32>(2.1, 0.72, 0.34), golden);
    let sunLit = sunTrans * warmTint * vec3<f32>(15.5, 15.2, 14.8) * smoothstep(-0.06, 0.08, sunDir.y) * (0.42 + 1.8 * hg);
    let moonLit = frame.moonColorNight.rgb * 0.055 * night * smoothstep(-0.02, 0.15, moonDir.y);
    let cloudColor = sunLit + zenithCol * 0.56 + moonLit;
    col = mix(col, cloudColor, alpha);
  }

  let sunCos = dot(rd, sunDir);
  let sunVis = smoothstep(-0.02, 0.06, sunDir.y) * smoothstep(-0.01, 0.02, rd.y);
  let sunTrans = sampleTransmittanceLut(0.15, max(0.0, sunDir.y));
  col += sunTrans * vec3<f32>(1.0, 0.95, 0.88) * pow(max(sunCos, 0.0), 120.0) * 10.0 * sunVis;

  let moonCos = dot(rd, moonDir);
  let moonVis = night * smoothstep(-0.02, 0.08, moonDir.y) * smoothstep(-0.01, 0.02, rd.y);
  col += frame.moonColorNight.rgb * pow(max(moonCos, 0.0), 260.0) * 1.1 * moonVis;

  textureStore(outTex, vec2<i32>(id.xy), vec4<f32>(max(col, vec3<f32>(0.0)), 1.0));
}
