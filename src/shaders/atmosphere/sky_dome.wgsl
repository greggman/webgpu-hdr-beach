// Full-resolution physically-based Sky Dome + HDR Sun + Volumetric Tropical
// Cumulus Clouds + Procedural Night Starfield, Milky Way & Cratered Moon.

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
const EARTH_R: f32 = 6360000.0;
const CLOUD_BOTTOM: f32 = 1750.0;
const CLOUD_TOP: f32 = 3650.0;

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var repeatSampler: sampler;
@group(0) @binding(3) var transmittanceLut: texture_2d<f32>;
@group(0) @binding(4) var skyViewLut: texture_2d<f32>;
@group(0) @binding(5) var cloudBaseTex: texture_3d<f32>;
@group(0) @binding(6) var cloudDetailTex: texture_3d<f32>;
@group(0) @binding(7) var weatherTex: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky_dome(@builtin(vertex_index) vid: u32) -> VsOut {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  let ndc = vec2<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0);
  var out: VsOut;
  // Render at far depth plane so sky sits cleanly behind all scene geometry
  out.pos = vec4<f32>(ndc, 0.99999, 1.0);
  out.ndc = ndc;
  return out;
}

fn dirToSkyViewUv(dir: vec3<f32>) -> vec2<f32> {
  let d = normalize(dir);
  let azimuth = atan2(d.x, -d.z);
  let u = azimuth / (2.0 * PI) + 0.5;
  let lat = asin(clamp(d.y, -1.0, 1.0));
  let v = 0.5 + 0.5 * sign(lat) * sqrt(abs(lat) / (PI * 0.5));
  return vec2<f32>(u, clamp(v, 0.001, 0.999));
}

fn sampleTransmittance(altKm: f32, cosZenith: f32) -> vec3<f32> {
  let u = clamp(cosZenith * 0.5 + 0.5, 0.0, 1.0);
  let v = clamp(altKm / 100.0, 0.0, 1.0);
  return textureSampleLevel(transmittanceLut, linearSampler, vec2<f32>(u, v), 0.0).rgb;
}

fn hgPhase(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 / (4.0 * PI)) * ((1.0 - g2) / pow(max(1e-4, 1.0 + g2 - 2.0 * g * cosTheta), 1.5));
}

fn ign(pixel: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

fn hash31(p: vec3<f32>) -> f32 {
  var p3 = fract(p * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
  var p3 = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yxz + 33.33);
  return fract((p3.xxy + p3.yxx) * p3.zyx);
}

fn valueNoise3(p: vec3<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
  let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
  let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
  let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
  let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
  let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
  let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
  let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
  return mix(
    mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
    mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
    u.z
  );
}

fn fbm3(p: vec3<f32>) -> f32 {
  var s = 0.0;
  var a = 0.5;
  var q = p;
  for (var i = 0; i < 4; i++) {
    s += a * valueNoise3(q);
    q = q * 2.05 + vec3<f32>(13.1, 7.7, 5.3);
    a *= 0.5;
  }
  return s;
}

// ---------------------------------------------------------------------------
// Procedural Starfield, Milky Way & Cratered Lunar Disc
// ---------------------------------------------------------------------------
fn starColorFromTemp(t: f32) -> vec3<f32> {
  // O/B blue-white -> A/F pure white -> G/K warm amber
  if (t < 0.35) {
    return mix(vec3<f32>(0.68, 0.82, 1.0), vec3<f32>(0.95, 0.97, 1.0), t / 0.35);
  }
  return mix(vec3<f32>(1.0, 0.98, 0.94), vec3<f32>(1.0, 0.74, 0.48), (t - 0.35) / 0.65);
}

fn starLayer(dir: vec3<f32>, scale: f32, threshold: f32, timeSec: f32) -> vec3<f32> {
  let p = dir * scale;
  let cell = floor(p);
  let local = fract(p) - 0.5;
  let rnd = hash33(cell);
  if (rnd.x < threshold) {
    return vec3<f32>(0.0);
  }
  let starPos = (rnd - 0.5) * 0.68;
  let d = length(local - starPos);
  let brightness = pow((rnd.x - threshold) / (1.0 - threshold), 3.4);
  let radius = mix(0.032, 0.072, brightness);
  let core = exp(-(d * d) / (radius * radius));
  let twinkle = 0.82 + 0.18 * sin(timeSec * (2.5 + rnd.y * 5.0) + rnd.z * 62.8);
  return starColorFromTemp(rnd.y) * core * (0.28 + 2.4 * brightness) * twinkle;
}

fn evalNightSky(dir: vec3<f32>, moonDir: vec3<f32>, sunDir: vec3<f32>, night: f32, timeSec: f32) -> vec3<f32> {
  if (night <= 0.002 || dir.y < -0.02) {
    return vec3<f32>(0.0);
  }
  let horizonFade = smoothstep(-0.01, 0.16, dir.y);
  let a = frame.exposureParams.z;
  let ca = cos(a);
  let sa = sin(a);
  let rotDir = vec3<f32>(dir.x * ca - dir.z * sa, dir.y, dir.x * sa + dir.z * ca);

  // Crisp multi-scale procedural starfield
  var stars = starLayer(rotDir, 155.0, 0.984, timeSec) * 1.45;
  stars += starLayer(rotDir + vec3<f32>(3.1, 1.7, 2.4), 260.0, 0.972, timeSec) * 0.75;
  stars += starLayer(rotDir + vec3<f32>(7.4, 5.2, 1.1), 420.0, 0.962, timeSec) * 0.34;

  // Milky Way galactic plane arching diagonally across the tropical night sky
  let galAxis = normalize(vec3<f32>(0.58, 0.42, 0.69));
  let galLat = dot(rotDir, galAxis);
  let band = exp(-(galLat * galLat) / 0.042);
  let mwCloud = fbm3(rotDir * 4.5 + vec3<f32>(1.2, 0.4, 2.8));
  let dustRift = smoothstep(0.38, 0.72, fbm3(rotDir * 9.5 + vec3<f32>(4.1, 2.3, 0.7)));
  let mwGlow = band * smoothstep(0.30, 0.80, mwCloud) * (1.0 - 0.68 * dustRift * exp(-(galLat * galLat) / 0.006));
  let mwColor = mix(vec3<f32>(0.025, 0.040, 0.085), vec3<f32>(0.085, 0.072, 0.062), smoothstep(0.5, 0.85, mwCloud));

  var col = (stars + mwColor * mwGlow * 0.55) * horizonFade * night;

  // Procedural full/gibbous Moon disc with lunar maria craters + soft HDR halo
  let moonCos = dot(dir, moonDir);
  let moonVis = smoothstep(-0.03, 0.06, moonDir.y) * smoothstep(-0.01, 0.02, dir.y);
  let moonAngularRad = 0.0165;
  let ang = acos(clamp(moonCos, -1.0, 1.0));

  if (ang < moonAngularRad && moonVis > 0.0) {
    // Construct local tangent basis on the lunar sphere
    let mUp = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(moonDir.y) > 0.95);
    let mRight = normalize(cross(mUp, moonDir));
    let mOrthoUp = cross(moonDir, mRight);
    let offset = dir - moonDir * moonCos;
    let lx = dot(offset, mRight) / moonAngularRad;
    let ly = dot(offset, mOrthoUp) / moonAngularRad;
    let r2 = lx * lx + ly * ly;
    if (r2 < 1.0) {
      let lz = sqrt(max(0.0, 1.0 - r2));
      let sphereN = normalize(vec3<f32>(lx, ly, lz));
      let maria = fbm3(sphereN * 3.8 + vec3<f32>(2.4, 1.1, 4.7));
      let craters = fbm3(sphereN * 14.0 + vec3<f32>(5.2, 8.1, 1.9));
      let albedo = mix(vec3<f32>(0.38, 0.41, 0.46), vec3<f32>(0.92, 0.93, 0.96), smoothstep(0.36, 0.66, maria));
      let micro = 0.84 + 0.28 * craters;
      // Gently gibbous illumination phase
      let phaseLight = normalize(vec3<f32>(0.36, 0.20, 0.91));
      let ndl = smoothstep(-0.12, 0.38, dot(sphereN, phaseLight));
      let limb = pow(lz, 0.30);
      let edgeAA = smoothstep(1.0, 0.90, r2);
      // True HDR lunar radiance (> 2.0) while preserving crisp lunar maria detail
      let moonSurf = albedo * micro * mix(0.04, 2.4, ndl) * limb * edgeAA * moonVis * night;
      col = mix(col, moonSurf, edgeAA);
    }
  }

  // Refined silvery lunar corona (never washing out nearby stars)
  let halo = (pow(max(moonCos, 0.0), 600.0) * 0.28 + pow(max(moonCos, 0.0), 48.0) * 0.018) * moonVis * night;
  col += frame.moonColorNight.rgb * halo;

  return col;
}

// ---------------------------------------------------------------------------
// Volumetric Raymarched Tropical Cumulus Clouds
// ---------------------------------------------------------------------------
fn sampleCloudDensity(pos: vec3<f32>, heightFrac: f32, cheap: bool) -> f32 {
  let wind = frame.windParams.xy * frame.cameraPosTime.w * 16.0;
  let p = vec3<f32>(pos.x + wind.x, pos.y, pos.z + wind.y);

  let weatherUv = fract(p.xz * 0.000038 + 0.5);
  let weather = textureSampleLevel(weatherTex, repeatSampler, weatherUv, 0.0);
  let coverage = smoothstep(0.18, 0.92, weather.r);
  let cloudType = weather.g;
  if (coverage < 0.01) {
    return 0.0;
  }

  // Classic puffy cumulus height profile: soft flat base, billowing rounded tops
  let topHeight = mix(0.58, 0.96, cloudType);
  let heightGrad =
    smoothstep(0.0, 0.22, heightFrac) *
    (1.0 - smoothstep(topHeight * 0.52, topHeight, heightFrac));
  if (heightGrad < 0.005) {
    return 0.0;
  }

  let baseUvw = fract(p * 0.00022);
  let baseNoise = textureSampleLevel(cloudBaseTex, repeatSampler, baseUvw, 0.0);
  let fbm = baseNoise.g * 0.625 + baseNoise.b * 0.25 + baseNoise.a * 0.125;
  var d = baseNoise.r * 0.80 + fbm * 0.26;
  let threshold = mix(0.68, 0.34, coverage);
  d = smoothstep(threshold, 0.96, d) * heightGrad;

  if (!cheap && d > 0.005) {
    let detailUvw = fract(p * 0.00105 + vec3<f32>(0.0, -frame.cameraPosTime.w * 0.0015, 0.0));
    let detail = textureSampleLevel(cloudDetailTex, repeatSampler, detailUvw, 0.0);
    let detailFbm = detail.r * 0.625 + detail.g * 0.25 + detail.b * 0.125;
    let detailMod = mix(detailFbm, 1.0 - detailFbm, clamp(heightFrac * 3.5, 0.0, 1.0));
    d = max(0.0, d - (1.0 - detailMod) * 0.20 * (1.0 - d * 0.65));
  }

  // Smooth power feathering prevents harsh slice shells on wispy edges
  return pow(d, 1.35) * 0.022 * weather.b;
}

fn intersectCloudShell(roY: f32, rd: vec3<f32>, alt: f32) -> f32 {
  let r = EARTH_R + alt;
  let cPos = vec3<f32>(0.0, EARTH_R + roY, 0.0);
  let b = dot(cPos, rd);
  let c = dot(cPos, cPos) - r * r;
  let disc = b * b - c;
  if (disc < 0.0) {
    return -1.0;
  }
  return -b + sqrt(disc);
}

fn raymarchClouds(
  rd: vec3<f32>,
  skyBase: vec3<f32>,
  sunDir: vec3<f32>,
  moonDir: vec3<f32>,
  pixelPos: vec2<f32>
) -> vec4<f32> {
  if (rd.y < 0.014) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }

  let tStart = intersectCloudShell(frame.cameraPosTime.y, rd, CLOUD_BOTTOM);
  let tEnd = intersectCloudShell(frame.cameraPosTime.y, rd, CLOUD_TOP);
  if (tStart < 0.0 || tEnd <= tStart) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }

  let maxMarch = min(tEnd, tStart + 28000.0);
  let steps = 56;
  let stepLen = (maxMarch - tStart) / f32(steps);
  let jitter = ign(pixelPos);

  let night = frame.moonColorNight.w;
  let useMoon = night > 0.65;
  let lightDir = select(sunDir, moonDir, useMoon);
  let lightUp = smoothstep(-0.07, 0.09, lightDir.y);

  let sunTrans = sampleTransmittance(2.5, max(-0.02, sunDir.y));
  let goldenBoost = mix(vec3<f32>(1.0), vec3<f32>(1.35, 0.85, 0.62), frame.exposureParams.y);
  let directLight = select(
    sunTrans * goldenBoost * vec3<f32>(17.0, 15.6, 14.2) * lightUp,
    frame.moonColorNight.rgb * 0.09 * lightUp,
    useMoon
  );
  let skyAmbientTop = textureSampleLevel(
    skyViewLut,
    linearSampler,
    dirToSkyViewUv(vec3<f32>(0.0, 0.85, -0.52)),
    0.0
  ).rgb;
  let skyAmbientHoriz = textureSampleLevel(
    skyViewLut,
    linearSampler,
    dirToSkyViewUv(normalize(vec3<f32>(rd.x, 0.08, rd.z))),
    0.0
  ).rgb;

  let cosLight = dot(rd, lightDir);
  let phase = mix(hgPhase(cosLight, 0.72), hgPhase(cosLight, -0.25), 0.35);

  var transmittance = 1.0;
  var scattered = vec3<f32>(0.0);

  for (var i = 0; i < steps; i++) {
    if (transmittance < 0.02) {
      break;
    }
    let t = tStart + (f32(i) + jitter) * stepLen;
    let pos = frame.cameraPosTime.xyz + rd * t;
    let alt = length(vec3<f32>(pos.x, pos.y + EARTH_R, pos.z)) - EARTH_R;
    let hFrac = clamp((alt - CLOUD_BOTTOM) / (CLOUD_TOP - CLOUD_BOTTOM), 0.0, 1.0);

    let density = sampleCloudDensity(pos, hFrac, false);
    if (density > 0.00005) {
      // 5-tap light march toward sun/moon for volumetric self-shadowing
      var lightOptDepth = 0.0;
      let lStep = 210.0;
      for (var j = 1; j <= 5; j++) {
        let lPos = pos + lightDir * (lStep * f32(j) * f32(j) * 0.36);
        let lAlt = length(vec3<f32>(lPos.x, lPos.y + EARTH_R, lPos.z)) - EARTH_R;
        let lH = clamp((lAlt - CLOUD_BOTTOM) / (CLOUD_TOP - CLOUD_BOTTOM), 0.0, 1.0);
        if (lH > 0.0 && lH < 1.0) {
          lightOptDepth += sampleCloudDensity(lPos, lH, true) * lStep;
        }
      }

      // Multi-scattering approximation (2-octave beer + gentle powder effect)
      let beer0 = exp(-lightOptDepth * 1.45);
      let beer1 = exp(-lightOptDepth * 0.35) * 0.52;
      let powder = 1.0 - exp(-density * stepLen * 3.0);
      let lightEnergy = max(beer0, beer1) * mix(1.0, 0.65 + powder * 0.85, 0.35);

      let ambient = mix(skyAmbientHoriz * 0.62, skyAmbientTop * 0.90, hFrac);
      let stepLum = directLight * lightEnergy * (0.38 + 2.6 * phase) + ambient * (0.38 + 0.62 * hFrac);

      let stepTrans = exp(-density * stepLen);
      let integ = 1.0 - stepTrans;
      scattered += transmittance * stepLum * integ;
      transmittance *= stepTrans;
    }
  }

  // Softly blend distant horizon clouds into atmospheric haze
  let aerialFade = exp(-tStart * 0.000028);
  let alpha = (1.0 - transmittance) * aerialFade * smoothstep(0.014, 0.11, rd.y);
  let finalTrans = 1.0 - alpha;
  let finalScatter = mix(skyBase * alpha, scattered * aerialFade, smoothstep(0.014, 0.09, rd.y));
  return vec4<f32>(finalScatter, finalTrans);
}

@fragment
fn fs_sky_dome(in: VsOut) -> @location(0) vec4<f32> {
  let clip = vec4<f32>(in.ndc, 1.0, 1.0);
  let worldH = frame.invViewProj * clip;
  let worldPos = worldH.xyz / worldH.w;
  let rd = normalize(worldPos - frame.cameraPosTime.xyz);

  let sunDir = normalize(frame.sunDirElev.xyz);
  let moonDir = normalize(frame.moonDirInt.xyz);
  let night = frame.moonColorNight.w;
  let timeSec = frame.cameraPosTime.w;

  // 1. Physically scattered Hillaire atmosphere
  var sky = textureSampleLevel(skyViewLut, linearSampler, dirToSkyViewUv(rd), 0.0).rgb;

  // 2. Night stars, Milky Way & procedural cratered moon
  sky += evalNightSky(rd, moonDir, sunDir, night, timeSec);

  // 3. Blazing HDR Sun Disc + limb darkening + crisp Mie aureole
  let sunCos = dot(rd, sunDir);
  let sunVis = smoothstep(-0.025, 0.025, sunDir.y) * smoothstep(-0.01, 0.015, rd.y);
  let sunTrans = sampleTransmittance(0.15, max(0.0, sunDir.y));
  let sunAng = acos(clamp(sunCos, -1.0, 1.0));
  let sunRadius = 0.0115; // Slightly enlarged artistic disc (~0.66 deg) for photographic punch
  let limb = sqrt(max(0.0, 1.0 - min(1.0, (sunAng / sunRadius) * (sunAng / sunRadius))));
  let sunDisc = smoothstep(sunRadius * 1.15, sunRadius * 0.85, sunAng) * (0.7 + 0.3 * limb);
  // True HDR radiance (> 40 at noon, ~25-40 warm blaze at sunset)
  let sunRadiance = sunTrans * vec3<f32>(1.0, 0.96, 0.90) * (68.0 * sunDisc + pow(max(sunCos, 0.0), 420.0) * 6.5) * sunVis;
  sky += sunRadiance;

  // 4. Volumetric Tropical Cumulus Clouds
  let clouds = raymarchClouds(rd, sky, sunDir, moonDir, in.pos.xy);
  let finalSky = sky * clouds.a + clouds.rgb;

  return vec4<f32>(max(finalSky, vec3<f32>(0.0)), 1.0);
}
