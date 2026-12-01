struct FrameUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  view: mat4x4<f32>,
  proj: mat4x4<f32>,
  reflViewProj: mat4x4<f32>,
  shadowViewProj0: mat4x4<f32>,
  shadowViewProj1: mat4x4<f32>,

  cameraPosTime: vec4<f32>,      // xyz = cameraPos, w = elapsedSeconds
  sunDirElev: vec4<f32>,         // xyz = sunDir, w = sunElevation
  sunColorInt: vec4<f32>,        // rgb = sunColor, w = sunIntensity
  moonDirInt: vec4<f32>,         // xyz = moonDir, w = moonIntensity
  moonColorNight: vec4<f32>,     // rgb = moonColor, w = nightFactor
  resolution: vec4<f32>,         // xy = width/height, zw = invWidth/invHeight
  exposureParams: vec4<f32>,     // x = exposure, y = goldenFactor, z = starAngle, w = hours
  clipHdrSplit: vec4<f32>,       // x = near, y = far, z = hdrActive, w = shadowSplitDist
  windParams: vec4<f32>,         // xy = windDir, z = windStrength, w = waveTime
  terrainBounds: vec4<f32>,      // x = minX, y = minZ, z = invSize, w = shadowBias
};
