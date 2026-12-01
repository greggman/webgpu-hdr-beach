# Implementation Plan: HDR Procedural Tropical Beach in WebGPU

This document outlines the architecture, rendering techniques, tooling, multi-agent visual quality workflow, and verification plan to implement [DESIGN.md](./DESIGN.md): a 100% procedurally generated, AAA-quality High Dynamic Range (HDR) tropical beach coastline in direct WebGPU with a 3-minute 24-hour day/night cycle.

---

## 1. Visual Direction & Scene Composition

Inspired by iconic tropical island coastlines (Bora Bora, Kauai Na Pali Coast, and Anse Source d'Argent in the Seychelles), the scene is composed as a curved white-sand cove with strong foreground-to-background depth layering:

- **Foreground (Beach & Botanical Framing)**:
  - Gently curved white coral sand beach (`0 m`–`3.5 m` elevation) transitioning smoothly into a glossy, dynamically wet swash zone near the waterline.
  - Leaning coconut palm trees along both edges of the frame creating natural canopy framing and dappled leaf shadows across the sand.
  - Weathered volcanic/granite coastal boulders half-buried in sand and shallow water, anchored by lush clusters of tropical flowers (**hibiscus**, **plumeria / frangipani** with fallen petals on the sand, and **bird-of-paradise**), tropical ferns, broadleaf foliage, and trailing coastal beach grass.
- **Midground (Lagoon, Breaking Shore Waves & Headlands)**:
  - Crystal-clear shallow turquoise lagoon revealing submerged coral sand and dancing underwater caustics, deepening organically via Beer-Lambert absorption into rich emerald and offshore cobalt blue.
  - Spectral ocean waves shoaling into rolling shore-break swells with lacy cellular foam colliding against coastal rocks and sweeping up the beach in an animated swash tongue.
  - Crisp reflections of the sky, clouds, volcanic mountains, palm silhouettes, and intense HDR sun/moon glitter across the ocean surface.
- **Background (Volcanic Mountains & Expansive Sky)**:
  - Towering eroded volcanic peaks (`250 m`–`550 m`) across the bay with fluted knife-edge ridges, exposed dark basalt cliffs on steep faces, dense multi-tone emerald tropical jungle on gentler slopes, and physically scattered blue-gold aerial perspective haze.
  - Expansive, physically simulated tropical sky with layered volumetric cumulus clouds catching silver linings and sunset under-lighting.
- **24-Hour Cycle (`180 s` real-time = `24 h` simulated)**:
  - **Sunrise (~05:45–07:00)**: Warm rose-gold alpenglow illuminating mountain faces and cloud undersides, calm misty turquoise sea, low blazing HDR sun peeking near the horizon.
  - **Morning / Noon (~10:00–14:30)**: High tropical sun (`~75°–85°` elevation), luminous coral sand with subtle silica micro-sparkles, translucent backlit emerald palm fronds, vivid crystal-clear turquoise shallows, crisp dappled shadows.
  - **Golden Hour / Sunset (~17:15–18:45)**: Intense HDR sun descending beside the volcanic headland into the ocean, blinding golden specular shimmer path across the waves, fiery orange/magenta cloud rims, rich silhouettes and backlit fronds.
  - **Twilight & Night (~19:30–05:00)**: Deep ozone-tinted cobalt twilight fading into a crisp procedural starfield (blackbody star colors + subtle scintillation), diagonal Milky Way band, and a high-detail procedural moon with an HDR halo casting cool silvery moonlight and a shimmering reflection path across the dark surf.

---

## 2. Constraints, Tooling & Repository Layout

### Core Constraints
- **Zero runtime libraries**: Direct WebGPU API, pure TypeScript, and handwritten WGSL shaders only (custom minimal vector/matrix/quaternion/PRNG/noise math in `src/math/`).
- **Toolchain (devDependencies only)**:
  - `typescript`: latest compatible TypeScript `>=5.x` matching `gts` v7.
  - `gts`: latest `v7.x` (ESLint flat config + Google TypeScript Style + Prettier).
  - `esbuild`: fast TypeScript + `.wgsl` text bundling into static `dist/`.
  - `@webgpu/types`: strict WebGPU TypeScript typings.
  - `puppeteer`: headless browser testing on macOS with **zero launch arguments** (`puppeteer.launch()`).
  - Node built-in `node:test` + `node:assert` for test execution (no extra test framework dependencies).
- **Deployment**: GitHub Actions workflow publishing the built static `dist/` bundle to GitHub Pages (`gh-pages`).

### Proposed Directory Structure
```text
webgpu-hdr-sky/
├── DESIGN.md
├── PLAN.md
├── package.json
├── tsconfig.json
├── eslint.config.js                 # GTS v7 flat config
├── scripts/
│   ├── build.mjs                    # esbuild bundler (+ .wgsl text loader + static assets)
│   └── serve.mjs                    # Localhost-only (127.0.0.1) static dev/test server
├── public/
│   ├── index.html                   # Minimal shell with strict CSP meta & canvas
│   └── styles.css                   # Full-viewport canvas + subtle collapsible HUD
├── src/
│   ├── main.ts                      # Entry point, URL param parser, lifecycle, test hook
│   ├── core/
│   │   ├── gpu_context.ts           # Adapter/device init, uncapturederror, device.lost, HDR/SDR monitor
│   │   ├── resource_utils.ts        # Enforced-label wrappers for WebGPU resources & passes
│   │   ├── mapped_buffer_ring.ts    # Pre-mapped MAP_WRITE staging ring buffer with async remap
│   │   ├── pipeline_cache.ts        # Async upfront pipeline compilation manager
│   │   └── hdr_capture.ts           # Offscreen rgba16float readback, f16 decode, HDR telemetry
│   ├── math/
│   │   ├── vec_mat.ts               # Vec2/Vec3/Vec4, Mat4, Frustum, Quat (zero-alloc typed views)
│   │   ├── prng.ts                  # Deterministic Mulberry32 / PCG32 seeded PRNG
│   │   └── camera.ts                # Cinematic 24h camera choreography, presets, & orbit controls
│   ├── scene/
│   │   ├── time_of_day.ts           # 180s 24h ephemeris: sun/moon vectors, colors, EV100 exposure
│   │   └── scene_uniforms.ts        # Packed WGSL-aligned global frame & light uniform layout
│   ├── procedural/
│   │   ├── textures_gpu.ts          # Startup compute passes baking all procedural 2D & 3D textures
│   │   ├── terrain_mesh.ts          # Adaptive radial/LOD beach + seabed + mountain grid generator
│   │   ├── palm_generator.ts        # Botanical coconut palm trunks, crowns, coconuts & 3D arched fronds
│   │   ├── flower_generator.ts      # Hibiscus, plumeria, bird-of-paradise & coastal foliage meshes
│   │   └── rock_generator.ts        # Displaced, stratified coastal boulder archetypes
│   ├── passes/
│   │   ├── atmosphere_pass.ts       # Hillaire Transmittance, Multi-Scatter, Sky-View, Aerial LUTs, IBL
│   │   ├── ocean_sim_pass.ts        # Dual-cascade 256x256 GPU Stockham FFT + shore wetness compute
│   │   ├── shadow_pass.ts           # 2-cascade Directional CSM (2048x2048x2 depth32float)
│   │   ├── reflection_pass.ts       # Half-res planar reflection render pass for ocean
│   │   ├── opaque_pass.ts           # 4x MSAA sky, terrain/sand/mountains, rocks, palms, flowers
│   │   ├── water_pass.ts            # Depth resolve + refractive/reflective FFT ocean & foam pass
│   │   ├── cloud_pass.ts            # Half-res volumetric cumulus raymarch + bilateral composite
│   │   ├── bloom_pass.ts            # 6-level Karis-weighted Jimenez downsample + tent upsample
│   │   └── present_pass.ts          # Dual HDR (extended sRGB) & SDR (AgX + dither) present pass
│   ├── shaders/
│   │   ├── common/                  # Uniform structs, noise, PBR/BRDF, color space, atmosphere math
│   │   ├── bake/                    # Compute shaders for heightfield, textures, 3D cloud noise
│   │   ├── atmosphere/              # Hillaire LUTs, sky dome, night stars/moon, IBL prefilter
│   │   ├── ocean/                   # JONSWAP spectrum, Stockham FFT, wave/swash/foam/caustics
│   │   ├── terrain/                 # Beach coral sand, wetness, triplanar rock, jungle canopy
│   │   ├── vegetation/              # Palm bark, backlit SSS fronds, tropical flowers, wind sway
│   │   └── post/                    # Depth resolve, clouds, crepuscular rays, bloom, HDR/SDR present
│   └── ui/
│       └── hud.ts                   # Safe DOM-only (no innerHTML) collapsible HUD & HDR badge
├── test/
│   ├── run_tests.mjs                # Puppeteer test suite (visual capture, HDR readback, error audit)
│   └── judge_capture.mjs            # Automated multi-time/multi-angle capture + HDR heatmap export
└── .github/
    └── workflows/
        └── deploy.yml               # Lint, build, and publish dist/ to gh-pages
```

---

## 3. WebGPU Best-Practices Architecture

Every requirement in [DESIGN.md](./DESIGN.md) is encoded as an architectural invariant:

1. **Early Asynchronous Pipeline Compilation**:
   - During startup, create all shader modules, bind group layouts, and pipeline layouts first.
   - Immediately launch all `device.createComputePipelineAsync(...)` and `device.createRenderPipelineAsync(...)` promises in parallel via `PipelineCache` (including **both** `presentHdrPipeline` and `presentSdrPipeline`).
   - While the browser/driver compiles pipelines on background threads, perform CPU procedural mesh generation (terrain grid, palms, flowers, rocks) and allocate GPU buffers/textures.
   - `await Promise.all(...)` once right before executing startup GPU bake compute passes and starting `requestAnimationFrame`.
2. **Zero GPU Resource Creation in the Render Loop**:
   - All `GPUBuffer`, `GPUTexture`, `GPUTextureView`, `GPUSampler`, `GPUBindGroup`, `GPUShaderModule`, and pipeline objects are created strictly during initialization (or inside an explicit `onResize(width, height)` handler that only runs when canvas pixel dimensions actually change and destroys superseded size-dependent textures cleanly).
   - Switching between HDR and SDR display modes only calls `context.configure(...)` and selects the already-compiled `presentHdrPipeline` or `presentSdrPipeline` — zero resource allocation.
3. **Pre-Mapped Upload Buffer Ring (`MappedBufferRing`)**:
   - Maintain a 3-slot pool of `GPUBuffer`s (`GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC`, created with `mappedAtCreation: true`) for structured CPU-to-GPU bulk updates (dynamic per-frame uniform blocks, light/cascade matrices, camera & instance parameter updates).
   - Per frame: acquire an already-mapped staging slot, write `Float32Array` directly into `buffer.getMappedRange()`, call `buffer.unmap()`, encode `encoder.copyBufferToBuffer(...)` to the GPU-resident `UNIFORM`/`STORAGE` buffers, submit via `device.queue.submit([commandBuffer])`, and immediately trigger `buffer.mapAsync(GPUMapMode.WRITE).then(...)` to return the slot asynchronously to the ready queue without blocking the CPU.
   - Gracefully handle the rare case where all 3 slots are temporarily in flight (wait/skip or grow only during init; never block with sync stalls).
4. **Universal Resource Labeling**:
   - Provide thin zero-overhead helper wrappers in `src/core/resource_utils.ts` (and enforce in code review/tests) requiring a descriptive `label: string` on **every** WebGPU object: `GPUDevice`, buffers, textures, texture views, samplers, shader modules, bind group layouts, pipeline layouts, bind groups, compute/render pipelines, command encoders, and compute/render passes.
5. **Uncaptured Error Surfacing & Device Loss**:
   - Immediately register `device.addEventListener('uncapturederror', (e) => ...)` on device acquisition.
   - Push errors into an in-memory diagnostic array exposed to Puppeteer tests (failing tests immediately if count > 0), log structured diagnostics to `console.error`, and render a non-intrusive error banner via `textContent`.
   - Attach `device.lost.then(...)` to surface clean status and avoid silent black screens.
6. **GPU-First Computation**:
   - Startup compute shaders generate the island heightfield + erosion maps, all procedural PBR surface textures, 3D cloud volumes, and blue-noise textures on the GPU.
   - Per-frame compute shaders run the atmospheric scattering LUTs, sky IBL cubemap + specular mip chain, dual-cascade 256×256 ocean FFT simulation, wetness map decay, auto-exposure metering, and multi-pass bloom entirely on the GPU.

---

## 4. Always-HDR Pipeline, Dynamic Display Monitoring & Offline HDR Testing

### Color Pipeline & Display Output
To achieve true HDR on capable displays (e.g., Apple Liquid Retina XDR / HDR10 monitors), seamless SDR fallback, and automated HDR verification even on headless SDR machines:

```mermaid
flowchart LR
    Scene["Scene, Ocean, Clouds — 4x MSAA rgba16float Linear HDR"] --> Resolve["Resolve + Bloom — postBloomHdrTex rgba16float COPY_SRC"]
    Resolve -->|"Test Readback f16 to f32"| HDRTest["Offline HDR Verification — Stats & False-Color Heatmap"]
    Resolve -->|"HDR Display Active"| PresentHDR["presentHdrPipeline — HDR-AgX + Extended sRGB, rgba16float extended"]
    Resolve -->|"SDR Fallback"| PresentSDR["presentSdrPipeline — AgX Filmic + Dither, preferredFormat standard"]
```

- **Internal Working Space**: Linear Rec. 709 / sRGB radiance in `rgba16float` (`1.0` = reference SDR diffuse white; sun disc reaches `30.0–100.0+`, ocean sun glints `3.0–25.0`, HDR bloom tails `1.0–4.0`).
- **HDR Display Path**:
  - Configure canvas with `{ device, format: 'rgba16float', colorSpace: 'srgb', toneMapping: { mode: 'extended' }, alphaMode: 'opaque' }`.
  - Verify actual activation via `context.getConfiguration()?.toneMapping?.mode === 'extended'`. If unsupported or if `configure()` throws, gracefully fall back to SDR.
  - Apply exposure, an **HDR-preserving AgX curve** (preserves natural contrast & hue desaturation near highlights while allowing linear luminance headroom up to ~`6.0–8.0×` reference white so the sun, clouds, and ocean sparkle genuinely shine brighter than SDR white), and the **extended sRGB OETF** (`sign(x) * srgbEncode(abs(x))`) required by `colorSpace: 'srgb'` with `rgba16float`.
- **SDR Fallback Path**:
  - Configure canvas with `{ device, format: navigator.gpu.getPreferredCanvasFormat(), colorSpace: 'srgb', toneMapping: { mode: 'standard' }, alphaMode: 'opaque' }`.
  - Apply exposure, **AgX Filmic tonemapping** (clean hue preservation on intense tropical sunsets, sun halos, and saturated hibiscus petals without harsh clipping), sRGB encoding, and subtle blue-noise dithering to eliminate 8-bit sky banding.
- **Dynamic HDR Availability Monitoring**:
  - Create `const hdrMql = window.matchMedia('(dynamic-range: high)')` and subscribe to `hdrMql.addEventListener('change', onDisplayRangeChange)`.
  - Also re-evaluate `hdrMql.matches` on `visibilitychange`, `resize`, and `devicePixelRatio` media-query changes (catching macOS window drags between external SDR displays and built-in HDR displays reliably across browser builds).
  - Support URL override `?hdr=auto|hdr|sdr` for debugging and automated testing.
- **Pre-Tonemap HDR Capture (Bypassing `toDataURL`/`toBlob` SDR Limits)**:
  - Keep `GPUTextureUsage.COPY_SRC` on `postBloomHdrTex` (`rgba16float`) and allocate a reusable `MAP_READ | COPY_DST` readback buffer only when a test capture is requested (or lazily once outside the normal loop).
  - Expose `window.__beachApp.captureHdrFrame()` to copy raw `rgba16float` pixels to CPU, decode IEEE-754 half-floats to `Float32Array`, compute luminance quantiles (`min`, `p50`, `p95`, `p99`, `max`, fraction of pixels `> 1.0`, `> 2.0`, `> 5.0`), and optionally emit a false-color HDR headroom visualization PNG (mapping `[0..1]` grayscale, `1–2` cyan, `2–4` yellow, `4–10` orange, `>10` magenta) so Art Director & Judge agents can verify real HDR energy distribution on any machine.

---

## 5. Detailed Procedural World & GPU Render Graph

### Per-Frame GPU Render Graph

```mermaid
flowchart TD
    T0["Frame Start: Update 24h Clock & MappedBufferRing"] --> P1["Compute: Atmosphere Sky-View LUT & Aerial 3D LUT"]
    T0 --> P2["Compute: Dual-Cascade 256x256 Ocean FFT + Swash Wetness"]
    P1 --> P3["Compute: Dynamic Sky IBL Cubemap & Specular Mips"]
    P2 --> P4["Render: 2-Cascade Directional Shadow Map 2048x2048x2"]
    P1 --> P5["Render: Half-Res Planar Reflection for Ocean"]
    P3 --> P6["Render: Opaque Scene 4x MSAA rgba16float — Sky, Terrain, Rocks, Palms, Flowers"]
    P4 --> P6
    P6 --> P7["Compute/Render: Depth Resolve depth32float to r32float"]
    P5 --> P8["Render: Ocean Surface 4x MSAA — FFT Waves, Refraction, Caustics, Reflections, Foam"]
    P7 --> P8
    P2 --> P8
    P8 --> P9["Compute/Render: Half-Res Volumetric Clouds + Bilateral Composite"]
    P7 --> P9
    P9 --> P10["Compute: Crepuscular Sun Shafts + 6-Level Karis/Jimenez HDR Bloom"]
    P10 --> P11["Render: Final Present Pass — HDR Extended or SDR AgX"]
```

### Subsystem Specifications

#### A. Startup Procedural GPU Texture Baking (`src/procedural/textures_gpu.ts`)
All textures are 100% procedurally generated on the GPU during initialization via compute shaders:
1. **Island Heightfield & Biome Map (`1024×1024`, `rgba32float`)**:
   - Analytic crescent bay bathymetry + shoreline curve (`z = curve(x)`), gentle coral sand beach berm, sloping dunes, coastal headlands, and towering ridged-multifractal volcanic peaks with domain-warped eroded gullies (`R = height`, `G = slope`, `B = erosion/cavity`, `A = biome/sand-rock-jungle weight`).
2. **White Coral Sand PBR Maps (`512×512`)**: Fine coral grain albedo variation, wind-blown ripple normal map, roughness map, and high-frequency crystal sparkle orientation map.
3. **Volcanic Basalt & Coastal Granite Maps (`512×512`)**: Stratified crack patterns, weathered rock albedo/normal/roughness/AO sampled via **triplanar projection** on mountains and coastal boulders to eliminate UV stretching.
4. **Palm Bark PBR Maps (`512×512`)**: Horizontal coconut-palm ring scars, fibrous vertical striations, subtle lichen/weathering, normal & roughness maps.
5. **High-Resolution Palm Frond Atlas (`1024×512`)**: Crisp procedural individual paired leaflets along a curved central rachis with V-fold cross-section normals, central leaflet veins, natural wind-split/frayed tips, color gradient from sunlit lime-emerald tips to deeper olive base, alpha mask (for `alphaToCoverage`), and subsurface thickness map.
6. **Tropical Botanical Textures (`512×512`)**: Ruffled hibiscus petal veins/gradient, waxy plumeria petal gradients, bird-of-paradise spathe/petal textures, glossy serrated hibiscus leaf and tropical fern frond masks/normals.
7. **Lacy Ocean Foam Map (`512×512`)**: Multi-scale Voronoi/Worley cellular bubble web texture + dissipation mask.
8. **3D Cloud Volumes & Weather Map**: `128×128×128` `rgba8unorm` Perlin-Worley base shape volume, `32×32×32` `rgba8unorm` Worley high-frequency erosion volume, `512×512` 2D tropical trade-wind cumulus weather coverage/type map.
9. **Blue Noise (`128×128`)**: Procedural Void-and-Cluster / golden-ratio blue-noise texture for cloud raymarch jittering, shadow PCF rotation, and SDR output dithering.

#### B. Physically-Based Sky, Clouds & Night Sky (`src/passes/atmosphere_pass.ts`, `src/passes/cloud_pass.ts`)
- **Hillaire (2020) Production Sky Model**:
  - `Transmittance LUT (256×64)` + `Multi-Scattering LUT (32×32)` computed at startup with Rayleigh, tropical marine Mie aerosol, and Ozone absorption coefficients.
  - `Sky-View LUT (256×128)` and `Aerial Perspective 3D LUT (32×32×32)` updated dynamically per frame for physically accurate sunrise/noon/sunset/twilight colors and distant mountain depth haze.
  - **HDR Sun Disc**: Physical angular radius with soft atmospheric limb darkening and intense linear radiance (`35–100+`), smoothly fading via transmittance at the horizon.
  - **Night Sky**: Seamless transition below `-4°` sun elevation into a procedural 3D-cell starfield (magnitude distribution + Planck blackbody tint + subtle twinkle), layered fBM Milky Way band + dust lanes, and a textured procedural Moon (lunar maria albedo + phase terminator + soft HDR glow ~`2.0` + Mie aureole) driving nighttime directional lighting and shadows.
  - **Dynamic Sky IBL Cubemap (`64×64×6` + prefiltered specular mips)**: Updated every frame (or interleaved faces) from the live sky + clouds so wet sand, ocean, rocks, and leaves always reflect true time-of-day sky colors.
- **Volumetric Tropical Cumulus Clouds**:
  - Half-resolution raymarch through a curved spherical cloud layer (`1.2 km`–`3.8 km` altitude) with blue-noise ray-offset jitter, dual-lobe Henyey-Greenstein phase function (bright silver linings toward sun), multi-scattering beer-powder lighting approximation, and warm bottom bounce from the turquoise sea/sunset sky.
  - Depth-tested against mountains and composited with bilateral depth-aware upsampling.

#### C. GPU Spectral Ocean, Shoreline Swash & Water Optics (`src/passes/ocean_sim_pass.ts`, `src/passes/water_pass.ts`)
- **Dual-Cascade GPU Stockham FFT**:
  - Cascade 0 (`256×256`, `64 m` patch): Rolling tropical ocean swells driven by JONSWAP spectrum + directional spreading.
  - Cascade 1 (`256×256`, `9 m` patch): Crisp wind chop and capillary micro-facets for glittering HDR sun reflections.
  - Outputs 3D displacement (`xyz`), analytic gradient normals, and surface Jacobian determinant (crest folding for whitecaps).
- **Bathymetry-Aware Shoaling & Animated Shore Swash**:
  - Sample island terrain depth beneath each water vertex; dampen open-ocean swells in ultra-shallow water while blending in rolling shore-aligned breaking wave trains and an animated thin foamy **swash tongue** surging up and receding down the sand beach.
- **Water Shading & Reflections**:
  - **Underwater Refraction & Caustics**: Perturb screen-space UV by wave normal to sample resolved `opaqueColorTex` and `resolvedDepthTex`; apply depth-based Beer-Lambert exponential absorption (`exp(-depth * vec3(0.42, 0.11, 0.06))`) so shallows glow luminous aqua-turquoise over white sand and deep water transitions to sapphire-cobalt; project dual-layer animated procedural caustics onto submerged sand and boulders.
  - **Wave Subsurface Scattering**: Sunlit emerald-turquoise forward scattering through thin wave crests when backlit by the sun.
  - **Reflections**: Blend half-res **Planar Reflection** texture (mountains, headlands, boulders, leaning palms) with Sky-View LUT + clouds using Schlick Fresnel (`F0 = 0.02`), layered with GGX sun/moon specular micro-glints reaching HDR values (`5.0–30.0+`).
  - **Foam**: Multi-layered lacy Voronoi foam driven by water depth (shoreline & boulder collision foam), wave-crest Jacobian folding (whitecaps), and trailing swash bubbles.

#### D. Terrain, White/Wet Coral Sand, Mountains & Boulders (`src/procedural/terrain_mesh.ts`, `src/procedural/rock_generator.ts`)
- **Adaptive Radial/LOD Terrain Mesh**: High vertex density (~`15 cm` spacing) along the foreground beach and shoreline transitioning smoothly out to `4 km` distant volcanic peaks and seabed.
- **Coral Sand & Dynamic Wetness Band**:
  - Dry sand: high-albedo warm coral white (`~0.80` linear) with subtle wind ripples, soft micro-grain bump, Oren-Nayar diffuse softness, and view-dependent high-frequency crystal sparkle glints.
  - Dynamic wetness zone: GPU compute / analytical wave-envelope wetness height tracks the highest recent wave wash with realistic slow drainage decay. Wet sand exhibits physically darkened albedo (`~0.42`), mirror-low roughness (`0.05–0.12`), strong grazing Fresnel reflection of the sky/palms/sunset, and a damp capillary transition band.
- **Volcanic Mountains & Jungle Canopy**:
  - Slope- and altitude-blended triplanar volcanic basalt rock on steep cliffs/ridges (`> 38°`), eroded crevices with ambient occlusion, and rich multi-tone tropical rainforest canopy shading (procedural clustered foliage micro-bump, subtle tree-crown height noise, color variation) on milder slopes, smoothly veiled in Hillaire aerial perspective haze.
- **Coastal Boulders**: 5 distinct procedural 3D displaced/stratified boulder meshes (fluted granite/basalt) instanced organically along the cove edges and partially submerged in the shallows, shaded with a dark wet tidal waterline band and subtle moss/lichen above high tide.

#### E. Procedural Palm Trees, Tropical Flowers & Coastal Vegetation (`src/procedural/palm_generator.ts`, `src/procedural/flower_generator.ts`)
- **Coconut Palm Trees (35–60 instanced trees across 4 distinct procedural archetypes)**:
  - **Trunks**: Sweeping cubic-Bezier curved trunks leaning organically (`15°–40°`) toward the ocean, flared fibrous root base embedded cleanly in sand/foliage, geometric ring-scar modulation, and baked fibrous bark PBR maps.
  - **Crowns & Coconuts**: Fibrous woven crown shaft + clustered procedural coconuts (green/amber shaded ellipsoids) tucked directly below the frond origins.
  - **Arched 3D Fronds (20–26 per tree)**: Curved 3D multi-segment geometry with a natural V-fold cross-section along the rachis, shaded with the GPU-baked `1024×512` leaflet atlas, `alphaToCoverageEnabled: true` (crisp 4× MSAA leaflet edges), warm yellow-green **backlit subsurface translucency**, and hierarchical vertex wind animation (slow trunk sway + frond bob + leaflet tip flutter).
- **Tropical Flowers & Ground Cover**:
  - **Hibiscus Shrubs**: Instanced lush glossy-leafed bushes framing foreground boulders and palm bases, dotted with procedural 3D 5-petal ruffled hibiscus blossoms (coral-red, hot-pink, and sunny-yellow varieties) complete with protruding golden stamen columns and petal subsurface glow.
  - **Plumeria (Frangipani) Clusters**: Waxy 5-petal spiraled white-and-gold blossoms clustered on low coastal branches plus scattered fallen plumeria blooms resting on the dry coral sand.
  - **Bird-of-Paradise & Broadleaf Tropical Accents**: Sculptural orange-and-blue spiky blooms rising from broad paddle leaves, paired with coastal ferns, sea-grape shrubs, and sparse wind-swept beach grass / morning glory vines to transition naturally from lush dune vegetation into open white sand.

#### F. Shadows, Post-Processing & Camera/UI
- **2-Cascade Directional Shadow Map (`2048×2048×2`, `depth32float`)**:
  - Cascade 0 (`0–45 m`): Crisp dappled palm frond shadows and boulder/flower shadows on the white sand.
  - Cascade 1 (`45–600 m`): Mountain ridge & headland shadows across the cove.
  - Rotated Poisson-disk PCF soft filtering with normal-offset bias to eliminate shadow acne and peter-panning.
- **HDR Bloom (`src/passes/bloom_pass.ts`)**:
  - 6-level `rgba16float` mip chain using Jimenez (2014) 13-tap downsample (with Karis luminance weighting on level 0 to eliminate specular firefly flicker) and 9-tap tent upsample, energy-conservingly composited into `postBloomHdrTex`.
  - Subtle radial screen-space crepuscular sun shafts during low-sun sunrise/sunset hours.
- **Camera Choreography & Minimal Safe UI**:
  - Default mode: graceful, slow cinematic breathing/drift along the curved beach cove tailored so sunrise, noon, sunset, and night are all magnificently composed (plus mouse/touch drag orbit & preset views `?cam=hero|sunrise|noon|sunset|night|flowers|overview`).
  - Minimal unobtrusive collapsible HUD (hidden/compact pill by default so the full-bleed tropical vista shines) showing simulated clock (`HH:MM`), play/pause, time scrubber, camera presets, and live `HDR` / `SDR` display status badge. Built strictly with safe DOM APIs (`createElement`, `textContent` — zero `innerHTML`).

---

## 6. Phased Implementation Roadmap

| Phase | Milestone | Key Deliverables & Exit Criteria |
|---|---|---|
| **Phase 0** | **Scaffolding, Tooling & CI/CD** | Initialize `package.json`, `tsconfig.json`, `gts` v7 (`eslint.config.js`), `esbuild` build script (with `.wgsl` loader), `127.0.0.1` local dev/test server, `public/index.html` + strict CSP, `.github/workflows/deploy.yml` for `gh-pages`. Verify `npm run lint`, `npm run build`, and zero-arg Puppeteer launch on macOS. |
| **Phase 1** | **WebGPU Core, Best Practices & HDR/SDR Pipeline** | Implement `gpu_context.ts` (`uncapturederror`, `device.lost`, live `(dynamic-range: high)` monitor switching), `resource_utils.ts` (mandatory labels), `mapped_buffer_ring.ts`, `pipeline_cache.ts` (async upfront compile), `hdr_capture.ts` (`rgba16float` readback + f16 decode), dual `presentHdrPipeline` / `presentSdrPipeline` (AgX + extended sRGB), 180s 24h clock, and `window.__beachApp` hook. Verify synthetic HDR > 1.0 readback and live HDR↔SDR toggle in Puppeteer with zero errors. |
| **Phase 2** | **Physically-Based Sky, 24h Cycle, Clouds & Dynamic IBL** | Implement Hillaire Transmittance/Multi-Scatter/Sky-View/Aerial LUTs, HDR sun disc, procedural starfield/Milky Way/moon, dynamic sky IBL cubemap + prefiltered mips, and half-res volumetric cumulus clouds. Capture and validate Sunrise, Noon, Sunset, and Night skies + HDR sun peak > 20.0. |
| **Phase 3** | **Procedural Island Terrain, White/Wet Sand, Mountains & Boulders** | Implement GPU heightfield + erosion compute bake, GPU procedural sand/rock/jungle texture bake, adaptive terrain mesh, coral sand with micro-sparkle & wet swash band, triplanar volcanic mountains + jungle slopes + aerial haze, procedural coastal boulders, and 2-cascade CSM shadows. |
| **Phase 4** | **GPU Spectral FFT Ocean, Reflections, Caustics & Foam** | Implement dual-cascade 256×256 GPU Stockham FFT ocean compute, shore wave shoaling + animated swash tongue, planar reflection pass, MSAA depth resolve, Beer-Lambert turquoise absorption, seabed caustics, wave-crest SSS, GGX HDR sun glints, and lacy Voronoi shore/rock/whitecap foam. |
| **Phase 5** | **Procedural Palm Trees, Tropical Flowers & Coastal Vegetation** | Implement GPU palm bark/frond/flower texture bakes, curved coconut palm generator (trunks, crowns, coconuts, 3D V-folded arched fronds, `alphaToCoverage`, backlit SSS, wind sway), hibiscus/plumeria/bird-of-paradise flower meshes, and coastal ferns/shrubs/beach grass anchoring rocks and trunks cleanly to sand. |
| **Phase 6** | **HDR Bloom, Crepuscular Rays, Auto-Exposure & HUD** | Implement 6-level Karis/Jimenez HDR bloom, subtle sunrise/sunset crepuscular rays, smooth 24h EV100 exposure curve, cinematic camera choreography + orbit controls, and minimal collapsible HUD with live HDR/SDR indicator. |
| **Phase 7** | **Multi-Agent Art Direction & AAA Judge Loop (≥ 9/10)** | Run iterative 3-agent loop (Graphics Engineer ↔ Art Director ↔ Independent AAA Visual Judge) over multi-time-of-day + close-up + HDR heatmap captures until Judge scores **≥ 9.0/10** with no category below `8.5/10`. |
| **Phase 8** | **Performance Audit, Security Verification & Release** | Confirm 60fps performance, audit 100% WebGPU best practices, run full Puppeteer test suite, verify `npm run lint` (GTS) and production `npm run build`, validate `.github/workflows/deploy.yml` for `gh-pages`. |

---

## 7. Multi-Agent Iterative Art Direction & AAA Visual Judge Protocol

To fulfill the multi-agent quality bar in [DESIGN.md](./DESIGN.md), Phase 7 runs a structured, automated visual feedback loop using three distinct agent roles (via separate subagents/conversations so the Judge stays completely independent and unanchored to implementation effort):

```mermaid
flowchart LR
    Capture["Automated Puppeteer Suite — 6 Times of Day, Close-ups, HDR Heatmap & JSON"] --> Judge["Agent 3: AAA Visual Quality Judge — Strict 10-Point Rubric"]
    Judge -->|"Score >= 9.0/10, all categories >= 8.5"| Done["Ship Candidate Approved"]
    Judge -->|"Score < 9.0/10 — Critique & Weakest Categories"| ArtDir["Agent 2: Art Director — Prioritized Visual Brief"]
    ArtDir --> Eng["Agent 1: Graphics Engineer — Shader, Geometry & Lighting Upgrades"]
    Eng -->|"Lint + Build + Zero GPU Errors"| Capture
```

### Agent Roles
1. **Agent 1 — Graphics Engineer (Code Writer)**:
   - Owns TypeScript/WGSL implementation, procedural geometry/texture generators, WebGPU best-practices compliance, build/lint health, and execution of Art Director improvement tickets.
2. **Agent 2 — Art Director**:
   - Inspects the full visual capture bundle (Sunrise `06:10`, Morning `09:30`, Noon `12:30`, Golden Hour `17:30`, Sunset `18:10`, Night `23:00`, plus Shoreline/Flower Close-up and HDR Headroom Heatmap) alongside real tropical photography reference criteria.
   - Translates visual gaps into specific, prioritized engineering briefs (e.g., *"Increase wet-sand Fresnel reflection intensity and narrow the capillary transition band; add denser curved lower palm fronds to break trunk silhouette; push volcanic mountain silhouette contrast with stronger aerial perspective blue separation; boost hibiscus petal SSS and add fallen plumeria blossoms along the left rock cluster"*).
3. **Agent 3 — Independent AAA Visual Quality Judge**:
   - Evaluates renders **cold** (fresh context, no knowledge of how hard a feature was to code) against modern AAA benchmarks (*Horizon Forbidden West*, *Microsoft Flight Simulator*, *Crysis Remastered*, *Assassin's Creed* tropical coasts).
   - Scores strictly on an 8-category, 10-point rubric:
     1. **Sky, Clouds & 24h Atmospheric Realism** (15%) — Hillaire scattering, volumetric cloud lighting, sunrise/sunset drama, night stars/moon.
     2. **Ocean, Waves, Turquoise Depth & Reflections** (18%) — Spectral wave realism, sky/mountain reflections, HDR sun glitter, Beer-Lambert shallows, caustics, lacy foam.
     3. **White Coral Sand & Wet Swash Realism** (12%) — Coral tone, grain/ripples, glossy wet mirror band near surf, natural swash transition.
     4. **Palm Trees & Canopy Craft** (15%) — Organic trunk curve/bark, coconuts, lush arched multi-leaflet fronds, backlit SSS, crisp silhouettes.
     5. **Tropical Flowers, Rocks & Foreground Grounding** (12%) — Recognizable vibrant hibiscus/plumeria/bird-of-paradise, stratified coastal boulders, seamless sand-to-vegetation integration.
     6. **Background Rocky Mountains & Aerial Perspective** (10%) — Dramatic eroded volcanic peaks, basalt cliff/jungle blend, atmospheric depth separation.
     7. **Composition, Lighting Cohesion & Shadows** (10%) — Balanced postcard framing, dappled palm shadows, believable 24h exposure transitions.
     8. **True HDR Dynamic Range & Bloom Quality** (8%) — Verified pre-tonemap `rgba16float` HDR luminance peaks (`sun > 20.0`, `glints > 3.0`), refined energy-conserving bloom without washout.
   - **Calibration Rule**: `6/10` = recognizable procedural demo with visible CG artifacts; `7.5/10` = attractive stylized/indie 3D scene; `8.5/10` = strong near-AAA render with minor telltale procedural flaws; `9.0+/10` = genuinely photorealistic / AAA-game screenshot quality across sunrise, noon, sunset, and night.
   - **Convergence Rule**: Continue iterating until **overall weighted score ≥ 9.0/10**, **every individual category ≥ 8.5/10**, and **every time of day (sunrise, noon, sunset, night)** passes with zero WebGPU errors.

---

## 8. Verification Plan

### 8.1 Automated Puppeteer & HDR Verification (`test/run_tests.mjs`)
- **Launch Configuration**: Launch Puppeteer on macOS with **no custom CLI arguments** (`puppeteer.launch()`), connecting strictly to our local static server on `http://127.0.0.1:<port>`.
- **Zero-Error Gate**: Fail immediately on any `pageerror`, `console.error`, failed network request, or WebGPU `uncapturederror`.
- **Pre-Tonemap HDR Telemetry Assertions** (works even on headless SDR machines):
  - At **Noon (`12:30`)** and **Sunset (`18:10`)**: read back `postBloomHdrTex` (`rgba16float`) and verify `maxLuminance > 10.0` (bright HDR sun), ocean specular/bright highlights `p99Luminance > 1.2`, and non-zero pixels exceeding `2.0` and `5.0`.
  - At **Night (`23:30`)**: verify median scene luminance stays dark (`< 0.15`) while moon/bright stars maintain crisp contrast (`maxLuminance > 1.0`).
- **Dynamic HDR ↔ SDR Fallback & Monitor Switching Test**:
  - Verify clean initialization in SDR fallback mode when `(dynamic-range: high)` is false.
  - Emulate / dispatch `(dynamic-range: high)` change events (and `?hdr=hdr` / `?hdr=sdr` modes) verifying `context.configure(...)` switches cleanly between `presentHdrPipeline` and `presentSdrPipeline` without creating any new pipelines/textures or raising WebGPU validation errors.
- **Visual Capture Suite**: Render deterministic PNG screenshots at `1280×720` (and `1920×1080` for Judge passes) for Sunrise, Morning, Noon, Golden Hour, Sunset, Night, Foreground Close-up, and HDR False-Color Headroom map.

### 8.2 WebGPU Best-Practices & Build/Lint Verification
- **Lint & Format**: `npm run lint` (`gts` v7 + TypeScript `tsc --noEmit`) passes with zero errors and zero warnings.
- **Zero Runtime Dependencies**: Verify `package.json` contains no `dependencies` section (only `devDependencies`) and bundled `dist/` is self-contained with zero external network fetches.
- **Resource Discipline Audit**:
  - Runtime instrumentation hook in test mode wraps `device.create*` methods after initialization and **fails the test** if any GPU buffer, texture, sampler, bind group, shader module, or pipeline is created during steady-state render frames.
  - Runtime/static check verifies every `create*` descriptor provides a non-empty `label`.
  - Verify `MappedBufferRing` successfully unmaps, copies, submits, and remaps across 120+ consecutive frames with zero buffer leaks or stalls.
- **GitHub Actions CI/CD**: Verify `.github/workflows/deploy.yml` runs `npm ci`, `npm run lint`, `npm run build`, and deploys `dist/` to GitHub Pages with least-privilege workflow permissions (`contents: read`, `pages: write`, `id-token: write`).

### 8.3 Security Verification Plan
Even though this is a purely static client-side WebGPU application with no backend, authentication, or database, the following web security controls are enforced and verified:

- **XSS & Safe DOM Construction**:
  - Verify zero usage of `innerHTML`, `outerHTML`, `document.write`, `insertAdjacentHTML`, `eval`, or `new Function` anywhere in `src/` (checked via grep/ESLint rules).
  - All HUD updates and WebGPU error banners strictly use `document.createElement()`, `setAttribute()`, `textContent`, and `replaceChildren()`.
  - Zero usage of native `alert()`, `confirm()`, or `prompt()`.
- **Strict Content Security Policy (CSP) & Zero Remote Code Loading**:
  - Configure strict CSP in `public/index.html` (`default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'none'`), with zero `'unsafe-inline'` or `'unsafe-eval'`.
  - Verify zero third-party CDNs or external network calls (all code, shaders, and procedural assets are self-hosted in `dist/`).
- **Input Validation (URL Query Parameters)**:
  - Strictly validate and sanitize all URL parameters (`time`, `paused`, `cam`, `hdr`) against explicit allow-lists and bounded finite numeric ranges before passing values to app state or GPU uniforms.
- **Local Dev & Test Static Server Security (`scripts/serve.mjs`)**:
  - Bind strictly to `127.0.0.1` (NEVER `0.0.0.0`).
  - Allow-list HTTP methods (`GET`, `HEAD` only; reject others with `405`).
  - Sanitize request paths using `path.resolve(rootDir, '.' + decodedPathname)` and enforce strict directory boundary containment (`resolved.startsWith(rootDir + path.sep)`) to prevent directory traversal (`../`, null bytes, encoded slashes).
  - Send security headers: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, and matching strict `Content-Security-Policy` including `frame-ancestors 'none'`.
- **Logging & Error Hygiene**:
  - Surface concise, safe diagnostics for WebGPU errors without exposing internal host paths or sensitive environment details.
- **Out-of-Scope Backend Controls (`TODO(security)`)**:
  - `TODO(security)`: This application is a 100% static, public, client-side WebGPU demo hosted on GitHub Pages with no user accounts, PII, persistent storage, backend APIs, file uploads, or databases. Consequently, authentication/OAuth/MFA, RBAC authorization, `HttpOnly`/`__Host-` session cookies, CSRF tokens, password hashing (Argon2/scrypt), upload validation/antivirus scanning, and database parameterized queries/mTLS are not applicable. If any backend API, user persistence, or asset upload feature is ever introduced in the future, all applicable backend security controls must be implemented before deployment.
