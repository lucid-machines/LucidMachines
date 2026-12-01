import { useEffect, useRef, useState } from "react";

interface GateLoaderProps {
  replayKey?: number;
  onComplete?: () => void;
}

const SEEN_STORAGE_KEY = "lucid_gate_seen_v2";
const FLIGHT_DURATION_MS = 3800;
const EXIT_DISSOLVE_MS = 750;

const VERT_SRC = `#version 300 es
precision highp float;
const vec2 POS[3] = vec2[3](
  vec2(-1.0, -1.0),
  vec2( 3.0, -1.0),
  vec2(-1.0,  3.0)
);
out vec2 v_uv;
void main() {
  vec2 p = POS[gl_VertexID];
  v_uv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;
precision highp sampler2D;

in vec2 v_uv;
out vec4 outColor;

uniform vec2 u_res;
uniform float u_time;
uniform float u_progress;
uniform vec2 u_pointer;
uniform sampler2D u_painting;
uniform float u_hasTex;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float hash31(vec3 p) {
  p = fract(p * vec3(443.897, 441.423, 437.195));
  p += dot(p, p.yzx + 19.19);
  return fract((p.x + p.y) * p.z);
}

float noise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float noise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float n000 = hash31(i);
  float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
  float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
  float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
  float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
  float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
  float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
  float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
  float nx00 = mix(n000, n100, f.x);
  float nx10 = mix(n010, n110, f.x);
  float nx01 = mix(n001, n101, f.x);
  float nx11 = mix(n011, n111, f.x);
  return mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z);
}

float fbm2(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 m = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 4; i++) {
    v += a * noise2(p);
    p = m * p * 2.03;
    a *= 0.5;
  }
  return v;
}

float fbm3(vec3 p) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 4; i++) {
    v += a * noise3(p);
    p = p * 2.07 + vec3(13.1, 7.7, 5.3);
    a *= 0.5;
  }
  return v;
}

vec2 mirror01(vec2 t) {
  return abs(fract(t * 0.5) * 2.0 - 1.0);
}

vec3 sampleRegion(vec2 uv01, vec2 bMin, vec2 bMax) {
  return texture(u_painting, mix(bMin, bMax, clamp(uv01, 0.003, 0.997))).rgb;
}

vec3 triplanarTravertine(vec3 p, vec3 n, float scale, vec2 bMin, vec2 bMax) {
  // Correct 1:13.2 aspect ratio of the vertical travertine pillar crop so limestone never stretches into wood planks
  vec3 an = pow(abs(n), vec3(4.0));
  an /= max(an.x + an.y + an.z, 1e-4);

  vec2 uvX1 = mirror01(vec2(p.z * scale * 2.6, p.y * scale * 0.21));
  vec2 uvX2 = mirror01(vec2((p.z * 0.65 - p.y * 0.76) * scale * 2.2 + 0.37, (p.z * 0.76 + p.y * 0.65) * scale * 0.19 + 0.19));
  vec3 tx = mix(sampleRegion(uvX1, bMin, bMax), sampleRegion(uvX2, bMin, bMax), 0.45);

  vec2 uvY1 = mirror01(vec2(p.x * scale * 2.6, p.z * scale * 0.21));
  vec2 uvY2 = mirror01(vec2((p.x * 0.65 - p.z * 0.76) * scale * 2.2 + 0.23, (p.x * 0.76 + p.z * 0.65) * scale * 0.19 + 0.41));
  vec3 ty = mix(sampleRegion(uvY1, bMin, bMax), sampleRegion(uvY2, bMin, bMax), 0.45);

  vec2 uvZ1 = mirror01(vec2(p.x * scale * 2.6, p.y * scale * 0.21));
  vec2 uvZ2 = mirror01(vec2((p.x * 0.65 - p.y * 0.76) * scale * 2.2 + 0.51, (p.x * 0.76 + p.y * 0.65) * scale * 0.19 + 0.63));
  vec3 tz = mix(sampleRegion(uvZ1, bMin, bMax), sampleRegion(uvZ2, bMin, bMax), 0.45);

  return tx * an.x + ty * an.y + tz * an.z;
}

vec3 triplanarRegion(vec3 p, vec3 n, float scale, vec2 bMin, vec2 bMax) {
  vec3 an = pow(abs(n), vec3(4.0));
  an /= max(an.x + an.y + an.z, 1e-4);
  vec3 tx = sampleRegion(mirror01(p.zy * scale), bMin, bMax);
  vec3 ty = sampleRegion(mirror01(p.xz * scale), bMin, bMax);
  vec3 tz = sampleRegion(mirror01(p.xy * scale), bMin, bMax);
  return tx * an.x + ty * an.y + tz * an.z;
}

float luma(vec3 c) {
  return dot(c, vec3(0.299, 0.587, 0.114));
}

float sdRoundBox(vec3 p, vec3 b, float r) {
  vec3 q = abs(p) - b;
  return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

float smin(float a, float b, float k) {
  float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
  return mix(b, a, h) - k * h * (1.0 - h);
}

vec2 sdMin(vec2 a, vec2 b) {
  return (a.x < b.x) ? a : b;
}

float rockyTerrain(vec2 xz) {
  // Subtle wind-swept dunes + crisp rocky swells & scattered pebbles (smooth far away to avoid grazing streaks)
  float nearDetail = smoothstep(32.0, 9.0, length(xz));
  float dune = 0.08 * sin(xz.x * 0.38 + xz.y * 0.22) + 0.05 * (noise2(xz * 0.18) - 0.5);
  float ridgeBase = 1.0 - abs(noise2(xz * 0.45 + vec2(3.1, 1.7)) * 2.0 - 1.0);
  float rock = (0.10 * pow(ridgeBase, 2.2) + 0.035 * (noise2(xz * 2.3) - 0.5)) * nearDetail;
  float pebbles = 0.022 * pow(noise2(xz * 5.8), 3.0) * nearDetail;
  float h = dune * mix(0.35, 1.0, nearDetail) + rock + pebbles;
  // Flatten gently near the doorway threshold so ocean horizon meets desert cleanly
  float flatMask = smoothstep(1.1, 3.6, length(xz - vec2(0.0, 0.55)));
  return h * flatMask - 0.03;
}

// Materials:
// 1.0 = travertine gate
// 2.0 = staircase & threshold travertine
// 3.0 = fiery rocky martian desert
// 4.0 = mottled terracotta planet
// 5.0 = distant tiny horizon gates
vec2 mapScene(vec3 p) {
  // Desert floor grounded around y = 0.0 with drifted sand mounds around pillar bases
  float groundH = rockyTerrain(p.xz);
  float dLeftBase = length(p.xz - vec2(-1.54, 0.0));
  float dRightBase = length(p.xz - vec2(1.54, 0.0));
  float sandDrift = 0.14 * exp(-dLeftBase * dLeftBase * 1.6) + 0.14 * exp(-dRightBase * dRightBase * 1.6);
  float dGround = p.y - (groundH + sandDrift);
  vec2 res = vec2(dGround, 3.0);

  // Monumental Travertine Gate at z = 0, grounded directly into desert floor (no plinth)
  float stoneWear = 0.008 * (noise3(p * 6.5) - 0.5);
  float pL = sdRoundBox(p - vec3(-1.54, 2.38, 0.0), vec3(0.36, 2.48, 0.52), 0.012);
  float pR = sdRoundBox(p - vec3( 1.54, 2.38, 0.0), vec3(0.36, 2.48, 0.52), 0.012);
  float lintel = sdRoundBox(p - vec3(0.0, 4.78, 0.0), vec3(1.90, 0.36, 0.52), 0.012);
  float gateD = min(min(pL, pR), lintel) + stoneWear;
  res = sdMin(res, vec2(gateD, 1.0));

  // Iconic slender diagonal ascending travertine staircase on the left (34 steps), grounded cleanly inside frame
  const vec3 stairStart = vec3(-4.25, 0.06, 4.35);
  const vec3 stairEnd   = vec3(-2.15, 4.05, 1.55);
  const vec3 stairDelta = stairEnd - stairStart;
  const vec3 stairCenter = 0.5 * (stairStart + stairEnd);
  const vec3 stepHalf = vec3(0.26, 0.06, 0.15);
  const vec3 stairBoundHalf = 0.5 * abs(stairDelta) + stepHalf + vec3(0.06);
  float stairBound = sdRoundBox(p - stairCenter, stairBoundHalf, 0.0);
  if (stairBound < 0.6) {
    float s = clamp(dot(p - stairStart, stairDelta) / dot(stairDelta, stairDelta), 0.0, 1.0);
    float idxC = floor(s * 33.0 + 0.5);
    float dStairs = 1e6;
    for (int k = -2; k <= 2; k++) {
      float idx = clamp(idxC + float(k), 0.0, 33.0);
      vec3 c = stairStart + stairDelta * (idx / 33.0);
      float stepD = sdRoundBox(p - c, stepHalf, 0.008);
      dStairs = min(dStairs, stepD);
    }
    res = sdMin(res, vec2(dStairs, 2.0));
  } else {
    res = sdMin(res, vec2(stairBound, 2.0));
  }

  // Giant levitating mottled terracotta planet upper-right behind gate
  float bob = 0.07 * sin(u_time * 0.8);
  vec3 sphereC = vec3(3.75, 4.75 + bob, -3.8);
  float dSphere = length(p - sphereC) - 1.95;
  res = sdMin(res, vec2(dSphere, 4.0));

  // Two tiny distant horizon gates grounded on the desert floor
  vec3 q1 = p - vec3(-15.5, 0.72, -22.0);
  float g1 = max(
    sdRoundBox(q1, vec3(0.68, 0.95, 0.22), 0.02),
    -sdRoundBox(q1 - vec3(0.0, -0.08, 0.0), vec3(0.40, 0.76, 0.35), 0.0)
  );
  vec3 q2 = p - vec3(15.8, 0.72, -23.5);
  float g2 = max(
    sdRoundBox(q2, vec3(0.64, 0.90, 0.22), 0.02),
    -sdRoundBox(q2 - vec3(0.0, -0.08, 0.0), vec3(0.37, 0.72, 0.35), 0.0)
  );
  res = sdMin(res, vec2(min(g1, g2), 5.0));

  return res;
}

vec3 calcNormal(vec3 p) {
  const float e = 0.004;
  vec2 h = vec2(1.0, -1.0) * 0.5773;
  return normalize(
    h.xyy * mapScene(p + h.xyy * e).x +
    h.yyx * mapScene(p + h.yyx * e).x +
    h.yxy * mapScene(p + h.yxy * e).x +
    h.xxx * mapScene(p + h.xxx * e).x
  );
}

float calcShadow(vec3 ro, vec3 rd) {
  float res = 1.0;
  float t = 0.05;
  for (int i = 0; i < 32; i++) {
    float h = mapScene(ro + rd * t).x;
    res = min(res, 11.0 * h / t);
    t += clamp(h, 0.035, 0.55);
    if (res < 0.01 || t > 22.0) break;
  }
  return clamp(res, 0.0, 1.0);
}

float calcAO(vec3 pos, vec3 nor) {
  float occ = 0.0;
  float sca = 1.0;
  for (int i = 0; i < 4; i++) {
    float h = 0.05 + 0.14 * float(i);
    float d = mapScene(pos + h * nor).x;
    occ += (h - d) * sca;
    sca *= 0.72;
  }
  return clamp(1.0 - 2.0 * occ, 0.0, 1.0);
}

vec3 renderDesertSky(vec3 rd) {
  const vec2 SKY_MIN = vec2(0.025, 0.030);
  const vec2 SKY_MAX = vec2(0.420, 0.615);

  float h = clamp((rd.y + 0.04) * 1.45, 0.0, 1.0);
  vec3 horizon = vec3(0.97, 0.68, 0.43);
  vec3 mid = vec3(0.95, 0.62, 0.42);
  vec3 zenith = vec3(0.89, 0.53, 0.37);
  vec3 col = mix(horizon, mid, smoothstep(0.0, 0.45, h));
  col = mix(col, zenith, smoothstep(0.40, 1.0, h));

  if (u_hasTex > 0.5) {
    float az = atan(rd.x, -rd.z);
    vec2 skyUv = vec2(
      mirror01(vec2(az * 0.45 + 0.5 + u_time * 0.002, 0.0)).x,
      clamp(1.0 - (rd.y + 0.03) * 2.1, 0.02, 0.98)
    );
    vec3 texSky = sampleRegion(skyUv, SKY_MIN, SKY_MAX);
    // Warm sunlit sky blend preserving exact peach-apricot brushwork
    col = mix(col, texSky, 0.84);
  } else {
    float skyDrift = fbm2(vec2(rd.x * 3.0 + u_time * 0.012, rd.y * 5.0));
    col = mix(col, vec3(0.98, 0.76, 0.55), smoothstep(0.45, 0.85, skyDrift) * 0.16);
  }

  // Luminous upper-left solar glow
  vec3 sunDir = normalize(vec3(-0.68, 0.44, 0.58));
  float sunAmt = max(dot(rd, sunDir), 0.0);
  col += vec3(1.0, 0.88, 0.68) * pow(sunAmt, 5.0) * 0.16;
  col += vec3(1.0, 0.94, 0.82) * pow(sunAmt, 36.0) * 0.12;

  // Two layered jagged rocky mountain silhouettes along horizon
  if (rd.y < 0.14) {
    float az = atan(rd.x, -rd.z);
    float cragBoost = smoothstep(-0.35, 0.65, rd.x);
    float r1 = 1.0 - abs(noise2(vec2(az * 10.5 + 1.4, 1.2)) * 2.0 - 1.0);
    float r2 = 1.0 - abs(noise2(vec2(az * 22.0 + 4.1, 3.7)) * 2.0 - 1.0);
    float ridgeBack = -0.022 + (0.024 + 0.032 * cragBoost) * pow(r1, 1.4) + 0.012 * r2;
    float ridgeFront = -0.026 + (0.018 + 0.024 * cragBoost) * pow(r2, 1.5) + 0.008 * sin(az * 13.0);

    float mBack = smoothstep(ridgeBack + 0.006, ridgeBack - 0.003, rd.y);
    float mFront = smoothstep(ridgeFront + 0.005, ridgeFront - 0.003, rd.y);

    vec3 backCol = vec3(0.79, 0.45, 0.33);
    vec3 frontCol = vec3(0.62, 0.34, 0.27);
    col = mix(col, backCol, mBack * 0.88);
    col = mix(col, frontCol, mFront * 0.92);
  }
  return col;
}

float oceanWaveHeight(vec2 p, float t) {
  float h = 0.0;
  h += 0.065 * sin(dot(p, vec2(0.82, 1.35)) + t * 1.45);
  h += 0.048 * sin(dot(p, vec2(-1.15, 1.75)) + t * 1.95);
  h += 0.036 * sin(dot(p, vec2(2.15, 2.65)) - t * 2.35);
  h += 0.026 * sin(dot(p, vec2(-2.90, 3.40)) + t * 2.80);
  h += 0.018 * sin(dot(p, vec2(4.20, -2.10)) + t * 3.15);
  h += 0.014 * sin(dot(p, vec2(0.35, 5.40)) - t * 3.60);
  // Crisp choppy wave peaks
  float f = fbm2(p * 1.45 + vec2(t * 0.18, t * 0.55));
  h += 0.055 * (1.0 - abs(f * 2.0 - 1.0));
  return h;
}

// Non-Euclidean Portal World: lavender-periwinkle sky, sunlit cumulus tower & deep cobalt ocean
vec3 renderPortalWorld(vec3 rd, float horizonY, float portalCenterX) {
  const vec2 PSKY_MIN = vec2(0.625, 0.345);
  const vec2 PSKY_MAX = vec2(0.698, 0.588);
  const vec2 PSEA_MIN = vec2(0.620, 0.605);
  const vec2 PSEA_MAX = vec2(0.703, 0.762);

  // Calibrated lavender-periwinkle sky base matching the exact outer edges of dream-desert.webp's portal
  float skyT = clamp((rd.y - horizonY) / 0.46, 0.0, 1.0);
  vec3 skyHoriz = vec3(0.79, 0.63, 0.68);
  vec3 skyMid   = vec3(0.66, 0.53, 0.67);
  vec3 skyTop   = vec3(0.48, 0.40, 0.63);
  vec3 sky = mix(skyHoriz, skyMid, smoothstep(0.0, 0.44, skyT));
  sky = mix(sky, skyTop, smoothstep(0.38, 1.0, skyT));

  // Soft painted atmospheric wisps for wide-angle continuity inside the portal
  float wisp = fbm2(vec2(rd.x * 3.2 + u_time * 0.01, (rd.y - horizonY) * 4.5));
  sky = mix(sky, vec3(0.85, 0.73, 0.78), smoothstep(0.52, 0.84, wisp) * 0.20);

  if (u_hasTex > 0.5) {
    float pu = 0.5 + (rd.x - portalCenterX) * 1.65;
    float pv = 1.0 - (rd.y - horizonY) * 2.45;
    vec3 paintedSky = sampleRegion(vec2(pu, pv), PSKY_MIN, PSKY_MAX);
    // Feather softly into the matched lavender gradient and boost sunlit cloud contrast
    float featherX = smoothstep(0.0, 0.28, pu) * (1.0 - smoothstep(0.72, 1.0, pu));
    float featherY = smoothstep(-0.02, 0.06, pv) * (1.0 - smoothstep(0.84, 1.0, pv));
    float cloudBoost = smoothstep(0.58, 0.84, luma(paintedSky));
    float blendMask = clamp(featherX * featherY * mix(0.65, 1.0, cloudBoost), 0.0, 1.0);
    float shimmer = 1.0 + 0.03 * sin(u_time * 0.9 + rd.y * 6.0) * cloudBoost;
    sky = mix(sky, paintedSky * shimmer, blendMask);
  } else {
    vec2 cp = vec2((rd.x - portalCenterX) * 2.9, (rd.y - horizonY - 0.18) * 2.7);
    float cBody = 1.0 - length(cp * vec2(1.15, 0.92));
    float cTurret = 1.0 - length((cp - vec2(0.04, 0.34)) * vec2(1.42, 1.08));
    float cSkirt = 1.0 - length((cp - vec2(-0.18, -0.15)) * vec2(0.90, 1.45));
    float cFbm = fbm2(cp * 4.2 + vec2(u_time * 0.025, 0.0));
    float cloudShape = max(max(cBody, cTurret), cSkirt) + (cFbm - 0.44) * 0.62;
    float cloudAlpha = smoothstep(0.24, 0.54, cloudShape) * smoothstep(horizonY - 0.005, horizonY + 0.03, rd.y);
    float cloudLight = clamp(0.48 + 0.65 * rd.y + 0.45 * (cFbm - 0.5) - 0.38 * cp.x, 0.0, 1.0);
    vec3 cloudCol = mix(vec3(0.55, 0.46, 0.66), vec3(0.98, 0.90, 0.81), cloudLight);
    sky = mix(sky, cloudCol, cloudAlpha * 0.96);
  }

  if (rd.y >= horizonY) {
    return sky;
  }

  // Deep animated cobalt/sapphire ocean with crisp multi-directional choppy wave facets
  float denom = min(rd.y - horizonY, -0.0015);
  float dist = clamp(-1.75 / denom, 0.35, 90.0);
  vec2 wuv = rd.xz * dist;
  float distAtten = exp(-dist * 0.028);

  float eps = 0.05 + dist * 0.004;
  float h0 = oceanWaveHeight(wuv, u_time);
  float hx = oceanWaveHeight(wuv + vec2(eps, 0.0), u_time);
  float hz = oceanWaveHeight(wuv + vec2(0.0, eps), u_time);
  vec3 rawNor = normalize(vec3(h0 - hx, eps * 0.52, h0 - hz));
  vec3 wNor = normalize(mix(vec3(0.0, 1.0, 0.0), rawNor, mix(0.18, 1.0, distAtten)));

  vec3 oceanSun = normalize(vec3(-0.45, 0.42, -0.78));
  float diff = clamp(dot(wNor, oceanSun), 0.0, 1.0);
  vec3 halfV = normalize(oceanSun - rd);
  float spec = pow(max(dot(wNor, halfV), 0.0), 42.0) * distAtten;
  float fres = pow(1.0 - max(dot(wNor, -rd), 0.0), 4.0);

  vec3 deepWater = vec3(0.03, 0.12, 0.28);
  vec3 midWater  = vec3(0.08, 0.25, 0.49);
  vec3 litWater  = vec3(0.20, 0.43, 0.70);
  vec3 seaCol = mix(deepWater, midWater, smoothstep(0.15, 0.65, diff));
  seaCol = mix(seaCol, litWater, smoothstep(0.55, 0.95, diff) * 0.65);

  if (u_hasTex > 0.5) {
    vec2 seaTexUv = mirror01(wuv * vec2(0.16, 0.14) + vec2(0.0, -u_time * 0.03));
    vec3 paintedSea = sampleRegion(seaTexUv, PSEA_MIN, PSEA_MAX);
    // Gently infuse real painted ocean brush texture in foreground, fading smoothly before horizon
    seaCol = mix(seaCol, paintedSea * (0.72 + 0.55 * diff), 0.34 * distAtten);
  }

  // Sunlit wave-crest highlights & sky reflection
  float crestFoam = smoothstep(0.11, 0.175, h0) * smoothstep(0.35, 0.85, diff) * distAtten;
  seaCol = mix(seaCol, vec3(0.86, 0.91, 0.98), crestFoam * 0.68);
  seaCol += vec3(0.95, 0.94, 0.96) * spec * 0.75;
  seaCol = mix(seaCol, vec3(0.52, 0.52, 0.76), fres * 0.28);

  // Seamless atmospheric horizon transition into exact skyHoriz (keeps deep sapphire water rich!)
  float hFog = exp(-dist * 0.022) * smoothstep(0.0, 0.012, horizonY - rd.y);
  seaCol = mix(skyHoriz, seaCol, hFog);
  return seaCol;
}

void main() {
  const vec2 STONE_MIN  = vec2(0.716, 0.310);
  const vec2 STONE_MAX  = vec2(0.734, 0.740);
  const vec2 DESERT_MIN = vec2(0.030, 0.785);
  const vec2 DESERT_MAX = vec2(0.195, 0.955);
  const vec2 PLANET_MIN = vec2(0.795, 0.135);
  const vec2 PLANET_MAX = vec2(0.892, 0.300);

  vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);

  // Smooth progress curve
  float p = clamp(u_progress, 0.0, 1.0);
  float glide = smoothstep(0.0, 0.45, p);
  float approach = smoothstep(0.40, 0.80, p);
  float enter = smoothstep(0.78, 1.0, p);

  // Subtle natural walking cadence damped cleanly at threshold
  float stepCadence = (1.0 - smoothstep(0.65, 0.82, p)) * 0.018 * abs(sin(p * 18.0));

  // Camera path: establishes dream-desert composition -> glides to doorway (framing jambs at 0.76) -> crosses into ocean
  vec3 roStart = vec3(-2.35, 1.80, 10.6);
  vec3 roMid   = vec3(-0.65, 1.85,  6.2);
  vec3 roGate  = vec3( 0.00, 1.85,  2.25);
  vec3 roIn    = vec3( 0.00, 1.85, -1.60);

  vec3 ro = mix(roStart, roMid, glide);
  ro = mix(ro, roGate, approach);
  ro = mix(ro, roIn, enter);
  ro.y += stepCadence;

  vec3 taStart = vec3(0.30, 2.30,  0.0);
  vec3 taMid   = vec3(0.05, 2.15, -1.0);
  vec3 taGate  = vec3(0.00, 1.98, -5.0);
  vec3 taIn    = vec3(0.00, 1.85, -10.0);

  vec3 ta = mix(taStart, taMid, glide);
  ta = mix(ta, taGate, approach);
  ta = mix(ta, taIn, enter);

  // Subtle interactive pointer parallax
  ro.x += u_pointer.x * 0.20 * (1.0 - enter * 0.75);
  ro.y += u_pointer.y * 0.11 * (1.0 - enter * 0.75);
  ta.x += u_pointer.x * 0.30;
  ta.y += u_pointer.y * 0.20;

  vec3 ww = normalize(ta - ro);
  vec3 uu = normalize(cross(ww, vec3(0.0, 1.0, 0.0)));
  vec3 vv = cross(uu, ww);

  float roll = (1.0 - smoothstep(0.45, 0.80, p)) * -0.015;
  vec2 ruv = mat2(cos(roll), -sin(roll), sin(roll), cos(roll)) * uv;

  float focal = mix(1.25, 1.32, smoothstep(0.60, 1.0, p));
  vec3 rd = normalize(ruv.x * uu + ruv.y * vv + focal * ww);

  float portalHorizonY = mix(0.04, -0.02, smoothstep(0.15, 0.78, p));
  float portalCenterX = clamp(-ro.x / max(ro.z, 2.8), -0.35, 0.35) * 0.78;

  // Once camera crosses z = 0 threshold, render pure open ocean & cumulus cloud
  if (ro.z <= 0.02) {
    vec3 col = renderPortalWorld(rd, portalHorizonY, portalCenterX);
    float veil = smoothstep(0.94, 1.0, p);
    col = mix(col, vec3(0.92, 0.72, 0.56), veil * 0.12);
    float grain = (hash21(gl_FragCoord.xy + u_time * 17.0) - 0.5) * 0.016;
    outColor = vec4(clamp(col + grain, 0.0, 1.0), 1.0);
    return;
  }

  // Ray-plane intersection with the non-Euclidean doorway aperture at z = 0
  float tPortalPlane = (rd.z < -0.0001) ? (-ro.z / rd.z) : 1e6;
  bool hitsPortalPlane = false;
  if (tPortalPlane > 0.0 && tPortalPlane < 48.0) {
    vec3 hp = ro + rd * tPortalPlane;
    if (abs(hp.x) < 1.18 && hp.y > -0.04 && hp.y < 4.42) {
      hitsPortalPlane = true;
    }
  }

  // Primary Lipschitz-safe Raymarch (84 steps, 0.82 step factor)
  float t = 0.0;
  float mat = -1.0;
  float maxDist = hitsPortalPlane ? (tPortalPlane + 0.02) : 76.0;
  for (int i = 0; i < 84; i++) {
    vec3 pos = ro + rd * t;
    vec2 h = mapScene(pos);
    if (h.x < 0.0022) {
      mat = h.y;
      break;
    }
    t += h.x * 0.82;
    if (t > maxDist) break;
  }

  vec3 col;
  if (hitsPortalPlane && (mat < 0.0 || t > tPortalPlane)) {
    col = renderPortalWorld(rd, portalHorizonY, portalCenterX);
    vec3 hp = ro + rd * tPortalPlane;
    float edgeX = 1.18 - abs(hp.x);
    float edgeY = min(hp.y + 0.04, 4.42 - hp.y);
    float rim = exp(-min(edgeX, edgeY) * 18.0) * 0.18;
    col = mix(col, vec3(0.96, 0.85, 0.72), rim);
  } else if (mat < 0.0) {
    col = renderDesertSky(rd);
  } else {
    vec3 pos = ro + rd * t;
    vec3 nor = calcNormal(pos);
    vec3 sunDir = normalize(vec3(-0.68, 0.44, 0.58));

    vec3 albedoSrgb = vec3(0.8);
    if (mat < 1.5) {
      // Veined honey-cream travertine limestone (aspect-corrected, zero wood striping)
      if (u_hasTex > 0.5) {
        albedoSrgb = triplanarTravertine(pos, nor, 0.48, STONE_MIN, STONE_MAX);
        vec3 gx = triplanarTravertine(pos + vec3(0.03, 0.0, 0.0), nor, 0.48, STONE_MIN, STONE_MAX);
        vec3 gy = triplanarTravertine(pos + vec3(0.0, 0.03, 0.0), nor, 0.48, STONE_MIN, STONE_MAX);
        vec3 gz = triplanarTravertine(pos + vec3(0.0, 0.0, 0.03), nor, 0.48, STONE_MIN, STONE_MAX);
        float l0 = luma(albedoSrgb);
        vec3 bump = vec3(luma(gx) - l0, luma(gy) - l0, luma(gz) - l0);
        nor = normalize(nor - bump * 1.45);
      } else {
        float tex = fbm3(pos * vec3(1.8, 3.6, 1.8));
        albedoSrgb = mix(vec3(0.84, 0.64, 0.44), vec3(0.96, 0.81, 0.62), tex);
      }
      float pore = noise3(pos * 18.0) - 0.5;
      nor = normalize(nor + vec3(pore, pore * 0.6, -pore) * 0.05);
      float seam = smoothstep(0.025, 0.0, abs(abs(pos.x) - (pos.y - 3.24)));
      albedoSrgb *= mix(1.0, 0.93, seam * step(4.35, pos.y));
      float dust = (1.0 - smoothstep(0.0, 0.24, pos.y)) * 0.35;
      albedoSrgb = mix(albedoSrgb, vec3(0.76, 0.30, 0.14), dust);
    } else if (mat < 2.5) {
      // Diagonal ascending travertine staircase
      if (u_hasTex > 0.5) {
        albedoSrgb = triplanarTravertine(pos * 1.15 + vec3(0.4, 0.2, 0.1), nor, 0.52, STONE_MIN, STONE_MAX);
      } else {
        float grain = fbm3(pos * vec3(2.8, 4.5, 2.8));
        albedoSrgb = mix(vec3(0.80, 0.60, 0.44), vec3(0.95, 0.80, 0.62), grain);
      }
      float dust = (1.0 - smoothstep(0.0, 0.14, pos.y)) * 0.28;
      albedoSrgb = mix(albedoSrgb, vec3(0.72, 0.27, 0.13), dust);
    } else if (mat < 3.5) {
      // Fiery burnt-ochre & vermilion rocky desert floor (distance-attenuated bump prevents far speckles)
      float nearAtten = exp(-t * 0.055);
      if (u_hasTex > 0.5) {
        vec2 uvA = mirror01(pos.xz * 0.095);
        vec2 rotXz = vec2(pos.x * 0.80 - pos.z * 0.60, pos.x * 0.60 + pos.z * 0.80);
        vec2 uvB = mirror01(rotXz * 0.22);
        vec3 dA = sampleRegion(uvA, DESERT_MIN, DESERT_MAX);
        vec3 dB = sampleRegion(uvB, DESERT_MIN, DESERT_MAX);
        float blendW = smoothstep(0.25, 0.75, noise2(pos.xz * 0.25));
        albedoSrgb = mix(dA, dB, 0.38 + 0.24 * blendW);
        float l0 = luma(albedoSrgb);
        float lx = luma(sampleRegion(mirror01((pos.xz + vec2(0.08, 0.0)) * 0.095), DESERT_MIN, DESERT_MAX));
        float lz = luma(sampleRegion(mirror01((pos.xz + vec2(0.0, 0.08)) * 0.095), DESERT_MIN, DESERT_MAX));
        nor = normalize(mix(vec3(0.0, 1.0, 0.0), nor + vec3(l0 - lx, 0.0, l0 - lz) * 1.4, mix(0.25, 1.0, nearAtten)));
      } else {
        float tex = fbm2(pos.xz * 0.85);
        albedoSrgb = mix(vec3(0.46, 0.14, 0.06), vec3(0.78, 0.30, 0.14), tex);
      }
    } else if (mat < 4.5) {
      // Mottled terracotta planet — contrast-normalized painted impasto lit by sunDir
      if (u_hasTex > 0.5) {
        vec3 raw = triplanarRegion(pos, nor, 0.32, PLANET_MIN, PLANET_MAX);
        float lum = luma(raw);
        vec3 chroma = raw / max(lum, 0.08);
        float detail = clamp(0.72 + (lum - 0.36) * 0.75, 0.48, 0.98);
        albedoSrgb = clamp(chroma * detail * 0.46, 0.06, 0.95);
        albedoSrgb = mix(albedoSrgb, vec3(0.86, 0.38, 0.16), 0.42);
        vec3 gx = triplanarRegion(pos + vec3(0.05, 0.0, 0.0), nor, 0.32, PLANET_MIN, PLANET_MAX);
        vec3 gy = triplanarRegion(pos + vec3(0.0, 0.05, 0.0), nor, 0.32, PLANET_MIN, PLANET_MAX);
        vec3 gz = triplanarRegion(pos + vec3(0.0, 0.0, 0.05), nor, 0.32, PLANET_MIN, PLANET_MAX);
        vec3 bump = vec3(luma(gx) - lum, luma(gy) - lum, luma(gz) - lum);
        nor = normalize(nor - bump * 2.1);
      } else {
        float mottling = fbm3(pos * 1.15);
        albedoSrgb = mix(vec3(0.48, 0.14, 0.08), vec3(0.92, 0.44, 0.18), mottling);
      }
    } else {
      // Distant tiny horizon gates
      albedoSrgb = vec3(0.58, 0.34, 0.27);
    }

    // Linear lighting workflow (zero Reinhard desaturation!)
    vec3 albedoLin = pow(max(albedoSrgb, 0.0), vec3(2.2));
    float diff = max(dot(nor, sunDir), 0.0);
    float sh = (mat < 4.5) ? calcShadow(pos + nor * 0.015, sunDir) : 1.0;
    float ao = (mat < 3.5) ? calcAO(pos, nor) : 1.0;
    float skyAmb = 0.5 + 0.5 * nor.y;
    float backBounce = max(dot(nor, normalize(vec3(0.4, -0.75, -0.35))), 0.0);

    vec3 sunCol = vec3(1.58, 1.40, 1.20) * diff * mix(0.18, 1.0, sh);
    vec3 ambCol = vec3(0.32, 0.22, 0.19) * (0.45 + 0.55 * skyAmb) + vec3(0.28, 0.11, 0.06) * backBounce;
    if (mat > 3.5 && mat < 4.5) {
      sunCol = vec3(1.48, 1.06, 0.70) * pow(diff, 0.85);
      ambCol = vec3(0.22, 0.07, 0.05) * (0.55 + 0.45 * skyAmb);
    }

    vec3 linCol = albedoLin * (sunCol + ambCol) * ao;
    linCol = linCol / (1.0 + max(linCol - vec3(0.90), vec3(0.0)) * 0.55);
    col = pow(clamp(linCol, 0.0, 1.0), vec3(1.0 / 2.2));

    if (mat > 3.5 && mat < 4.5) {
      float lowerHaze = smoothstep(-0.25, -0.92, nor.y) * 0.46;
      col = mix(col, vec3(0.94, 0.61, 0.42), lowerHaze);
    }

    // Aerial perspective: blends distant desert seamlessly into horizon mountains
    float fogT = smoothstep(14.0, 62.0, t);
    col = mix(col, vec3(0.93, 0.61, 0.41), fogT * 0.82);
  }

  // Delicate radial vignette + subtle painterly analog grain
  float vig = 1.0 - 0.16 * dot(uv, uv);
  col *= clamp(vig, 0.78, 1.0);
  float grain = (hash21(gl_FragCoord.xy + u_time * 15.0) - 0.5) * 0.016;
  col += grain;

  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

function createProgram(gl: WebGL2RenderingContext): WebGLProgram | null {
  const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
  if (!vs || !fs) return null;
  const prog = gl.createProgram();
  if (!prog) return null;
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    gl.deleteProgram(prog);
    return null;
  }
  return prog;
}

function renderFallbackCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  progress: number,
  paintingImg: HTMLImageElement | null,
) {
  const p = Math.min(1, Math.max(0, progress));

  if (paintingImg && paintingImg.complete && paintingImg.naturalWidth > 0) {
    // Smooth Ken Burns zoom toward the portal doorway in dream-desert.webp
    const ease = p * p * (3 - 2 * p);
    const scale = 1 + ease * 2.4;
    const targetX = 0.662;
    const targetY = 0.535;
    const iw = paintingImg.naturalWidth;
    const ih = paintingImg.naturalHeight;
    const cover = Math.max(width / iw, height / ih) * scale;
    const dw = iw * cover;
    const dh = ih * cover;
    const dx = width * 0.5 - targetX * dw;
    const dy = height * 0.5 - targetY * dh;
    const baseDx = (width - iw * Math.max(width / iw, height / ih)) * 0.5;
    const baseDy = (height - ih * Math.max(width / iw, height / ih)) * 0.5;
    ctx.drawImage(
      paintingImg,
      baseDx + (dx - baseDx) * ease,
      baseDy + (dy - baseDy) * ease,
      dw,
      dh,
    );
    return;
  }

  const scale = 1 + p * p * 1.9;
  const cx = width * 0.5;
  const cy = height * (0.48 - p * 0.03);

  const sky = ctx.createLinearGradient(0, 0, 0, height);
  sky.addColorStop(0, "#e89056");
  sky.addColorStop(0.55, "#f7ad6e");
  sky.addColorStop(1, "#a83b1d");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, width, height);

  ctx.beginPath();
  ctx.arc(
    cx + width * 0.25 * scale,
    cy - height * 0.22 * scale,
    Math.min(width, height) * 0.14 * scale,
    0,
    Math.PI * 2,
  );
  ctx.fillStyle = "#c94c24";
  ctx.fill();

  const gw = Math.min(width, height) * 0.22 * scale;
  const gh = gw * 1.72;
  const gx = cx - gw * 0.5;
  const gy = cy - gh * 0.42;

  ctx.fillStyle = "#7a66a6";
  ctx.fillRect(gx, gy, gw, gh);
  ctx.fillStyle = "#163357";
  ctx.fillRect(gx, gy + gh * 0.56, gw, gh * 0.44);
  ctx.strokeStyle = "#ebbd8c";
  ctx.lineWidth = Math.max(18, gw * 0.26);
  ctx.strokeRect(
    gx - ctx.lineWidth * 0.35,
    gy - ctx.lineWidth * 0.35,
    gw + ctx.lineWidth * 0.7,
    gh + ctx.lineWidth * 0.35,
  );

  for (let i = 14; i >= 0; i--) {
    const k = i / 14;
    const sw = gw * (0.55 + k * 0.45);
    const sh = Math.max(6, gh * 0.04);
    const sx = cx - sw * 0.5 - k * width * 0.16 * (1 - p);
    const sy = gy + gh + k * height * 0.42;
    ctx.fillStyle = i % 2 === 0 ? "#ebbd8c" : "#d49f6c";
    ctx.fillRect(sx, sy, sw, sh);
  }
}

export function GateLoader({ replayKey = 0, onComplete }: GateLoaderProps) {
  const [visible, setVisible] = useState(false);
  const [exiting, setExiting] = useState(false);
  const [progressValue, setProgressValue] = useState(0);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const exitingRef = useRef(false);
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  // Effect 1: decide whether to mount the loader overlay (keeps SSR completely clean)
  useEffect(() => {
    if (typeof window === "undefined") return;

    const params = new URLSearchParams(window.location.search);
    const forceGate = params.has("gate");
    const forceSkip = params.has("skip-gate");
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ?? false;
    let alreadySeen = false;
    try {
      alreadySeen = window.sessionStorage.getItem(SEEN_STORAGE_KEY) === "1";
    } catch {
      alreadySeen = false;
    }

    if (forceSkip || (!forceGate && replayKey === 0 && (reduced || alreadySeen))) {
      setVisible(false);
      setExiting(false);
      onCompleteRef.current?.();
      return;
    }

    exitingRef.current = false;
    setExiting(false);
    setProgressValue(0);
    setVisible(true);
  }, [replayKey]);

  // Effect 2: ONLY runs once `visible === true` so <canvas> is mounted in the DOM!
  useEffect(() => {
    if (!visible || typeof window === "undefined") return;
    const canvas = canvasRef.current;
    if (!canvas) return;

    const params = new URLSearchParams(window.location.search);
    const frozenParam = params.get("gate-t");
    const frozenProgress =
      frozenParam !== null && !Number.isNaN(Number(frozenParam))
        ? Math.max(0, Math.min(0.999, Number(frozenParam)))
        : null;

    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    let closed = false;
    let rafId = 0;
    let dissolveTimer = 0;
    let targetPx = 0;
    let targetPy = 0;
    let smoothPx = 0;
    let smoothPy = 0;
    let hasTex = 0.0;
    const startMs = performance.now();

    const finishGate = () => {
      if (exitingRef.current) return;
      exitingRef.current = true;
      setExiting(true);
      try {
        window.sessionStorage.setItem(SEEN_STORAGE_KEY, "1");
      } catch {
        // Ignore private browsing storage failures
      }
      onCompleteRef.current?.();
      dissolveTimer = window.setTimeout(() => {
        if (!closed) {
          setVisible(false);
          document.body.style.overflow = prevOverflow;
        }
      }, EXIT_DISSOLVE_MS);
    };

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") finishGate();
    };
    const onPointerMove = (event: PointerEvent) => {
      targetPx = (event.clientX / Math.max(1, window.innerWidth) - 0.5) * 2.0;
      targetPy = (0.5 - event.clientY / Math.max(1, window.innerHeight)) * 2.0;
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("pointermove", onPointerMove, { passive: true });

    // Try WebGL2 raymarching first; fall back cleanly to 2D painterly canvas
    const gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: "high-performance",
    });
    const program = gl ? createProgram(gl) : null;
    const vao = gl && program ? gl.createVertexArray() : null;
    const uRes = gl && program ? gl.getUniformLocation(program, "u_res") : null;
    const uTime = gl && program ? gl.getUniformLocation(program, "u_time") : null;
    const uProgress = gl && program ? gl.getUniformLocation(program, "u_progress") : null;
    const uPointer = gl && program ? gl.getUniformLocation(program, "u_pointer") : null;
    const uPainting = gl && program ? gl.getUniformLocation(program, "u_painting") : null;
    const uHasTex = gl && program ? gl.getUniformLocation(program, "u_hasTex") : null;
    const fallbackCtx = !program ? canvas.getContext("2d") : null;

    let paintingTex: WebGLTexture | null = null;
    if (gl && program) {
      paintingTex = gl.createTexture();
      if (paintingTex) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, paintingTex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA,
          1,
          1,
          0,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          new Uint8Array([217, 155, 118, 255]),
        );
      }
      gl.useProgram(program);
      if (uPainting) gl.uniform1i(uPainting, 0);
    }

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.75);
      const w = Math.max(320, Math.floor(window.innerWidth * dpr));
      const h = Math.max(200, Math.floor(window.innerHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      if (gl && program) {
        gl.viewport(0, 0, canvas.width, canvas.height);
      }
    };
    resize();
    window.addEventListener("resize", resize, { passive: true });

    const paintingImg = new Image();
    paintingImg.decoding = "async";

    const renderFrame = (now: number) => {
      if (closed) return;

      const elapsed = now - startMs;
      const p =
        frozenProgress !== null ? frozenProgress : Math.min(1, elapsed / FLIGHT_DURATION_MS);

      smoothPx += (targetPx - smoothPx) * 0.08;
      smoothPy += (targetPy - smoothPy) * 0.08;
      setProgressValue(p);

      if (gl && program && vao) {
        gl.useProgram(program);
        gl.bindVertexArray(vao);
        if (paintingTex) {
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, paintingTex);
        }
        if (uRes) gl.uniform2f(uRes, canvas.width, canvas.height);
        if (uTime) gl.uniform1f(uTime, now * 0.001);
        if (uProgress) gl.uniform1f(uProgress, p);
        if (uPointer) gl.uniform2f(uPointer, smoothPx, smoothPy);
        if (uHasTex) gl.uniform1f(uHasTex, hasTex);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      } else if (fallbackCtx) {
        renderFallbackCanvas(fallbackCtx, canvas.width, canvas.height, p, paintingImg);
      }

      if (frozenProgress === null && p >= 1 && !exitingRef.current) {
        finishGate();
      }
      // Keep animating live ocean waves continuously during the 750ms cross-dissolve exit
      if (frozenProgress === null && !closed) {
        rafId = window.requestAnimationFrame(renderFrame);
      }
    };

    const uploadPainting = () => {
      if (closed || !paintingImg.complete || paintingImg.naturalWidth <= 0) return;
      if (gl && program && paintingTex) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, paintingTex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, paintingImg);
        gl.generateMipmap(gl.TEXTURE_2D);
        hasTex = 1.0;
      }
      if (frozenProgress !== null) {
        renderFrame(performance.now());
      }
    };

    paintingImg.addEventListener("load", uploadPainting);
    paintingImg.src = "/dream-desert.webp";
    if (paintingImg.complete && paintingImg.naturalWidth > 0) {
      uploadPainting();
    }

    rafId = window.requestAnimationFrame(renderFrame);

    // Store finish callback so Skip button can trigger it safely
    skipHandlerRef.current = finishGate;

    return () => {
      closed = true;
      skipHandlerRef.current = null;
      paintingImg.removeEventListener("load", uploadPainting);
      if (rafId) window.cancelAnimationFrame(rafId);
      if (dissolveTimer) window.clearTimeout(dissolveTimer);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("resize", resize);
      if (gl && paintingTex) gl.deleteTexture(paintingTex);
      if (gl && vao) gl.deleteVertexArray(vao);
      if (gl && program) gl.deleteProgram(program);
      document.body.style.overflow = prevOverflow;
    };
  }, [visible, replayKey]);

  const skipHandlerRef = useRef<(() => void) | null>(null);

  if (!visible) return null;

  return (
    <div
      className={`gate-loader${exiting ? " is-exiting" : ""}`}
      role="dialog"
      aria-modal="true"
      aria-label="Ascending the desert threshold into Lucid Machines"
    >
      <canvas ref={canvasRef} className="gate-loader-canvas" aria-hidden="true" />
      <div className="gate-loader-chrome">
        <span className="gate-loader-brand">Lucid Machines</span>
        <button
          type="button"
          className="gate-loader-skip"
          onClick={() => skipHandlerRef.current?.()}
        >
          Skip intro
        </button>
      </div>
      <div className="gate-loader-footer">
        <span className={`gate-loader-caption${progressValue > 0.72 ? " is-fading" : ""}`}>
          {progressValue < 0.55
            ? "Ascend the threshold"
            : progressValue < 0.85
              ? "Through the gate"
              : ""}
        </span>
      </div>
      <div
        className="gate-loader-progress-line"
        aria-hidden="true"
        style={{ transform: `scaleX(${progressValue})` }}
      />
    </div>
  );
}
