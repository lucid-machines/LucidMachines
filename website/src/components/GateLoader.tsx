import { useEffect, useRef, useState } from "react";

interface GateLoaderProps {
  replayKey?: number;
  onComplete?: () => void;
}

const SEEN_STORAGE_KEY = "lucid_gate_seen_v2";
const FLIGHT_DURATION_MS = 3600;
const EXIT_DISSOLVE_MS = 560;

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

in vec2 v_uv;
out vec4 outColor;

uniform vec2 u_res;
uniform float u_time;
uniform float u_progress;
uniform vec2 u_pointer;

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
  for (int i = 0; i < 3; i++) {
    v += a * noise3(p);
    p = p * 2.07 + vec3(13.1, 7.7, 5.3);
    a *= 0.5;
  }
  return v;
}

float sdRoundBox(vec3 p, vec3 b, float r) {
  vec3 q = abs(p) - b;
  return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

vec2 sdMin(vec2 a, vec2 b) {
  return (a.x < b.x) ? a : b;
}

// Materials:
// 1.0 = travertine gate
// 2.0 = staircase travertine
// 3.0 = desert sand
// 4.0 = terracotta sphere
// 5.0 = distant tiny horizon gates
vec2 mapScene(vec3 p) {
  // Desert floor with subtle wind dunes
  float sandRipple = 0.025 * sin(p.x * 1.4 + p.z * 0.45) + 0.045 * (noise2(p.xz * 0.22) - 0.5);
  float dGround = p.y + 3.45 - sandRipple;
  vec2 res = vec2(dGround, 3.0);

  // Monumental Gate at z = 0, doorway aperture |x| < 1.24, y in [0.0, 4.45]
  // Unconditional Lipschitz-continuous SDF (zero bounding-box stepping gaps)
  float pL = sdRoundBox(p - vec3(-1.58, 2.25, 0.0), vec3(0.32, 2.25, 0.43), 0.035);
  float pR = sdRoundBox(p - vec3( 1.58, 2.25, 0.0), vec3(0.32, 2.25, 0.43), 0.035);
  float lintel = sdRoundBox(p - vec3(0.0, 4.82, 0.0), vec3(1.90, 0.34, 0.43), 0.035);
  float plinth = sdRoundBox(p - vec3(0.0, -0.18, 0.05), vec3(2.00, 0.16, 0.58), 0.03);
  float gateD = min(min(pL, pR), min(lintel, plinth));
  res = sdMin(res, vec2(gateD, 1.0));

  // Endless floating ascending staircase leading diagonally up to gate threshold
  float stairBounds = sdRoundBox(p - vec3(-1.2, -2.5, 9.6), vec3(3.2, 3.4, 10.6), 0.0);
  if (stairBounds < 1.2) {
    float baseZ = (p.z - 0.80) / 0.68;
    float idxC = clamp(floor(baseZ + 0.5), 0.0, 27.0);
    float dStairs = 1e6;
    for (int k = -1; k <= 1; k++) {
      float idx = clamp(idxC + float(k), 0.0, 27.0);
      vec3 center = vec3(-0.085 * idx, -0.26 - idx * 0.20, 0.80 + idx * 0.68);
      vec3 halfExt = vec3(0.92 + idx * 0.008, 0.135, 0.37);
      float stepD = sdRoundBox(p - center, halfExt, 0.025);
      dStairs = min(dStairs, stepD);
    }
    res = sdMin(res, vec2(dStairs, 2.0));
  } else {
    res = sdMin(res, vec2(stairBounds, 2.0));
  }

  // Levitating terracotta sphere upper-right behind gate
  float bob = 0.08 * sin(u_time * 0.85);
  vec3 sphereC = vec3(3.95, 4.35 + bob, -4.4);
  float dSphere = length(p - sphereC) - 1.92;
  res = sdMin(res, vec2(dSphere, 4.0));

  // Two tiny distant horizon gates (echoing the hero painting)
  vec3 q1 = p - vec3(-13.5, -2.55, -24.0);
  float g1 = max(sdRoundBox(q1, vec3(0.85, 1.15, 0.25), 0.02), -sdRoundBox(q1 - vec3(0.0, -0.1, 0.0), vec3(0.50, 0.90, 0.4), 0.0));
  vec3 q2 = p - vec3(15.2, -2.50, -26.5);
  float g2 = max(sdRoundBox(q2, vec3(0.78, 1.05, 0.25), 0.02), -sdRoundBox(q2 - vec3(0.0, -0.1, 0.0), vec3(0.45, 0.82, 0.4), 0.0));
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
  float t = 0.06;
  for (int i = 0; i < 28; i++) {
    float h = mapScene(ro + rd * t).x;
    res = min(res, 10.0 * h / t);
    t += clamp(h, 0.04, 0.65);
    if (res < 0.01 || t > 18.0) break;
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
  return clamp(1.0 - 2.2 * occ, 0.0, 1.0);
}

vec3 renderDesertSky(vec3 rd) {
  float h = clamp(rd.y * 0.55 + 0.22, 0.0, 1.0);
  vec3 horizon = vec3(0.95, 0.65, 0.41);
  vec3 mid = vec3(0.87, 0.48, 0.30);
  vec3 zenith = vec3(0.69, 0.35, 0.24);
  vec3 col = mix(horizon, mid, smoothstep(0.0, 0.42, h));
  col = mix(col, zenith, smoothstep(0.35, 1.0, h));

  // Warm atmospheric sun glow upper-left
  vec3 sunDir = normalize(vec3(-0.62, 0.40, 0.68));
  float sunAmt = max(dot(rd, sunDir), 0.0);
  col += vec3(1.0, 0.84, 0.62) * pow(sunAmt, 7.0) * 0.26;
  col += vec3(1.0, 0.92, 0.78) * pow(sunAmt, 64.0) * 0.18;

  // Painterly warm cloud wisps across sky
  float skyDrift = fbm2(vec2(rd.x * 3.0 + u_time * 0.015, rd.y * 5.0));
  col = mix(col, vec3(0.95, 0.78, 0.61), smoothstep(0.45, 0.85, skyDrift) * 0.14);

  // Distant mauve-terracotta mountain ridge silhouette near horizon
  if (rd.y < 0.12) {
    float az = atan(rd.x, -rd.z);
    float ridge = 0.026 * sin(az * 7.0 + 1.1) + 0.014 * fbm2(vec2(az * 14.0, 2.5)) - 0.025;
    float mtnMask = smoothstep(ridge + 0.008, ridge - 0.004, rd.y);
    vec3 mtnCol = mix(vec3(0.66, 0.38, 0.34), vec3(0.79, 0.50, 0.40), clamp((rd.y + 0.05) * 8.0, 0.0, 1.0));
    col = mix(col, mtnCol, mtnMask * 0.85);
  }
  return col;
}

// Non-Euclidean Portal World: shimmering cobalt ocean & backlit cumulus cloud
vec3 renderPortalWorld(vec3 rd, float horizonY) {

  // Sky above ocean horizon (rich cobalt-violet zenith -> periwinkle -> rose horizon)
  float skyT = clamp((rd.y - horizonY) / 0.48, 0.0, 1.0);
  vec3 skyHoriz = vec3(0.82, 0.72, 0.80);
  vec3 skyMid = vec3(0.48, 0.50, 0.80);
  vec3 skyTop = vec3(0.22, 0.28, 0.68);
  vec3 sky = mix(skyHoriz, skyMid, smoothstep(0.0, 0.42, skyT));
  sky = mix(sky, skyTop, smoothstep(0.36, 1.0, skyT));

  // Towering sculpted cumulus cloud billow inside doorway
  vec2 cp = vec2(rd.x * 3.1, (rd.y - 0.14) * 2.9);
  float cBody = 1.0 - length(cp * vec2(1.15, 0.92));
  float cTurret = 1.0 - length((cp - vec2(0.05, 0.36)) * vec2(1.42, 1.08));
  float cSkirt = 1.0 - length((cp - vec2(-0.20, -0.16)) * vec2(0.90, 1.50));
  float cFbm = fbm2(cp * 4.2 + vec2(u_time * 0.035, 0.0));
  float cloudShape = max(max(cBody, cTurret), cSkirt) + (cFbm - 0.44) * 0.65;
  float cloudAlpha = smoothstep(0.24, 0.54, cloudShape) * smoothstep(horizonY - 0.005, horizonY + 0.035, rd.y);
  float cloudLight = clamp(0.48 + 0.65 * rd.y + 0.48 * (cFbm - 0.5) - 0.38 * cp.x, 0.0, 1.0);
  vec3 cloudDark = vec3(0.55, 0.47, 0.67);
  vec3 cloudBright = vec3(0.99, 0.94, 0.86);
  vec3 cloudCol = mix(cloudDark, cloudBright, cloudLight);
  sky = mix(sky, cloudCol, cloudAlpha * 0.97);

  if (rd.y >= horizonY) {
    return sky;
  }

  // Deep animated ocean with textured wave ridges and sun-silvered glints
  float dist = clamp(-1.85 / (rd.y - horizonY - 0.002), 0.5, 95.0);
  vec2 wuv = rd.xz * dist;
  float w1 = fbm2(vec2(wuv.x * 0.65, wuv.y * 1.9 + u_time * 0.45));
  float w2 = fbm2(vec2(wuv.x * 1.8 - u_time * 0.22, wuv.y * 4.6 + u_time * 0.72));
  float ridge = smoothstep(0.38, 0.78, w1 * 0.58 + w2 * 0.42);

  vec3 deepWater = vec3(0.03, 0.11, 0.27);
  vec3 midWater = vec3(0.08, 0.28, 0.54);
  vec3 seaCol = mix(deepWater, midWater, ridge);

  // Subtle horizon atmospheric blend & sparkling central path
  float fresnel = pow(1.0 - clamp(abs(rd.y - horizonY) * 2.5, 0.0, 1.0), 3.2);
  seaCol = mix(seaCol, vec3(0.44, 0.52, 0.78), fresnel * 0.42);

  float glint = pow(ridge, 3.5) * exp(-abs(rd.x) * 3.8);
  seaCol += vec3(0.98, 0.89, 0.74) * glint * 0.75;

  float hFog = exp(-dist * 0.022);
  seaCol = mix(vec3(0.65, 0.64, 0.80), seaCol, hFog);
  return seaCol;
}

void main() {
  vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);

  // Smooth progress curve
  float p = clamp(u_progress, 0.0, 1.0);
  float climb = smoothstep(0.0, 0.82, p);
  float enter = smoothstep(0.76, 1.0, p);

  // Step cadence subtly damped as we reach threshold
  float stepCadence = (1.0 - smoothstep(0.66, 0.84, p)) * 0.04 * abs(sin(climb * 20.0));

  // Camera path: wide surreal view showing full stairs, gate, and sphere -> smooth climb -> enter portal
  vec3 roStart = vec3(-2.65, -2.05, 16.5);
  vec3 roMid   = vec3(-0.95, -0.25,  9.2);
  vec3 roGate  = vec3( 0.00,  1.65,  3.15);
  vec3 roIn    = vec3( 0.00,  1.72, -1.45);

  vec3 ro = mix(roStart, roMid, smoothstep(0.0, 0.45, p));
  ro = mix(ro, roGate, smoothstep(0.35, 0.80, p));
  ro = mix(ro, roIn, smoothstep(0.76, 1.0, p));
  ro.y += stepCadence;

  // Target frames full monument & orb on ascent, then locks straight into ocean-cloud portal
  vec3 ta = mix(vec3(0.65, 1.85, 0.0), vec3(0.0, 2.05, -2.0), smoothstep(0.15, 0.76, p));
  ta = mix(ta, vec3(0.0, 1.72, -8.0), enter);

  // Subtle interactive pointer parallax
  ro.x += u_pointer.x * 0.24 * (1.0 - enter * 0.7);
  ro.y += u_pointer.y * 0.14 * (1.0 - enter * 0.7);
  ta.x += u_pointer.x * 0.35;
  ta.y += u_pointer.y * 0.24;

  vec3 ww = normalize(ta - ro);
  vec3 uu = normalize(cross(ww, vec3(0.0, 1.0, 0.0)));
  vec3 vv = cross(uu, ww);

  // Gentle roll during ascent that levels cleanly at doorway threshold
  float roll = (1.0 - smoothstep(0.45, 0.80, p)) * -0.025;
  vec2 ruv = mat2(cos(roll), -sin(roll), sin(roll), cos(roll)) * uv;

  float focal = mix(1.22, 1.32, smoothstep(0.65, 1.0, p));
  vec3 rd = normalize(ruv.x * uu + ruv.y * vv + focal * ww);

  float portalHorizonY = mix(0.16, -0.015, smoothstep(0.18, 0.72, p));

  // Check if camera is already inside the portal dimension
  if (ro.z <= 0.02) {
    vec3 col = renderPortalWorld(rd, portalHorizonY);
    // Warm optical dissolve veil as transition completes into hero painting
    float bloom = smoothstep(0.86, 1.0, p);
    col = mix(col, vec3(0.89, 0.67, 0.51), bloom * 0.85);
    float grain = (hash21(gl_FragCoord.xy + u_time * 19.0) - 0.5) * 0.025;
    outColor = vec4(clamp(col + grain, 0.0, 1.0), 1.0);
    return;
  }

  // Distance to portal opening plane z = 0
  float tPortalPlane = (rd.z < -0.0001) ? (-ro.z / rd.z) : 1e6;
  bool hitsPortalPlane = false;
  if (tPortalPlane > 0.0 && tPortalPlane < 40.0) {
    vec3 hp = ro + rd * tPortalPlane;
    if (abs(hp.x) < 1.25 && hp.y > 0.0 && hp.y < 4.45) {
      hitsPortalPlane = true;
    }
  }

  // Primary Raymarch
  float t = 0.0;
  float mat = -1.0;
  float maxDist = hitsPortalPlane ? (tPortalPlane + 0.02) : 48.0;
  for (int i = 0; i < 68; i++) {
    vec3 pos = ro + rd * t;
    vec2 h = mapScene(pos);
    if (h.x < 0.0025) {
      mat = h.y;
      break;
    }
    t += h.x * 0.92;
    if (t > maxDist) break;
  }

  vec3 col;
  // If ray passed through the portal doorway without hitting gate/stairs before z=0, render the ocean+cloud portal world!
  if (hitsPortalPlane && (mat < 0.0 || t > tPortalPlane)) {
    col = renderPortalWorld(rd, portalHorizonY);
    // Delicate bevel light rim right inside the doorway jambs
    vec3 hp = ro + rd * tPortalPlane;
    float edgeX = 1.25 - abs(hp.x);
    float edgeY = min(hp.y, 4.45 - hp.y);
    float rim = exp(-min(edgeX, edgeY) * 14.0) * 0.22;
    col = mix(col, vec3(0.95, 0.86, 0.76), rim);
  } else if (mat < 0.0) {
    col = renderDesertSky(rd);
  } else {
    vec3 pos = ro + rd * t;
    vec3 nor = calcNormal(pos);
    vec3 sunDir = normalize(vec3(-0.62, 0.44, 0.65));

    // Travertine procedural bump
    if (mat < 2.5) {
      float vein = fbm3(pos * vec3(2.4, 5.2, 2.4));
      nor = normalize(nor + vec3(vein - 0.5, (vein - 0.5) * 0.5, vein - 0.5) * 0.14);
    }

    float diff = max(dot(nor, sunDir), 0.0);
    float sh = (mat < 4.5) ? calcShadow(pos + nor * 0.01, sunDir) : 1.0;
    float ao = (mat < 3.5) ? calcAO(pos, nor) : 1.0;
    float backBounce = max(dot(nor, normalize(vec3(0.4, -0.7, -0.3))), 0.0);
    float skyAmb = 0.5 + 0.5 * nor.y;

    vec3 baseCol = vec3(0.8);
    if (mat < 1.5) {
      // Sculpted Travertine Gate
      float tex = fbm3(pos * vec3(1.8, 3.6, 1.8));
      baseCol = mix(vec3(0.79, 0.63, 0.48), vec3(0.95, 0.86, 0.72), tex);
      // Chiseled mitered stone seams on gate corners
      float seam = smoothstep(0.03, 0.0, abs(abs(pos.x) - (pos.y - 3.23)));
      baseCol *= mix(1.0, 0.82, seam * step(4.35, pos.y));
    } else if (mat < 2.5) {
      // Ascending Stone Staircase
      float grain = fbm3(pos * vec3(2.8, 4.5, 2.8));
      baseCol = mix(vec3(0.74, 0.57, 0.44), vec3(0.93, 0.83, 0.69), grain);
    } else if (mat < 3.5) {
      // Warm Burnt-Ochre Desert Floor
      float tex = fbm2(pos.xz * 0.85);
      baseCol = mix(vec3(0.58, 0.21, 0.11), vec3(0.80, 0.39, 0.19), tex);
    } else if (mat < 4.5) {
      // Levitating Terracotta Planetary Sphere
      float mottling = fbm3(pos * 1.1);
      baseCol = mix(vec3(0.55, 0.20, 0.09), vec3(0.89, 0.45, 0.21), mottling);
      float rim = pow(1.0 - max(dot(nor, -rd), 0.0), 3.0);
      baseCol += vec3(0.32, 0.15, 0.08) * rim;
    } else {
      // Far horizon twin gates
      baseCol = vec3(0.68, 0.44, 0.35);
    }

    vec3 sunCol = vec3(1.08, 0.90, 0.68) * diff * mix(0.24, 1.0, sh);
    vec3 ambCol = vec3(0.55, 0.35, 0.28) * skyAmb * 0.55 + vec3(0.65, 0.31, 0.17) * backBounce * 0.26;
    col = baseCol * (sunCol + ambCol) * ao;

    // Warm atmospheric desert fog
    float fogT = 1.0 - exp(-0.0014 * t * t);
    vec3 fogCol = vec3(0.86, 0.58, 0.39);
    col = mix(col, fogCol, clamp(fogT, 0.0, 0.88));
  }

  // Subtle warm filmic tone map + vignette + painterly analog grain
  col = col / (col + vec3(0.75)) * 1.28;
  col = pow(clamp(col, 0.0, 1.0), vec3(0.94));
  float vig = 1.0 - 0.24 * dot(uv, uv);
  col *= clamp(vig, 0.68, 1.0);
  float grain = (hash21(gl_FragCoord.xy + u_time * 17.0) - 0.5) * 0.024;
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
) {
  const p = Math.min(1, Math.max(0, progress));
  const scale = 1 + p * p * 1.9;
  const cx = width * 0.5;
  const cy = height * (0.48 - p * 0.03);

  const sky = ctx.createLinearGradient(0, 0, 0, height);
  sky.addColorStop(0, "#b96e52");
  sky.addColorStop(0.55, "#d98f61");
  sky.addColorStop(1, "#a74423");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, width, height);

  // Terracotta orb
  ctx.beginPath();
  ctx.arc(cx + width * 0.25 * scale, cy - height * 0.22 * scale, Math.min(width, height) * 0.14 * scale, 0, Math.PI * 2);
  ctx.fillStyle = "#c95a2b";
  ctx.fill();

  // Monumental gate frame + portal inside
  const gw = Math.min(width, height) * 0.22 * scale;
  const gh = gw * 1.72;
  const gx = cx - gw * 0.5;
  const gy = cy - gh * 0.42;

  ctx.fillStyle = "#4852a4";
  ctx.fillRect(gx, gy, gw, gh);
  ctx.fillStyle = "#174873";
  ctx.fillRect(gx, gy + gh * 0.58, gw, gh * 0.42);
  ctx.strokeStyle = "#e6cfa9";
  ctx.lineWidth = Math.max(18, gw * 0.26);
  ctx.strokeRect(gx - ctx.lineWidth * 0.35, gy - ctx.lineWidth * 0.35, gw + ctx.lineWidth * 0.7, gh + ctx.lineWidth * 0.35);

  // Ascending steps
  for (let i = 14; i >= 0; i--) {
    const k = i / 14;
    const sw = gw * (0.55 + k * 0.45);
    const sh = Math.max(6, gh * 0.04);
    const sx = cx - sw * 0.5 - k * width * 0.16 * (1 - p);
    const sy = gy + gh + k * height * 0.42;
    ctx.fillStyle = i % 2 === 0 ? "#ebd8b9" : "#dfcaa6";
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
    const fallbackCtx = !program ? canvas.getContext("2d") : null;

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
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
        if (uRes) gl.uniform2f(uRes, canvas.width, canvas.height);
        if (uTime) gl.uniform1f(uTime, now * 0.001);
        if (uProgress) gl.uniform1f(uProgress, p);
        if (uPointer) gl.uniform2f(uPointer, smoothPx, smoothPy);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      } else if (fallbackCtx) {
        renderFallbackCanvas(fallbackCtx, canvas.width, canvas.height, p);
      }

      if (frozenProgress === null && p >= 1 && !exitingRef.current) {
        finishGate();
        return;
      }
      if (frozenProgress === null) {
        rafId = window.requestAnimationFrame(renderFrame);
      }
    };

    rafId = window.requestAnimationFrame(renderFrame);

    // Store finish callback so Skip button can trigger it safely
    skipHandlerRef.current = finishGate;

    return () => {
      closed = true;
      skipHandlerRef.current = null;
      if (rafId) window.cancelAnimationFrame(rafId);
      if (dissolveTimer) window.clearTimeout(dissolveTimer);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("resize", resize);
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
