import { useEffect, useRef, useState } from "react";
import { canvasScale, frameClock } from "./canvasBudget";

interface HeroCanvasProps {
  refracted: boolean;
  onTransitioningChange?: (transitioning: boolean) => void;
}

const TRANSITION_MS = 920;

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
uniform float u_scroll;
uniform vec2 u_pointer;
uniform sampler2D u_desert;
uniform sampler2D u_sky;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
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

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 m = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 4; i++) {
    v += a * noise2(p);
    p = m * p * 2.02;
    a *= 0.5;
  }
  return v;
}

float sdBox2(vec2 p, vec2 b) {
  vec2 d = abs(p) - b;
  return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
}

float sdSeg(vec2 p, vec2 a, vec2 b) {
  vec2 pa = p - a;
  vec2 ba = b - a;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
  return length(pa - ba * h);
}

vec2 coverUv(vec2 fragUv, float posX, float scaleFactor) {
  float screenX = fragUv.x;
  float screenY = 1.0 - fragUv.y;
  float sx = (screenX - 0.5) / scaleFactor + 0.5;
  float sy = (screenY - 0.5) / scaleFactor + 0.5 - u_scroll * 0.07;

  float viewAspect = u_res.x / max(u_res.y, 1.0);
  const float imgAspect = 1536.0 / 864.0;
  vec2 texUv;
  if (viewAspect < imgAspect) {
    float visW = viewAspect / imgAspect;
    texUv = vec2(posX * (1.0 - visW) + sx * visW, sy);
  } else {
    float visH = imgAspect / viewAspect;
    texUv = vec2(sx, 0.50 * (1.0 - visH) + sy * visH);
  }
  return clamp(texUv, 0.002, 0.998);
}

float depthDesert(vec2 uv) {
  float d = 0.10;
  // Foreground desert floor
  float floorD = smoothstep(0.66, 0.98, uv.y);
  d = mix(d, 0.88, floorD);
  // Diagonal staircase corridor (broad C1 feathering so UV bends smoothly)
  float stairDist = sdSeg(uv, vec2(0.22, 0.89), vec2(0.55, 0.25));
  float stairMask = 1.0 - smoothstep(0.03, 0.14, stairDist);
  float stairDepth = mix(0.72, 0.48, smoothstep(0.89, 0.25, uv.y));
  d = max(d, stairMask * stairDepth);
  // Terracotta planet
  float orbDist = length((uv - vec2(0.842, 0.215)) * vec2(1.78, 1.0));
  d = mix(d, 0.42, 1.0 - smoothstep(0.11, 0.24, orbDist));
  // Monumental stone gate frame
  float outerGate = sdBox2(uv - vec2(0.662, 0.495), vec2(0.095, 0.295));
  d = mix(d, 0.68, 1.0 - smoothstep(-0.04, 0.11, outerGate));
  // Soft doorway recess
  float innerDoor = sdBox2(uv - vec2(0.662, 0.530), vec2(0.044, 0.235));
  d = mix(d, 0.18, 1.0 - smoothstep(-0.03, 0.09, innerDoor));
  return d;
}

float depthSky(vec2 uv) {
  float d = 0.12;
  // Lavender tiled terrace
  d = mix(d, 0.88, smoothstep(0.62, 0.98, uv.y));
  // Foreground clouds & orb
  float orbDist = length((uv - vec2(0.14, 0.27)) * vec2(1.78, 1.0));
  d = mix(d, 0.50, 1.0 - smoothstep(0.03, 0.13, orbDist));
  // Curved arch outer frame
  float outerArch = sdBox2(uv - vec2(0.690, 0.415), vec2(0.155, 0.365));
  d = mix(d, 0.68, 1.0 - smoothstep(-0.04, 0.12, outerArch));
  // Soft arch ocean + spiral stairs recess
  float innerArch = sdBox2(uv - vec2(0.690, 0.435), vec2(0.098, 0.335));
  d = mix(d, 0.20, 1.0 - smoothstep(-0.03, 0.10, innerArch));
  return d;
}

vec3 texDesertAlive(vec2 uv, float t) {
  float mx = smoothstep(0.616, 0.624, uv.x) * (1.0 - smoothstep(0.700, 0.708, uv.x));
  float my = smoothstep(0.598, 0.608, uv.y) * (1.0 - smoothstep(0.760, 0.768, uv.y));
  float seaMask = mx * my;

  float w1 = sin(uv.y * 115.0 - t * 2.1 + uv.x * 18.0);
  float w2 = sin(uv.y * 205.0 - t * 3.2 - uv.x * 26.0);
  float ripple = (w1 + 0.5 * w2) * 0.0014 * seaMask;
  vec2 suv = clamp(uv + vec2(ripple, ripple * 0.45), 0.002, 0.998);

  vec3 col = texture(u_desert, suv).rgb;
  float glint = pow(max(0.0, w1 * 0.55 + w2 * 0.45), 3.0) * exp(-abs(uv.x - 0.662) * 32.0);
  col += vec3(0.92, 0.95, 1.0) * glint * 0.085 * seaMask;
  float sunPulse = 0.5 + 0.5 * sin(t * 0.65);
  vec2 orbDelta = (uv - vec2(0.842, 0.215)) * vec2(1.78, 1.0);
  col += vec3(0.98, 0.76, 0.52) * exp(-dot(orbDelta, orbDelta) * 18.0) * 0.045 * sunPulse;
  return col;
}

vec3 texSkyAlive(vec2 uv, float t) {
  float mx = smoothstep(0.593, 0.603, uv.x) * (1.0 - smoothstep(0.778, 0.788, uv.x));
  float my = smoothstep(0.576, 0.586, uv.y) * (1.0 - smoothstep(0.752, 0.762, uv.y));
  float boxMask = mx * my;

  vec3 baseCol = texture(u_sky, uv).rgb;
  float waterMask = boxMask * smoothstep(0.01, 0.14, baseCol.b - baseCol.r);

  float w1 = sin(uv.y * 105.0 - t * 1.9 + uv.x * 15.0);
  float w2 = sin(uv.y * 185.0 - t * 2.8 - uv.x * 22.0);
  float ripple = (w1 + 0.5 * w2) * 0.0014 * waterMask;
  vec2 suv = clamp(uv + vec2(ripple, ripple * 0.45), 0.002, 0.998);

  vec3 col = mix(baseCol, texture(u_sky, suv).rgb, waterMask);
  float glint = pow(max(0.0, w1 * 0.5 + w2 * 0.5), 3.0) * exp(-abs(uv.x - 0.658) * 28.0);
  col += vec3(1.0, 0.78, 0.48) * glint * 0.095 * waterMask;
  float sunPulse = 0.5 + 0.5 * sin(t * 0.6 + 1.2);
  vec2 sunsetDelta = (uv - vec2(0.658, 0.555)) * vec2(1.78, 1.0);
  col += vec3(1.0, 0.80, 0.54) * exp(-dot(sunsetDelta, sunsetDelta) * 28.0) * 0.045 * sunPulse * boxMask;
  return col;
}

vec3 sampleDesertChroma(vec2 uv, vec2 ca, float t) {
  if (dot(ca, ca) < 1e-9) return texDesertAlive(uv, t);
  float r = texDesertAlive(clamp(uv + ca, 0.002, 0.998), t).r;
  float g = texDesertAlive(uv, t).g;
  float b = texDesertAlive(clamp(uv - ca, 0.002, 0.998), t).b;
  return vec3(r, g, b);
}

vec3 sampleSkyChroma(vec2 uv, vec2 ca, float t) {
  if (dot(ca, ca) < 1e-9) return texSkyAlive(uv, t);
  float r = texSkyAlive(clamp(uv + ca, 0.002, 0.998), t).r;
  float g = texSkyAlive(uv, t).g;
  float b = texSkyAlive(clamp(uv - ca, 0.002, 0.998), t).b;
  return vec3(r, g, b);
}

vec3 subtleMotes(vec2 uv, float t) {
  vec3 acc = vec3(0.0);
  for (int layer = 0; layer < 2; layer++) {
    float fl = float(layer);
    float scale = 4.2 + fl * 3.1;
    vec2 flow = vec2(sin(t * 0.16 + fl * 2.1) * 0.10, -t * (0.045 + fl * 0.025));
    vec2 gp = uv * scale + flow + vec2(fl * 3.7, fl * 1.9);
    vec2 cell = floor(gp);
    vec2 f = fract(gp) - 0.5;
    float rnd = hash21(cell + fl * 19.0);
    if (rnd > 0.78) {
      vec2 jitter = vec2(hash21(cell + 2.3) - 0.5, hash21(cell + 6.7) - 0.5) * 0.5;
      float r = length(f - jitter);
      float rad = 0.018 + 0.02 * fract(rnd * 11.3);
      float glow = smoothstep(rad, 0.0, r);
      float twinkle = 0.45 + 0.55 * sin(t * (1.3 + fl * 0.6) + rnd * 31.0);
      acc += vec3(1.0, 0.90, 0.74) * glow * twinkle * (0.075 - fl * 0.02);
    }
  }
  return acc;
}

void main() {
  float p = clamp(u_progress, 0.0, 1.0);
  float mid = sin(p * 3.14159265);

  vec2 baseD = coverUv(v_uv, 0.58, 1.045);
  vec2 baseS = coverUv(v_uv, 0.58, 1.030);

  // Subtle 2.5D depth parallax
  float dD = depthDesert(baseD);
  float dS = depthSky(baseS);
  vec2 paraD = baseD - u_pointer * (dD - 0.42) * 0.0085;
  vec2 paraS = baseS - u_pointer * (dS - 0.42) * 0.0085;

  // Fast-path rest state when no transition is running
  if (p <= 0.0005) {
    vec3 col = texDesertAlive(clamp(paraD, 0.002, 0.998), u_time);
    col += subtleMotes(v_uv, u_time);
    outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    return;
  }
  if (p >= 0.9995) {
    vec3 col = texSkyAlive(clamp(paraS, 0.002, 0.998), u_time);
    col += subtleMotes(v_uv, u_time) * 0.85;
    outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    return;
  }

  // Lusion / Active Theory optical portal-warp between real paintings
  const vec2 focalD = vec2(0.662, 0.535);
  const vec2 focalS = vec2(0.690, 0.480);
  vec2 focalMix = mix(focalD, focalS, p);

  vec2 uvFrom = focalD + (paraD - focalD) / (1.0 + p * p * 1.45);
  vec2 uvTo   = focalS + (paraS - focalS) / (1.0 + (1.0 - p) * (1.0 - p) * 0.85);

  vec2 uvMid = mix(paraD, paraS, p);
  vec2 flow = vec2(
    fbm(uvMid * 4.5 + vec2(u_time * 0.15, 0.0)) - 0.5,
    fbm(uvMid * 4.5 + vec2(5.2, -u_time * 0.12)) - 0.5
  );
  vec2 radVec = uvMid - focalMix;
  vec2 radDir = radVec / max(length(radVec), 1e-4);

  vec2 disp = (flow * 0.032 + radDir * 0.018) * mid;
  uvFrom = clamp(uvFrom + disp, 0.002, 0.998);
  uvTo   = clamp(uvTo - disp * 0.65, 0.002, 0.998);

  vec2 ca = radDir * (0.0042 * mid * mid);
  vec3 colFrom = sampleDesertChroma(uvFrom, ca, u_time);
  vec3 colTo   = sampleSkyChroma(uvTo, ca * 0.8, u_time);

  // Expanding architectural portal aperture
  float apDist = length((uvMid - focalMix) * vec2(1.45, 0.88));
  float edgeNoise = (fbm(uvMid * 6.0 + vec2(u_time * 0.08)) - 0.5) * 0.12 * mid;
  float apField = apDist + edgeNoise;
  float radius = mix(-0.18, 1.42, p);
  float blendW = smoothstep(radius + 0.22, radius - 0.22, apField);

  vec3 col = mix(colFrom, colTo, blendW);

  // Delicate luminous refraction rim along the expanding portal boundary
  float rim = exp(-abs(apField - radius) * 14.0) * mid * 0.20;
  col += vec3(1.0, 0.91, 0.78) * rim;
  col += subtleMotes(v_uv, u_time);

  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    console.error("HeroCanvas shader compile error:", gl.getShaderInfoLog(shader));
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
    console.error("HeroCanvas program link error:", gl.getProgramInfoLog(prog));
    gl.deleteProgram(prog);
    return null;
  }
  return prog;
}

function createTextureFromImage(
  gl: WebGL2RenderingContext,
  unit: number,
  img: HTMLImageElement,
): WebGLTexture | null {
  const tex = gl.createTexture();
  if (!tex) return null;
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
  gl.generateMipmap(gl.TEXTURE_2D);
  return tex;
}

function smoothPortalEase(t: number): number {
  const x = Math.max(0, Math.min(1, t));
  const smooth = x * x * (3 - 2 * x);
  const cubicOut = 1 - Math.pow(1 - x, 3);
  return 0.35 * smooth + 0.65 * cubicOut;
}

export function HeroCanvas({ refracted, onTransitioningChange }: HeroCanvasProps) {
  const [ready, setReady] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const targetRef = useRef(refracted ? 1 : 0);
  const animFromRef = useRef(refracted ? 1 : 0);
  const animStartRef = useRef<number | null>(null);
  const progressRef = useRef(refracted ? 1 : 0);
  const onTransRef = useRef(onTransitioningChange);
  const triggerDrawRef = useRef<(() => void) | null>(null);
  onTransRef.current = onTransitioningChange;

  // Trigger smooth optical transition whenever refracted changes
  useEffect(() => {
    const nextTarget = refracted ? 1 : 0;
    if (nextTarget === targetRef.current) return;
    if (!triggerDrawRef.current) {
      // The CSS fallback has no render loop to finish a portal transition.
      targetRef.current = progressRef.current = nextTarget;
      return;
    }
    animFromRef.current = progressRef.current;
    targetRef.current = nextTarget;
    animStartRef.current = performance.now();
    onTransRef.current?.(true);
    triggerDrawRef.current?.();
  }, [refracted]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ?? false;
    if (reduced) return;

    const canvas = canvasRef.current;
    if (!canvas) return;

    const params = new URLSearchParams(window.location.search);
    const frozenParam = params.get("hero-t");
    const frozenProgress =
      frozenParam !== null && !Number.isNaN(Number(frozenParam))
        ? Math.max(0, Math.min(1, Number(frozenParam)))
        : null;

    const gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: "high-performance",
    });
    if (!gl) return;

    const program = createProgram(gl);
    if (!program) return;

    const vao = gl.createVertexArray();
    const uRes = gl.getUniformLocation(program, "u_res");
    const uTime = gl.getUniformLocation(program, "u_time");
    const uProgress = gl.getUniformLocation(program, "u_progress");
    const uScroll = gl.getUniformLocation(program, "u_scroll");
    const uPointer = gl.getUniformLocation(program, "u_pointer");
    const uDesert = gl.getUniformLocation(program, "u_desert");
    const uSky = gl.getUniformLocation(program, "u_sky");

    gl.useProgram(program);
    if (uDesert) gl.uniform1i(uDesert, 0);
    if (uSky) gl.uniform1i(uSky, 1);

    let closed = false;
    let rafId = 0;
    let desertTex: WebGLTexture | null = null;
    let skyTex: WebGLTexture | null = null;
    let bothLoaded = false;
    let painted = false;
    let inView = true;
    let targetPx = 0;
    let targetPy = 0;
    let smoothPx = 0;
    let smoothPy = 0;

    const frame = frameClock();
    let lastScroll = -1;
    let pendingW = 0;
    let pendingH = 0;
    let needsResize = false;

    const applyResize = () => {
      if (!needsResize) return;
      needsResize = false;
      if (pendingW > 0 && pendingH > 0 && (canvas.width !== pendingW || canvas.height !== pendingH)) {
        canvas.width = pendingW;
        canvas.height = pendingH;
        gl.viewport(0, 0, pendingW, pendingH);
      }
    };

    const resize = () => {
      const width = canvas.clientWidth || window.innerWidth;
      const height = canvas.clientHeight || window.innerHeight;
      // Both paintings are 1536 x 864. Supersampling them on a 4K screen
      // spends millions of extra shader invocations without adding detail.
      const dpr = canvasScale(width, height, window.devicePixelRatio, 1536 * 864);
      const w = Math.max(1, Math.floor(width * dpr));
      const h = Math.max(1, Math.floor(height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        pendingW = w;
        pendingH = h;
        needsResize = true;
        // Resize and paint atomically in the same task so the WebGL backbuffer
        // is never composited blank/black between resize and next rAF.
        if (bothLoaded && !closed && (frozenProgress !== null || (inView && !document.hidden))) {
          drawFrame(performance.now(), true);
        } else {
          applyResize();
        }
      }
    };

    const drawFrame = (now: number, force = false) => {
      if (!force) rafId = 0;
      if (closed || !bothLoaded || (frozenProgress === null && (!inView || document.hidden))) return;
      const scrollY = window.scrollY;
      const interacting = force || needsResize || animStartRef.current !== null || scrollY !== lastScroll ||
        Math.abs(targetPx - smoothPx) + Math.abs(targetPy - smoothPy) > 0.01;
      const elapsed = frame(now, interacting ? 60 : 24);
      if (!elapsed && !force && !needsResize && frozenProgress === null) {
        scheduleFrame();
        return;
      }
      applyResize();
      lastScroll = scrollY;

      if (frozenProgress !== null) {
        progressRef.current = frozenProgress;
      } else if (animStartRef.current !== null) {
        const rawT = Math.min(1, (now - animStartRef.current) / TRANSITION_MS);
        const eased = smoothPortalEase(rawT);
        progressRef.current =
          animFromRef.current + (targetRef.current - animFromRef.current) * eased;
        if (rawT >= 1) {
          progressRef.current = targetRef.current;
          animStartRef.current = null;
          onTransRef.current?.(false);
        }
      }

      const easing = 1 - Math.pow(0.93, (elapsed || 16) * 0.06);
      smoothPx += (targetPx - smoothPx) * easing;
      smoothPy += (targetPy - smoothPy) * easing;
      const scrollNorm = Math.min(1, Math.max(0, scrollY / Math.max(1, window.innerHeight)));

      gl.useProgram(program);
      if (vao) gl.bindVertexArray(vao);
      if (desertTex) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, desertTex);
      }
      if (skyTex) {
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, skyTex);
      }
      if (uRes) gl.uniform2f(uRes, canvas.width, canvas.height);
      if (uTime) gl.uniform1f(uTime, now * 0.001);
      if (uProgress) gl.uniform1f(uProgress, progressRef.current);
      if (uScroll) gl.uniform1f(uScroll, scrollNorm);
      if (uPointer) gl.uniform2f(uPointer, smoothPx, smoothPy);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (!painted) {
        painted = true;
        setReady(true);
      }

      if (!force) scheduleFrame();
    };

    const scheduleFrame = () => {
      if (
        !closed &&
        bothLoaded &&
        !rafId &&
        !document.hidden &&
        inView &&
        frozenProgress === null
      ) {
        rafId = window.requestAnimationFrame(drawFrame);
      }
    };
    resize();

    // Leave the CSS paintings and portal usable if the GPU context goes away.
    const onContextLost = () => {
      closed = true;
      triggerDrawRef.current = null;
      if (rafId) window.cancelAnimationFrame(rafId);
      animStartRef.current = null;
      onTransRef.current?.(false);
      setReady(false);
    };
    canvas.addEventListener("webglcontextlost", onContextLost);

    const desertImg = new Image();
    const skyImg = new Image();
    desertImg.decoding = "async";
    skyImg.decoding = "async";

    const tryCompleteLoad = () => {
      if (closed || bothLoaded) return;
      if (
        desertImg.complete &&
        desertImg.naturalWidth > 0 &&
        skyImg.complete &&
        skyImg.naturalWidth > 0
      ) {
        desertTex = createTextureFromImage(gl, 0, desertImg);
        skyTex = createTextureFromImage(gl, 1, skyImg);
        bothLoaded = true;
        if (frozenProgress !== null) drawFrame(performance.now());
        else {
          triggerDrawRef.current = scheduleFrame;
          scheduleFrame();
        }
      }
    };

    desertImg.addEventListener("load", tryCompleteLoad);
    skyImg.addEventListener("load", tryCompleteLoad);
    desertImg.src = "/dream-desert.webp";
    skyImg.src = "/dream-sky.webp";
    tryCompleteLoad();

    const onPointerMove = (ev: PointerEvent) => {
      if (!inView) return;
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const nx = ((ev.clientX - rect.left) / rect.width - 0.5) * 2;
      const ny = ((ev.clientY - rect.top) / rect.height - 0.5) * 2;
      targetPx = Math.max(-1, Math.min(1, nx));
      targetPy = Math.max(-1, Math.min(1, ny));
    };
    const onPointerLeave = () => {
      targetPx = 0;
      targetPy = 0;
    };
    const onVisibility = () => {
      if (!document.hidden) scheduleFrame();
    };

    const observer =
      typeof IntersectionObserver !== "undefined"
        ? new IntersectionObserver(
            (entries) => {
              inView = entries.some((e) => e.isIntersecting);
              if (inView) {
                scheduleFrame();
              } else {
                targetPx = 0;
                targetPy = 0;
                smoothPx = 0;
                smoothPy = 0;
              }
            },
            { threshold: 0.01 },
          )
        : null;
    observer?.observe(canvas);

    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(canvas);
    window.addEventListener("resize", resize, { passive: true });
    window.addEventListener("pointermove", onPointerMove, { passive: true });
    window.addEventListener("pointerleave", onPointerLeave, { passive: true });
    document.addEventListener("visibilitychange", onVisibility);

    return () => {
      closed = true;
      triggerDrawRef.current = null;
      canvas.removeEventListener("webglcontextlost", onContextLost);
      desertImg.removeEventListener("load", tryCompleteLoad);
      skyImg.removeEventListener("load", tryCompleteLoad);
      if (rafId) window.cancelAnimationFrame(rafId);
      observer?.disconnect();
      resizeObserver.disconnect();
      window.removeEventListener("resize", resize);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerleave", onPointerLeave);
      document.removeEventListener("visibilitychange", onVisibility);
      if (desertTex) gl.deleteTexture(desertTex);
      if (skyTex) gl.deleteTexture(skyTex);
      if (vao) gl.deleteVertexArray(vao);
      gl.deleteProgram(program);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      className={`hero-webgl-canvas${ready ? " is-ready" : ""}`}
      aria-hidden="true"
    />
  );
}
