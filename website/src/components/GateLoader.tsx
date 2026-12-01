import { useEffect, useRef, useState } from "react";

interface GateLoaderProps {
  replayKey?: number;
}

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

interface CamState {
  x: number;
  y: number;
  z: number;
  yaw: number;
  pitch: number;
  focal: number;
  cx: number;
  cy: number;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function easeInOutCubic(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function projectPoint(p: Vec3, cam: CamState): { x: number; y: number; z: number } | null {
  const dx = p.x - cam.x;
  const dy = p.y - cam.y;
  const dz = p.z - cam.z;

  const cosY = Math.cos(cam.yaw);
  const sinY = Math.sin(cam.yaw);
  const x1 = dx * cosY - dz * sinY;
  const z1 = dx * sinY + dz * cosY;

  const cosP = Math.cos(cam.pitch);
  const sinP = Math.sin(cam.pitch);
  const y2 = dy * cosP - z1 * sinP;
  const z2 = dy * sinP + z1 * cosP;

  if (z2 <= 0.15) return null;
  const scale = cam.focal / z2;
  return {
    x: cam.cx + x1 * scale,
    y: cam.cy - y2 * scale,
    z: z2,
  };
}

function drawQuad(
  ctx: CanvasRenderingContext2D,
  pts: Vec3[],
  cam: CamState,
  fillStyle: string,
  strokeStyle?: string,
): void {
  const projected = pts.map((p) => projectPoint(p, cam));
  if (projected.some((p) => p === null)) return;
  const valid = projected as { x: number; y: number; z: number }[];
  ctx.beginPath();
  ctx.moveTo(valid[0].x, valid[0].y);
  for (let i = 1; i < valid.length; i += 1) {
    ctx.lineTo(valid[i].x, valid[i].y);
  }
  ctx.closePath();
  ctx.fillStyle = fillStyle;
  ctx.fill();
  if (strokeStyle) {
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = 0.8;
    ctx.stroke();
  }
}

function drawBox3D(
  ctx: CanvasRenderingContext2D,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
  minZ: number,
  maxZ: number,
  cam: CamState,
  colors: {
    top: string;
    front: string;
    left: string;
    right: string;
    bottom?: string;
    stroke?: string;
  },
): void {
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;

  const faces: Array<{ pts: Vec3[]; fill: string; normal: Vec3; center: Vec3 }> = [
    {
      // Front face (facing camera at -Z)
      pts: [
        { x: minX, y: minY, z: minZ },
        { x: maxX, y: minY, z: minZ },
        { x: maxX, y: maxY, z: minZ },
        { x: minX, y: maxY, z: minZ },
      ],
      fill: colors.front,
      normal: { x: 0, y: 0, z: -1 },
      center: { x: cx, y: cy, z: minZ },
    },
    {
      // Top face (+Y)
      pts: [
        { x: minX, y: maxY, z: minZ },
        { x: maxX, y: maxY, z: minZ },
        { x: maxX, y: maxY, z: maxZ },
        { x: minX, y: maxY, z: maxZ },
      ],
      fill: colors.top,
      normal: { x: 0, y: 1, z: 0 },
      center: { x: cx, y: maxY, z: cz },
    },
    {
      // Left face (-X)
      pts: [
        { x: minX, y: minY, z: maxZ },
        { x: minX, y: minY, z: minZ },
        { x: minX, y: maxY, z: minZ },
        { x: minX, y: maxY, z: maxZ },
      ],
      fill: colors.left,
      normal: { x: -1, y: 0, z: 0 },
      center: { x: minX, y: cy, z: cz },
    },
    {
      // Right face (+X)
      pts: [
        { x: maxX, y: minY, z: minZ },
        { x: maxX, y: minY, z: maxZ },
        { x: maxX, y: maxY, z: maxZ },
        { x: maxX, y: maxY, z: minZ },
      ],
      fill: colors.right,
      normal: { x: 1, y: 0, z: 0 },
      center: { x: maxX, y: cy, z: cz },
    },
  ];

  if (colors.bottom) {
    faces.push({
      pts: [
        { x: minX, y: minY, z: maxZ },
        { x: maxX, y: minY, z: maxZ },
        { x: maxX, y: minY, z: minZ },
        { x: minX, y: minY, z: minZ },
      ],
      fill: colors.bottom,
      normal: { x: 0, y: -1, z: 0 },
      center: { x: cx, y: minY, z: cz },
    });
  }

  const visible = faces.filter((face) => {
    const vx = cam.x - face.center.x;
    const vy = cam.y - face.center.y;
    const vz = cam.z - face.center.z;
    return vx * face.normal.x + vy * face.normal.y + vz * face.normal.z > 0;
  });

  visible.sort((a, b) => {
    const da =
      (a.center.x - cam.x) ** 2 + (a.center.y - cam.y) ** 2 + (a.center.z - cam.z) ** 2;
    const db =
      (b.center.x - cam.x) ** 2 + (b.center.y - cam.y) ** 2 + (b.center.z - cam.z) ** 2;
    return db - da;
  });

  for (const face of visible) {
    drawQuad(ctx, face.pts, cam, face.fill, colors.stroke);
  }
}

export function GateLoader({ replayKey = 0 }: GateLoaderProps) {
  const [visible, setVisible] = useState(false);
  const [exiting, setExiting] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const pointerRef = useRef({ x: 0, y: 0 });
  const skipRef = useRef<() => void>(() => {});

  useEffect(() => {
    if (typeof window === "undefined") return;
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    if (reduced) return;

    setVisible(true);
    setExiting(false);
    setProgressPct(0);

    const canvas = canvasRef.current;
    let rafId = 0;
    let exitTimer = 0;
    let closed = false;
    const durationMs = 2450;
    const startTime = performance.now();

    const finishLoader = () => {
      if (closed) return;
      closed = true;
      setProgressPct(100);
      setExiting(true);
      exitTimer = window.setTimeout(() => {
        setVisible(false);
      }, 480);
    };

    skipRef.current = finishLoader;

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") finishLoader();
    };
    const onPointerMove = (event: PointerEvent) => {
      pointerRef.current.x = (event.clientX / Math.max(1, window.innerWidth) - 0.5) * 2;
      pointerRef.current.y = (event.clientY / Math.max(1, window.innerHeight) - 0.5) * 2;
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("pointermove", onPointerMove, { passive: true });

    const renderFrame = (now: number) => {
      const targetCanvas = canvasRef.current || canvas;
      if (!targetCanvas || closed) return;
      const ctx = targetCanvas.getContext("2d");
      if (!ctx) return;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const width = window.innerWidth;
      const height = window.innerHeight;
      if (targetCanvas.width !== Math.floor(width * dpr) || targetCanvas.height !== Math.floor(height * dpr)) {
        targetCanvas.width = Math.floor(width * dpr);
        targetCanvas.height = Math.floor(height * dpr);
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const rawT = clamp((now - startTime) / durationMs, 0, 1);
      setProgressPct(Math.round(rawT * 100));
      const t = easeInOutCubic(rawT);

      // Camera starts near bottom of the endless stairs and ascends into the monumental gate
      const gateZ = 24.0;
      const gateOpeningW = 4.6;
      const gatePillarW = 1.45;
      const gateOpeningH = 10.6;
      const gateTopH = 12.6;
      const gateDepth = 2.0;

      // Staircase runs along X/Y/Z from foreground left up to the threshold of the gate
      const camX = -5.6 * (1 - clamp(t * 1.18, 0, 1)) + pointerRef.current.x * 0.42;
      const camY = 1.7 + 4.35 * easeInOutCubic(clamp(t * 0.92, 0, 1)) + pointerRef.current.y * -0.18;
      const camZ = -2.5 + t * (gateZ + 1.8);
      const yaw = 0.24 * (1 - clamp(t * 1.3, 0, 1)) + pointerRef.current.x * -0.04;
      const pitch = 0.06 * (1 - t) + pointerRef.current.y * 0.025;

      const cam: CamState = {
        x: camX,
        y: camY,
        z: camZ,
        yaw,
        pitch,
        focal: Math.max(width, height) * 0.88,
        cx: width * 0.5,
        cy: height * 0.54,
      };

      // Sky & desert backdrop matching dream-desert.webp
      const horizonPt = projectPoint({ x: cam.x, y: 0.4, z: cam.z + 200 }, cam);
      const horizonY = horizonPt ? clamp(horizonPt.y, height * 0.35, height * 0.72) : height * 0.6;

      ctx.fillStyle = "#dfa175";
      ctx.fillRect(0, 0, width, horizonY);
      ctx.fillStyle = "#e6b488";
      ctx.fillRect(0, horizonY - height * 0.12, width, height * 0.12);

      // Distant mountains along horizon
      ctx.fillStyle = "#bc6c4a";
      ctx.beginPath();
      ctx.moveTo(0, horizonY);
      const ridgePoints = [0, 0.14, 0.28, 0.41, 0.55, 0.69, 0.83, 1];
      const ridgeHeights = [18, 32, 14, 26, 12, 34, 22, 16];
      for (let i = 0; i < ridgePoints.length; i += 1) {
        ctx.lineTo(width * ridgePoints[i], horizonY - ridgeHeights[i]);
      }
      ctx.lineTo(width, horizonY);
      ctx.closePath();
      ctx.fill();

      // Desert ground plane
      ctx.fillStyle = "#9d3a1f";
      ctx.fillRect(0, horizonY, width, height - horizonY);
      ctx.fillStyle = "#842e18";
      ctx.fillRect(0, horizonY + (height - horizonY) * 0.36, width, (height - horizonY) * 0.64);

      // Twin distant mini-gates on the horizon
      for (const gx of [-22, 24]) {
        const gp = projectPoint({ x: gx, y: 0, z: 68 }, cam);
        if (gp) {
          const gw = 16;
          const gh = 26;
          ctx.fillStyle = "#8f513b";
          ctx.fillRect(gp.x - gw * 0.5, gp.y - gh, 3.5, gh);
          ctx.fillRect(gp.x + gw * 0.5 - 3.5, gp.y - gh, 3.5, gh);
          ctx.fillRect(gp.x - gw * 0.5, gp.y - gh, gw, 4);
        }
      }

      // Levitating 3D terracotta orb behind upper-right of the gate
      const sunCenter = projectPoint({ x: 5.9, y: 11.4, z: gateZ + 6.5 }, cam);
      if (sunCenter) {
        const sunEdge = projectPoint({ x: 5.9 + 3.05, y: 11.4, z: gateZ + 6.5 }, cam);
        const radius = sunEdge ? Math.max(12, Math.abs(sunEdge.x - sunCenter.x)) : 90;

        ctx.save();
        ctx.beginPath();
        ctx.arc(sunCenter.x, sunCenter.y, radius, 0, Math.PI * 2);
        ctx.fillStyle = "#bf4f2c";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(sunCenter.x - radius * 0.16, sunCenter.y - radius * 0.14, radius * 0.88, 0, Math.PI * 2);
        ctx.fillStyle = "#cf6239";
        ctx.fill();
        ctx.restore();
      }

      // Cast shadow of the monumental gate across the desert ground
      drawQuad(
        ctx,
        [
          { x: -gateOpeningW * 0.5 - gatePillarW, y: 0.01, z: gateZ },
          { x: gateOpeningW * 0.5 + gatePillarW, y: 0.01, z: gateZ },
          { x: gateOpeningW * 0.5 + gatePillarW + 10.5, y: 0.01, z: gateZ - 4.2 },
          { x: -gateOpeningW * 0.5 - gatePillarW + 10.5, y: 0.01, z: gateZ - 4.2 },
        ],
        cam,
        "rgb(58 18 11 / 46%)",
      );

      // Endless 3D ascending stone staircase leading from foreground to gate threshold
      const numSteps = 44;
      for (let i = 0; i < numSteps; i += 1) {
        const frac = i / (numSteps - 1);
        const stepZ = -1.5 + frac * (gateZ - 0.6);
        const stepX = -6.8 * (1 - frac) + -0.8 * frac;
        const stepY = 0.0 + frac * 4.8;
        const stepW = 1.9 - frac * 0.45;
        const stepH = 0.24;
        const stepD = 0.72;

        if (stepZ < cam.z + 0.35) continue;

        // Cast step shadow onto desert floor
        drawQuad(
          ctx,
          [
            { x: stepX - stepW * 0.5, y: 0.01, z: stepZ },
            { x: stepX + stepW * 0.5, y: 0.01, z: stepZ },
            { x: stepX + stepW * 0.5 + 1.2 + frac * 2.2, y: 0.01, z: stepZ + stepD },
            { x: stepX - stepW * 0.5 + 1.2 + frac * 2.2, y: 0.01, z: stepZ + stepD },
          ],
          cam,
          "rgb(68 23 14 / 32%)",
        );

        drawBox3D(
          ctx,
          stepX - stepW * 0.5,
          stepX + stepW * 0.5,
          stepY,
          stepY + stepH,
          stepZ,
          stepZ + stepD,
          cam,
          {
            top: "#efe2cb",
            front: "#d8bfa1",
            left: "#cab093",
            right: "#9f8268",
            stroke: "rgb(79 58 44 / 24%)",
          },
        );
      }

      // Ocean + Cloud Portal inside the 3D gate aperture (drawn inside projected aperture quad)
      const pBL = projectPoint({ x: -gateOpeningW * 0.5, y: 0, z: gateZ }, cam);
      const pBR = projectPoint({ x: gateOpeningW * 0.5, y: 0, z: gateZ }, cam);
      const pTR = projectPoint({ x: gateOpeningW * 0.5, y: gateOpeningH, z: gateZ }, cam);
      const pTL = projectPoint({ x: -gateOpeningW * 0.5, y: gateOpeningH, z: gateZ }, cam);

      if (pBL && pBR && pTR && pTL) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(pBL.x, pBL.y);
        ctx.lineTo(pBR.x, pBR.y);
        ctx.lineTo(pTR.x, pTR.y);
        ctx.lineTo(pTL.x, pTL.y);
        ctx.closePath();
        ctx.clip();

        const minPx = Math.min(pBL.x, pTL.x);
        const maxPx = Math.max(pBR.x, pTR.x);
        const minPy = Math.min(pTL.y, pTR.y);
        const maxPy = Math.max(pBL.y, pBR.y);
        const pw = maxPx - minPx;
        const ph = maxPy - minPy;
        const seaSplitY = minPy + ph * 0.62;

        // Portal sky
        ctx.fillStyle = "#8a85bf";
        ctx.fillRect(minPx - 4, minPy - 4, pw + 8, ph * 0.65);

        // Portal sunlit cumulus cloud
        const cloudDrift = Math.sin(now * 0.0012) * pw * 0.03;
        const cxCloud = minPx + pw * 0.52 + cloudDrift;
        const cyCloud = minPy + ph * 0.42;
        ctx.fillStyle = "#f2e5dc";
        ctx.beginPath();
        ctx.arc(cxCloud, cyCloud, pw * 0.16, 0, Math.PI * 2);
        ctx.arc(cxCloud - pw * 0.12, cyCloud + ph * 0.05, pw * 0.12, 0, Math.PI * 2);
        ctx.arc(cxCloud + pw * 0.13, cyCloud + ph * 0.04, pw * 0.13, 0, Math.PI * 2);
        ctx.arc(cxCloud, cyCloud - ph * 0.09, pw * 0.14, 0, Math.PI * 2);
        ctx.fill();

        // Portal cobalt ocean
        ctx.fillStyle = "#1b4b84";
        ctx.fillRect(minPx - 4, seaSplitY, pw + 8, ph * 0.45);
        ctx.strokeStyle = "rgb(174 205 236 / 45%)";
        ctx.lineWidth = 1.2;
        for (let w = 0; w < 9; w += 1) {
          const wy = seaSplitY + (w + 1) * (ph * 0.04);
          const waveShift = Math.sin(now * 0.004 + w) * pw * 0.05;
          ctx.beginPath();
          ctx.moveTo(minPx + pw * 0.12 + waveShift, wy);
          ctx.lineTo(maxPx - pw * 0.12 + waveShift, wy);
          ctx.stroke();
        }
        ctx.restore();
      }

      // 3D Monumental Limestone Gate (Left pillar, Right pillar, Top lintel)
      const travertine = {
        top: "#f0e1c6",
        front: "#e6d2b4",
        left: "#d9c2a2",
        right: "#9c7c63",
        bottom: "#856750",
        stroke: "rgb(66 47 35 / 28%)",
      };

      // Left pillar
      drawBox3D(
        ctx,
        -gateOpeningW * 0.5 - gatePillarW,
        -gateOpeningW * 0.5,
        0,
        gateTopH,
        gateZ,
        gateZ + gateDepth,
        cam,
        travertine,
      );
      // Right pillar
      drawBox3D(
        ctx,
        gateOpeningW * 0.5,
        gateOpeningW * 0.5 + gatePillarW,
        0,
        gateTopH,
        gateZ,
        gateZ + gateDepth,
        cam,
        travertine,
      );
      // Top lintel
      drawBox3D(
        ctx,
        -gateOpeningW * 0.5 - gatePillarW,
        gateOpeningW * 0.5 + gatePillarW,
        gateOpeningH,
        gateTopH,
        gateZ,
        gateZ + gateDepth,
        cam,
        travertine,
      );

      if (rawT >= 1) {
        finishLoader();
        return;
      }

      rafId = window.requestAnimationFrame(renderFrame);
    };

    rafId = window.requestAnimationFrame(renderFrame);

    return () => {
      window.cancelAnimationFrame(rafId);
      window.clearTimeout(exitTimer);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("pointermove", onPointerMove);
    };
  }, [replayKey]);

  if (!visible) return null;

  return (
    <div
      className={`gate-loader${exiting ? " is-exiting" : ""}`}
      role="dialog"
      aria-modal="true"
      aria-label="Entering Lucid Machines"
    >
      <canvas ref={canvasRef} className="gate-loader-canvas" />
      <div className="gate-loader-chrome">
        <span className="gate-loader-brand">Lucid Machines · Threshold</span>
        <button
          type="button"
          className="gate-loader-skip"
          onClick={() => skipRef.current()}
        >
          Enter site
        </button>
      </div>
      <div className="gate-loader-footer">
        <span className="gate-loader-caption">Ascending the gate, into a new light.</span>
        <span className="gate-loader-meter">{String(progressPct).padStart(2, "0")}%</span>
      </div>
    </div>
  );
}
