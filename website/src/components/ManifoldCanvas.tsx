import { useEffect, useRef } from "react";
import { canvasScale, frameClock } from "./canvasBudget";

interface ManifoldCanvasProps {
  type: number;
  active?: boolean;
}

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

interface Projected {
  x: number;
  y: number;
  z: number;
  scale: number;
}

const INK = "#2b1f24";
const SEPIA = "#7a5544";
const VERMILION = "#a03b24";
const PAPER = "#ecdfc7";
const MONO_FONT = '500 10px "IBM Plex Mono", monospace';
const MONO_SMALL = '500 8.5px "IBM Plex Mono", monospace';

function rotProject(
  p: Vec3,
  yaw: number,
  pitch: number,
  cx: number,
  cy: number,
  scale: number,
  fov = 5.6,
): Projected {
  const cyaw = Math.cos(yaw);
  const syaw = Math.sin(yaw);
  const cpitch = Math.cos(pitch);
  const spitch = Math.sin(pitch);

  const x1 = p.x * cyaw - p.z * syaw;
  const z1 = p.x * syaw + p.z * cyaw;
  const y2 = p.y * cpitch - z1 * spitch;
  const z2 = p.y * spitch + z1 * cpitch;

  const persp = fov / Math.max(1.2, fov + z2);
  return {
    x: cx + x1 * scale * persp,
    y: cy - y2 * scale * persp,
    z: z2,
    scale: persp,
  };
}

function drawGridBackground(ctx: CanvasRenderingContext2D, w: number, h: number) {
  ctx.save();
  ctx.strokeStyle = "rgba(107, 52, 35, 0.085)";
  ctx.lineWidth = 1;
  const step = 24;
  ctx.beginPath();
  for (let x = step; x < w; x += step) {
    ctx.moveTo(x + 0.5, 10);
    ctx.lineTo(x + 0.5, h - 10);
  }
  for (let y = step; y < h; y += step) {
    ctx.moveTo(10, y + 0.5);
    ctx.lineTo(w - 10, y + 0.5);
  }
  ctx.stroke();
  ctx.restore();
}

function drawHudOverlay(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  topLeft: string,
  topRight: string,
  botLeft: string,
  botRight: string,
) {
  ctx.save();
  ctx.strokeStyle = "rgba(43, 31, 36, 0.28)";
  ctx.lineWidth = 1;
  const m = 12;
  ctx.beginPath();
  for (const [cx, cy] of [
    [m, m],
    [w - m, m],
    [m, h - m],
    [w - m, h - m],
  ]) {
    ctx.moveTo(cx - 4, cy);
    ctx.lineTo(cx + 4, cy);
    ctx.moveTo(cx, cy - 4);
    ctx.lineTo(cx, cy + 4);
  }
  ctx.stroke();

  ctx.font = MONO_FONT;
  ctx.fillStyle = SEPIA;
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  ctx.fillText(topLeft, 18, 12);

  ctx.textAlign = "right";
  ctx.fillStyle = VERMILION;
  ctx.fillText(topRight, w - 18, 12);

  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.fillStyle = INK;
  ctx.fillText(botLeft, 18, h - 10);

  ctx.textAlign = "right";
  ctx.fillStyle = SEPIA;
  ctx.fillText(botRight, w - 18, h - 10);
  ctx.restore();
}

function drawTriuneLattice(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  t: number,
  yaw: number,
  pitch: number,
) {
  drawGridBackground(ctx, w, h);

  ctx.save();
  ctx.beginPath();
  ctx.rect(14, 28, w - 28, h - 54);
  ctx.clip();

  const cx = w * 0.43;
  const cy = h * 0.53;
  const scale = Math.min(w, h) * 0.265;

  const layers = [
    { y: 1.05, label: "L2 · REFLEX", exitRatio: "31.3% EXIT", highlight: false },
    { y: 0.0, label: "L4 · LIMBIC", exitRatio: "28.4% EXIT", highlight: true },
    { y: -1.05, label: "L8 · CORTEX", exitRatio: "40.3% EXIT", highlight: false },
  ];

  const planeCorners: Vec3[] = [
    { x: -1.3, y: 0, z: -0.9 },
    { x: 1.3, y: 0, z: -0.9 },
    { x: 1.3, y: 0, z: 0.9 },
    { x: -1.3, y: 0, z: 0.9 },
  ];

  const sortedLayers = [...layers].sort((a, b) => {
    const za = rotProject({ x: 0, y: a.y, z: 0 }, yaw, pitch, cx, cy, scale).z;
    const zb = rotProject({ x: 0, y: b.y, z: 0 }, yaw, pitch, cx, cy, scale).z;
    return zb - za;
  });

  const nodes: { p: Vec3; expert: number; layerIdx: number }[] = [];
  for (let li = 0; li < layers.length; li++) {
    const ly = layers[li].y;
    for (let ei = 0; ei < 4; ei++) {
      const ang = (ei / 4) * Math.PI * 2 + 0.45;
      nodes.push({
        p: { x: Math.cos(ang) * 0.76, y: ly, z: Math.sin(ang) * 0.54 },
        expert: ei,
        layerIdx: li,
      });
    }
  }

  const callouts: { anchor: Projected; label: string; highlight: boolean; targetY: number }[] = [];

  for (const layer of sortedLayers) {
    const pts = planeCorners.map((c) =>
      rotProject({ x: c.x, y: layer.y, z: c.z }, yaw, pitch, cx, cy, scale),
    );
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < 4; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.closePath();
    ctx.fillStyle = layer.highlight ? "rgba(160, 59, 36, 0.08)" : "rgba(236, 223, 199, 0.72)";
    ctx.fill();
    ctx.strokeStyle = layer.highlight ? VERMILION : "rgba(43, 31, 36, 0.45)";
    ctx.lineWidth = layer.highlight ? 1.4 : 1;
    ctx.stroke();

    // GLA constant-state ring
    ctx.beginPath();
    for (let s = 0; s <= 32; s++) {
      const a = (s / 32) * Math.PI * 2;
      const gp = rotProject(
        { x: Math.cos(a) * 0.35, y: layer.y, z: Math.sin(a) * 0.27 },
        yaw,
        pitch,
        cx,
        cy,
        scale,
      );
      if (s === 0) ctx.moveTo(gp.x, gp.y);
      else ctx.lineTo(gp.x, gp.y);
    }
    ctx.strokeStyle = layer.highlight ? VERMILION : SEPIA;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Pick rightmost corner of this plane for a clean leader callout
    let rightPt = pts[0];
    for (let i = 1; i < pts.length; i++) {
      if (pts[i].x > rightPt.x) rightPt = pts[i];
    }
    const clampedY = Math.max(42, Math.min(h - 40, rightPt.y));
    callouts.push({
      anchor: rightPt,
      label: `${layer.label}  [${layer.exitRatio}]`,
      highlight: layer.highlight,
      targetY: clampedY,
    });
  }

  // De-overlap right-hand callout labels vertically (min 16px separation)
  callouts.sort((a, b) => a.targetY - b.targetY);
  for (let i = 1; i < callouts.length; i++) {
    if (callouts[i].targetY - callouts[i - 1].targetY < 16) {
      callouts[i].targetY = Math.min(h - 40, callouts[i - 1].targetY + 16);
    }
  }
  for (let i = callouts.length - 2; i >= 0; i--) {
    if (callouts[i + 1].targetY - callouts[i].targetY < 16) {
      callouts[i].targetY = Math.max(42, callouts[i + 1].targetY - 16);
    }
  }

  // Inter-layer sparse routing filaments + animated token pulses
  const activeRoute = Math.floor(t * 0.75) % 4;
  for (let i = 0; i < 4; i++) {
    const isSelected = i === activeRoute;
    const pTop = rotProject(nodes[i].p, yaw, pitch, cx, cy, scale);
    const pMid = rotProject(nodes[4 + ((i + 1) % 4)].p, yaw, pitch, cx, cy, scale);
    const pBot = rotProject(nodes[8 + i].p, yaw, pitch, cx, cy, scale);

    ctx.beginPath();
    ctx.moveTo(pTop.x, pTop.y);
    ctx.lineTo(pMid.x, pMid.y);
    ctx.lineTo(pBot.x, pBot.y);
    ctx.strokeStyle = isSelected ? VERMILION : "rgba(43, 31, 36, 0.22)";
    ctx.lineWidth = isSelected ? 1.8 : 0.9;
    ctx.stroke();

    if (isSelected) {
      const seg = (t * 0.9) % 2;
      const u = seg < 1 ? seg : seg - 1;
      const a = seg < 1 ? pTop : pMid;
      const b = seg < 1 ? pMid : pBot;
      const tx = a.x + (b.x - a.x) * u;
      const ty = a.y + (b.y - a.y) * u;
      ctx.beginPath();
      ctx.arc(tx, ty, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = VERMILION;
      ctx.fill();
    }
  }

  // Draw expert nodes sorted back to front
  const projNodes = nodes
    .map((n, idx) => ({
      ...n,
      idx,
      proj: rotProject(n.p, yaw, pitch, cx, cy, scale),
    }))
    .sort((a, b) => b.proj.z - a.proj.z);

  for (const n of projNodes) {
    const isAct =
      n.expert === activeRoute || (n.layerIdx === 1 && n.expert === (activeRoute + 1) % 4);
    ctx.beginPath();
    ctx.arc(n.proj.x, n.proj.y, (isAct ? 4.2 : 2.8) * n.proj.scale, 0, Math.PI * 2);
    ctx.fillStyle = isAct ? VERMILION : PAPER;
    ctx.fill();
    ctx.strokeStyle = isAct ? VERMILION : INK;
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }

  // Draw external leader lines & non-overlapping layer callouts
  for (const c of callouts) {
    const labelX = Math.min(w - 138, Math.max(c.anchor.x + 14, w * 0.68));
    ctx.beginPath();
    ctx.moveTo(c.anchor.x, c.anchor.y);
    ctx.lineTo(labelX - 5, c.targetY);
    ctx.strokeStyle = c.highlight ? VERMILION : "rgba(43, 31, 36, 0.35)";
    ctx.lineWidth = 0.85;
    ctx.stroke();

    ctx.font = MONO_SMALL;
    ctx.fillStyle = c.highlight ? VERMILION : INK;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(c.label, labelX, c.targetY);
  }

  ctx.restore();

  drawHudOverlay(
    ctx,
    w,
    h,
    "TRIUNE // ADAPTIVE GLA + SPARSE MoE",
    "48.0 KiB KV-LESS STATE",
    "EXITS: 92.6K / 42.2K / 30.8K TOK/S",
    "DRAG TO ORBIT",
  );
}

function drawLayerStreamingPipeline(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  t: number,
  yaw: number,
  pitch: number,
) {
  drawGridBackground(ctx, w, h);

  ctx.save();
  ctx.beginPath();
  ctx.rect(14, 28, w - 28, h - 54);
  ctx.clip();

  const cx = w * 0.49;
  const cy = h * 0.54;
  const scale = Math.min(w, h) * 0.255;
  const activeIdx = Math.floor(t * 1.15) % 10;
  const prefetchIdx = (activeIdx + 1) % 10;

  // Draw 10 host RAM layer slabs on the left (bounded yaw prevents crossing GPU box)
  const slabBoxes: {
    idx: number;
    z: number;
    corners: Projected[];
    isAct: boolean;
    isPref: boolean;
  }[] = [];
  for (let i = 0; i < 10; i++) {
    const y = 1.12 - i * 0.245;
    const isAct = i === activeIdx;
    const isPref = i === prefetchIdx;
    const xShift = isAct ? 0.14 : isPref ? 0.07 : 0;
    const pts = [
      { x: -1.48 + xShift, y: y + 0.07, z: -0.45 },
      { x: -0.34 + xShift, y: y + 0.07, z: -0.45 },
      { x: -0.34 + xShift, y: y + 0.07, z: 0.45 },
      { x: -1.48 + xShift, y: y + 0.07, z: 0.45 },
      { x: -1.48 + xShift, y: y - 0.06, z: 0.45 },
      { x: -0.34 + xShift, y: y - 0.06, z: 0.45 },
      { x: -0.34 + xShift, y: y - 0.06, z: -0.45 },
    ].map((p) => rotProject(p, yaw, pitch * 0.7, cx, cy, scale));
    const center = rotProject({ x: -0.91, y, z: 0 }, yaw, pitch * 0.7, cx, cy, scale);
    slabBoxes.push({ idx: i, z: center.z, corners: pts, isAct, isPref });
  }

  slabBoxes.sort((a, b) => b.z - a.z);
  for (const s of slabBoxes) {
    const p = s.corners;
    ctx.beginPath();
    ctx.moveTo(p[0].x, p[0].y);
    ctx.lineTo(p[1].x, p[1].y);
    ctx.lineTo(p[2].x, p[2].y);
    ctx.lineTo(p[3].x, p[3].y);
    ctx.closePath();
    ctx.fillStyle = s.isAct ? VERMILION : s.isPref ? "rgba(160, 59, 36, 0.24)" : PAPER;
    ctx.fill();
    ctx.strokeStyle = s.isAct || s.isPref ? VERMILION : INK;
    ctx.lineWidth = s.isAct ? 1.4 : 0.9;
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(p[3].x, p[3].y);
    ctx.lineTo(p[4].x, p[4].y);
    ctx.lineTo(p[5].x, p[5].y);
    ctx.lineTo(p[2].x, p[2].y);
    ctx.stroke();
  }

  // GPU Working Set enclosure pinned safely on the right half
  const gpuTop = rotProject({ x: 0.96, y: 0.52, z: 0 }, yaw * 0.45, pitch * 0.55, cx, cy, scale);
  const gpuBot = rotProject({ x: 0.96, y: -0.52, z: 0 }, yaw * 0.45, pitch * 0.55, cx, cy, scale);
  const boxW = Math.min(w * 0.26, 175);
  const boxH = Math.max(120, Math.abs(gpuBot.y - gpuTop.y) + 52);
  const gx = Math.max(w * 0.54, gpuTop.x - boxW * 0.5);
  const gy = (gpuTop.y + gpuBot.y) * 0.5 - boxH * 0.5;

  ctx.strokeStyle = INK;
  ctx.lineWidth = 1.2;
  ctx.fillStyle = "rgba(236, 223, 199, 0.85)";
  ctx.fillRect(gx, gy, boxW, boxH);
  ctx.strokeRect(gx, gy, boxW, boxH);

  ctx.font = MONO_SMALL;
  ctx.fillStyle = SEPIA;
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.fillText("GPU WORKING SET", gx, gy - 6);

  ctx.fillStyle = VERMILION;
  ctx.fillRect(gx + 12, gy + 14, boxW - 24, (boxH - 38) * 0.52);
  ctx.fillStyle = "#f4ecda";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = MONO_FONT;
  ctx.fillText(
    `LAYER ${String(activeIdx).padStart(2, "0")} · COMPUTE`,
    gx + boxW * 0.5,
    gy + 14 + (boxH - 38) * 0.26,
  );

  ctx.save();
  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = VERMILION;
  ctx.strokeRect(gx + 12, gy + 24 + (boxH - 38) * 0.52, boxW - 24, (boxH - 38) * 0.48);
  ctx.restore();
  ctx.fillStyle = INK;
  ctx.fillText(
    `LAYER ${String(prefetchIdx).padStart(2, "0")} · PREFETCH`,
    gx + boxW * 0.5,
    gy + 24 + (boxH - 38) * 0.76,
  );

  // Streaming DMA pulse bus between active RAM slab & GPU compute slot
  const busStart = rotProject(
    { x: -0.18, y: 1.12 - activeIdx * 0.245, z: 0 },
    yaw,
    pitch * 0.7,
    cx,
    cy,
    scale,
  );
  const busEndX = gx;
  const busEndY = gy + 14 + (boxH - 38) * 0.26;

  ctx.beginPath();
  ctx.moveTo(busStart.x, busStart.y);
  ctx.bezierCurveTo(
    (busStart.x + busEndX) * 0.5,
    busStart.y,
    (busStart.x + busEndX) * 0.5,
    busEndY,
    busEndX,
    busEndY,
  );
  ctx.strokeStyle = VERMILION;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  const phase = (t * 1.15) % 1;
  const px = busStart.x + (busEndX - busStart.x) * phase;
  const py = busStart.y + (busEndY - busStart.y) * (phase * phase * (3 - 2 * phase));
  ctx.beginPath();
  ctx.arc(px, py, 4, 0, Math.PI * 2);
  ctx.fillStyle = VERMILION;
  ctx.fill();

  const hostLabelP = rotProject({ x: -0.91, y: 1.58, z: 0 }, yaw, pitch * 0.7, cx, cy, scale);
  ctx.font = MONO_SMALL;
  ctx.fillStyle = SEPIA;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("HOST PINNED RAM", hostLabelP.x, Math.max(40, hostLabelP.y - 6));

  ctx.restore();

  drawHudOverlay(
    ctx,
    w,
    h,
    "LAYERSTREAMING // PINNED H2D DMA",
    "1.97X VS WDDM SPILL",
    "1.52B + CENTROIDSTEER IN 3.13 GiB",
    "DRAG TO ORBIT",
  );
}

function drawStiefelManifold(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  t: number,
  yaw: number,
  pitch: number,
) {
  drawGridBackground(ctx, w, h);

  ctx.save();
  ctx.beginPath();
  ctx.rect(14, 28, w - 28, h - 54);
  ctx.clip();

  const cx = w * 0.5;
  const cy = h * 0.52;
  const scale = Math.min(w, h) * 0.295;

  // Geodesic latitude / longitude wireframe sphere representing Stiefel manifold V_k(R^n)
  for (let lat = -2; lat <= 2; lat++) {
    const phi = (lat / 3) * (Math.PI * 0.5);
    const r = Math.cos(phi);
    const y = Math.sin(phi);
    ctx.beginPath();
    for (let s = 0; s <= 40; s++) {
      const th = (s / 40) * Math.PI * 2;
      const p = rotProject(
        { x: Math.cos(th) * r, y, z: Math.sin(th) * r },
        yaw,
        pitch,
        cx,
        cy,
        scale,
      );
      if (s === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    }
    ctx.strokeStyle = lat === 0 ? "rgba(43, 31, 36, 0.36)" : "rgba(43, 31, 36, 0.14)";
    ctx.lineWidth = lat === 0 ? 1.1 : 0.8;
    ctx.stroke();
  }

  for (let lon = 0; lon < 6; lon++) {
    const th = (lon / 6) * Math.PI;
    ctx.beginPath();
    for (let s = 0; s <= 40; s++) {
      const phi = (s / 40) * Math.PI * 2;
      const p = rotProject(
        { x: Math.cos(phi) * Math.cos(th), y: Math.sin(phi), z: Math.cos(phi) * Math.sin(th) },
        yaw,
        pitch,
        cx,
        cy,
        scale,
      );
      if (s === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    }
    ctx.strokeStyle = "rgba(43, 31, 36, 0.14)";
    ctx.lineWidth = 0.8;
    ctx.stroke();
  }

  // Tangent subspace plane at north pole
  const tilt = 0.16 * Math.sin(t * 0.7);
  const tangentCorners = [
    { x: -0.92, y: 0.74 - tilt, z: -0.72 },
    { x: 0.92, y: 0.74 + tilt, z: -0.72 },
    { x: 0.92, y: 0.74 + tilt, z: 0.72 },
    { x: -0.92, y: 0.74 - tilt, z: 0.72 },
  ].map((p) => rotProject(p, yaw, pitch, cx, cy, scale));

  ctx.beginPath();
  ctx.moveTo(tangentCorners[0].x, tangentCorners[0].y);
  for (let i = 1; i < 4; i++) ctx.lineTo(tangentCorners[i].x, tangentCorners[i].y);
  ctx.closePath();
  ctx.fillStyle = "rgba(160, 59, 36, 0.08)";
  ctx.fill();
  ctx.strokeStyle = VERMILION;
  ctx.lineWidth = 1.1;
  ctx.stroke();

  // Origin + k_c = 8 Block-Oja orthonormal basis vectors
  const origin = rotProject({ x: 0, y: 0, z: 0 }, yaw, pitch, cx, cy, scale);
  const centroidPts: { p: Projected; idx: number }[] = [];
  for (let k = 0; k < 8; k++) {
    const golden = k * 2.39996;
    const py = 0.25 + 0.65 * Math.sin(k * 0.7 + t * 0.35);
    const pr = Math.sqrt(Math.max(0.08, 1 - py * py));
    const vec: Vec3 = {
      x: Math.cos(golden + t * 0.25) * pr,
      y: py,
      z: Math.sin(golden + t * 0.25) * pr,
    };
    const proj = rotProject(vec, yaw, pitch, cx, cy, scale);
    centroidPts.push({ p: proj, idx: k });
  }
  centroidPts.sort((a, b) => b.p.z - a.p.z);

  // Orbiting expert gradient cloud (32 points)
  for (let i = 0; i < 32; i++) {
    const phi = Math.acos(1 - (2 * (i + 0.5)) / 32);
    const theta = i * 2.39996 + t * 0.14;
    const p = rotProject(
      {
        x: Math.sin(phi) * Math.cos(theta) * 1.02,
        y: Math.cos(phi) * 1.02,
        z: Math.sin(phi) * Math.sin(theta) * 1.02,
      },
      yaw,
      pitch,
      cx,
      cy,
      scale,
    );
    ctx.beginPath();
    ctx.arc(p.x, p.y, (p.z < 0 ? 2.4 : 1.7) * p.scale, 0, Math.PI * 2);
    ctx.fillStyle = p.z < 0 ? "rgba(43, 31, 36, 0.68)" : "rgba(43, 31, 36, 0.22)";
    ctx.fill();
  }

  for (const c of centroidPts) {
    ctx.beginPath();
    ctx.moveTo(origin.x, origin.y);
    ctx.lineTo(c.p.x, c.p.y);
    ctx.strokeStyle = c.idx < 3 ? VERMILION : "rgba(160, 59, 36, 0.45)";
    ctx.lineWidth = c.idx < 3 ? 1.7 : 1.0;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(c.p.x, c.p.y, (c.idx < 3 ? 4.2 : 2.8) * c.p.scale, 0, Math.PI * 2);
    ctx.fillStyle = VERMILION;
    ctx.fill();
  }

  // External tangent label anchored to rightmost (or leftmost) corner with leader line
  let rightCorner = tangentCorners[0];
  let leftCorner = tangentCorners[0];
  for (let i = 1; i < tangentCorners.length; i++) {
    if (tangentCorners[i].x > rightCorner.x) rightCorner = tangentCorners[i];
    if (tangentCorners[i].x < leftCorner.x) leftCorner = tangentCorners[i];
  }

  ctx.font = MONO_SMALL;
  ctx.fillStyle = VERMILION;
  ctx.textBaseline = "middle";
  if (rightCorner.x + 145 < w - 16) {
    const lx = rightCorner.x + 14;
    const ly = Math.max(44, Math.min(h - 42, rightCorner.y));
    ctx.beginPath();
    ctx.moveTo(rightCorner.x, rightCorner.y);
    ctx.lineTo(lx - 4, ly);
    ctx.strokeStyle = "rgba(160, 59, 36, 0.6)";
    ctx.lineWidth = 0.85;
    ctx.stroke();
    ctx.textAlign = "left";
    ctx.fillText("T_Q Gr(k,n) // sCholQR2", lx, ly);
  } else {
    const lx = leftCorner.x - 14;
    const ly = Math.max(44, Math.min(h - 42, leftCorner.y));
    ctx.beginPath();
    ctx.moveTo(leftCorner.x, leftCorner.y);
    ctx.lineTo(lx + 4, ly);
    ctx.strokeStyle = "rgba(160, 59, 36, 0.6)";
    ctx.lineWidth = 0.85;
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText("T_Q Gr(k,n) // sCholQR2", lx, ly);
  }

  ctx.restore();

  drawHudOverlay(
    ctx,
    w,
    h,
    "CENTROIDSTEER // STIEFEL Q^T Q = I",
    "0.201 B/p · -97.5% STATE",
    "ENERGY CAPTURE: 92.2% · ISO_ERR 9.1e-7",
    "DRAG TO ORBIT",
  );
}

export function ManifoldCanvas({ type, active = true }: ManifoldCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (!active || typeof window === "undefined") return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let closed = false;
    let rafId = 0;
    let inView = true;
    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    let userYaw = type === 1 ? 0.14 : 0.48;
    let userPitch = type === 1 ? 0.28 : 0.34;
    let velYaw = 0;
    let velPitch = 0;
    let hoverX = 0;
    let hoverY = 0;
    let smoothYaw = userYaw;
    let smoothPitch = userPitch;
    let currentDpr = 1;
    let w = 680;
    let h = 420;
    const frame = frameClock();

    let pendingPw = 0;
    let pendingPh = 0;
    let needsResize = false;

    const applyResize = () => {
      if (!needsResize) return;
      needsResize = false;
      if (pendingPw > 0 && pendingPh > 0 && (canvas.width !== pendingPw || canvas.height !== pendingPh)) {
        canvas.width = pendingPw;
        canvas.height = pendingPh;
      }
    };

    const resize = () => {
      // Measure unrotated layout box via clientWidth/clientHeight so panel rotation never causes buffer skew
      w = canvas.clientWidth || 680;
      h = canvas.clientHeight || 420;
      currentDpr = canvasScale(w, h, window.devicePixelRatio, 1024 * 768);
      const pw = Math.floor(w * currentDpr);
      const ph = Math.floor(h * currentDpr);
      if (canvas.width !== pw || canvas.height !== ph) {
        pendingPw = pw;
        pendingPh = ph;
        needsResize = true;
        if (!closed && inView && !document.hidden) {
          draw(performance.now(), true);
        } else {
          applyResize();
        }
      }
    };

    const draw = (now: number, force = false) => {
      if (!force) rafId = 0;
      if (closed || !inView || document.hidden) return;

      const elapsed = frame(now, dragging || force || needsResize ? 60 : 30);
      if (!elapsed && !force && !needsResize) {
        schedule();
        return;
      }
      applyResize();
      const steps = elapsed * 0.06;
      const t = now * 0.001;

      if (!dragging) {
        const yawDecay = Math.pow(0.92, steps);
        const pitchDecay = Math.pow(0.9, steps);
        userYaw += velYaw * (1 - yawDecay) / 0.08;
        userPitch += velPitch * (1 - pitchDecay) / 0.1;
        velYaw *= yawDecay;
        velPitch *= pitchDecay;
        if (Math.abs(velYaw) < 1e-5) velYaw = 0;
        if (Math.abs(velPitch) < 1e-5) velPitch = 0;

        if (type !== 1) {
          userYaw += 0.002 * steps;
        }
      }

      if (type === 1) {
        userYaw = Math.max(-0.42, Math.min(0.42, userYaw));
      }
      userPitch = Math.max(-0.45, Math.min(0.58, userPitch));

      const idleBreathYaw = type === 1 && !dragging ? Math.sin(t * 0.55) * 0.12 : 0;
      const easing = 1 - Math.pow(0.9, steps);
      smoothYaw += (userYaw + idleBreathYaw + hoverX * 0.18 - smoothYaw) * easing;
      smoothPitch += (userPitch + hoverY * 0.14 - smoothPitch) * easing;

      // Identity clear across full physical pixel backing store so zero smear stripes remain
      ctx.save();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.restore();
      ctx.setTransform(currentDpr, 0, 0, currentDpr, 0, 0);

      if (type === 0) {
        drawTriuneLattice(ctx, w, h, t, smoothYaw, smoothPitch);
      } else if (type === 1) {
        drawLayerStreamingPipeline(ctx, w, h, t, smoothYaw, smoothPitch);
      } else {
        drawStiefelManifold(ctx, w, h, t, smoothYaw, smoothPitch);
      }

      if (!force) schedule();
    };

    const schedule = () => {
      if (!closed && !rafId && inView && !document.hidden) {
        rafId = window.requestAnimationFrame(draw);
      }
    };
    resize();

    const onDown = (ev: PointerEvent) => {
      dragging = true;
      velYaw = 0;
      velPitch = 0;
      lastX = ev.clientX;
      lastY = ev.clientY;
      canvas.setPointerCapture(ev.pointerId);
    };
    const onMove = (ev: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width && rect.height) {
        hoverX = Math.max(-0.5, Math.min(0.5, (ev.clientX - rect.left) / rect.width - 0.5));
        hoverY = Math.max(-0.5, Math.min(0.5, (ev.clientY - rect.top) / rect.height - 0.5));
      }
      if (!dragging) return;
      const dy = (ev.clientX - lastX) * 0.0085;
      const dp = (ev.clientY - lastY) * 0.0065;
      userYaw += dy;
      userPitch = Math.max(-0.45, Math.min(0.58, userPitch + dp));
      if (type === 1) {
        userYaw = Math.max(-0.42, Math.min(0.42, userYaw));
      }
      velYaw = dy * 0.6;
      velPitch = dp * 0.6;
      lastX = ev.clientX;
      lastY = ev.clientY;
    };
    const onUp = (ev: PointerEvent) => {
      dragging = false;
      try {
        canvas.releasePointerCapture(ev.pointerId);
      } catch {}
    };
    const onLeave = () => {
      dragging = false;
      hoverX = 0;
      hoverY = 0;
    };
    const onVis = () => {
      if (!document.hidden) schedule();
    };

    const obs =
      typeof IntersectionObserver !== "undefined"
        ? new IntersectionObserver(
            (entries) => {
              inView = entries.some((e) => e.isIntersecting);
              if (inView) schedule();
            },
            { threshold: 0.02 },
          )
        : null;
    obs?.observe(canvas);

    const resizeObs =
      typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => resize()) : null;
    resizeObs?.observe(canvas);

    canvas.addEventListener("pointerdown", onDown);
    canvas.addEventListener("pointermove", onMove);
    canvas.addEventListener("pointerup", onUp);
    canvas.addEventListener("pointercancel", onLeave);
    canvas.addEventListener("pointerleave", onLeave);
    window.addEventListener("resize", resize, { passive: true });
    document.addEventListener("visibilitychange", onVis);

    schedule();

    return () => {
      closed = true;
      if (rafId) window.cancelAnimationFrame(rafId);
      obs?.disconnect();
      resizeObs?.disconnect();
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("pointercancel", onLeave);
      canvas.removeEventListener("pointerleave", onLeave);
      window.removeEventListener("resize", resize);
      document.removeEventListener("visibilitychange", onVis);
    };
  }, [type, active]);

  return <canvas ref={canvasRef} className="manifold-canvas" aria-hidden="true" />;
}
