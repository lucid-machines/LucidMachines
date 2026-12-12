// Keep animation time independent of refresh rate. Carry fractional frames
// forward so 120/144 Hz displays don't round 30 fps down to the next divisor.
export function frameClock() {
  let next = 0;
  let last = -Infinity;
  return (now: number, fps: number) => {
    const interval = 1000 / fps;
    const due = Math.min(next, last + interval);
    if (now + 0.5 < due) return 0;
    const elapsed = Math.min(50, now - last);
    last = now;
    next = (now - due >= interval ? now : due) + interval;
    return elapsed;
  };
}

export function canvasScale(width: number, height: number, dpr: number, pixels: number) {
  return Math.min(dpr || 1, 2, Math.sqrt(pixels / Math.max(1, width * height)));
}
