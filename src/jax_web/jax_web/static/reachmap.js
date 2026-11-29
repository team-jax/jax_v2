// The manual grasp's cell map: geometry only (no DOM), so drawing and picking cannot disagree.
// Seen from above as the robot sees the table: up = away from the robot (-dx), right = the robot's right, the arm's
// side (+dy). Document frame: x = base y (the robot faces -x), y = 0.01 - base x. Until 2026-11-29 the map had +dx up
// and +dy right, a mirror image of the table: a cube placed by it would have gone to the wrong side.
export const REF = { x: -0.285, y: 0.26 };          // model README 10: the reference place (dx = dy = 0)

export function layout(g, w, h) {
  return { nx: g.gx.length, ny: g.gy.length, cw: w / g.gy.length, ch: h / g.gx.length };
}
// cell (i = gx index, j = gy index) -> top-left pixel: the far row (smallest gx) is the top one
export function cellRect(g, w, h, i, j) {
  const l = layout(g, w, h);
  return { x: j * l.cw, y: i * l.ch, w: l.cw, h: l.ch };
}
// pixel -> the cell under it, or null outside the map
export function pickCell(g, w, h, px, py) {
  const l = layout(g, w, h), i = Math.floor(py / l.ch), j = Math.floor(px / l.cw);
  if (i < 0 || j < 0 || i >= l.nx || j >= l.ny) return null;
  return { i, j, dx: round3(g.gx[i]), dy: round3(g.gy[j]), valid: !!g.valid[i][j] };
}
// offset (m) -> pixel of its centre
export function offsetToPixel(g, w, h, dx, dy) {
  const l = layout(g, w, h);
  const at = (a, v) => (v - a[0]) / (a[a.length - 1] - a[0]) * (a.length - 1) + 0.5;
  return { x: at(g.gy, dy) * l.cw, y: at(g.gx, dx) * l.ch };
}
// where to put the cube, to measure with a ruler: forward of the shoulder pitch axis (base y 0) and to the robot's
// right of the neck's centre line (base x -0.005), cm
export function placeCm(dx, dy) {
  const x = REF.x + dx, y = REF.y + dy;
  return { forward: -x * 100, right: (-0.005 - (0.01 - y)) * 100 };
}
const round3 = (v) => Math.round(v * 1000) / 1000;
