// Draw the exported shell and object envelopes in their shared XY coordinates.
type Assembly = {
  layer: string;
  kind: string;
  position: [number, number, number];
  angle: number;
  illustrative?: boolean;
  clearance?: { shift: number };
  return_landmarks?: number;
  bounds: number[][];
  params: { width: number; length: number; opening?: number[] };
};

export function roomPlan(assemblies: Assembly[]) {
  const floors = assemblies.filter(a => a.layer === "shell" && a.kind === "floor");
  const walls = assemblies.filter(a => a.layer === "shell" && a.kind === "wall");
  if (!floors.length || !walls.length) return;
  const left = Math.min(...floors.map(f => f.position[0] - f.params.width / 2));
  const top = Math.max(...floors.map(f => f.position[1] + f.params.length / 2));
  const width = Math.max(...floors.map(f => f.position[0] + f.params.width / 2)) - left;
  const height = top - Math.min(...floors.map(f => f.position[1] - f.params.length / 2));
  const stroke = Math.max(width, height) * 0.012;
  const pad = 3 * stroke;
  const rect = (x: number, y: number, w: number, h: number) =>
    `<rect x="${x}" y="${-y-h}" width="${w}" height="${h}"/>`;
  const panels = floors.map(({ position: [x, y], params: p }) =>
    rect(x - p.width / 2, y - p.length / 2, p.width, p.length));
  const contents = assemblies.filter(a => a.layer === "object").flatMap(o =>
    o.bounds.map(([x, y, , u, v]) => rect(x, y, u - x, v - y)));
  const lines = walls.map(wall => {
    const [x, y] = wall.position;
    const half = wall.params.width / 2;
    const [center, span, low] = wall.params.opening ?? [];
    const segments = low === 0 ? [[-half, center - span / 2], [center + span / 2, half]] : [[-half, half]];
    const color = wall.clearance ? "#32629b" : wall.return_landmarks ? "#bc4c21" : "#1d4646";
    const dash = wall.illustrative ? ` stroke-dasharray="${stroke * 2} ${stroke * 2}"` : "";
    return `<g transform="translate(${x} ${-y}) rotate(${-wall.angle})" stroke="${color}"${dash}>` +
      segments.map(([a, b]) => `<line x1="${a}" x2="${b}"/>`).join("") + "</g>";
  });
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${left-pad} ${-top-pad} ${width+2*pad} ${height+2*pad}">
<title>Inferred room footprint and approximate object bounds</title>
<g fill="#e1e7e2">${panels.join("")}</g>
<g fill="#769496" fill-opacity=".52" stroke="#506e70" stroke-width="${stroke * .15}">${contents.join("")}</g>
<g stroke-width="${stroke}" stroke-linecap="square">${lines.join("")}</g></svg>`;
}
