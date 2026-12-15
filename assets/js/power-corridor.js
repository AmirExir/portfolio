/* A schematic easement across a rural parcel. Drawing units have no survey scale. */
(() => {
  'use strict';

  const dash = 0.26, repeat = 0.42;

  function tree(g, x, z, height) {
    g.line([[x, 0, z], [x, height * 0.8, z]], '#c4a886', 0.7, 1.4);
    for (let i = 0; i < 3; i += 1) {
      const r = height * (0.33 - 0.065 * i), y = height * (0.18 + 0.2 * i);
      const top = [x, y + height * 0.42, z], left = [x - r, y, z], right = [x + r, y, z];
      const front = [x, y, z + r * 0.8];
      g.face([left, top, front], '#23504c', 0.84);
      g.face([right, top, front], '#122d30', 0.96);
      g.line([left, top, right, front, left], '#82bba5', 0.56, 0.65);
    }
  }

  function landscape(g, extent, edge) {
    for (const side of [-1, 1]) {
      const border = side * edge, field = side * (edge + 1.45);
      g.face([[-extent, 0, border], [extent, 0, border], [extent, 0, field], [-extent, 0, field]], '#648878', 0.1, -20);
      for (let x = -extent; x < extent - 0.65; x += 0.33) {
        g.line([[x, 0, border], [x + 0.65, 0, field]], '#a2b895', 0.18, 0.6, -18);
      }
      for (const [offset, depth, h] of [[0.85, 0.82, 1.16], [1.55, 0.48, 0.86], [2.25, 1.1, 1.06], [2.8, 0.59, 0.66]]) {
        tree(g, side * (extent - offset), -edge - depth, h);
      }
      // The ranch fence is set back from the dashed survey line.
      const z = edge + 1.28, end = side * extent, start = end * 0.6;
      for (let i = 0; i <= 6; i += 1) {
        const x = start + (end - start) * i / 6;
        g.line([[x, 0, z], [x, 0.5, z]], '#d7bb94', 0.64, 1.6);
      }
      for (const y of [0.16, 0.39]) g.line([[start, y, z], [end, y, z]], '#d7bb94', 0.56, 1);
      tree(g, end * 0.88, edge + 0.65, 1.33);
      tree(g, end * 0.76, edge + 0.88, 0.82);
    }
  }

  function stake(g, x, color) {
    g.box(x, 0, 0, 0.09, 0.57, 0.09, 'warm');
    g.face([[x, 0.56, 0], [x + 0.36, 0.48, 0], [x, 0.37, 0]], color, 1, 0.05);
    g.circle(x, 0.01, 0, 0.17, 'xz', color, 0.86, 0.85);
  }

  // The rear of the shed extends into the strip. Keep the overlap visible
  // through the cutaway walls, including when only the shed is magnified.
  function shed(g, halfWidth, inside, outside, boundaryColor) {
    const w = halfWidth, back = -inside, front = outside, y = 0.76;
    const base = [[-w, 0, back], [w, 0, back], [w, 0, front], [-w, 0, front]];
    const roof = base.map(([x, , z]) => [x, y, z]);
    g.box(0, 0, (front + back) / 2, 2 * w, y, front - back, 'warm', 0.9);
    for (const [i, j] of [[0, 1], [3, 2]]) {
      const z = roof[i][2], peak = [0, y + 0.39, z];
      g.face([roof[i], peak, roof[j]], '#775745', 0.9);
      g.line([roof[i], peak, roof[j]], '#ffe1b7', 0.94, 1.3);
    }
    for (const side of [-1, 1]) {
      const corners = [[0, y + 0.39, back], [w * side, y, back], [w * side, y, front], [0, y + 0.39, front]];
      g.face(corners, side < 0 ? '#a67553' : '#704331', 0.91);
      g.line([...corners, corners[0]], '#fdd8a8', 0.78, 1);
      for (let z = back + 0.16; z < front; z += 0.16) g.line([[0, y + 0.39, z], [w * side, y, z]], '#ffdbab', 0.44, 0.5);
    }
    g.box(0, 0, front + 0.02, 0.69, 0.61, 0.04, 'dark');
    g.line([[-0.32, 0, front + 0.05], [0.32, 0.6, front + 0.05], [-0.32, 0.6, front + 0.05], [0.32, 0, front + 0.05]], '#f2debc', 0.72, 0.85);
    const overlap = [base[0], base[1], [w, 0, 0], [-w, 0, 0]];
    g.face(overlap, '#fc7158', 0.5, 3);
    g.line([...overlap, overlap[0]], '#ff9479', 1, 1.5, 3.1);
    for (let x = -w; x <= w - 0.25; x += 0.2) g.line([[x, 0, back], [x + 0.25, 0, 0]], '#ffcfaa', 0.94, 1, 3.2);
    for (let x = -w; x < w; x += repeat) g.line([[x, 0, 0], [Math.min(x + dash, w), 0, 0]], boundaryColor, 1, 1.8, 3.3);
  }

  /** Build the right-of-way detail using the same circuits and clock as the overview. */
  function build({ geometry, Group, tower, connectThree, COLORS, point, mobile }) {
    const edge = 3.18, extent = mobile ? 5.55 : 11;
    const ground = new Group(geometry, 0, 0);
    landscape(ground, extent, edge);
    // In this example the easement covers the entire shaded right-of-way.
    // Keep the large ground fill out of hit testing so wires stay selectable.
    ground.face([[-extent, 0, -edge], [extent, 0, -edge], [extent, 0, edge], [-extent, 0, edge]], '#49bbb0', 0.18, -20);
    const row = new Group(geometry.part('Right-of-way (ROW)', false, 'row'), 0.63, 0);
    row.g.caption = 'Transmission corridor';
    row.g.note = 'Right-of-way (ROW) · The teal arrow spans the land corridor used by both circuits. The drawing has no survey scale.';
    // Retain a sample of both limits and the land between them in the lens.
    row.face([[-0.52, 0, -edge], [0.52, 0, -edge], [0.52, 0, edge], [-0.52, 0, edge]], '#49bbb0', 0.12, -16);
    row.line([[0, 0, -edge], [0, 0, edge]], COLORS.ice, 0.95, 1.35, -12);
    for (const side of [-1, 1]) {
      const z = side * edge;
      row.face([[-0.13, 0, z - side * 0.39], [0, 0, z], [0.13, 0, z - side * 0.39]], COLORS.ice, 1, -11);
    }
    const boundary = new Group(geometry.part('Easement boundary', false, 'easement'), mobile ? -3.1 : -4, edge);
    boundary.g.caption = 'Illustrative limit';
    boundary.g.note = 'Easement · The gold dashes show the assumed extent of land rights for these lines. The actual limits depend on the easement documents.';
    stake(boundary, -0.9, COLORS.gold);
    stake(boundary, 0.9, COLORS.gold);
    const building = new Group(geometry.part('Possible encroachment', false, 'encroachment'), mobile ? 1.75 : 2.7, edge);
    building.g.caption = 'Shed footprint overlap';
    building.g.note = 'Possible encroachment · The hatched area is the part of the shed inside the illustrated boundary. An actual site would need review.';
    const halfWidth = 0.79;
    shed(building, halfWidth, 0.64, 0.82, COLORS.gold);
    for (const z of [-edge, edge]) {
      for (let x = -extent; x < extent; x += repeat) {
        const end = Math.min(x + dash, extent);
        if (z === edge && x < building.x + halfWidth && end > building.x - halfWidth) continue;
        const owner = z === edge && Math.abs(x - boundary.x) < 1.12 ? boundary.g
          : Math.abs(x - row.x) < 0.52 ? row.g : geometry;
        owner.line([point(x, 0, z), point(end, 0, z)], COLORS.gold, 0.98, 1.4, -10);
      }
    }

    // Spans continue beyond the crop. Only their visible portions are drawn.
    const spacing = mobile ? 4.1 : 6, scale = mobile ? 0.8 : 0.66;
    const circuits = [
      { id: 'A', zone: 'line', color: COLORS.gold, z: -1.36, positions: [-spacing, -0.72, spacing] },
      { id: 'B', zone: 'alternate', color: COLORS.ice, z: 1.36, positions: [-spacing * 0.69, spacing * 0.69] },
    ];
    for (const circuit of circuits) {
      const { id, zone, color, z, positions } = circuit;
      const supports = positions.map(x => {
        const shadow = new Group(geometry, x, z, scale);
        shadow.face([[-0.44, 0, -0.59], [0.44, 0, -0.59], [1.36, 0, 0.91], [0.44, 0, 0.59], [-0.44, 0, 0.59]], '#071619', 0.54, -15);
        return tower(new Group(geometry.part(`Transmission tower ${id}`), x, z, scale));
      });
      const ends = supports[0].map(([, y, depth]) => point(-extent, y, depth));
      const spans = [ends, ...supports, ends.map(([, y, depth]) => point(extent, y, depth))];
      for (let i = 1; i < spans.length; i += 1) {
        const start = (spans[i - 1][0][0] + extent) / (2 * extent);
        const length = spans[i][0][0] - spans[i - 1][0][0];
        const span = connectThree(geometry, spans[i - 1], spans[i], 0.244 + 0.331 * start, 0.331 * length / (2 * extent),
          length * 0.059, color, { zone });
        if (i === 2) {
          span.zone = zone;
          const conductor = span.routes[1].points;
          circuit.anchor = conductor[Math.round((conductor.length - 1) * (id === 'A' ? 0.3 : 0.76))];
        }
        // Same phase and pair of towers as the strike in the overview.
        if (id === 'A' && i === 3) geometry.strike = span.routes[2].points[17];
      }
    }
    geometry.annotations = [
      { point: circuits[0].anchor, text: 'Circuit A', zone: 'line', side: 'top', slot: 0 },
      { point: row.p(0, 0, -edge), text: mobile ? 'ROW' : 'Right-of-way', zone: 'row', side: 'top', slot: 1 },
      { point: circuits[1].anchor, text: 'Circuit B', zone: 'alternate', side: 'top', slot: 2 },
      { point: boundary.p(0, 0, 0), text: mobile ? 'Easement' : 'Easement boundary', zone: 'easement', side: 'bottom', slot: 0 },
      { point: building.p(0, 0, 0), text: 'Possible encroachment', zone: 'encroachment', side: 'bottom', slot: 1 },
    ];
    return geometry.finish();
  }

  window.PowerCorridor = Object.freeze({ build });
})();
