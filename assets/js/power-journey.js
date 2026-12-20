/*
 * A conceptual power-system journey, drawn as cinematic industrial linework.
 * Moving lights illustrate energy transfer, not electron trajectories, measured
 * power, a study-case topology, protection behavior, or an AC simulation.
 * The caller owns DPR, canvas dimensions, scheduling and motion preferences.
 */
(() => {
  'use strict';

  const TAU = Math.PI * 2;
  const COLORS = { ivory: '#e5e1d0', gold: '#f4bf75', ice: '#77dadb', muted: '#657f85', white: '#fff2d5' };
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
  const lerp = (a, b, t) => a + (b - a) * t;
  const point = (x, y, z) => [x, y, z];
  const smooth = (value) => { const t = clamp(value, 0, 1); return t * t * (3 - 2 * t); };
  const labels = Object.freeze({ normal: 'Both supply paths in service', strike: 'Fault on circuit A', tripping: 'Circuit A breakers opening', isolated: 'Circuit A isolated · B supplies loads', substation: 'Receiving A isolated · B supplies loads', reclosing: 'Resetting circuit A', restoring: 'Returning to base case', restored: 'Both supply paths in service' });
  const eventCues = Object.freeze({ replay: 7.6, isolated: 10, restored: 19 });

  /**
   * Each circuit has its own sending and receiving transformer and MV feeder.
   * Each source has its own tie into one sending bus; compatible paths join
   * only at the load-side MV bus.
   * Line A faults open both line terminals; a receiving-A outage opens its
   * HV and MV breakers instead.
   * Supply continuity is an assumed illustration, not an N−1 adequacy result.
   * The reset is presentation playback, not an automatic-reclosing scheme.
   */
  function getEventState({ time = 0, reducedMotion = false, state = 'auto' } = {}) {
    const manual = ['base', 'open', 'redistributed', 'substation'].includes(state);
    const cycleTime = (Number.isFinite(time) ? Math.max(0, time) : 0) % 26;
    let stage = 'normal', sendingOpen = 0, receivingOpen = 0, downstreamPower = 1, strikeOpacity = 0;
    let primaryFeederOpen = 0, primaryStationPower = 1;
    if (cycleTime >= 8 && cycleTime < 8.3) {
      stage = 'strike';
      strikeOpacity = reducedMotion ? 0 : Math.sin((cycleTime - 8) / 0.3 * Math.PI) * 0.85;
    } else if (cycleTime >= 8.3 && cycleTime < 9.1) {
      stage = 'tripping';
      sendingOpen = smooth((cycleTime - 8.3) / 0.65);
      receivingOpen = smooth((cycleTime - 8.35) / 0.65);
    } else if (cycleTime >= 9.1 && cycleTime < 13.8) {
      stage = 'isolated'; sendingOpen = 1; receivingOpen = 1;
    } else if (cycleTime >= 13.8 && cycleTime < 15.2) {
      stage = 'reclosing';
      sendingOpen = 1 - smooth((cycleTime - 13.8) / 0.65);
      receivingOpen = 1 - smooth((cycleTime - 14.6) / 0.6);
    } else if (cycleTime >= 15.2 && cycleTime < 18.5) {
      stage = 'restoring';
    } else if (cycleTime >= 18.5) stage = 'restored';
    let redistributionGain = cycleTime < 8.3 ? 0 : cycleTime < 15.2 ? smooth((cycleTime - 8.3) / 0.8) : 1 - smooth((cycleTime - 15.2) / 3.3);
    if (state === 'base' || state === 'open' || state === 'redistributed') {
      const isolated = state !== 'base';
      stage = isolated ? 'isolated' : 'normal';
      sendingOpen = receivingOpen = isolated ? 1 : 0;
      strikeOpacity = 0;
      redistributionGain = state === 'redistributed' ? 1 : 0;
    }
    if (state === 'substation') {
      stage = 'substation'; sendingOpen = 0; receivingOpen = 1;
      primaryFeederOpen = 1; primaryStationPower = 0;
      strikeOpacity = 0; redistributionGain = 1;
    }
    // Contact continuity determines energization, including the healthy B path
    // backfeeding through A's connected MV side. No separate timer can darken
    // a conductor while its contact is still closed.
    const linePower = sendingOpen === 0 || (receivingOpen === 0 && primaryStationPower > 0) ? 1 : 0;
    // An energized line or backfed transformer need not carry through-transfer.
    const lineFlow = linePower && sendingOpen === 0 && receivingOpen === 0 ? 1 : 0;
    const primaryStationFlow = primaryFeederOpen === 0 ? lineFlow : 0;
    return { stage, label: labels[stage], cycleTime, cycleDuration: 26, sendingOpen, receivingOpen, linePower, lineFlow, downstreamPower, alternatePower: 1, primaryFeederOpen, alternateFeederOpen: 0, primaryStationPower, alternateStationPower: 1, primaryStationFlow, alternateStationFlow: 1, redistributionGain, strikeOpacity, restorationProgress: 1 - redistributionGain, canReplay: manual || cycleTime < eventCues.replay || cycleTime >= 18.5 };
  }
  const palettes = {
    steel: ['rgba(162,182,178,.21)', 'rgba(57,75,83,.76)', 'rgba(87,103,108,.55)'],
    warm: ['rgba(215,185,135,.27)', 'rgba(93,84,69,.73)', 'rgba(121,110,90,.5)'],
    dark: ['rgba(100,129,134,.13)', 'rgba(18,30,38,.87)', 'rgba(32,48,55,.74)'],
  };

  class Geometry {
    constructor() {
      this.items = [];
      this.routes = [];
      this.rotors = [];
      this.lights = [];
      this.flux = [];
      this.wind = [];
      this.water = [];
      this.storage = [];
      this.breakers = [];
      this.strike = null;
      this.parts = [];
    }

    add(kind, points, color, alpha = 1, width = 0.65, order = 0) {
      const item = { kind, points, color, alpha, width,
        depth: points.reduce((sum, p) => sum + p[2] + p[1] * 0.28, 0) / points.length + order,
        screen: new Float32Array(points.length * 2) };
      this.items.push(item);
      return item;
    }

    line(points, color = COLORS.ivory, alpha = 0.5, width = 0.65, order = 0) {
      return this.add('line', points, color, alpha, width, order);
    }

    face(points, fill, alpha = 1, order = 0) { return this.add('face', points, fill, alpha, 0, order); }

    box(x, y, z, width, height, depth, palette = 'steel', opacity = 1) {
      const [top, front, side] = palettes[palette];
      const x0 = x - width / 2, x1 = x + width / 2;
      const z0 = z - depth / 2, z1 = z + depth / 2, y1 = y + height;
      const a = point(x0, y, z1), b = point(x1, y, z1), c = point(x1, y1, z1), d = point(x0, y1, z1);
      this.face([a, b, c, d], front, opacity);
      this.face([point(x1, y, z0), b, c, point(x1, y1, z0)], side, opacity);
      this.face([point(x0, y1, z0), point(x1, y1, z0), c, d], top, opacity);
      this.line([a, b, c, d, a], COLORS.ivory, 0.39 * opacity, 0.65, 0.002);
      this.line([d, point(x0, y1, z0), point(x1, y1, z0), c], COLORS.ivory, 0.56 * opacity, 0.65, 0.003);
      this.line([point(x1, y1, z0), point(x1, y, z0), b], COLORS.ice, 0.28 * opacity, 0.6, 0.002);
    }

    route(points, phase, start, duration, color = COLORS.gold, width = 0.65, options = {}) {
      const zone = options.zone || 'source';
      if (options.static !== false) Object.assign(this.line(points, color, 0.48, width, 0.02), { circuitZone: options.energizedZone || zone });
      this.routes.push({ points, phase, start, duration, color, zone, ...options });
    }

    // Parts retain their own geometry for the close-up. The overview uses the
    // same primitives and route objects, sorted together as a single scene.
    part(label, wire = false, zone = null) {
      const part = new Geometry();
      Object.assign(part, { label, wire, zone });
      this.parts.push(part);
      return part;
    }

    finish() {
      for (const part of this.parts) {
        for (const key of ['items', 'routes', 'rotors', 'lights', 'flux', 'wind', 'water', 'storage', 'breakers']) {
          this[key].push(...part[key]);
        }
        part.items.sort((a, b) => a.depth - b.depth);
      }
      this.items.sort((a, b) => a.depth - b.depth);
      return this;
    }
  }

  class Group {
    constructor(geometry, x, z, scale = 1) { this.g = geometry; this.x = x; this.z = z; this.s = scale; }
    p(x, y, z) { return point(this.x + x * this.s, y * this.s, this.z + z * this.s); }
    line(points, ...style) { this.g.line(points.map(p => this.p(...p)), ...style); }
    face(points, ...style) { this.g.face(points.map(p => this.p(...p)), ...style); }
    box(x, y, z, w, h, d, palette = 'steel', opacity = 1) { this.g.box(this.x + x * this.s, y * this.s, this.z + z * this.s, w * this.s, h * this.s, d * this.s, palette, opacity); }
    circle(x, y, z, radius, plane = 'xz', color = COLORS.ivory, alpha = 0.5, width = 0.65, segments = 28) {
      const points = [];
      for (let i = 0; i <= segments; i += 1) {
        const angle = i / segments * TAU;
        points.push(plane === 'xy' ? point(x + Math.cos(angle) * radius, y + Math.sin(angle) * radius, z)
          : point(x + Math.cos(angle) * radius, y, z + Math.sin(angle) * radius));
      }
      this.line(points, color, alpha, width);
    }
    insulator(x, y, z, height = 0.52, radius = 0.095) {
      this.line([point(x, y, z), point(x, y + height, z)], COLORS.gold, 0.7, 1.25);
      for (let i = 1; i <= 7; i += 1) this.circle(x, y + height * i / 8, z, radius * (1.08 - i * 0.045), 'xz', COLORS.ivory, 0.72, 0.7, 16);
      this.circle(x, y + height, z, radius * 0.42, 'xz', COLORS.gold, 0.9, 0.8, 16);
      return this.p(x, y + height, z);
    }
    cylinder(x, y, z, radius, length, color = COLORS.ivory) {
      const segments = 28;
      for (let i = 0; i < segments; i += 1) {
        const a = i / segments * TAU, b = (i + 1) / segments * TAU;
        const shade = 0.07 + Math.max(0, Math.sin(a)) * 0.15;
        this.face([point(x + Math.cos(a) * radius, y + Math.sin(a) * radius, z - length / 2), point(x + Math.cos(b) * radius, y + Math.sin(b) * radius, z - length / 2), point(x + Math.cos(b) * radius, y + Math.sin(b) * radius, z + length / 2), point(x + Math.cos(a) * radius, y + Math.sin(a) * radius, z + length / 2)], `rgba(163,190,191,${shade})`);
        if (i % 2 === 0) this.line([point(x + Math.cos(a) * radius, y + Math.sin(a) * radius, z - length / 2), point(x + Math.cos(a) * radius, y + Math.sin(a) * radius, z + length / 2)], color, 0.4, 0.5);
      }
      this.circle(x, y, z - length / 2, radius, 'xy', color, 0.54, 0.7);
      this.circle(x, y, z + length / 2, radius, 'xy', color, 0.85, 1.05);
    }
  }

  function generator(g) {
    g.box(0, 0, 0, 2.52, 0.11, 1.95, 'dark');
    g.box(-0.08, 0.13, -0.48, 2.12, 1.32, 0.92, 'steel');
    g.box(0, 0.14, 0.32, 1.78, 0.2, 1.35, 'dark');
    g.cylinder(-0.06, 0.94, 0.36, 0.63, 1.18, COLORS.ice);
    g.circle(-0.06, 0.94, 0.967, 0.49, 'xy', COLORS.ivory, 0.62, 0.75);
    g.circle(-0.06, 0.94, 0.971, 0.21, 'xy', COLORS.gold, 0.88, 1.05);
    g.g.rotors.push({ group: g, x: -0.06, y: 0.94, z: 0.978, radius: 0.45 });
    for (let i = 0; i < 11; i += 1) {
      const x = -1.02 + i * 0.18;
      g.line([point(x, 0.31, -0.001), point(x, 1.32, -0.001)], COLORS.ivory, 0.32, 0.65);
    }
    for (let i = 0; i < 5; i += 1) g.box(-0.7 + i * 0.34, 1.46, -0.49, 0.19, 0.13, 0.45, 'dark');
    g.box(1.02, 0.26, 0.31, 0.35, 0.58, 0.68, 'warm');
    const outputs = [];
    for (let phase = 0; phase < 3; phase += 1) outputs.push(g.insulator(1.05, 0.85, -0.04 + phase * 0.27, 0.28, 0.06));
    // Guardrail and a service pipe supply scale without adding a toy-like base.
    g.line([point(-1.1, 0.33, 1.03), point(-1.1, 0.57, 1.03), point(1.2, 0.57, 1.03), point(1.2, 0.33, 1.03)], COLORS.ice, 0.46, 0.65);
    for (let i = 0; i < 5; i += 1) g.line([point(-0.97 + i * 0.48, 0.33, 1.03), point(-0.97 + i * 0.48, 0.57, 1.03)], COLORS.ivory, 0.35, 0.5);
    return outputs;
  }

  // Source equipment is artwork, not a shared-voltage study model. Each plant
  // terminates at its own AC interface and dedicated three-phase tie line.
  // Solar and storage retain their separate DC/converter interfaces.
  function verticalShell(g, x, z, profile, color = COLORS.ivory) {
    const segments = 32;
    for (let side = 0; side < segments; side += 1) {
      const a = side / segments * TAU, b = (side + 1) / segments * TAU;
      const strip = profile.map(([y, r]) => point(x + Math.cos(a) * r, y, z + Math.sin(a) * r));
      const other = profile.slice().reverse().map(([y, r]) => point(x + Math.cos(b) * r, y, z + Math.sin(b) * r));
      g.face([...strip, ...other], `rgba(149,172,170,${0.09 + Math.max(0, Math.sin(a)) * 0.2})`);
      if (side % 2 === 0) g.line(strip, color, Math.sin(a) > 0 ? 0.53 : 0.24, 0.6);
    }
    for (const [y, r] of profile) g.circle(x, y, z, r, 'xz', color, 0.35, 0.6);
  }

  function plantInterface(g, x, z, color = COLORS.ice) {
    g.box(x, 0.02, z, 0.58, 0.36, 0.55, 'dark');
    const terminals = [];
    for (let phase = 0; phase < 3; phase += 1) terminals.push(g.insulator(x - 0.18 + phase * 0.18, 0.39, z + 0.03, 0.22, 0.045));
    g.line([point(x - 0.23, 0.27, z + 0.281), point(x + 0.23, 0.27, z + 0.281)], color, 0.6, 0.65);
    return terminals;
  }

  function nuclearPlant(g) {
    g.box(0, 0, 0.02, 3.16, 0.07, 1.88, 'dark');
    // Hyperboloid cooling tower; the contained reactor is the separate domed
    // structure. Neither cooling-tower water nor steam is drawn as a conductor.
    verticalShell(g, -0.78, -0.25, [[0.1, 0.59], [0.38, 0.52], [0.95, 0.35], [1.51, 0.31], [2.16, 0.42]], COLORS.ivory);
    g.circle(-0.78, 2.16, -0.25, 0.35, 'xz', COLORS.ice, 0.7, 1.0);
    for (let i = 0; i < 12; i += 1) {
      const a = i / 12 * TAU;
      g.line([point(-0.78 + Math.cos(a) * 0.48, 0.1, -0.25 + Math.sin(a) * 0.48), point(-0.78 + Math.cos(a) * 0.55, 0, -0.25 + Math.sin(a) * 0.55)], COLORS.ivory, 0.5, 0.65);
    }
    const dome = [[0.06, 0.48], [0.92, 0.48]];
    for (let i = 1; i <= 8; i += 1) { const a = i / 8 * Math.PI / 2; dome.push([0.92 + Math.sin(a) * 0.46, Math.cos(a) * 0.48]); }
    verticalShell(g, 0.69, -0.39, dome, COLORS.ice);
    g.box(0.2, 0.06, 0.55, 1.28, 0.57, 0.7, 'steel');
    for (let i = 0; i < 7; i += 1) g.line([point(-0.35 + i * 0.18, 0.12, 0.907), point(-0.35 + i * 0.18, 0.58, 0.907)], COLORS.ice, 0.45, 0.7);
    g.line([point(-0.52, 0.32, 0.2), point(0.57, 0.32, 0.2)], COLORS.ivory, 0.5, 1.2);
    return plantInterface(g, 1.17, 0.51);
  }

  function gasPlant(g) {
    const outputs = generator(g);
    verticalShell(g, -0.82, -0.65, [[1.44, 0.18], [2.44, 0.16], [2.54, 0.2]], COLORS.ivory);
    g.line([point(-0.68, 1.31, -0.26), point(-0.68, 1.77, -0.26), point(-0.82, 1.77, -0.65)], COLORS.ice, 0.57, 0.85);
    g.box(0.61, 1.49, -0.52, 0.63, 0.32, 0.55, 'dark');
    for (let i = 0; i < 5; i += 1) g.line([point(0.33, 1.55 + i * 0.046, -0.239), point(0.89, 1.55 + i * 0.046, -0.239)], COLORS.ivory, 0.48, 0.65);
    return outputs;
  }

  function hydroDam(g) {
    const front = [], crest = [], rear = [];
    const curve = x => 0.04 + 0.38 * (1 - x * x / 1.69);
    for (let i = 0; i <= 24; i += 1) {
      const x = -1.3 + i / 24 * 2.6, z = curve(x);
      front.push(point(x, 0.08, z + 0.4)); crest.push(point(x, 1.34, z)); rear.push(point(x, 1.34, z - 0.17));
    }
    g.face([...front, ...crest.slice().reverse()], 'rgba(125,147,148,.35)');
    g.face([...crest, ...rear.slice().reverse()], 'rgba(202,212,199,.24)');
    g.line(crest, COLORS.ivory, 0.88, 1.0);g.line(rear, COLORS.ice, 0.48, 0.6);g.line(front, COLORS.ice, 0.55, 0.7);
    // Reservoir and tailwater lie on opposite sides of the curved spillway.
    g.face([point(-1.25, 1.19, -0.8), point(1.25, 1.19, -0.8), ...rear.slice().reverse().map(p => point(p[0], 1.19, p[2]))], 'rgba(86,151,169,.13)');
    for (let i = 0; i < 9; i += 1) {
      const x = -1.2 + i * 0.3, z = curve(x);
      g.line([point(x, 0.09, z + 0.39), point(x, 1.32, z)], COLORS.ivory, 0.42, 0.65);
      g.line([point(x, 1.34, z), point(x, 1.51, z)], COLORS.ivory, 0.42, 0.5);
    }
    g.line(crest.map(p => point(p[0], p[1] + 0.17, p[2])), COLORS.ivory, 0.52, 0.6);
    for (let spill = 0; spill < 3; spill += 1) {
      const x = -0.64 + spill * 0.62;
      g.g.water.push({ group: g, x, z: curve(x) });
      g.line([point(x - 0.16, 1.25, curve(x)), point(x + 0.16, 1.25, curve(x))], COLORS.ice, 0.8, 1.8);
    }
    g.box(0.45, 0.02, 1.05, 1.52, 0.39, 0.52, 'steel');
    for (let i = 0; i < 8; i += 1) g.line([point(-0.22 + i * 0.18, 0.08, 1.319), point(-0.22 + i * 0.18, 0.36, 1.319)], COLORS.ice, 0.55, 0.6);
    return plantInterface(g, 1.18, 0.63);
  }

  function windFarm(g) {
    for (const [x, z, scale] of [[-0.72, -0.27, 0.84], [0.7, -0.65, 0.68], [0.09, 0.52, 1]]) {
      const height = 2.46 * scale;
      g.box(x, 0.02, z, 0.3, 0.09, 0.3, 'dark');
      g.face([point(x - 0.075 * scale, 0.1, z), point(x + 0.075 * scale, 0.1, z), point(x + 0.031 * scale, height, z), point(x - 0.031 * scale, height, z)], 'rgba(196,213,207,.48)');
      g.line([point(x - 0.075 * scale, 0.1, z), point(x - 0.031 * scale, height, z)], COLORS.ivory, 0.85, 0.85);
      g.box(x, height - 0.1 * scale, z - 0.03, 0.17 * scale, 0.18 * scale, 0.36 * scale, 'steel');
      g.g.wind.push({ group: g, x, y: height, z: z + 0.2 * scale, radius: 0.91 * scale, offset: x * 1.7 });
    }
    return plantInterface(g, 1.02, 0.74, COLORS.ice);
  }

  function converter(g, x, z) {
    g.box(x, 0.04, z, 0.49, 0.69, 0.46, 'steel');
    for (let i = 0; i < 5; i += 1) g.line([point(x - 0.16, 0.13 + i * 0.062, z + 0.234), point(x + 0.16, 0.13 + i * 0.062, z + 0.234)], COLORS.ice, 0.64, 0.6);
    const sine = [];
    for (let i = 0; i <= 18; i += 1) sine.push(point(x - 0.14 + i / 18 * 0.28, 0.58 + Math.sin(i / 18 * TAU) * 0.05, z + 0.235));
    g.line(sine, COLORS.gold, 0.82, 0.8);
    const ac = [];
    for (let phase = 0; phase < 3; phase += 1) ac.push(g.insulator(x - 0.15 + phase * 0.15, 0.75, z, 0.18, 0.034));
    return { ac, dc: [g.p(x - 0.17, 0.24, z - 0.234), g.p(x + 0.17, 0.24, z - 0.234)] };
  }

  function solarFarm(g) {
    for (let row = 0; row < 2; row += 1) {
      for (let column = 0; column < 3; column += 1) {
        const x = -1.16 + column * 0.79, z = -0.64 + row * 0.81;
        const panel = [point(x, 0.23, z + 0.62), point(x + 0.72, 0.23, z + 0.62), point(x + 0.72, 0.69, z), point(x, 0.69, z)];
        g.face(panel, 'rgba(71,129,148,.27)');g.line([...panel, panel[0]], COLORS.ice, 0.88, 0.8);
        for (let cell = 1; cell < 4; cell += 1) g.line([point(x + cell * 0.18, 0.23, z + 0.62), point(x + cell * 0.18, 0.69, z)], COLORS.ivory, 0.39, 0.5);
        for (let cell = 1; cell < 3; cell += 1) g.line([point(x, 0.23 + cell / 3 * 0.46, z + 0.62 - cell / 3 * 0.62), point(x + 0.72, 0.23 + cell / 3 * 0.46, z + 0.62 - cell / 3 * 0.62)], COLORS.ice, 0.55, 0.5);
        g.line([point(x + 0.1, 0, z + 0.1), point(x + 0.1, 0.59, z + 0.1)], COLORS.ivory, 0.48, 0.7);
      }
    }
    const interfaceUnit = converter(g, 1.57, 0.41);
    for (let pole = 0; pole < 2; pole += 1) {
      const start = g.p(0.37 + pole * 0.15, 0.15, 0.99);
      g.g.route([start, g.p(1.19 + pole * 0.08, 0.12, 0.99), interfaceUnit.dc[pole]], pole, -0.2, 0.075, COLORS.ice, 0.5);
    }
    return interfaceUnit.ac;
  }

  function batteryStorage(g) {
    g.box(-0.13, 0.02, 0.02, 2.09, 0.1, 1.11, 'dark');
    for (let cabinet = 0; cabinet < 3; cabinet += 1) {
      const x = -0.82 + cabinet * 0.62;
      g.box(x, 0.14, 0, 0.55, 0.91, 0.79, 'steel');
      for (let vent = 0; vent < 5; vent += 1) g.line([point(x - 0.19, 0.27 + vent * 0.047, 0.401), point(x + 0.19, 0.27 + vent * 0.047, 0.401)], COLORS.ivory, 0.56, 0.6);
      g.line([point(x - 0.17, 0.64, 0.403), point(x + 0.17, 0.64, 0.403), point(x + 0.17, 0.86, 0.403), point(x - 0.17, 0.86, 0.403), point(x - 0.17, 0.64, 0.403)], COLORS.ice, 0.58, 0.65);
      g.g.storage.push({ group: g, x, y: 0.675, z: 0.409 });
    }
    const interfaceUnit = converter(g, 1.2, 0.21);
    for (let pole = 0; pole < 2; pole += 1) {
      const start = g.p(0.65, 0.23 + pole * 0.09, -0.18);
      g.g.route([start, g.p(0.84 + pole * 0.08, 0.16, -0.18), interfaceUnit.dc[pole]], pole, -0.21, 0.075, COLORS.ice, 0.55, { storage: true });
    }
    return interfaceUnit.ac;
  }

  function storageState(time) {
    const safeTime = Number.isFinite(time) ? Math.max(0, time) : 0;
    const cycle = safeTime % 18.4;
    if (cycle < 8.2) return { mode: 'discharge', direction: 1, level: lerp(0.85, 0.25, cycle / 8.2) };
    if (cycle < 9.2) return { mode: 'idle', direction: 0, level: 0.25 };
    if (cycle < 17.4) return { mode: 'charge', direction: -1, level: lerp(0.25, 0.85, (cycle - 9.2) / 8.2) };
    return { mode: 'idle', direction: 0, level: 0.85 };
  }

  function transformer(g, stepDown = false, circuit = 'primary') {
    g.box(0, 0, 0, 1.96, 0.12, 1.8, 'dark');
    g.box(0, 0.16, -0.04, 1.27, 1.07, 1.12, 'steel');
    g.box(0, 1.23, -0.04, 1.42, 0.07, 1.24, 'warm');
    // Radiator banks and headers remain visible as separate industrial parts.
    for (const side of [-1, 1]) {
      for (let fin = 0; fin < 11; fin += 1) {
        const x = -0.76 + fin * 0.151;
        g.line([point(x, 0.28, side * 0.72), point(x, 1.14, side * 0.72)], COLORS.ivory, side === 1 ? 0.66 : 0.28, 1.0);
        g.line([point(x + 0.025, 0.3, side * 0.77), point(x + 0.025, 1.12, side * 0.77)], COLORS.ice, 0.32, 0.5);
      }
      g.line([point(-0.85, 0.3, side * 0.73), point(0.84, 0.3, side * 0.73)], COLORS.ivory, 0.52, 1.0);
      g.line([point(-0.85, 1.13, side * 0.73), point(0.84, 1.13, side * 0.73)], COLORS.ivory, 0.61, 1.0);
    }
    g.cylinder(-0.49, 1.49, -0.43, 0.15, 0.92, COLORS.ivory);
    g.line([point(-0.49, 1.34, -0.25), point(-0.49, 1.25, -0.25)], COLORS.gold, 0.55, 0.9);
    const high = [], low = [];
    for (let phase = 0; phase < 3; phase += 1) {
      // Each winding side has its own three insulated, unshorted terminals.
      high.push(g.insulator(-0.43 + phase * 0.43, 1.31, -0.21, 0.65, 0.098));
      low.push(g.insulator(-0.43 + phase * 0.43, 1.31, 0.4, 0.32, 0.07));
    }
    g.box(0.73, 0.4, 0.22, 0.22, 0.48, 0.43, 'dark');
    g.g.flux.push({ point: g.p(0, 0.88, 0.59), radius: 0.4 * g.s, phase: stepDown ? 0.73 : 0.18, zone: stepDown ? `station-${circuit}` : 'source' });
    return { high, low };
  }

  function sendingBus(g, circuit) {
    // Three incoming bays, each with three insulated phase taps. Sources share
    // conductors only inside their assigned station; A and B have no bus tie.
    g.box(0.12, 0, 0, 2.5, 0.08, 1.6, 'dark');
    const bays = [-0.9, -0.15, 0.6].map(x =>
      [-0.56, 0, 0.56].map(z => g.insulator(x, 0.12, z, 0.8, 0.065)));
    const outputs = [-0.56, 0, 0.56].map(z => g.insulator(1.25, 0.12, z, 0.8, 0.065));
    for (let phase = 0; phase < 3; phase += 1) {
      const taps = [...bays.map(bay => bay[phase]), outputs[phase]];
      for (let bay = 0; bay < 3; bay += 1) {
        g.g.route([taps[bay], taps[bay + 1]], phase, 0.015 + bay * 0.03, 0.03,
          circuit === 'primary' ? COLORS.gold : COLORS.ice, 1.05,
          { zone: `sending-${circuit}`, circuit, energizedZone: 'source' });
      }
    }
    return { bays, outputs };
  }

  function tower(g, height = 3.58) {
    const footX = 0.32, footZ = 0.47;
    const shoulder = 0.12;
    for (const sx of [-1, 1]) {
      for (const sz of [-1, 1]) {
        g.box(sx * footX, 0, sz * footZ, 0.21, 0.08, 0.23, 'dark');
        g.line([point(sx * footX, 0.07, sz * footZ), point(sx * shoulder, height * 0.74, sz * shoulder), point(0, height, 0)], COLORS.ivory, sz > 0 ? 0.77 : 0.33, sz > 0 ? 0.92 : 0.65);
      }
    }
    for (let level = 0; level < 7; level += 1) {
      const y0 = 0.1 + level / 7 * height * 0.72;
      const y1 = 0.1 + (level + 1) / 7 * height * 0.72;
      const rx0 = lerp(footX, shoulder, level / 7), rx1 = lerp(footX, shoulder, (level + 1) / 7);
      const rz0 = lerp(footZ, shoulder, level / 7), rz1 = lerp(footZ, shoulder, (level + 1) / 7);
      for (const sign of [-1, 1]) {
        g.line([point(-rx0, y0, sign * rz0), point(rx1, y1, sign * rz1), point(-rx1, y1, sign * rz1), point(rx0, y0, sign * rz0)], COLORS.ivory, sign > 0 ? 0.54 : 0.21, 0.57);
        g.line([point(sign * rx0, y0, -rz0), point(sign * rx1, y1, rz1), point(sign * rx1, y1, -rz1), point(sign * rx0, y0, rz0)], COLORS.ice, 0.36, 0.55);
      }
    }
    const armY = height * 0.77;
    g.line([point(0, armY, -1.03), point(0, armY, 1.03)], COLORS.ivory, 0.9, 1.05);
    g.line([point(0, armY, -1.03), point(0, armY + 0.36, 0), point(0, armY, 1.03)], COLORS.ivory, 0.6, 0.72);
    for (const z of [-0.74, -0.38, 0.38, 0.74]) g.line([point(0, armY, z), point(0, armY + (1 - Math.abs(z)) * 0.34, z)], COLORS.ice, 0.6, 0.6);
    // Conductors run along the route; crossarms extend perpendicular to it.
    const terminals = [];
    terminals.push(g.insulator(0, armY - 0.36, -0.94, 0.34, 0.075));
    terminals.push(g.insulator(0, height - 0.39, 0, 0.34, 0.075));
    terminals.push(g.insulator(0, armY - 0.36, 0.94, 0.34, 0.075));
    // Connections are at the lower ends of suspension insulator strings.
    terminals[0][1] -= 0.34 * g.s;
    terminals[1][1] -= 0.34 * g.s;
    terminals[2][1] -= 0.34 * g.s;
    return terminals;
  }

  function sag(a, b, amount = 0.28, steps = 30) {
    const route = [];
    for (let i = 0; i <= steps; i += 1) {
      const t = i / steps;
      route.push(point(lerp(a[0], b[0], t), lerp(a[1], b[1], t) - 4 * amount * t * (1 - t), lerp(a[2], b[2], t)));
    }
    return route;
  }

  function breakerPole(g, x, z, role, phase, circuit = 'primary') {
    // Sealed interrupter with an illustrative cutaway contact window. The
    // moving contact translates inside the chamber: this is not a load-breaking
    // knife disconnect. Each pole retains its own insulated terminals.
    g.box(x, 0.03, z, 0.89, 0.12, 0.4, 'dark');
    g.box(x - 0.2, 0.16, z, 0.12, 0.24, 0.15, 'steel');
    g.box(x + 0.2, 0.16, z, 0.12, 0.24, 0.15, 'steel');
    g.box(x, 0.4, z, 0.87, 0.29, 0.31, 'steel');
    const input = g.insulator(x - 0.32, 0.7, z, 0.4, 0.072);
    const output = g.insulator(x + 0.32, 0.7, z, 0.4, 0.072);
    const y = 0.54, front = z + 0.168;
    const window = [g.p(x - 0.31, 0.435, front), g.p(x + 0.31, 0.435, front), g.p(x + 0.31, 0.65, front), g.p(x - 0.31, 0.65, front)];
    g.g.face(window, 'rgba(7,14,18,.94)', 1, 0.01);
    const inputLead = [input, g.p(x - 0.32, y, z), g.p(x - 0.3, y, front)];
    const outputLead = [g.p(x + 0.3, y, front), g.p(x + 0.32, y, z), output];
    for (const lead of [inputLead, outputLead]) g.g.line(lead, COLORS.ivory, 0.55, 0.85);
    const breaker = { group: g, x, z: front, y, role, phase, circuit, inputLead, outputLead, window };
    g.g.breakers.push(breaker);
    // Pulses use the same terminal leads and closed contact as the drawing.
    const path = [...inputLead, g.p(x + 0.055, y, front), ...outputLead];
    return { input, output, path };
  }

  function sendingBreaker(g, circuit = 'primary') {
    const inputs = [], outputs = [];
    for (let phase = 0; phase < 3; phase += 1) {
      const pole = breakerPole(g, 0, -0.73 + phase * 0.73, 'sending', phase, circuit);
      inputs.push(pole.input); outputs.push(pole.output);
      g.g.route(pole.path, phase, 0.226, 0.018, COLORS.gold, 0.6, { zone: circuit === 'alternate' ? 'alternate' : 'line', breakerRole: 'sending', circuit, static: false });
    }
    return { inputs, outputs };
  }

  // The braced steel carries the crossbeam. Only the three lower ends of
  // the insulator strings are conductor attachment points.
  function aFrame(g, x = 0, strings = g) {
    for (const z of [-1.23, 1.23]) {
      for (const sign of [-1, 1]) {
        g.box(x + sign * 0.46, 0, z, 0.26, 0.1, 0.26, 'steel');
        g.line([point(x + sign * 0.46, 0.1, z), point(x, 2.66, z)], COLORS.ivory, 0.86, 1.5);
      }
      for (const height of [0.82, 1.53]) {
        const extent = 0.46 * (2.66 - height) / 2.56;
        g.line([point(x - extent, height, z), point(x + extent, height, z)], COLORS.ice, 0.74, 1);
      }
    }
    for (const height of [2.5, 2.68]) {
      g.line([point(x, height, -1.34), point(x, height, 1.34)], COLORS.ivory, 0.85, 1.2);
    }
    g.line(Array.from({ length: 17 }, (_, i) => point(x, 2.5 + i % 2 * 0.18, -1.24 + i * 0.155)), COLORS.ice, 0.68, 0.9);
    return [-0.79, 0, 0.79].map(z => {
      strings.insulator(x, 2.09, z, 0.41, 0.075);
      return strings.p(x, 2.09, z);
    });
  }

  function receivingYard(g, circuit = 'primary') {
    const inputs = aFrame(g, -1.25), outputs = [];
    for (let phase = 0; phase < 3; phase += 1) {
      const z = -0.79 + phase * 0.79;
      const pole = breakerPole(g, -0.26, z, 'receiving', phase, circuit);
      outputs.push(pole.output);
      g.g.route(sag(inputs[phase], pole.input, 0.035, 12), phase, 0.575, 0.022, circuit === 'alternate' ? COLORS.ice : COLORS.gold, 0.6, { zone: circuit === 'alternate' ? 'alternate' : 'line' });
      g.g.route(pole.path, phase, 0.597, 0.018, COLORS.gold, 0.6, { zone: circuit === 'alternate' ? 'alternate' : 'downstream', breakerRole: 'receiving', circuit, static: false });
    }
    for (let i = 0; i < 9; i += 1) g.line([point(-1.6 + i * 0.24, 0.02, 1.4), point(-1.6 + i * 0.24, 0.35, 1.4)], COLORS.muted, 0.22, 0.45);
    g.line([point(-1.6, 0.35, 1.4), point(0.4, 0.35, 1.4)], COLORS.ice, 0.2, 0.45);
    return { inputs, outputs };
  }

  function feederBreaker(g, circuit) {
    const inputs = [], outputs = [];
    for (let phase = 0; phase < 3; phase += 1) {
      const pole = breakerPole(g, 0, -0.6 + phase * 0.6, 'feeder', phase, circuit);
      inputs.push(pole.input); outputs.push(pole.output);
      g.g.route(pole.path, phase, 0.825, 0.015, COLORS.ice, 0.6,
        { zone: `station-${circuit}`, breakerRole: 'feeder', circuit, static: false });
    }
    return { inputs, outputs };
  }

  function house(g, arrival) {
    g.box(0, 0.02, 0, 0.95, 0.69, 0.87, 'warm');
    const ridge = point(0, 1.08, 0), left = point(-0.59, 0.71, 0), right = point(0.59, 0.71, 0);
    g.face([point(left[0], left[1], -0.54), point(ridge[0], ridge[1], -0.54), point(ridge[0], ridge[1], 0.54), point(left[0], left[1], 0.54)], 'rgba(103,110,105,.32)');
    g.face([point(ridge[0], ridge[1], -0.54), point(right[0], right[1], -0.54), point(right[0], right[1], 0.54), point(ridge[0], ridge[1], 0.54)], 'rgba(160,157,137,.29)');
    g.face([point(-0.47, 0.71, 0.44), point(0, 1.01, 0.44), point(0.47, 0.71, 0.44)], 'rgba(153,125,82,.34)');
    g.line([point(-0.59, 0.71, 0.54), point(0, 1.08, 0.54), point(0.59, 0.71, 0.54)], COLORS.gold, 0.72, 0.85);
    g.line([point(0, 1.08, 0.54), point(0, 1.08, -0.54), point(0.59, 0.71, -0.54), point(0.59, 0.71, 0.54)], COLORS.ivory, 0.41, 0.7);
    for (let row = 0; row < 2; row += 1) {
      for (const x of [-0.27, 0.2]) {
        const y = 0.21 + row * 0.27;
        const corners = [g.p(x, y, 0.443), g.p(x + 0.13, y, 0.443), g.p(x + 0.13, y + 0.16, 0.443), g.p(x, y + 0.16, 0.443)];
        unlitPane(g.g, corners);
        g.g.face(corners, 'rgba(239,179,94,.22)', 1, 0.008).emission = true;
        g.g.lights.push({ points: corners, color: COLORS.gold, phase: arrival, strength: 0.52, zone: 'downstream' });
      }
    }
    g.box(-0.33, 0.93, -0.26, 0.13, 0.23, 0.16, 'steel');
    return g.p(-0.45, 0.51, -0.14);
  }

  function dataCenter(g) {
    g.box(0, 0.02, 0, 2.54, 1.0, 1.45, 'dark');
    g.box(0, 1.02, 0, 2.64, 0.055, 1.53, 'steel');
    for (let bay = 0; bay < 6; bay += 1) {
      const x = -1.12 + bay * 0.42;
      g.box(x + 0.035, 0.13, 0.744, 0.27, 0.76, 0.025, 'steel', 0.45);
      for (let row = 0; row < 7; row += 1) {
        const y = 0.2 + row * 0.092;
        g.line([point(x - 0.07, y, 0.766), point(x + 0.13, y, 0.766)], COLORS.ice, 0.45, 0.6);
        const corners = [g.p(x + 0.16, y, 0.776), g.p(x + 0.19, y, 0.776), g.p(x + 0.19, y + 0.028, 0.776), g.p(x + 0.16, y + 0.028, 0.776)];
        g.g.lights.push({ points: corners, color: COLORS.ice, phase: 0.94 + row * 0.002 + bay * 0.003, strength: 0.65, zone: 'downstream' });
      }
    }
    for (let x = -0.86; x < 1; x += 0.84) {
      for (const z of [-0.32, 0.34]) {
        g.box(x, 1.08, z, 0.56, 0.18, 0.47, 'steel');
        g.circle(x, 1.269, z, 0.17, 'xz', COLORS.ice, 0.57, 0.7, 24);
        g.circle(x, 1.271, z, 0.075, 'xz', COLORS.ivory, 0.5, 0.65, 20);
        for (let fin = 0; fin < 5; fin += 1) g.line([point(x - 0.21 + fin * 0.1, 1.13, z + 0.242), point(x - 0.21 + fin * 0.1, 1.23, z + 0.242)], COLORS.ivory, 0.4, 0.48);
      }
    }
    g.box(-1.39, 0.03, -0.12, 0.31, 0.65, 0.53, 'warm');
    return g.p(-1.54, 0.35, -0.12);
  }

  function unlitPane(geometry, corners) {
    // Glazing and frames persist during the outage; only emitted light fades.
    geometry.face(corners, 'rgba(5,14,18,.83)', 1, 0.003);
    geometry.line([...corners, corners[0]], COLORS.muted, 0.4, 0.45, 0.009);
  }

  function loadWindow(g, x, y, z, width, height, color, phase = 0.95, strength = 0.5, zone = 'downstream') {
    const corners = [g.p(x, y, z), g.p(x + width, y, z), g.p(x + width, y + height, z), g.p(x, y + height, z)];
    unlitPane(g.g, corners);
    g.g.face(corners, 'rgba(167,190,179,.13)', 1, 0.007).emission = zone;
    g.g.lights.push({ points: corners, color, phase, strength, zone });
  }

  function distributionCabinet(g, circuit = 'primary') {
    g.box(0, 0.01, 0, 1.09, 0.08, 0.89, 'dark');
    g.box(0, 0.1, 0, 0.95, 0.55, 0.71, 'steel');
    g.box(0, 0.65, 0, 1.01, 0.045, 0.75, 'warm');
    const inputs = [], outputs = [];
    for (let phase = 0; phase < 3; phase += 1) {
      const x = -0.3 + phase * 0.3;
      g.line([point(x - 0.125, 0.16, 0.359), point(x - 0.125, 0.59, 0.359), point(x + 0.125, 0.59, 0.359), point(x + 0.125, 0.16, 0.359)], COLORS.ivory, 0.57, 0.65);
      g.line([point(x + 0.077, 0.32, 0.367), point(x + 0.077, 0.4, 0.367)], COLORS.gold, 0.8, 0.9);
      const input = g.insulator(x, 0.704, -0.2, 0.23, 0.052);
      const output = g.p(x, 0.17, 0.43);
      inputs.push(input);outputs.push(output);
      // Each bay passes one phase independently; there is no common phase bar.
      g.g.route([input, g.p(x, 0.62, -0.2), g.p(x, 0.57, 0.15), g.p(x, 0.17, 0.37), output], phase, 0.813, 0.022, COLORS.gold, 0.53, { zone: `station-${circuit}` });
      loadWindow(g, x - 0.04, 0.5, 0.371, 0.055, 0.03, COLORS.gold, 0.835 + phase * 0.018, 0.4, `station-${circuit}`);
    }
    return { inputs, outputs };
  }

  function cryptoContainer(g) {
    g.box(0, 0.06, 0, 1.88, 0.65, 0.91, 'dark');
    g.box(0, 0.71, 0, 1.96, 0.055, 0.97, 'steel');
    for (let seam = 0; seam < 14; seam += 1) {
      const x = -0.88 + seam * 0.135;
      g.line([point(x, 0.12, -0.46), point(x, 0.68, -0.46)], COLORS.ice, 0.29, 0.55);
    }
    // The ventilated mining enclosure differs from the data center's rack bays.
    for (let fan = 0; fan < 5; fan += 1) {
      const x = -0.72 + fan * 0.36;
      g.circle(x, 0.43, 0.465, 0.135, 'xy', COLORS.ice, 0.79, 0.72, 22);
      g.circle(x, 0.43, 0.467, 0.103, 'xy', COLORS.ivory, 0.42, 0.45, 20);
      for (let blade = 0; blade < 4; blade += 1) {
        const angle = blade / 4 * TAU + 0.35;
        g.line([point(x, 0.43, 0.47), point(x + Math.cos(angle) * 0.104, 0.43 + Math.sin(angle) * 0.104, 0.47)], COLORS.ivory, 0.53, 0.6);
      }
      loadWindow(g, x - 0.08, 0.15, 0.473, 0.12, 0.03, COLORS.ice, 0.945 + fan * 0.004, 0.65);
    }
    for (let grille = 0; grille < 6; grille += 1) g.line([point(0.945, 0.15 + grille * 0.08, -0.35), point(0.945, 0.15 + grille * 0.08, 0.3)], COLORS.ivory, 0.47, 0.5);
    g.box(-0.69, 0.765, -0.18, 0.25, 0.055, 0.27, 'steel');
    return g.p(-0.96, 0.2, -0.18);
  }

  function industrialWorkshop(g) {
    g.box(0, 0.025, 0, 1.95, 0.59, 1.05, 'steel');
    for (let bay = 0; bay < 3; bay += 1) {
      const left = -0.99 + bay * 0.66;
      const ridge = left + 0.46;
      const right = left + 0.66;
      g.face([point(left, 0.62, -0.58), point(ridge, 0.99, -0.58), point(ridge, 0.99, 0.58), point(left, 0.62, 0.58)], 'rgba(152,169,162,.22)');
      g.face([point(ridge, 0.99, -0.58), point(right, 0.62, -0.58), point(right, 0.62, 0.58), point(ridge, 0.99, 0.58)], 'rgba(147,190,193,.15)');
      g.face([point(left, 0.62, 0.531), point(ridge, 0.99, 0.531), point(right, 0.62, 0.531)], 'rgba(86,107,107,.4)');
      g.line([point(left, 0.62, 0.58), point(ridge, 0.99, 0.58), point(right, 0.62, 0.58)], COLORS.ivory, 0.71, 0.72);
      g.line([point(ridge, 0.99, 0.58), point(ridge, 0.99, -0.58)], COLORS.ice, 0.6, 0.58);
      loadWindow(g, left + 0.12, 0.4, 0.539, 0.35, 0.1, COLORS.gold, 0.955 + bay * 0.006, 0.4);
    }
    for (let slat = 0; slat < 6; slat += 1) g.line([point(-0.24, 0.09 + slat * 0.05, 0.54), point(0.24, 0.09 + slat * 0.05, 0.54)], COLORS.ivory, 0.36, 0.45);
    return g.p(-1.0, 0.22, -0.08);
  }

  function commercialBuilding(g) {
    g.box(0, 0.02, 0, 1.31, 1.47, 0.91, 'dark');
    g.box(0, 1.49, 0, 1.42, 0.065, 1.01, 'steel');
    for (let row = 0; row < 4; row += 1) {
      for (let column = 0; column < 3; column += 1) {
        const x = -0.54 + column * 0.37;
        const y = 0.27 + row * 0.29;
        loadWindow(g, x, y, 0.463, 0.25, 0.2, row % 2 ? COLORS.ivory : COLORS.gold, 0.945 + row * 0.006 + column * 0.004, 0.38);
      }
      g.line([point(-0.61, 0.24 + row * 0.29, 0.47), point(0.61, 0.24 + row * 0.29, 0.47)], COLORS.ivory, 0.47, 0.5);
    }
    g.box(0, 0.24, 0.57, 0.64, 0.04, 0.3, 'steel');
    g.box(0.22, 1.555, -0.17, 0.39, 0.16, 0.34, 'steel');
    return g.p(-0.67, 0.21, -0.16);
  }

  function highRise(g, floors, color) {
    const height = 0.32 + floors * 0.27;
    g.box(0, 0.02, 0, 1.24, height, 1.02, 'dark');
    g.box(0, height + 0.02, 0, 1.32, 0.055, 1.1, 'steel');
    // A recessed mechanical crown and fine floor bands keep the skyline in
    // the same architectural wireframe style as the smaller commercial loads.
    g.box(0.06, height + 0.075, -0.08, 0.79, 0.22, 0.7, 'steel');
    g.box(0.06, height + 0.295, -0.08, 0.87, 0.035, 0.77, 'steel');
    for (let row = 0; row < floors; row += 1) {
      const y = 0.26 + row * 0.27;
      for (let column = 0; column < 4; column += 1) {
        loadWindow(g, -0.52 + column * 0.28, y, 0.518, 0.18, 0.17,
          (row + column) % 4 === 0 ? COLORS.gold : color,
          0.95 + row * 0.002 + column * 0.003, 0.25);
      }
      g.line([point(-0.62, y - 0.055, 0.525), point(0.62, y - 0.055, 0.525), point(0.62, y - 0.055, -0.51)], COLORS.ice, 0.4, 0.5);
      for (let bay = 0; bay < 3; bay += 1) {
        const z = -0.4 + bay * 0.3;
        const corners = [g.p(0.627, y, z), g.p(0.627, y, z + 0.19), g.p(0.627, y + 0.17, z + 0.19), g.p(0.627, y + 0.17, z)];
        unlitPane(g.g, corners);
        g.g.lights.push({ points: corners, color, phase: 0.96 + row * 0.002, strength: 0.2, zone: 'downstream' });
      }
    }
    for (const x of [-0.6, -0.01, 0.6]) g.line([point(x, 0.12, 0.53), point(x, height, 0.53)], COLORS.ivory, 0.46, 0.6);
    g.box(0, 0.2, 0.63, 0.66, 0.045, 0.28, 'steel');
    return g.p(-0.64, 0.2, -0.16);
  }

  function connectThree(geometry, from, to, start, duration, amount = 0.13, color = COLORS.gold, options = {}) {
    const zone = options.zone || 'source';
    const label = zone === 'line' ? 'Transmission line A' : zone === 'alternate' ? 'Transmission line B'
      : zone.startsWith('distribution') ? 'Distribution feeder' : 'Substation leads';
    const span = geometry.part(label, true);
    for (let phase = 0; phase < 3; phase += 1) span.route(sag(from[phase], to[phase], amount), phase, start, duration, color, 0.65, options);
    return span;
  }

  function distributionPole(g) {
    // Lower, simple crossarms distinguish distribution from lattice transmission.
    g.box(0, 0, 0, 0.12, 2.3, 0.12, 'warm');
    g.line([point(0, 1.97, -0.65), point(0, 1.97, 0.65)], COLORS.ivory, 0.95, 1.65);
    g.line([point(0, 1.6, -0.04), point(0, 1.97, -0.48), point(0, 1.97, 0.48), point(0, 1.6, 0.04)], COLORS.ice, 0.7, 0.7);
    return [-0.53, 0, 0.53].map(z => g.insulator(0, 1.98, z, 0.2, 0.055));
  }

  function serviceTransformer(g) {
    // A visible pad-mounted transformer separates primary feeder and services.
    g.box(0, 0, 0, 1.0, 0.12, 0.86, 'dark');
    g.box(0, 0.12, 0, 0.85, 0.72, 0.66, 'warm');
    g.box(0, 0.84, 0, 0.94, 0.08, 0.75, 'steel');
    for (let i = 0; i < 6; i += 1) g.line([point(-0.32 + i * 0.12, 0.24, 0.34), point(-0.32 + i * 0.12, 0.73, 0.34)], COLORS.ivory, 0.7, 0.8);
    const primary = [], secondary = [];
    for (let phase = 0; phase < 3; phase += 1) {
      primary.push(g.insulator(-0.27 + phase * 0.27, 0.93, -0.16, 0.2, 0.045));
      secondary.push(g.p(-0.27 + phase * 0.27, 0.27, 0.4));
    }
    return { primary, secondary };
  }

  function foldedLayout(narrowPhone) {
    // Lay out successive rows in projected horizontal coordinates. Undo the
    // neutral camera's shear so the two bays line up despite their depth.
    const at = (x, z, size) => [x * (1 - z * 0.3 / 28) - z * 0.43, z, size];
    const sources = narrowPhone ? -9.65 : -9.1;
    const a = -1.14, b = 3.05;
    return {
      nuclear: at(-6, sources, 0.68), gas: at(-3.59, sources, 0.68),
      wind: at(-1.31, sources, 0.68), solar: at(0.86, sources, 0.72),
      hydro: at(3.51, sources, 0.79), battery: at(5.94, sources, 0.74),
      sourceBus: at(-6.09, a, 0.49), alternateSourceBus: at(-6.09, b, 0.49),
      stepUp: at(-4.65, a, 0.64), alternateStepUp: at(-4.65, b, 0.64),
      sending: at(-3.55, a, 0.54), alternateSending: at(-3.55, b, 0.54),
      towers: [-2.52, -0.4, 1.78].map(x => at(x, a, 0.55)),
      alternateTowers: [-1.92, 1.08].map(x => at(x, b, 0.55)),
      yard: at(3.54, a, 0.56), alternateYard: at(3.54, b, 0.56),
      receiving: at(4.56, a, 0.65), alternateReceiving: at(4.56, b, 0.65),
      distribution: at(5.58, a, 0.52), alternateDistribution: at(5.58, b, 0.52),
      feeder: at(6.38, a, 0.5), alternateFeeder: at(6.38, b, 0.5),
      poles: [4.25, 2.96, 1.64].map(x => at(x, 8, 0.52)),
      alternatePoles: [4.25, 2.96, 1.64].map(x => at(x, 10.25, 0.52)),
      service: at(0.8, 9.43, 0.7),
      data: at(-3.66, 8.24, 0.61), crypto: at(-1.84, 8.24, 0.54),
      industrial: at(-3.78, 10.48, 0.57), commercial: at(-0.48, 8.37, 0.6),
      highRises: [at(-6.38, 10.12, 0.49), at(-5.36, 10.23, 0.48)],
      houses: [at(-2.01, 10.49, 0.73), at(-0.69, 10.49, 0.71)],
    };
  }

  function build(mobile, narrowPhone = false) {
    const geometry = new Geometry();
    const layout = mobile ? foldedLayout(narrowPhone) : {
      nuclear: [-11.84, -4, 0.92], wind: [-8.7, -3.2, 0.79], hydro: [-13.65, 0.1, 0.85],
      gas: [-10.43, 0.66, 0.76], solar: [-14.35, 3.1, 0.84], battery: [-11.3, 3.12, 0.83],
      sourceBus: [-7.48, -1.28, 0.63], alternateSourceBus: [-8.18, 2.62, 0.63],
      stepUp: [-5.85, -1.05, 0.87], alternateStepUp: [-6.56, 2.65, 0.86],
      sending: [-4.5, -1.05, 0.75],
      towers: [[-3.12, -0.9, 0.88], [-0.14, -0.9, 0.92], [2.5, -0.9, 0.88]],
      alternateSending: [-5.22, 2.65, 0.75], alternateTowers: [[-3.4, 2.65, 0.84], [0.82, 2.65, 0.84]],
      alternateYard: [4.1, 2.65, 0.83],
      yard: [5.08, -1.05, 0.83], receiving: [6.55, -1.05, 0.82], distribution: [7.91, -1.05, 0.72], feeder: [8.78, -1.05, 0.6],
      alternateReceiving: [5.52, 2.65, 0.82], alternateDistribution: [6.91, 2.65, 0.72], alternateFeeder: [7.78, 2.65, 0.6],
      poles: [[9.54, -1.22, 0.83], [10.95, -1.22, 0.83], [12.35, -1.22, 0.83]],
      alternatePoles: [[8.66, 2.75, 0.81], [9.95, 2.75, 0.81], [11.23, 2.75, 0.81]], service: [11.95, 1.34, 0.9],
      data: [13.88, -0.48, 0.84], crypto: [13.63, -3.47, 0.8], industrial: [16.5, -1.55, 0.84], commercial: [15.37, 0.87, 0.7],
      highRises: [[16.16, -4.04, 0.78], [18.07, -3.83, 0.75]],
      houses: [[12.49, 2.92, 0.91], [14.03, 2.92, 0.88], [15.57, 2.92, 0.94]],
    };
    const make = (values, label, zone) => new Group(label ? geometry.part(label, false, zone) : geometry, ...values);
    const sources = [
      { id: 'nuclear', circuit: 'primary', bay: 0, outputs: nuclearPlant(make(layout.nuclear, 'Nuclear plant')) },
      { id: 'gas', circuit: 'alternate', bay: 0, outputs: gasPlant(make(layout.gas, 'Gas plant')) },
      { id: 'hydro', circuit: 'primary', bay: 1, outputs: hydroDam(make(layout.hydro, 'Hydroelectric dam')) },
      { id: 'wind', circuit: 'primary', bay: 2, outputs: windFarm(make(layout.wind, 'Wind farm')) },
      { id: 'solar', circuit: 'alternate', bay: 1, outputs: solarFarm(make(layout.solar, 'Solar farm')) },
      { id: 'battery', circuit: 'alternate', bay: 2, outputs: batteryStorage(make(layout.battery, 'Battery storage')), storage: true },
    ];
    const sourceBuses = {
      primary: sendingBus(make(layout.sourceBus, 'Sending bus A'), 'primary'),
      alternate: sendingBus(make(layout.alternateSourceBus, 'Sending bus B'), 'alternate'),
    };
    const stepUp = transformer(make(layout.stepUp, 'Step-up transformer A', 'sending-primary'), false, 'primary');
    const alternateStepUp = transformer(make(layout.alternateStepUp, 'Step-up transformer B', 'sending-alternate'), false, 'alternate');
    const sending = sendingBreaker(make(layout.sending, 'Sending breaker A'));
    const towers = layout.towers.map((position, index) => tower(make(position, 'Transmission tower A', index === 1 ? 'line' : null), index === 1 ? 3.68 : 3.52));
    const yard = receivingYard(make(layout.yard, 'Receiving yard A'));
    const alternateSending = sendingBreaker(make(layout.alternateSending, 'Sending breaker B'), 'alternate');
    const alternateTowers = layout.alternateTowers.map(position => tower(make(position, 'Transmission tower B', 'alternate'), 3.1));
    const alternateYard = receivingYard(make(layout.alternateYard, 'Receiving yard B'), 'alternate');
    const receiving = transformer(make(layout.receiving, 'Step-down transformer A', 'station-primary'), true);
    const distribution = distributionCabinet(make(layout.distribution, 'Switchgear A'));
    const feeder = feederBreaker(make(layout.feeder, 'Feeder breaker A'), 'primary');
    const alternateReceiving = transformer(make(layout.alternateReceiving, 'Step-down transformer B', 'station-alternate'), true, 'alternate');
    const alternateDistribution = distributionCabinet(make(layout.alternateDistribution, 'Switchgear B'), 'alternate');
    const alternateFeeder = feederBreaker(make(layout.alternateFeeder, 'Feeder breaker B'), 'alternate');
    const poles = layout.poles.map((position, i) => distributionPole(make(position, 'Distribution pole A', i === 1 ? 'distribution-primary' : null)));
    const alternatePoles = layout.alternatePoles.map((position, i) => distributionPole(make(position, 'Distribution pole B', i === 1 ? 'distribution-alternate' : null)));
    const services = serviceTransformer(make(layout.service, 'Service transformer'));
    const campus = [
      { terminal: dataCenter(make(layout.data, 'Data center')), color: COLORS.ice },
      { terminal: cryptoContainer(make(layout.crypto, 'Crypto mining')), color: COLORS.ice },
      { terminal: industrialWorkshop(make(layout.industrial, 'Industrial load')), color: COLORS.gold },
      { terminal: commercialBuilding(make(layout.commercial, 'Commercial load')), color: COLORS.ivory },
      ...layout.highRises.map((position, index) => ({
        terminal: highRise(make(position, 'High-rise building'), index === 0 ? 11 : 8, COLORS.ice), color: COLORS.ice,
      })),
    ];
    const homes = layout.houses.map((position, index) => house(make(position, 'Home'), 0.94 + index * 0.038));

    // Each plant has a dedicated three-phase tie to its own station bay.
    // The A/B allocation is a layout assumption, not a real dispatch or model.
    // DC panels and cells connect through their converters before these ties.
    for (const source of sources) {
      const tie = geometry.part(source.storage ? 'Battery connection' : 'Generation tie', true);
      for (let phase = 0; phase < 3; phase += 1) {
        const start = source.outputs[phase], end = sourceBuses[source.circuit].bays[source.bay][phase];
        // Fold the incoming ties along the left margin on phones, leaving the
        // two transmission corridors clear. The bend belongs to this tie only.
        const bend = point(-6.4 - start[2] * 0.43 - source.bay * 0.15, 0.44 + phase * 0.09,
          start[2] + (source.circuit === 'primary' ? 1.2 : 2.38));
        const lead = mobile ? [...sag(start, bend, 0.05, 14), ...sag(bend, end, 0.035, 16).slice(1)]
          : sag(start, end, 0.09);
        tie.route(lead, phase, -0.125, 0.14,
          source.circuit === 'primary' ? COLORS.gold : COLORS.ice, mobile ? 0.59 : 0.9,
          { sourceId: source.id, bayIndex: source.bay, circuit: source.circuit,
            zone: `sending-${source.circuit}`, energizedZone: 'source', storage: Boolean(source.storage) });
      }
    }

    connectThree(geometry, sourceBuses.primary.outputs, stepUp.low, 0.105, 0.06, mobile ? 0.045 : 0.16, COLORS.ice,
      { zone: 'sending-primary', circuit: 'primary', energizedZone: 'source' });
    connectThree(geometry, sourceBuses.alternate.outputs, alternateStepUp.low, 0.105, 0.06, mobile ? 0.045 : 0.16, COLORS.ice,
      { zone: 'sending-alternate', circuit: 'alternate', energizedZone: 'source' });
    connectThree(geometry, stepUp.high, sending.inputs, 0.2, 0.026, 0.025, COLORS.gold,
      { zone: 'sending-primary', circuit: 'primary' });
    connectThree(geometry, sending.outputs, towers[0], 0.244, 0.051, mobile ? 0.045 : 0.12, COLORS.gold, { zone: 'line' });
    connectThree(geometry, towers[0], towers[1], 0.295, 0.105, mobile ? 0.18 : 0.4, COLORS.gold, { zone: 'line' });
    connectThree(geometry, towers[1], towers[2], 0.40, 0.105, mobile ? 0.18 : 0.39, COLORS.gold, { zone: 'line' });
    connectThree(geometry, towers[2], yard.inputs, 0.505, 0.07, mobile ? 0.07 : 0.2, COLORS.gold, { zone: 'line' });
    connectThree(geometry, yard.outputs, receiving.high, 0.62, 0.085, 0.055, COLORS.gold,
      { zone: 'station-primary', circuit: 'primary' });
    // Separate sending transformers have no shared high-voltage connection.
    connectThree(geometry, alternateStepUp.high, alternateSending.inputs, 0.2, 0.026, 0.05, COLORS.ice,
      { zone: 'sending-alternate', circuit: 'alternate' });
    const alternateChain = [alternateSending.outputs, ...alternateTowers, alternateYard.inputs];
    alternateChain.slice(1).forEach((to, index) => connectThree(geometry, alternateChain[index], to,
      0.244 + index * 0.11, 0.11, mobile ? 0.12 : 0.3, COLORS.ice, { zone: 'alternate' }));
    connectThree(geometry, alternateYard.outputs, alternateReceiving.high, 0.62, 0.085, 0.055, COLORS.ice, { zone: 'station-alternate' });
    geometry.annotations = [
      { point: stepUp.high[1], text: 'Sending A', zone: 'sending-primary', breakerRoles: ['sending'], side: 'top', slot: 0 },
      { point: towers[1][1], text: 'A · transmission', zone: 'line', side: 'top', slot: 1 },
      { point: receiving.high[1], text: 'Receiving A', zone: 'station-primary', breakerRoles: ['receiving', 'feeder'], side: 'top', slot: 2 },
      { point: poles[1][1], text: mobile ? 'Feeder A' : 'Distribution A', zone: 'distribution-primary', side: 'top', slot: 3 },
      { point: make(layout.alternateStepUp).p(0, 0.15, 0.85), text: 'Sending B', zone: 'sending-alternate', side: 'bottom', slot: 0 },
      { point: make(layout.alternateTowers[0]).p(0, 0.1, 0.42), text: mobile ? 'B · alternate' : 'B · alternate path', zone: 'alternate', side: 'bottom', slot: 1 },
      { point: make(layout.alternateReceiving).p(0, 0.15, 0.85), text: 'Receiving B', zone: 'station-alternate', side: 'bottom', slot: 2 },
      { point: make(layout.alternatePoles[1]).p(0, 0, 0), text: mobile ? 'Feeder B' : 'Distribution B', zone: 'distribution-alternate', side: 'bottom', slot: 3 },
    ];
    // The strike lands on one phase conductor, not on a shared three-phase
    // junction. The circuit's three poles nevertheless trip together.
    geometry.strike = sag(towers[1][2], towers[2][2], mobile ? 0.18 : 0.39)[17];

    // Each receiving station feeds its own three-pole overhead distribution run.
    // The feeders join only at the load-side service-transformer primary bus.
    // Compatible transformer ratios/phase shifts and adequate spare capacity
    // are assumptions; this artwork does not solve parallel transformer loading.
    const direction = mobile ? -1 : 1;
    for (const [tx, cabinet, outlet, feederPoles, circuit] of [
      [receiving, distribution, feeder, poles, 'primary'],
      [alternateReceiving, alternateDistribution, alternateFeeder, alternatePoles, 'alternate'],
    ]) {
      const zone = `station-${circuit}`;
      connectThree(geometry, tx.low, cabinet.inputs, 0.77, 0.043, 0.09, COLORS.gold, { zone });
      connectThree(geometry, cabinet.outputs, outlet.inputs, 0.813, 0.012, 0.05, COLORS.ice, { zone });
      // With the load-side tie closed, B can back-energize A's idle feeder up
      // to its open MV contact. Energization and transfer remain separate.
      const feederOptions = { zone: `distribution-${circuit}`, circuit, energizedZone: 'downstream' };
      const color = circuit === 'primary' ? COLORS.gold : COLORS.ice;
      connectThree(geometry, outlet.outputs, feederPoles[0], 0.84, 0.02, 0.05, color, feederOptions);
      connectThree(geometry, feederPoles[0], feederPoles[1], 0.86, 0.025, 0.12, color, feederOptions);
      connectThree(geometry, feederPoles[1], feederPoles[2], 0.885, 0.025, 0.12, color, feederOptions);
      connectThree(geometry, feederPoles[2], services.primary, 0.91, 0.025, 0.08, color, feederOptions);
    }
    const serviceLines = campus.map(() => geometry.part('Service connection', true));
    for (let phase = 0; phase < 3; phase += 1) {
      const phaseFork = services.secondary[phase];
      campus.forEach((load, index) => {
        const end = point(load.terminal[0], load.terminal[1] + phase * 0.034, load.terminal[2] + phase * 0.075);
        serviceLines[index].route([phaseFork, point(phaseFork[0] + direction * 0.18, 0.16 + phase * 0.035, end[2]), end], phase, 0.94, 0.05, load.color, 0.7, { zone: 'downstream' });
      });
    }
    homes.forEach((home, index) => {
      const start = services.secondary[index % 3];
      geometry.part('Home service', true).route([start, point(start[0] + direction * 0.16, 0.24, home[2]), point(home[0] - direction * 0.1, 0.24, home[2]), home], index, 0.94, 0.05, COLORS.gold, 0.85, { zone: 'downstream' });
    });

    // A faint site survey plane grounds the equipment without a boxed diorama.
    const halfWidth = mobile ? 5.9 : 13.4;
    if (!mobile) {
      const strip = [[-3.78, 0, -2.15], [3.14, 0, -2.15], [3.14, 0, 3.82], [-3.78, 0, 3.82]];
      geometry.face(strip, '#49bbb0', 0.105, -20);
      for (const z of [-2.15, 3.82]) {
        for (let x = -3.78; x < 3.08; x += 0.4) {
          geometry.line([point(x, 0, z), point(x + 0.23, 0, z)], COLORS.gold, 0.6, 0.96, -10);
        }
      }
    }
    for (let z = -3.1; z < 3.5; z += 0.65) geometry.line([point(-halfWidth, -0.065, z), point(halfWidth, -0.065, z)], COLORS.muted, 0.07, 0.45, -30);
    for (let x = -halfWidth; x < halfWidth; x += mobile ? 0.7 : 1.15) geometry.line([point(x, -0.068, -3.1), point(x, -0.068, 3.5)], COLORS.muted, 0.07, 0.45, -30);
    return geometry.finish();
  }

  const models = new Map();
  const detailBuilders = { substation: window.PowerSubstation?.build, corridor: window.PowerCorridor?.build };
  const views = Object.freeze(['overview', ...Object.keys(detailBuilders).filter(key => typeof detailBuilders[key] === 'function')]);
  const temp = new Float32Array(2);
  const temp2 = new Float32Array(2);
  const lightBuffer = new Float32Array(8);

  function projection(p, view, output, index = 0) {
    if (view.project) return view.project(p, output, index);
    const depth = p[2];
    const perspective = 28 / (28 - depth * 0.3 - p[1] * 0.1);
    output[index] = view.cx + (p[0] + depth * view.depthX) * view.scale * perspective;
    output[index + 1] = view.ground + (depth * view.depthY - p[1] * (view.vertical || 0.95)) * view.scale * perspective;
  }

  function path(ctx, points, view, buffer) {
    ctx.beginPath();
    for (let i = 0; i < points.length; i += 1) {
      projection(points[i], view, buffer, i * 2);
      if (i === 0) ctx.moveTo(buffer[0], buffer[1]);
      else ctx.lineTo(buffer[i * 2], buffer[i * 2 + 1]);
    }
  }

  function glow(ctx, x, y, radius, color, opacity) {
    ctx.fillStyle = color;
    ctx.globalAlpha = opacity * 0.055;
    ctx.beginPath(); ctx.arc(x, y, radius * 3.8, 0, TAU); ctx.fill();
    ctx.globalAlpha = opacity * 0.13;
    ctx.beginPath(); ctx.arc(x, y, radius * 1.9, 0, TAU); ctx.fill();
    ctx.globalAlpha = opacity;
    ctx.beginPath(); ctx.arc(x, y, Math.max(0.55, radius * 0.5), 0, TAU); ctx.fill();
  }

  function eventPulse(time, phase, spread = 0.1) {
    const spacing = 1 / 3;
    const cycle = ((time / 9.2 - phase) % spacing + spacing) % spacing;
    return Math.exp(-Math.pow(Math.min(cycle, spacing - cycle) / (spread * 0.72), 2));
  }

  function routePower(route, event) {
    if (route.zone === 'station-primary' || route.zone === 'distribution-primary') return event.primaryStationFlow;
    if (route.zone === 'station-alternate' || route.zone === 'distribution-alternate') return event.alternateStationFlow;
    if (route.zone === 'sending-primary') return event.lineFlow;
    if (route.circuit === 'alternate' || route.zone === 'alternate') return event.alternatePower;
    if (route.breakerRole === 'sending' || route.breakerRole === 'receiving') return event.lineFlow;
    if (route.breakerRole === 'feeder' && event.primaryFeederOpen > 0) return 0;
    if (route.zone === 'line') return event.lineFlow;
    if (route.zone === 'downstream') return event.downstreamPower;
    return 1;
  }

  function zonePower(zone, event) {
    if (zone === 'station-primary') return event.primaryStationPower;
    if (zone === 'station-alternate') return event.alternateStationPower;
    if (zone === 'line') return event.linePower;
    return zone === 'downstream' || zone === 'distribution-primary' || zone === 'distribution-alternate' ? event.downstreamPower : 1;
  }

  // Follow every bend between the tail and the head. In particular, a trail
  // must never cut across a service drop or extend past an open terminal.
  function drawTrail(ctx, route, view, scaled, direction, fade, head) {
    const points = route.points;
    const last = points.length - 1;
    const previous = clamp(scaled - direction * last * 0.19, 0, last);
    const index = Math.min(last - 1, Math.floor(previous));
    const a = points[index], b = points[index + 1], part = previous - index;
    projection(point(lerp(a[0], b[0], part), lerp(a[1], b[1], part), lerp(a[2], b[2], part)), view, temp2);
    const length = Math.hypot(head[0] - temp2[0], head[1] - temp2[1]);
    const longSpan = length > 5;
    if (longSpan) {
      const trail = ctx.createLinearGradient(temp2[0], temp2[1], head[0], head[1]);
      trail.addColorStop(0, 'transparent');
      trail.addColorStop(0.7, route.color);
      trail.addColorStop(1, COLORS.white);
      ctx.strokeStyle = trail;
    } else ctx.strokeStyle = route.color;
    ctx.beginPath();
    ctx.moveTo(temp2[0], temp2[1]);
    const first = direction > 0 ? Math.floor(previous) + 1 : Math.ceil(previous) - 1;
    for (let i = first; (scaled - i) * direction > 0; i += direction) {
      projection(points[i], view, temp2);
      ctx.lineTo(temp2[0], temp2[1]);
    }
    ctx.lineTo(head[0], head[1]);
    if (longSpan) {
      ctx.globalAlpha = fade * 0.15;
      ctx.lineWidth = 4;
      ctx.stroke();
    }
    ctx.globalAlpha = fade * 0.86;
    ctx.lineWidth = longSpan ? 1.45 : 1;
    ctx.stroke();
  }

  function drawRoutes(ctx, geometry, view, time, event = getEventState()) {
    ctx.globalCompositeOperation = 'lighter';
    const battery = storageState(time);
    for (const route of geometry.routes) {
      const power = routePower(route, event);
      if (power <= 0) continue;
      const direction = route.storage ? battery.direction : 1;
      if (direction === 0) continue;
      const extraFlow = ['alternate', 'sending-alternate', 'station-alternate', 'distribution-alternate'].includes(route.zone) ? event.redistributionGain : 0;
      for (let train = 0; train < (extraFlow > 0 ? 6 : 3); train += 1) {
        // Mirror the entire storage interval, not only each path. Charging must
        // enter along the dedicated AC tie before continuing through converter to DC.
        const start = direction === -1 ? -0.195 - (route.start + route.duration) : route.start;
        const offset = train < 3 ? train / 3 : (train - 3) / 3 + 1 / 6;
        const clock = ((time / 9.2 - start - route.phase * 0.018 + offset) % 1 + 1) % 1;
        if (clock > route.duration) continue;
        const progress = clock / route.duration;
        const scaled = (direction === 1 ? progress : 1 - progress) * (route.points.length - 1);
        const index = Math.min(route.points.length - 2, Math.floor(scaled));
        const part = scaled - index;
        const a = route.points[index], b = route.points[index + 1];
        const position = point(lerp(a[0], b[0], part), lerp(a[1], b[1], part), lerp(a[2], b[2], part));
        projection(position, view, temp);
        const fade = Math.min(1, Math.sin(progress * Math.PI) * 3.0) * power * (train < 3 ? 1 : extraFlow);
        const transmission = route.zone === 'line' || route.zone === 'alternate';
        const radius = transmission ? (view.mobile ? 2 : 3) : (view.mobile ? 1.4 : 1.9);
        glow(ctx, temp[0], temp[1], radius, route.color, fade);
        drawTrail(ctx, route, view, scaled, direction, fade, temp);
      }
    }
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
  }

  function breakerOpening(breaker, event) {
    return breaker.circuit === 'alternate' ? 0 : breaker.role === 'sending' ? event.sendingOpen
      : breaker.role === 'feeder' ? event.primaryFeederOpen : event.receivingOpen;
  }

  // Use the same state as the drawing. An energized span or transformer
  // can be open-ended or backfed without carrying through-transfer.
  function inspectionStatus(part, time, event) {
    if (part.caption) return part.caption;
    if (part.zone === 'ccvt') return event.linePower ? 'CCVT · line energized' : 'CCVT · line isolated';
    if (part.zone === 'pt') return event.primaryStationPower ? 'PT · energized' : 'PT · isolated';
    if (part.zone === 'ct') return event.lineFlow ? 'CT · through-flow' : 'CT · no through-flow';
    if (part.storage.length) {
      const mode = storageState(time).mode;
      return mode === 'charge' ? 'Charging' : mode === 'discharge' ? 'Discharging' : 'Idle';
    }
    if (part.breakers.length) {
      // All three poles of each illustrated breaker move together.
      const gap = breakerOpening(part.breakers[0], event);
      if (gap === 0) return 'Contacts closed';
      if (gap === 1) return 'Contacts open';
      return event.stage === 'reclosing' ? 'Contacts closing' : 'Contacts opening';
    }
    if (part.zone === 'station-primary' || part.zone === 'station-alternate') {
      return zonePower(part.zone, event) ? 'Energized' : 'Isolated';
    }
    const span = part.wire && part.routes[0]?.zone;
    if (span === 'line') return event.linePower ? 'Energized' : 'Isolated';
    if (span === 'alternate') return event.alternatePower ? 'Energized' : 'Isolated';
    return '';
  }

  function drawBreakerContacts(ctx, breaker, view, open) {
    const { group: g, x, y, z } = breaker;
    const segments = [
      [g.p(x - 0.3, y, z), g.p(x + 0.055 - open * 0.29, y, z)],
      [g.p(x + 0.055, y, z), g.p(x + 0.3, y, z)],
    ];
    for (const [start, end] of segments) {
      projection(start, view, temp); projection(end, view, temp2);
      ctx.beginPath(); ctx.moveTo(temp[0], temp[1]); ctx.lineTo(temp2[0], temp2[1]); ctx.stroke();
    }
    // Square tips belong to the same projected contact ends in both passes.
    for (const contactX of [x + 0.055 - open * 0.29, x + 0.055]) {
      projection(g.p(contactX, y - 0.043, z), view, temp);
      projection(g.p(contactX, y + 0.043, z), view, temp2);
      ctx.beginPath(); ctx.moveTo(temp[0], temp[1]); ctx.lineTo(temp2[0], temp2[1]); ctx.stroke();
    }
  }

  function drawBreakers(ctx, geometry, view, event, showIndicators = true) {
    for (const breaker of geometry.breakers) {
      const { group: g, x, z } = breaker;
      const open = breakerOpening(breaker, event);
      const color = open > 0.01 ? '#d9a274' : COLORS.ice;
      ctx.strokeStyle = COLORS.ivory;ctx.globalAlpha = 0.9;ctx.lineWidth = view.mobile ? 1.25 : 1.65;
      drawBreakerContacts(ctx, breaker, view, open);
      if (showIndicators) {
        projection(g.p(x + 0.32, 0.29, z), view, temp);
        glow(ctx, temp[0], temp[1], view.mobile ? 1.15 : 1.7, color, 0.73);
      }
    }
    ctx.globalAlpha = 1;
  }

  function drawBreakerCues(ctx, geometry, view, event) {
    // Highlight the actual three-pole cutaway and its connected terminal leads.
    // All coordinates are shared with the apparatus: no enlarged symbol can
    // mask another circuit or imply a gap away from the conductor being opened.
    ctx.save();
    try {
      for (const breaker of geometry.breakers) {
        const open = breakerOpening(breaker, event);
        if (open <= 0.01) continue;
        ctx.globalAlpha = 1; ctx.fillStyle = '#071014';
        path(ctx, breaker.window, view, lightBuffer); ctx.closePath(); ctx.fill();
        ctx.strokeStyle = '#ffe0ad'; ctx.lineWidth = view.mobile ? 1.25 : 1.65;
        drawBreakerContacts(ctx, breaker, view, open);
        // Follow each bushing down to the chamber so the isolated line can be
        // traced to its opening contacts instead of to a floating status icon.
        ctx.globalAlpha = 0.85; ctx.lineWidth = view.mobile ? 0.9 : 1.1;
        for (const lead of [breaker.inputLead, breaker.outputLead]) {
          path(ctx, lead, view, lightBuffer); ctx.stroke();
        }
      }
    } finally { ctx.restore(); }
  }

  function camera(width, height, mobile, mode, px, py) {
    const frame = { width, height, mode, mobile, cx: width * 0.5 };
    if (mode === 'corridor') return {
      ...frame, ground: height * (mobile ? 0.64 : 0.67),
      scale: Math.min(width / (mobile ? 11.55 : 22), height / (mobile ? 29 : 28)),
      depthX: 0.32 + px * 0.04, depthY: 0.47 + py * 0.02,
    };
    if (mode === 'substation') return {
      ...frame, ground: height * (mobile ? 0.66 : 0.717),
      scale: Math.min(width / (mobile ? 11.65 : 22.9), height / (mobile ? 23 : 20)),
      depthX: 0.36 + px * 0.06, depthY: (mobile ? 0.52 : 0.37) + py * 0.02,
    };
    const scale = mobile ? Math.min(width / 15, 32) : Math.min(width / 35.5, height / 23.4);
    return {
      ...frame, cx: width * (mobile ? 0.5 : 0.465),
      ground: height * (mobile ? 0.628 : 0.698), scale,
      depthX: 0.43 + px * (mobile ? 0.016 : 0.045),
      depthY: (mobile ? 9.86 / scale : Math.max(0.35, 10.5 / scale)) + py * (mobile ? 0.008 : 0.02),
      vertical: mobile ? 23 / scale : Math.max(0.84, 21 / scale),
    };
  }

  // Horizontal callout positions in the neutral camera's drawing units.
  // Separate rows keep labels fixed even as outage captions change length.
  const calloutRows = {
    overview: { top: [-6.87, -0.58, 5.68, 11.35], bottom: [-5.71, -1.12, 6.32, 11.7] },
    substation: { top: [-6.2, -2.1, 1.44, 4.4], bottom: [-6.85, -3.8, -0.18, 6.94] },
    corridor: { top: [-5.9, 0, 4.65], bottom: [-4, 4.2] },
  };
  const mobileRows = {
    substation: { top: [-4.24, -1.95, 0.55, 3.68], bottom: [-4.96, -2.68, -0.05, 3.74] },
    corridor: { top: [-3.9, 0, 3.6], bottom: [-3.38, 2.18] },
  };

  function annotationPosition({ side, slot }, view) {
    const { cx, ground, mobile, mode = 'overview', scale } = view;
    const above = side === 'top';
    if (mobile && mode === 'overview') {
      // The two feeders fold back towards the loads below the main circuits.
      if (slot === 3) return [cx + 5.75 * scale, ground + (above ? 74 : 106)];
      return [cx + (slot - 1) * 4.91 * scale, ground + (above ? -63 : 48)];
    }
    const rows = mobile ? mobileRows : calloutRows;
    const x = cx + rows[mode][side][slot] * scale;
    const y = mode === 'overview' ? ground + (above ? -128 : 67)
      : view.height * (mobile ? (above ? 0.51 : 0.74) : (above ? 0.556 : 0.773));
    return [x, y];
  }

  function drawAnnotations(ctx, geometry, view, event) {
    ctx.save();
    try {
      const compact = view.mobile || view.scale < 30;
      ctx.font = `600 ${compact ? 11 : 13}px system-ui, sans-serif`;
      ctx.textAlign = 'center';
      for (const annotation of geometry.annotations) {
        const { zone, side } = annotation;
        const activeBreakers = annotation.breakerRoles ? geometry.breakers.filter(breaker =>
          breaker.circuit === 'primary' && breaker.phase === 1 &&
          annotation.breakerRoles.includes(breaker.role) && breakerOpening(breaker, event) > 0.01) : [];
        let label = annotation.text;
        if (activeBreakers.length) {
          const status = activeBreakers.every(breaker => breakerOpening(breaker, event) > 0.99)
            ? 'open' : event.stage === 'reclosing' ? 'closing' : 'opening';
          const equipment = zone === 'sending-primary'
            ? (compact ? 'A send' : 'Sending A') : event.primaryFeederOpen > 0.01 ? 'A HV/MV' : 'A HV';
          label = `${equipment} · ${status}`;
        } else if (zone === 'hv' || zone === 'mv') {
          const gap = zone === 'hv' ? event.receivingOpen : event.primaryFeederOpen;
          if (gap > 0) {
            const status = gap === 1 ? 'open' : event.stage === 'reclosing' ? 'closing' : 'opening';
            label = `${zone.toUpperCase()} · ${status}`;
          }
        } else if (zone === 'line') {
          if (event.stage === 'strike') label = 'A · fault';
          else if (event.stage === 'tripping' && event.lineFlow === 0) label = 'A · opening';
          else if (event.sendingOpen > 0.99 && event.receivingOpen > 0.99) label = 'A · line isolated';
          else if (event.stage === 'reclosing') label = event.linePower ? 'A · energized' : 'A · isolated';
        } else if (zone === 'alternate') {
          if (event.redistributionGain > 0.01) label = compact ? 'B · supply' : 'B · supplying loads';
          else if (compact && view.mode !== 'corridor') label = 'B · alternate';
        }
        // Brighter label tints keep the two paths distinct without changing the equipment palette.
        const color = zone === 'encroachment' ? '#ffc3ac'
          : zone === 'alternate' || zone.endsWith('-alternate') || ['row', 'pt', 'mv'].includes(zone) ? '#a0f2f1' : '#ffdc9f';
        const [x, y] = annotationPosition(annotation, view);
        const w = ctx.measureText(label).width + (compact ? 10 : 14);
        const targets = activeBreakers.length ? activeBreakers.map(b => b.group.p(b.x, b.y, b.z)) : [annotation.point];
        for (const target of targets) {
          projection(target, view, temp);
          const endY = temp[1] - (activeBreakers.length ? 2 : 0);
          ctx.strokeStyle = color; ctx.globalAlpha = 0.72; ctx.lineWidth = 0.85;
          ctx.setLineDash([2, 3]);
          ctx.beginPath(); ctx.moveTo(x, y + (side === 'top' ? 8 : -8));
          ctx.lineTo(temp[0], endY); ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = color;
          ctx.beginPath(); ctx.arc(temp[0], endY, 1.75, 0, TAU); ctx.fill();
        }
        ctx.fillStyle = '#060d10'; ctx.globalAlpha = 1;
        annotation.bounds = { x: x - w / 2, y: y - 10, width: w, height: 20 };
        ctx.fillRect(x - w / 2, y - 10, w, 20);
        ctx.fillStyle = color;
        ctx.fillText(label, x, y + 4);
      }
    } finally { ctx.restore(); }
  }

  function drawLightning(ctx, geometry, view, event) {
    if (event.strikeOpacity <= 0 || !geometry.strike) return;
    projection(geometry.strike, view, temp);
    const x = temp[0], y = temp[1];
    const size = clamp(view.scale * 1.35, 27, 64);
    const bolt = [[0.39, -1], [0.14, -0.77], [0.29, -0.67], [0.02, -0.41], [0.13, -0.28], [0, 0]];
    ctx.save();
    try {
      ctx.globalCompositeOperation = 'lighter';
      ctx.beginPath();
      bolt.forEach(([dx, dy], index) => {
        if (index === 0) ctx.moveTo(x + dx * size, y + dy * size);
        else ctx.lineTo(x + dx * size, y + dy * size);
      });
      ctx.strokeStyle = COLORS.ice;ctx.lineWidth = 7;ctx.globalAlpha = event.strikeOpacity * 0.075;ctx.stroke();
      ctx.lineWidth = 3;ctx.globalAlpha = event.strikeOpacity * 0.27;ctx.stroke();
      ctx.strokeStyle = '#f1f1df';ctx.lineWidth = 1.2;ctx.globalAlpha = event.strikeOpacity;ctx.stroke();
      ctx.beginPath();ctx.moveTo(x + 0.14 * size, y - 0.77 * size);ctx.lineTo(x - 0.02 * size, y - 0.83 * size);ctx.lineTo(x - 0.13 * size, y - 0.68 * size);
      ctx.strokeStyle = COLORS.ice;ctx.lineWidth = 0.7;ctx.globalAlpha = event.strikeOpacity * 0.5;ctx.stroke();
      glow(ctx, x, y, view.mobile ? 2.2 : 3.2, COLORS.ice, event.strikeOpacity * 0.6);
    } finally { ctx.restore(); }
  }

  function drawDetails(ctx, geometry, view, time, event = getEventState()) {
    for (const rotor of geometry.wind) {
      const g = rotor.group;
      for (let blade = 0; blade < 3; blade += 1) {
        const angle = blade / 3 * TAU + time * 0.48 + rotor.offset;
        const shape = [[0.08, -0.037], [0.39, -0.095], [1, -0.021], [0.94, 0.025], [0.25, 0.045]];
        ctx.beginPath();
        shape.forEach(([length, width], index) => {
          const x = rotor.x + (Math.cos(angle) * length - Math.sin(angle) * width) * rotor.radius;
          const y = rotor.y + (Math.sin(angle) * length + Math.cos(angle) * width) * rotor.radius;
          projection(g.p(x, y, rotor.z), view, temp);
          if (index === 0) ctx.moveTo(temp[0], temp[1]); else ctx.lineTo(temp[0], temp[1]);
        });
        ctx.closePath();ctx.fillStyle = COLORS.ivory;ctx.globalAlpha = 0.58;ctx.fill();
        ctx.strokeStyle = COLORS.ivory;ctx.lineWidth = 0.65;ctx.globalAlpha = 0.88;ctx.stroke();
      }
      projection(g.p(rotor.x, rotor.y, rotor.z), view, temp);
      glow(ctx, temp[0], temp[1], view.mobile ? 1.15 : 1.6, COLORS.ice, 0.8);
    }
    for (const water of geometry.water) {
      const g = water.group;
      for (let stream = 0; stream < 5; stream += 1) {
        ctx.beginPath();
        for (let step = 0; step <= 16; step += 1) {
          const progress = step / 16;
          const x = water.x + (stream - 2) * 0.067 + Math.sin(progress * 9 + time * 1.4 + stream) * 0.013;
          projection(g.p(x, lerp(1.22, 0.06, progress), water.z + progress * 0.41), view, temp);
          if (step === 0) ctx.moveTo(temp[0], temp[1]); else ctx.lineTo(temp[0], temp[1]);
        }
        ctx.strokeStyle = COLORS.ice;ctx.lineWidth = 0.75;ctx.globalAlpha = 0.36 + Math.sin(time * 1.5 + stream) * 0.1;ctx.stroke();
        const flow = ((time * 0.44 + stream * 0.19) % 1 + 1) % 1;
        projection(g.p(water.x + (stream - 2) * 0.067, lerp(1.22, 0.06, flow), water.z + flow * 0.41), view, temp);
        ctx.globalAlpha = Math.sin(flow * Math.PI) * 0.65;ctx.fillStyle = COLORS.ice;ctx.fillRect(temp[0], temp[1], 0.85, 1.7);
      }
      for (let ripple = 0; ripple < 3; ripple += 1) {
        const progress = ((time * 0.23 + ripple / 3) % 1 + 1) % 1;
        ctx.beginPath();
        for (let step = 0; step <= 18; step += 1) {
          const angle = step / 18 * Math.PI;
          projection(g.p(water.x + Math.cos(angle) * progress * 0.38, 0.045, water.z + 0.43 + Math.sin(angle) * progress * 0.2), view, temp);
          if (step === 0) ctx.moveTo(temp[0], temp[1]); else ctx.lineTo(temp[0], temp[1]);
        }
        ctx.strokeStyle = COLORS.ice;ctx.globalAlpha = (1 - progress) * 0.32;ctx.lineWidth = 0.6;ctx.stroke();
      }
    }
    const battery = storageState(time);
    for (const cabinet of geometry.storage) {
      for (let bar = 0; bar < 4; bar += 1) {
        const x = cabinet.x - 0.125 + bar * 0.066;
        const corners = [cabinet.group.p(x, cabinet.y, cabinet.z), cabinet.group.p(x + 0.047, cabinet.y, cabinet.z), cabinet.group.p(x + 0.047, cabinet.y + 0.15, cabinet.z), cabinet.group.p(x, cabinet.y + 0.15, cabinet.z)];
        path(ctx, corners, view, lightBuffer);ctx.closePath();
        ctx.fillStyle = battery.direction === -1 ? COLORS.gold : COLORS.ice;
        ctx.globalAlpha = 0.12 + clamp(battery.level * 4 - bar, 0, 1) * 0.76;ctx.fill();
      }
    }
    for (const rotor of geometry.rotors) {
      const g = rotor.group;
      for (let blade = 0; blade < 14; blade += 1) {
        const angle = blade / 14 * TAU + time * 0.2;
        const a = g.p(rotor.x + Math.cos(angle) * rotor.radius * 0.3, rotor.y + Math.sin(angle) * rotor.radius * 0.3, rotor.z);
        const b = g.p(rotor.x + Math.cos(angle + 0.2) * rotor.radius, rotor.y + Math.sin(angle + 0.2) * rotor.radius, rotor.z);
        projection(a, view, temp); projection(b, view, temp2);
        ctx.strokeStyle = blade % 2 === 0 ? COLORS.ice : COLORS.ivory;ctx.globalAlpha = 0.8;ctx.lineWidth = 0.75;
        ctx.beginPath();ctx.moveTo(temp[0], temp[1]);ctx.lineTo(temp2[0], temp2[1]);ctx.stroke();
      }
      projection(g.p(rotor.x, rotor.y, rotor.z + 0.01), view, temp);
      glow(ctx, temp[0], temp[1], view.mobile ? 1.5 : 2.3, COLORS.ice, 0.55 + eventPulse(time, 0.01) * 0.35);
    }
    for (const flux of geometry.flux) {
      const power = zonePower(flux.zone, event);
      if (power <= 0) continue;
      projection(flux.point, view, temp);
      const pulse = eventPulse(time, flux.phase, 0.06);
      ctx.strokeStyle = COLORS.gold;
      for (let coil = 0; coil < 2; coil += 1) {
        ctx.globalAlpha = (0.23 + pulse * 0.49) * power;
        ctx.lineWidth = 0.75;
        ctx.beginPath();
        for (let step = 0; step <= 42; step += 1) {
          const angle = step / 42 * Math.PI * 6;
          const x = temp[0] + (coil - 0.5) * flux.radius * view.scale * 0.65 + Math.cos(angle) * flux.radius * view.scale * 0.14;
          const y = temp[1] - flux.radius * view.scale * 0.41 + step / 42 * flux.radius * view.scale * 0.82;
          if (step === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      // The two winding symbols remain separated; light conveys transfer
      // through the transformer without drawing a conductive bridge.
      if (pulse > 0.15) glow(ctx, temp[0], temp[1], view.mobile ? 1.4 : 2, COLORS.gold, pulse * 0.24 * power);
    }
    for (const light of geometry.lights) {
      const power = zonePower(light.zone, event);
      if (power <= 0) continue;
      const pulse = eventPulse(time, light.phase, 0.11);
      path(ctx, light.points, view, lightBuffer);
      ctx.closePath();ctx.fillStyle = light.color;ctx.globalAlpha = Math.min(1, 0.25 + pulse * light.strength) * power;ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  function drawTerrain(ctx, view, time, width) {
    const half = view.mobile ? 6.4 : 14.4;
    const rows = view.mobile ? 22 : 36;
    const columns = view.mobile ? 65 : 113;
    const color = ctx.createLinearGradient(width * 0.03, 0, width * 0.97, 0);
    color.addColorStop(0, 'rgba(132,187,195,0)');
    color.addColorStop(0.15, 'rgba(132,187,195,.42)');
    color.addColorStop(0.52, 'rgba(222,219,187,.58)');
    color.addColorStop(0.83, 'rgba(204,158,94,.45)');
    color.addColorStop(1, 'rgba(204,158,94,0)');
    ctx.strokeStyle = color;
    ctx.globalCompositeOperation = 'lighter';
    for (let row = 0; row < rows; row += 1) {
      const z = -3.8 + row / (rows - 1) * 7.6;
      ctx.lineWidth = row % 7 === 0 ? 0.74 : 0.43;
      ctx.globalAlpha = (row % 7 === 0 ? 0.31 : 0.16) * (z > 1.5 ? 0.5 : 1);
      ctx.beginPath();
      for (let column = 0; column < columns; column += 1) {
        const x = -half + column / (columns - 1) * half * 2;
        const curve = Math.sin(x * 0.24 + z * 0.6 + time * 0.07);
        const y = -0.1 - curve * curve * 0.15;
        projection(point(x, y, z + Math.sin(x * 0.38 + time * 0.045) * 0.15), view, temp);
        if (column === 0) ctx.moveTo(temp[0], temp[1]); else ctx.lineTo(temp[0], temp[1]);
      }
      ctx.stroke();
    }
    // A few vertical survey threads give the contours real depth and scale.
    for (let column = 0; column < 32; column += 1) {
      const x = -half + column / 31 * half * 2;
      ctx.lineWidth = 0.4;ctx.globalAlpha = 0.11;
      ctx.beginPath();
      for (let row = 0; row < 24; row += 1) {
        const z = -3.8 + row / 23 * 7.6;
        const curve = Math.sin(x * 0.24 + z * 0.6 + time * 0.07);
        projection(point(x, -0.1 - curve * curve * 0.15, z), view, temp);
        if (row === 0) ctx.moveTo(temp[0], temp[1]); else ctx.lineTo(temp[0], temp[1]);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;ctx.globalCompositeOperation = 'source-over';
  }

  function conductorBloom(ctx, geometry, view, event = getEventState()) {
    ctx.globalCompositeOperation = 'lighter';
    for (const route of geometry.routes) {
      const power = routePower(route, event);
      if (power <= 0 || route.static === false) continue;
      if (route.points[0][1] < 1.2 && route.points[route.points.length - 1][1] < 1.2) continue;
      ctx.beginPath();
      route.points.forEach((p, index) => {
        projection(p, view, temp);
        if (index === 0) ctx.moveTo(temp[0], temp[1]); else ctx.lineTo(temp[0], temp[1]);
      });
      const emphasis = route.zone === 'alternate' ? event.redistributionGain : 0;
      const transmission = route.zone === 'line' || route.zone === 'alternate';
      ctx.strokeStyle = route.color;
      ctx.lineWidth = 5 + emphasis * 3;
      ctx.globalAlpha = (transmission ? 0.065 + emphasis * 0.055 : 0.028) * power;
      ctx.stroke();
      ctx.lineWidth = transmission ? 1.3 : 2.2;
      ctx.globalAlpha = (transmission ? 0.32 + emphasis * 0.32 : 0.045) * power;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;ctx.globalCompositeOperation = 'source-over';
  }

  function atmosphere(ctx, width, height, view) {
    ctx.save();
    try {
      ctx.translate(width * 0.51, view.ground - view.scale * 0.7);
      ctx.scale(1, view.mobile ? 0.86 : 0.32);
      const radius = width * 0.53;
      const light = ctx.createRadialGradient(0, 0, 0, 0, 0, radius);
      light.addColorStop(0, 'rgba(55,122,139,.24)');
      light.addColorStop(0.5, 'rgba(47,96,114,.14)');
      light.addColorStop(1, 'rgba(82,126,142,0)');
      ctx.fillStyle = light;ctx.fillRect(-radius, -radius, radius * 2, radius * 2);
    } finally {
      ctx.restore();
    }
    // Deterministic site particles give the fine architecture a grounded scale.
    ctx.fillStyle = COLORS.ivory;
    for (let i = 0; i < (view.mobile ? 420 : 1250); i += 1) {
      const x = Math.sin(i * 127.13) * (view.mobile ? 5.7 : 13.2);
      const z = Math.cos(i * 51.77) * 2.8;
      projection(point(x, -0.06, z), view, temp);
      ctx.globalAlpha = 0.07 + (i % 7) * 0.012;
      ctx.fillRect(temp[0], temp[1], i % 11 === 0 ? 1 : 0.65, 0.65);
    }
    ctx.globalAlpha = 1;
  }

  function drawEquipment(ctx, geometry, view, time, event) {
    for (const item of geometry.items) {
      path(ctx, item.points, view, view.buffer || item.screen);
      ctx.globalAlpha = item.alpha;
      if (item.emission) ctx.globalAlpha *= zonePower(item.emission, event);
      if (item.circuitZone) ctx.globalAlpha *= 0.16 + 0.84 * zonePower(item.circuitZone, event);
      if (item.kind === 'face') {
        ctx.closePath(); ctx.fillStyle = item.color; ctx.fill();
      } else {
        ctx.strokeStyle = item.color;
        ctx.lineWidth = item.width;
        if (geometry.wire) {
          // In a close-up keep an isolated conductor legible as unlit steel.
          ctx.lineWidth = 1.6;
          ctx.globalAlpha = 0.85;
          if (!zonePower(item.circuitZone, event)) ctx.strokeStyle = COLORS.muted;
        }
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    drawDetails(ctx, geometry, view, time, event);
    drawBreakers(ctx, geometry, view, event);
    drawRoutes(ctx, geometry, view, time, event);
  }

  /** Paint one transparent, resolution-independent frame of the power journey. */
  function draw(ctx, { width, height, time = 0, eventTime = time, state = 'auto', powerView = 'overview', reducedMotion = false, suppressFlash = false, pointerX = 0, pointerY = 0, inspection = null }) {
    if (!ctx || !Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return;
    const mobile = width <= 640;
    const t = reducedMotion ? 0 : (Number.isFinite(time) ? time : 0);
    const event = getEventState({ time: eventTime, state, reducedMotion: reducedMotion || suppressFlash });
    const px = Number.isFinite(pointerX) ? clamp(pointerX, -1, 1) : 0;
    const py = Number.isFinite(pointerY) ? clamp(pointerY, -1, 1) : 0;
    const mode = views.includes(powerView) ? powerView : 'overview';
    const view = camera(width, height, mobile, mode, px, py);
    const layout = mobile ? (width <= 480 ? 'phone' : 'mobile') : 'desktop';
    const modelKey = mode === 'overview' ? layout : mode + (mobile ? '-mobile' : '-desktop');
    if (!models.has(modelKey)) {
      const model = mode === 'overview' ? build(mobile, layout === 'phone')
        : detailBuilders[mode]({ geometry: new Geometry(), Group, point, COLORS, mobile,
          aFrame, breakerPole, feederBreaker, transformer, tower, distributionCabinet, distributionPole, connectThree, sag });
      models.set(modelKey, model);
    }
    const geometry = models.get(modelKey);
    ctx.save();
    try {
      ctx.clearRect(0, 0, width, height);
      ctx.lineJoin = 'round';ctx.lineCap = 'round';
      atmosphere(ctx, width, height, view);
      drawTerrain(ctx, view, t, width);
      conductorBloom(ctx, geometry, view, event);
      drawEquipment(ctx, geometry, view, t, event);
      drawLightning(ctx, geometry, view, event);
      drawBreakerCues(ctx, geometry, view, event);
      drawAnnotations(ctx, geometry, view, event);
      inspection?.render(ctx, geometry, {
        ...view, width, height, time: t, getStatus: part => inspectionStatus(part, t, event),
      }, projection,
        (part, closeUp) => drawEquipment(ctx, part, closeUp, t, event));
    } finally {
      ctx.restore();
    }
  }

  window.PowerJourney = Object.freeze({ draw, getEventState, labels, eventCues, views, cycleDuration: 26 });
})();
