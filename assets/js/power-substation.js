/* Expanded view of receiving bay A. Positions are schematic drawing units.
 * The example POI identifies the line termination, not a property boundary. */
(() => {
  'use strict';

  function pedestal(g, z) {
    g.box(0, 0, z, 0.4, 0.08, 0.4, 'dark');
    for (const dx of [-0.1, 0.1]) g.box(dx, 0.08, z, 0.055, 0.4, 0.11);
    g.box(0, 0.48, z, 0.34, 0.07, 0.3);
    g.box(0.12, 0.27, z + 0.1, 0.13, 0.16, 0.1, 'warm');
  }

  function currentTransformer(g, z, color) {
    pedestal(g, z);
    g.insulator(0, 0.55, z, 0.83, 0.145);
    // One continuous primary bar through the head, separate from the base.
    const ring = (x, r) => Array.from({ length: 25 }, (_, i) => {
      const angle = i * Math.PI / 12;
      return [x, 1.56 + Math.sin(angle) * r, z + Math.cos(angle) * r];
    });
    for (const x of [-0.15, 0.15]) {
      g.face(ring(x, 0.21), '#607878', 0.56);
      g.line(ring(x, 0.21), color, 0.9, 1.25);
      g.line(ring(x, 0.115), color, 0.84, 0.85);
    }
    for (const dy of [-0.21, 0, 0.21]) {
      const front = dy ? z : z + 0.21;
      g.line([[-0.15, 1.56 + dy, front], [0.15, 1.56 + dy, front]], color, 0.85, 0.9);
    }
    for (const x of [-0.22, 0.22]) g.box(x, 1.49, z, 0.075, 0.14, 0.11, 'warm');
    return [g.p(-0.26, 1.56, z), g.p(0.26, 1.56, z)];
  }

  function voltageTransformer(g, z, tap, capacitive, color) {
    pedestal(g, z);
    g.box(0, 0.55, z, 0.35, capacitive ? 0.23 : 0.32, 0.34, 'steel');
    if (capacitive) {
      // Two ribbed capacitor sections above the electromagnetic unit.
      for (const y of [0.78, 1.3]) {
        g.insulator(0, y, z, 0.49, 0.124);
        g.box(0, y + 0.49, z, 0.2, 0.03, 0.2);
      }
      g.circle(0, 1.77, z, 0.18, 'xz', color, 0.93, 1.2);
    } else {
      g.insulator(0, 0.87, z, 0.42, 0.14);
      g.box(0, 1.29, z, 0.19, 0.06, 0.19, 'warm');
    }
    // Voltage taps stop at the instrument. They never carry transfer pulses
    // or bridge the HV breaker. Use vertices from the actual phase leads.
    const lead = g.g.line([tap, g.p(0, capacitive ? 1.82 : 1.35, z)], color, 0.96, 1.45);
    lead.circuitZone = capacitive ? 'line' : 'station-primary';
  }

  function foundations(g, left, right, color) {
    const back = -1.68, front = 1.68;
    const pad = [[left, 0, back], [right, 0, back], [right, 0, front], [left, 0, front]];
    g.face(pad, '#526068', 0.19, -12);
    g.line([...pad, pad[0]], color, 0.32, 0.9, -11);
    for (let x = left + 0.4; x < right; x += 0.4) {
      g.line([[x, 0, back], [x, 0, front]], color, 0.16, 0.5, -10);
    }
    // The back fence and paired cable trench covers give the yard depth.
    for (let x = left; x < right; x += 0.55) {
      g.line([[x, 0, back], [x, 0.56, back]], color, 0.35, 1.15);
    }
    for (const y of [0.18, 0.5]) g.line([[left, y, back], [right, y, back]], color, 0.35, 0.85);
    for (const z of [1.37, 1.5]) g.line([[left, 0, z], [right, 0, z]], color, 0.5, 0.85);
  }

  /** Spread the receiving bay along the line so each instrument can be inspected. */
  function build({ geometry, Group, COLORS, aFrame, sag, breakerPole, transformer, feederBreaker,
    distributionCabinet, tower, distributionPole, connectThree, mobile }) {
    const group = (label, zone, x, scale = 1) => new Group(geometry.part(label, false, zone), x, 0, scale);
    const frame = group('A-frame', 'frame', mobile ? -4.35 : -6.2);
    const poi = group('POI', 'poi', frame.x);
    frame.g.caption = 'Line termination';
    poi.g.caption = 'Point of interconnection';
    const ccvt = group('Coupling capacitor VT', 'ccvt', mobile ? -3.05 : -4.06);
    const ct = group('Current transformer', 'ct', mobile ? -1.98 : -2.11);
    const hv = group('Receiving breaker A', 'hv', mobile ? -0.8 : -0.46);
    const pt = group('Potential transformer', 'pt', mobile ? 0.33 : 1.44);
    const tx = group('Step-down transformer A', 'station-primary', mobile ? 1.73 : 3.6, mobile ? 0.94 : 1.23);
    const gear = group('Switchgear A', 'switchgear', mobile ? 3.15 : 5.55, mobile ? 0.72 : 1);
    const mv = group('Feeder breaker A', 'mv', mobile ? 4.23 : 6.95, mobile ? 0.8 : 0.96);
    frame.g.note = 'A-frame · The braced steel supports the incoming line. Three insulator strings separate the phases from the crossbeam.';
    poi.g.note = 'Point of interconnection (POI) · The rings mark where the incoming line meets receiving station A in this example.';
    ccvt.g.note = 'Coupling capacitor voltage transformer (CCVT) · This tap senses line voltage upstream of the high-voltage breaker.';
    ct.g.note = 'Current transformer (CT) · Each phase passes through its own CT. Opening the breaker stops the illustrated through-flow.';
    hv.g.note = 'High-voltage breaker · Opening these contacts separates the incoming line from the step-down transformer.';
    pt.g.note = 'Potential transformer (PT) · This tap senses voltage on the transformer side. With line A isolated, feeder B can still energize this side.';
    tx.g.note = 'Step-down transformer · Separate windings link the high-voltage line to the lower-voltage distribution system.';
    gear.g.note = 'Switchgear · Each phase connects the transformer to the feeder breaker through its own path.';
    mv.g.note = 'Medium-voltage breaker · In “Receiving A out”, this breaker opens to separate the transformer from the shared load bus.';
    foundations(new Group(geometry, 0, 0), frame.x - 0.68, mv.x + 0.68, COLORS.ice);
    const inputs = aFrame(frame, 0, poi);
    const windings = transformer(tx, true);
    const cabinet = distributionCabinet(gear);
    const feeder = feederBreaker(mv, 'primary');
    // Phone views crop the two supports outside the bay. Keep their endpoints
    // for phase continuity without adding off-screen keyboard targets.
    const incomingTower = tower(mobile ? new Group(geometry, -9, 0, 0.89) : group('Transmission tower A', 'approach', -10.4, 0.89));
    const outgoingPole = distributionPole(mobile ? new Group(geometry, 9, 0, 1.1) : group('Distribution pole A', 'outlet', 10.3, 1.1));
    const line = { zone: 'line' }, station = { zone: 'station-primary' };
    const entry = geometry.part('Transmission line A', true);
    const lineSide = geometry.part('Line-side leads', true);
    const ctLeads = geometry.part('CT leads', true);
    const transformerLeads = geometry.part('Transformer leads', true);
    for (const [phase, input] of inputs.entries()) {
      const z = input[2];
      // The rings mark one three-phase interface without connecting phases.
      poi.box(0, input[1] - 0.04, z, 0.2, 0.08, 0.09, 'warm');
      poi.circle(0, input[1], z, 0.119, 'xy', COLORS.gold, 1, 1.85);
      poi.circle(0, input[1], z, 0.174, 'xy', COLORS.gold, 0.51, 0.85);
      const [start, end] = currentTransformer(ct, z, COLORS.gold);
      const pole = breakerPole(hv, 0, z, 'receiving', phase);
      const incoming = sag(input, start, 0.09);
      const outgoing = sag(pole.output, windings.high[phase], 0.06);
      // Offset each voltage instrument along the bay to leave its tap visible.
      voltageTransformer(ccvt, z, incoming[12], true, COLORS.gold);
      voltageTransformer(pt, z, outgoing[11], false, COLORS.ice);
      // Clamp sleeves follow the incoming span and jumper around the POI.
      const approach = sag(incomingTower[phase], input, 0.18);
      poi.g.line([...approach.slice(-6), ...incoming.slice(1, 5)], COLORS.gold, 0.88, 2).circuitZone = 'line';
      entry.route(approach, phase, 0.505, 0.07, COLORS.gold, 1.15, line);
      lineSide.route(incoming, phase, 0.575, 0.01, COLORS.gold, 1.15, line);
      ct.g.route([start, end], phase, 0.585, 0.004, COLORS.gold, 2, line);
      ctLeads.route(sag(end, pole.input, 0.035), phase, 0.589, 0.008, COLORS.gold, 1.15, line);
      hv.g.route(pole.path, phase, 0.597, 0.018, COLORS.gold, 0.6,
        { ...station, breakerRole: 'receiving', circuit: 'primary', static: false });
      transformerLeads.route(outgoing, phase, 0.615, 0.09, COLORS.gold, 1.15, station);
    }
    connectThree(geometry, windings.low, cabinet.inputs, 0.77, 0.043, 0.08, COLORS.ice, station);
    connectThree(geometry, cabinet.outputs, feeder.inputs, 0.813, 0.012, 0.05, COLORS.ice, station);
    connectThree(geometry, feeder.outputs, outgoingPole, 0.84, 0.02, 0.1, COLORS.gold,
      { zone: 'distribution-primary', energizedZone: 'downstream' });
    geometry.annotations = [
      { point: frame.p(0, 2.68, 0), text: 'A-frame', zone: 'frame', side: 'top', slot: 0 },
      { point: ct.p(0, 1.76, 0), text: 'CT', zone: 'ct', side: 'top', slot: 1 },
      { point: pt.p(0, 1.35, 0), text: 'PT', zone: 'pt', side: 'top', slot: 2 },
      { point: windings.high[1], text: 'Step-down', zone: 'station-primary', side: 'top', slot: 3 },
      { point: inputs[2], text: 'POI', zone: 'poi', side: 'bottom', slot: 0 },
      { point: ccvt.p(0, 0.67, 0.79), text: 'CCVT', zone: 'ccvt', side: 'bottom', slot: 1 },
      { point: hv.p(0, 0.54, 0.958), text: 'HV breaker', zone: 'hv', side: 'bottom', slot: 2 },
      { point: mv.p(0, 0.54, 0.768), text: 'MV breaker', zone: 'mv', side: 'bottom', slot: 3 },
    ];
    return geometry.finish();
  }

  window.PowerSubstation = Object.freeze({ build });
})();
