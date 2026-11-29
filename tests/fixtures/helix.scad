// spring(): ImpliSCAD's own module (not OpenSCAD's), a round wire whose center runs along a
// helix. Its field is the exact distance to the helix less the wire, so the wire is round at
// any size and the ends are round, with no $fn anywhere.
//
// spring(r | d, wire_r | wire_d, pitch, turns | h, start = 0, center = false):
//   r       the helix's radius (d its diameter)
//   wire_r  the wire's radius (wire_d its diameter)
//   pitch   the rise per turn; negative for a left-handed spring, 0 for a flat ring
//   turns   how many turns, or h, the height the helix rises
//   start   the angle of the first end, in degrees
//   center  center the helix in z

// A compression spring standing on a plate, capped by another.
cylinder(h = 1, r = 11);
translate([0, 0, 2]) spring(r = 8, wire_r = 1.2, pitch = 4.5, turns = 6);
translate([0, 0, 2 + 27]) cylinder(h = 1, r = 11);

// Left-handed, given by its height, starting at 90 degrees.
translate([32, 0, 1]) spring(d = 14, wire_d = 2, pitch = -4, h = 20, start = 90);

// Tight: coils a hair apart, centered on its middle.
translate([0, 32, 10]) spring(r = 6, wire_r = 0.7, pitch = 1.5, turns = 10, center = true);

// Long and fine: fifty turns.
translate([32, 32, 1]) spring(r = 4, wire_r = 0.3, pitch = 0.8, turns = 50);

// A flat ring: pitch 0, three quarters of a turn.
translate([-32, 0, 3]) spring(r = 7, wire_r = 1.5, pitch = 0, turns = 0.75, start = 45);

// A spring as a cutter: a round helical groove in a rod.
translate([-32, 32, 0]) difference() {
    cylinder(h = 24, r = 6);
    translate([0, 0, 3]) spring(r = 6, wire_r = 1, pitch = 4, turns = 4.5);
}
