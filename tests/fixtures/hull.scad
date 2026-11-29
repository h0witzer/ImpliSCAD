// hull() as an exact field (isc_field::hull): rounded shapes from spheres and cylinders at
// corners, a 2D hull extruded, a hull of a cone and a box, and a hull of hulls.
$fn = 0;

// A rounded box: spheres at a box's corners.
hull() for (x = [-12, 12], y = [-8, 8], z = [-4, 4]) translate([x, y, z]) sphere(r = 3);

// A rounded plate: cylinders at a rectangle's corners.
translate([40, 0, -6]) hull() for (x = [-10, 10], y = [-6, 6]) translate([x, y, 0]) cylinder(h = 4, r = 4);

// A 2D hull extruded: a slot with a lobe.
translate([0, 40, -6]) linear_extrude(height = 6) hull() {
    translate([-14, 0]) circle(r = 4);
    translate([14, 0]) circle(r = 4);
    translate([0, 9]) square(6, center = true);
}

// A cone and a turned box.
translate([40, 40, -8]) hull() {
    cylinder(h = 16, r1 = 8, r2 = 2);
    translate([10, 0, 2]) rotate([30, 20, 45]) cube([6, 6, 10], center = true);
}

// A hull of hulls: two capsules.
translate([80, 20, 0]) hull() {
    hull() { translate([-10, 0, 0]) sphere(r = 4); translate([10, 0, 0]) sphere(r = 4); }
    hull() { translate([0, -12, 0]) sphere(r = 2); translate([0, 12, 6]) sphere(r = 2); }
}
