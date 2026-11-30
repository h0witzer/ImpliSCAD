// minkowski() with convex operands as an exact field (isc_field::hull::minkowski): a box
// grown by a ball, a plate rounded by a cylinder, a 2D sum extruded, an L of two boxes
// (a union: one sum per piece), and a turned box swept by a cone.
$fn = 0;

// A box grown by a ball: the rounded box.
minkowski() {
    cube([20, 12, 6], center = true);
    sphere(r = 2);
}

// A plate whose edges a cylinder rounds about z only.
translate([40, 0, -4]) minkowski() {
    cube([20, 12, 4], center = true);
    cylinder(h = 2, r = 3, center = true);
}

// In the plane: a square and a circle, extruded.
translate([0, 40, -3]) linear_extrude(height = 6) minkowski() {
    square([20, 8], center = true);
    circle(r = 3);
}

// An L of two boxes and a ball: the sum distributes over the union.
translate([40, 40, -3]) minkowski() {
    union() {
        cube([20, 4, 4]);
        cube([4, 16, 4]);
    }
    sphere(r = 1.5);
}

// A turned box swept by a cone.
translate([80, 20, 0]) minkowski() {
    rotate([30, 20, 45]) cube([10, 4, 6], center = true);
    cylinder(h = 4, r1 = 3, r2 = 0);
}
