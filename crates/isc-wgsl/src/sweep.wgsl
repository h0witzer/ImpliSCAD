// Twisted and scaled extrusions and partial revolves (isc_field::sweep), in single
// precision. Shared by the generated kernels (isc-wgsl) and the viewer's interpreter
// (isc-view's field.wgsl).

fn isc_sweep_near(x: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let ab = b - a;
    let l2 = dot(ab, ab);
    var t = 0.0;
    if (l2 > 0.0) {
        t = clamp(dot(x - a, ab) / l2, 0.0, 1.0);
    }
    return a + ab * t;
}

// A twisted or scaled extrusion's point p moved to the nearest point of the frustum C,
// pulled back into the shape's plane: (u, sigma), sigma the least scale there (0, with u at
// the origin, only at an apex). l0 = (h, the twist in radians, the top scale's x and y);
// r = C's radius at the bottom and at the top (`TwistMap::pull`).
fn isc_twist_pull(p: vec3<f32>, l0: vec4<f32>, r: vec2<f32>) -> vec3<f32> {
    let h = l0.x;
    let rq = length(p.xy);
    var q = p.xy;
    var z = p.z;
    if (!(p.z >= 0.0 && p.z <= h && rq <= r.x + (r.y - r.x) * (p.z / h))) {
        // Onto the top above it, the bottom below it, else the side (chosen by position).
        let x = vec2<f32>(rq, p.z);
        var best = vec2<f32>(x.x, h);
        if (x.y >= h && x.x <= r.y) {
            best = vec2<f32>(x.x, h);
        } else if (x.y <= 0.0 && x.x <= r.x) {
            best = vec2<f32>(x.x, 0.0);
        } else {
            best = isc_sweep_near(x, vec2<f32>(r.x, 0.0), vec2<f32>(r.y, h));
        }
        q = select(vec2<f32>(0.0), p.xy * (best.x / rq), rq > 0.0);
        z = best.y;
    }
    let t = z / h;
    let sx = 1.0 + (l0.z - 1.0) * t;
    let sy = 1.0 + (l0.w - 1.0) * t;
    let s = min(sx, sy);
    if (!(s > 0.0)) {
        return vec3<f32>(0.0);
    }
    let w = vec2<f32>(q.x / sx, q.y / sy);
    // The angle reduced to within half a turn first: WGSL promises sin and cos only there.
    let c0 = l0.y * t;
    let c = c0 - 6.2831855 * round(c0 / 6.2831855);
    let cs = cos(c);
    let sn = sin(c);
    return vec3<f32>(cs * w.x - sn * w.y, sn * w.x + cs * w.y, s);
}

// A partial revolve's wedge, from lo (w.xy) counterclockwise to hi (w.zw): <= 0 in the closed
// wedge (`Sector::side`).
fn isc_wedge_side(q: vec2<f32>, w: vec4<f32>, reflex: bool) -> f32 {
    let y0 = w.x * q.y - w.y * q.x;
    let y1 = w.z * q.y - w.w * q.x;
    return select(max(-y0, y1), min(-y0, y1), reflex);
}
