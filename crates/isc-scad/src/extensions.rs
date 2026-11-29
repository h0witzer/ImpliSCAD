//! ImpliSCAD's own geometry modules: field-native shapes OpenSCAD has no module for. They
//! are not OpenSCAD ports (no OpenSCAD code is involved), and a file that uses them is not
//! OpenSCAD. They are asked for only after OpenSCAD's own modules (natives.rs), so a name
//! OpenSCAD defines always means OpenSCAD's module, and a user module of the same name
//! still wins over them, as over any builtin.
//!
//! - `spring(r, wire_r, wire_d, pitch, turns, h, start = 0, center = false)`, also `d`: a
//!   round wire of radius `wire_r` (or diameter `wire_d`) whose center runs along a helix of
//!   radius `r` (or diameter `d`), starting at angle `start` (degrees) on height 0 and rising
//!   |pitch| a turn, counterclockwise seen from above (right-handed) for a positive pitch,
//!   clockwise for a negative one; for `turns` turns, or until it has risen `h`. `center`
//!   centers the helix in z. The ends are round. Its field is exact (isc_field::helix).
//!
//! Arguments are read as OpenSCAD's own modules read theirs: positionally in the order
//! above, a diameter winning over a radius with a warning, `turns` winning over `h` with a
//! warning, `center` true only for `true`. Values that make no spring (a radius or wire not
//! above zero, no pitch, neither turns nor h, a height with a pitch of 0, turns or a height
//! not above zero, anything not finite) give a warning and no node, as OpenSCAD's modules do
//! for theirs. A pitch of 0 is a flat ring (a torus, or an arc of one).
//!
//! The node is written as OpenSCAD writes its nodes, normalized:
//! `spring(r = .., wire_r = .., pitch = .., turns = .., start = .., center = ..)`.

use crate::params::{Args, Params};
use crate::value::Value;
use isc_csg::{Arg as CArg, Call, Value as CV};

/// Whether `name` is one of these modules, and whether it instantiates its children.
pub fn takes_children(name: &str) -> Option<bool> {
    match name {
        "spring" => Some(false),
        _ => None,
    }
}

/// The module `name` instantiated, as `modules::instantiate` does for OpenSCAD's: None where
/// `name` is not one of these modules, Some(None) where it makes no node.
pub fn instantiate(name: &str, args: Args, specials: &dyn Fn(&str) -> Option<Value>, has_children: bool, line: usize, warnings: &mut Vec<String>) -> Option<Option<Call>> {
    takes_children(name)?;
    if has_children {
        warnings.push(format!("module {name}() does not support child modules"));
    }
    let call = match name {
        "spring" => spring(args, specials, line, warnings),
        _ => unreachable!(),
    };
    Some(call)
}

fn arg(name: &str, v: CV) -> CArg {
    CArg { name: Some(name.to_string()), value: v }
}

/// A finite number from `name`, or a warning: (value, given).
fn number(p: &mut Params, name: &str) -> (Option<f64>, bool) {
    let v = p.get(name);
    if v.is_undef() {
        return (None, false);
    }
    match v.num() {
        Some(x) if x.is_finite() => (Some(x), true),
        _ => {
            p.warnings.push(format!("spring(..., {name}={}) argument must be a finite number", v.to_str()));
            (None, true)
        }
    }
}

fn spring(args: Args, specials: &dyn Fn(&str) -> Option<Value>, line: usize, warnings: &mut Vec<String>) -> Option<Call> {
    let mut p = Params::parse(args, &["r", "wire_r", "wire_d", "pitch", "turns", "h", "start", "center"], &["d"], specials);
    let made = 'make: {
        let r = p.radius("spring", "d", "r", true);
        let wire = p.radius("spring", "wire_d", "wire_r", true);
        let (pitch, _) = number(&mut p, "pitch");
        let (turns, has_turns) = number(&mut p, "turns");
        let (h, has_h) = number(&mut p, "h");
        let (start, _) = number(&mut p, "start");
        let center = matches!(p.get("center"), Value::Bool(true));
        let Some(r) = r.filter(|r| r.is_finite() && *r > 0.0) else {
            if r.is_none() {
                p.warnings.push("spring() needs a coil radius r (or diameter d)".into());
            }
            break 'make None;
        };
        let Some(wire) = wire.filter(|w| w.is_finite() && *w > 0.0) else {
            if wire.is_none() {
                p.warnings.push("spring() needs a wire radius wire_r (or diameter wire_d)".into());
            }
            break 'make None;
        };
        let Some(pitch) = pitch else {
            p.warnings.push("spring() needs a pitch (the rise per turn; negative for a left-handed spring)".into());
            break 'make None;
        };
        if has_turns && has_h {
            p.warnings.push("spring(): specified both \"turns\" and \"h\"; using \"turns\"".into());
        }
        let turns = if has_turns {
            turns
        } else if has_h {
            match h {
                Some(h) if pitch == 0.0 => {
                    p.warnings.push(format!("spring(..., h={h}) needs a nonzero pitch"));
                    None
                }
                Some(h) => Some(h / pitch.abs()),
                None => None,
            }
        } else {
            p.warnings.push("spring() needs turns or h".into());
            None
        };
        let Some(turns) = turns else { break 'make None };
        if !(turns > 0.0 && turns.is_finite()) {
            p.warnings.push(format!("spring(..., turns={turns}) must be greater than zero"));
            break 'make None;
        }
        Some(vec![arg("r", CV::Num(r)), arg("wire_r", CV::Num(wire)), arg("pitch", CV::Num(pitch)), arg("turns", CV::Num(turns)), arg("start", CV::Num(start.unwrap_or(0.0))), arg("center", CV::Bool(center))])
    };
    warnings.append(&mut p.warnings);
    made.map(|args| Call { name: "spring".into(), modifiers: Vec::new(), args, children: Vec::new(), line })
}

#[cfg(test)]
mod tests {
    use crate::{evaluate, natives::OpenScad, Loader};
    use std::path::Path;

    fn run(src: &str) -> crate::Output {
        evaluate(src.as_bytes(), Path::new("t.scad"), &Loader::default(), &OpenScad::default()).unwrap()
    }

    fn num(c: &isc_csg::Call, name: &str) -> f64 {
        match c.named(name) {
            Some(isc_csg::Value::Num(x)) => *x,
            other => panic!("{name}: {other:?}"),
        }
    }

    #[test]
    fn spring_calls() {
        let o = run("spring(2, 0.3, pitch = 1.5, turns = 3);");
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        let c = &o.nodes[0];
        assert_eq!(c.name, "spring");
        assert_eq!((num(c, "r"), num(c, "wire_r"), num(c, "pitch"), num(c, "turns"), num(c, "start")), (2.0, 0.3, 1.5, 3.0, 0.0));
        assert_eq!(c.named("center"), Some(&isc_csg::Value::Bool(false)));
        // Diameters, a height, a start, center, under a transform and in a module.
        let o = run("module coil() spring(d = 10, wire_d = 1, pitch = -2, h = 7, start = 45, center = true); translate([1, 0, 0]) coil();");
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        // translate's child is the module's group.
        let c = &o.nodes[0].children[0].children[0];
        assert_eq!((num(c, "r"), num(c, "wire_r"), num(c, "pitch"), num(c, "turns"), num(c, "start")), (5.0, 0.5, -2.0, 3.5, 45.0));
        assert_eq!(c.named("center"), Some(&isc_csg::Value::Bool(true)));
        // It prints as a .csg call that lowers to the exact spring.
        let text = isc_csg::write(&o.nodes);
        assert!(text.contains("spring(r = 5.0, wire_r = 0.5, pitch = -2.0, turns = 3.5, start = 45.0, center = true)"), "{text}");
        // A user module of the same name wins.
        let o = run("module spring(r) cube(r); spring(2);");
        assert_eq!(o.nodes[0].children[0].name, "cube");
    }

    #[test]
    fn spring_arguments_are_checked() {
        let warns = |src: &str| {
            let o = run(src);
            assert!(o.nodes.is_empty(), "{src}: {:?}", o.nodes);
            o.warnings.join("\n")
        };
        assert!(warns("spring(wire_r = 0.3, pitch = 1, turns = 2);").contains("coil radius"));
        assert!(warns("spring(r = -1, wire_r = 0.3, pitch = 1, turns = 2);").contains("greater than zero"));
        assert!(warns("spring(r = 2, pitch = 1, turns = 2);").contains("wire radius"));
        assert!(warns("spring(r = 2, wire_r = 0, pitch = 1, turns = 2);").contains("greater than zero"));
        assert!(warns("spring(r = 2, wire_r = 0.3, turns = 2);").contains("pitch"));
        assert!(warns("spring(r = 2, wire_r = 0.3, pitch = 1);").contains("turns or h"));
        assert!(warns("spring(r = 2, wire_r = 0.3, pitch = 0, h = 5);").contains("nonzero pitch"));
        assert!(warns("spring(r = 2, wire_r = 0.3, pitch = 1, turns = -1);").contains("greater than zero"));
        assert!(warns("spring(r = 2, wire_r = 0.3, pitch = \"a\", turns = 1);").contains("finite number"));
        assert!(warns("spring(r = 2, wire_r = 0.3, pitch = 1, turns = 1/0);").contains("finite number"));
        // Which wins, with a warning, and a node still made.
        let o = run("spring(r = 2, d = 6, wire_r = 0.3, wire_d = 0.4, pitch = 1, turns = 2, h = 9) cube();");
        let c = &o.nodes[0];
        assert_eq!((num(c, "r"), num(c, "wire_r"), num(c, "turns")), (3.0, 0.2, 2.0));
        let w = o.warnings.join("\n");
        assert!(w.contains("Ignoring radius argument \"r\"") && w.contains("Ignoring radius argument \"wire_r\"") && w.contains("using \"turns\"") && w.contains("child modules"), "{w}");
        // A flat ring is a spring of pitch 0.
        let o = run("spring(r = 2, wire_r = 0.3, pitch = 0, turns = 0.5);");
        assert_eq!(num(&o.nodes[0], "pitch"), 0.0);
    }
}
