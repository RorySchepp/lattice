//! M4: Pauli frame tracking (spec, "Pauli frame and corrections").
//!
//! [`track`] walks a schedule in time order, draws an outcome for every
//! measurement from the caller, and applies the spec's update rules. It
//! returns each T piece's fix decision, the final frame bits and the
//! corrections to report on the outputs.
//!
//! Conventions where the spec leaves a choice:
//! * one outcome per merge; a T piece's outcome is the bit `m` of the T rule
//!   (it does not also flip `z` by the generic merge rule);
//! * a fix that is not applied (r = 0 or 4) has no outcome;
//! * with external fixes there is no fix merge: an applied fix still has an
//!   outcome, drawn as [`Measured::ExternalFix`];
//! * spiders with k = 4 or 6 start with `z = 1` (the spec's phase table: "a
//!   Pauli frame update", "also puts a Z in the Pauli frame");
//! * in a step, merges come first (in schedule order, fixes first), then the
//!   patches they consumed are measured, then the step's closes.

use std::collections::{HashMap, HashSet};

use serde::Serialize;

use crate::diagram::Diagram;
use crate::env::{Edge, Effect, MergeKind, PatchKind};
use crate::schedule::Schedule;

/// A measurement whose outcome [`track`] asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Measured {
    /// The merge at this index of `schedule.merges`.
    Merge(usize),
    /// A patch consumed by a merge, measured out after it.
    Patch(u32),
    /// A holder measured out by Close.
    Holder(u32),
    /// The fix of this spider, done outside the board.
    ExternalFix(u32),
}

/// What happened to one T piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct FixDecision {
    pub spider: u32,
    /// The step of the T piece; the fix (if applied) is in the next.
    pub step: u32,
    /// The phase still needed, in units of pi/4 (0, 2, 4 or 6).
    pub r: u8,
    pub applied: bool,
}

/// The Pauli to apply to one output: `X^x Z^z` on the output qubit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct OutputCorrection {
    pub qubit: u32,
    pub spider: u32,
    pub edge: Edge,
    pub x: bool,
    pub z: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Frame {
    pub x: Vec<bool>,
    pub z: Vec<bool>,
    pub fixes: Vec<FixDecision>,
    pub outputs: Vec<OutputCorrection>,
    /// Outcomes drawn.
    pub measured: u32,
}

/// The T rule: with phase `k` (odd), frame bit `x` and outcome bit `m`,
/// returns (r, fix applied, flip z).
pub fn t_rule(k: u8, x: bool, m: bool) -> (u8, bool, bool) {
    let k = k as i32;
    let a = if m { -1 } else { 1 };
    let signed = if x { -k } else { k };
    let r = (signed - a).rem_euclid(8) as u8;
    match r {
        2 => (r, true, false),
        6 => (r, true, true),
        4 => (r, false, true),
        _ => (r, false, false),
    }
}

/// Track the frame through a complete schedule. `outcome` returns true for
/// a -1 outcome.
pub fn track(
    d: &Diagram,
    s: &Schedule,
    outcome: &mut dyn FnMut(Measured) -> bool,
) -> Result<Frame, String> {
    if !s.complete {
        return Err("the schedule is not complete".into());
    }
    let n = d.n();
    let mut f = Frame {
        x: vec![false; n],
        z: (0..n).map(|v| matches!(d.k[v], 4 | 6)).collect(),
        fixes: vec![],
        outputs: vec![],
        measured: 0,
    };
    let external = s.fixes == "external";
    let spider_of: HashMap<u32, u32> = s.patches.iter().map(|p| (p.id, p.spider)).collect();
    let mut consumed: HashSet<u32> = HashSet::new();
    // Fix decisions waiting for their fix merge, by spider.
    let mut pending: HashMap<u32, bool> = HashMap::new();
    let mut draw = |f: &mut Frame, what: Measured| {
        f.measured += 1;
        outcome(what)
    };

    let mut mi = 0;
    let mut ci = 0;
    for step in 1..=s.steps {
        while mi < s.merges.len() && s.merges[mi].step == step {
            let m = &s.merges[mi];
            let v = m.owner as usize;
            if m.kind == MergeKind::Fix {
                let applied = pending
                    .remove(&m.owner)
                    .ok_or(format!("merge {mi}: fix of {} without a T piece", m.owner))?;
                if applied && draw(&mut f, Measured::Merge(mi)) {
                    f.z[v] ^= true;
                }
            } else if m.t_port.is_some() {
                let bit = draw(&mut f, Measured::Merge(mi));
                let (r, applied, flip) = t_rule(d.k[v], f.x[v], bit);
                f.z[v] ^= flip;
                f.fixes.push(FixDecision {
                    spider: m.owner,
                    step,
                    r,
                    applied,
                });
                if external {
                    if applied && draw(&mut f, Measured::ExternalFix(m.owner)) {
                        f.z[v] ^= true;
                    }
                } else {
                    pending.insert(m.owner, applied);
                }
            } else if draw(&mut f, Measured::Merge(mi)) {
                f.z[v] ^= true;
            }
            for c in m.contacts.iter().filter(|c| c.effect == Effect::Consume) {
                consumed.insert(c.patch);
                if draw(&mut f, Measured::Patch(c.patch)) {
                    let u = *spider_of
                        .get(&c.patch)
                        .ok_or(format!("merge {mi}: unknown patch {}", c.patch))?;
                    f.z[u as usize] ^= true;
                }
            }
            mi += 1;
        }
        while ci < s.closes.len() && s.closes[ci].step == step {
            let c = &s.closes[ci];
            let v = c.spider as usize;
            // S spiders: at close for non-outputs; an output's X frame can
            // still change after it closes, so outputs wait for the end.
            if d.needs_s(c.spider) && f.x[v] && !d.is_output[v] {
                f.z[v] ^= true;
            }
            if let Some(p) = c.patch {
                if !consumed.contains(&p) && draw(&mut f, Measured::Holder(c.spider)) {
                    f.z[v] ^= true;
                }
            }
            if !d.is_output[v] && f.z[v] {
                for &w in &d.corr[v] {
                    f.x[w as usize] ^= true;
                }
                for &u in &d.odd_corr[v] {
                    if u as usize != v {
                        f.z[u as usize] ^= true;
                    }
                }
            }
            ci += 1;
        }
    }
    if mi < s.merges.len() || ci < s.closes.len() {
        return Err("merges or closes out of step order".into());
    }
    if !pending.is_empty() {
        return Err("a T piece without its fix".into());
    }

    // End of the run.
    for v in 0..n as u32 {
        if d.is_output[v as usize] && d.needs_s(v) && f.x[v as usize] {
            f.z[v as usize] ^= true;
        }
    }
    let mut edge_of: HashMap<u32, Edge> = HashMap::new();
    for m in &s.merges {
        for c in m.contacts.iter().filter(|c| c.effect == Effect::Create) {
            edge_of.insert(c.patch, c.edge);
        }
    }
    for p in s.patches.iter().filter(|p| p.kind == PatchKind::Output) {
        let q = p
            .qubit
            .ok_or(format!("output patch {} without a qubit", p.id))?;
        let edge = *edge_of
            .get(&p.id)
            .ok_or(format!("output patch {} not created by a merge", p.id))?;
        let v = p.spider as usize;
        let (x, z) = match edge {
            Edge::Smooth => (f.x[v], f.z[v]),
            Edge::Rough => (f.z[v], f.x[v]),
        };
        f.outputs.push(OutputCorrection {
            qubit: q,
            spider: p.spider,
            edge,
            x,
            z,
        });
    }
    f.outputs.sort_by_key(|o| o.qubit);
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t_rule_table() {
        // With x = 0 and outcome +1 (a = 1): r = k - 1.
        assert_eq!(t_rule(1, false, false), (0, false, false));
        assert_eq!(t_rule(3, false, false), (2, true, false));
        assert_eq!(t_rule(5, false, false), (4, false, true));
        assert_eq!(t_rule(7, false, false), (6, true, true));
        // Outcome -1 (a = -1): r = k + 1.
        assert_eq!(t_rule(1, false, true), (2, true, false));
        assert_eq!(t_rule(7, false, true), (0, false, false));
        // x = 1 flips the needed phase: r = -k - a.
        assert_eq!(t_rule(1, true, false), (6, true, true));
        assert_eq!(t_rule(1, true, true), (0, false, false));
        for k in [1, 3, 5, 7] {
            for x in [false, true] {
                for m in [false, true] {
                    let (r, applied, _) = t_rule(k, x, m);
                    assert_eq!(r % 2, 0);
                    assert_eq!(applied, r == 2 || r == 6);
                }
            }
        }
    }
}
