//! M6: the baseline heuristic (spec, "Baseline heuristic").
//!
//! A hand-written policy that packs work into each step. Each step it
//! applies, while anything in the list is still accepted:
//!
//! 1. forced fix merges (placed by the environment at End step);
//! 2. T pieces for spiders the flow rule allows, most urgent first (the
//!    environment routes each to the nearest port with stock);
//! 3. pieces for spiders whose legs are present, most urgent first: one
//!    piece takes every leg available and the S state if it is due;
//! 4. Opens for spiders that have work now or soon;
//! 5. Splits of copies towards the most urgent upcoming spiders;
//!
//! then closes everything closable and ends the step. Urgency is the longest
//! remaining chain of T pieces (through R10) that starts at the spider.
//!
//! **Never longer than the fallback.** The heuristic keeps the invariant
//! `steps done + fallback prediction <= F0` at every step boundary, where
//! `F0` is the fallback's length from the start ([`crate::safety::predict`]
//! is exact for the fallback). A step that would break it is undone and one
//! fallback step is played instead, which lowers the prediction by exactly
//! one. So the heuristic finishes in at most `F0` steps, by construction.
//!
//! Holders are not moved (spec item 5, moving holders of T spiders towards
//! factories, is left out: on the board family the router already reaches
//! the ports, and Moves cost slots and steps). The spec allows this baseline
//! to be simple; the model is what should beat it.

use std::collections::HashSet;

use crate::env::{Action, ActionKind, Env, Leg, Refusal, NONE};
use crate::safety::{fallback_step, predict};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    pub done: bool,
    pub steps: u32,
    /// The fallback's length from the start (the bound).
    pub bound: u32,
    /// Steps played by the heuristic, and steps replaced by fallback steps.
    pub greedy_steps: u32,
    pub fallback_steps: u32,
    /// Actions applied (End steps included), counting undone ones.
    pub actions: u64,
    /// Actions refused (unroutable, R12 or illegal) and skipped.
    pub refused: u64,
    /// Offered as legal and refused as illegal: always a bug.
    pub illegal: Vec<String>,
}

/// Run the heuristic from the current state (a step boundary) to the end.
/// Errors if the diagram does not fit or the fallback fails (a bug).
pub fn run(env: &mut Env) -> Result<Outcome, String> {
    run_guarded(env, greedy_step)
}

/// Play steps chosen by `step` under the guard: a step after which the
/// fallback could no longer finish within the original bound is undone and
/// replaced by a fallback step. `step` plays one step and returns how many
/// actions it applied (End step included) and whether End step was accepted.
/// Any step function gives a schedule no longer than the fallback's.
pub fn run_guarded<F>(env: &mut Env, step: F) -> Result<Outcome, String>
where
    F: FnMut(&mut Env, &mut Outcome) -> (u32, bool),
{
    run_limited_with(env, step, u32::MAX)?.ok_or_else(|| "no limit was set (a bug)".into())
}

/// The heuristic, abandoned (`Ok(None)`) once it has taken more than `limit`
/// steps: a board search that already holds a better board need not finish
/// a run that cannot beat it.
pub fn run_limited(env: &mut Env, limit: u32) -> Result<Option<Outcome>, String> {
    run_limited_with(env, greedy_step, limit)
}

fn run_limited_with<F>(env: &mut Env, mut step: F, limit: u32) -> Result<Option<Outcome>, String>
where
    F: FnMut(&mut Env, &mut Outcome) -> (u32, bool),
{
    let f = predict(env).ok_or("the diagram does not fit this board")?;
    let cap = env.steps_done() + f;
    let mut out = Outcome {
        bound: cap,
        ..Default::default()
    };
    env.clear_undo();
    while !env.is_done() {
        if env.steps_done() >= cap {
            return Err(format!("heuristic passed its bound of {cap} steps (a bug)"));
        }
        if env.steps_done() > limit {
            return Ok(None);
        }
        let (applied, ended) = step(env, &mut out);
        let ok =
            ended && (env.is_done() || predict(env).is_some_and(|p| env.steps_done() + p <= cap));
        if ok {
            out.greedy_steps += 1;
        } else {
            for _ in 0..applied {
                env.undo();
            }
            fallback_step(env)?;
            out.fallback_steps += 1;
        }
        env.clear_undo();
    }
    out.done = true;
    out.steps = env.steps_done();
    Ok((out.steps <= limit).then_some(out))
}

/// Longest chain of T pieces still to do that starts at each spider, through
/// R10 (a T piece of `w` waits for the spiders in `r10_preds[w]` to close).
pub fn urgency(env: &Env) -> Vec<u32> {
    let d = &env.diagram;
    let n = d.n();
    let mut u = vec![u32::MAX; n];
    // Iterative DFS over r10_succ (a DAG: the flow order).
    for root in 0..n {
        if u[root] != u32::MAX {
            continue;
        }
        let mut stack = vec![(root as u32, false)];
        while let Some((v, done)) = stack.pop() {
            let vi = v as usize;
            if done {
                let own = u32::from(d.needs_t(v) && !env.spiders[vi].t_done);
                let best = d.r10_succ[vi].iter().map(|&w| u[w as usize]).max();
                u[vi] = own + best.unwrap_or(0);
                continue;
            }
            if u[vi] != u32::MAX {
                continue;
            }
            stack.push((v, true));
            for &w in &d.r10_succ[vi] {
                if u[w as usize] == u32::MAX {
                    stack.push((w, false));
                }
            }
        }
    }
    u
}

/// The actions to try now, best first.
fn candidates(env: &Env, urg: &[u32]) -> Vec<Action> {
    let d = &env.diagram;
    let n = d.n() as u32;
    let mut order: Vec<u32> = (0..n)
        .filter(|&s| !env.spiders[s as usize].closed)
        .collect();
    order.sort_by_key(|&s| (std::cmp::Reverse(urg[s as usize]), s));
    let rank = {
        let mut r = vec![0usize; n as usize];
        for (i, &s) in order.iter().enumerate() {
            r[s as usize] = i;
        }
        r
    };

    let pieces = env.legal(ActionKind::Piece);
    let mut out = Vec::new();

    // 2. T pieces.
    let mut t: Vec<&Action> = pieces
        .iter()
        .filter(|a| matches!(a, Action::Piece { t_state: true, .. }))
        .collect();
    t.sort_by_key(|a| match a {
        Action::Piece { t, .. } => rank[*t as usize],
        _ => 0,
    });
    out.extend(t.into_iter().cloned());

    // 3. Leg and S pieces: all legs at once first, then one at a time.
    let mut by_spider: Vec<Vec<&Action>> = vec![Vec::new(); n as usize];
    for a in &pieces {
        if let Action::Piece {
            t, t_state: false, ..
        } = a
        {
            by_spider[*t as usize].push(a);
        }
    }
    for &s in &order {
        let v = &by_spider[s as usize];
        if v.is_empty() {
            continue;
        }
        let mut legs: Vec<Leg> = Vec::new();
        let mut s_state = false;
        for a in v {
            if let Action::Piece {
                legs: l,
                s_state: ss,
                ..
            } = a
            {
                legs.extend(l.iter().copied());
                s_state |= *ss;
            }
        }
        legs.sort_unstable();
        legs.dedup();
        let has_holder = env.spiders[s as usize].holder != NONE;
        if has_holder && legs.len() + usize::from(s_state) > 1 {
            out.push(Action::Piece {
                t: s,
                legs: legs.clone(),
                t_state: false,
                s_state,
            });
            if s_state && !legs.is_empty() {
                out.push(Action::Piece {
                    t: s,
                    legs,
                    t_state: false,
                    s_state: false,
                });
            }
        }
        out.extend(v.iter().map(|a| (*a).clone()));
    }

    // 4. Opens for spiders with work now or soon (if any slot is free).
    let can_open = !env.legal(ActionKind::Open).is_empty();
    for &s in order.iter().filter(|_| can_open) {
        let sp = &env.spiders[s as usize];
        if sp.holder != NONE || sp.closed {
            continue;
        }
        let t_soon = d.needs_t(s) && !sp.t_done && sp.r10_wait == 0;
        let neighbour_open = d.spider_wires[s as usize].iter().any(|&w| {
            let ws = env.wires[w as usize];
            !ws.realised && {
                let o = d.other(w, s);
                env.spiders[o as usize].holder != NONE || ws.copy != NONE
            }
        });
        let has_io = d.spider_inputs[s as usize]
            .iter()
            .any(|&q| env.input_patch[q as usize] != NONE)
            || !d.spider_outputs[s as usize].is_empty();
        if t_soon || neighbour_open || has_io || !env.available_legs(s).is_empty() {
            out.push(Action::Open { s, slot: None });
        }
    }

    // 5. Splits towards the most urgent spiders, preferring ones that are open.
    let mut splits: Vec<(usize, bool, Action)> = Vec::new();
    for a in env.legal(ActionKind::Split) {
        if let Action::Split { s, wire, .. } = a {
            // The last leg is better given as the holder itself; and a
            // holder with no free side lane cannot split this step.
            let sp = &env.spiders[s as usize];
            if sp.legs_left <= 1 || !env.side_free(sp.holder) {
                continue;
            }
            let o = d.other(wire, s);
            let open = env.spiders[o as usize].holder != NONE;
            splits.push((rank[o as usize], !open, a));
        }
    }
    splits.sort_by_key(|(r, closed, _)| (*closed, *r));
    out.extend(splits.into_iter().map(|x| x.2));
    out
}

/// A multi-leg (or legs plus S) piece built here rather than offered by
/// the environment: its refusal is not a bug.
fn composite(a: &Action) -> bool {
    matches!(a, Action::Piece { legs, s_state, .. } if legs.len() > 1 || (*s_state && !legs.is_empty()))
}

/// Play one step greedily. Returns the actions applied (to undo them) and
/// whether End step was accepted.
///
/// Each pass builds the candidate list and applies every candidate that is
/// accepted, in order; passes repeat while any action was accepted (an Open
/// enables pieces, a piece frees what R12 refused). Applying the whole list
/// per pass, rather than rebuilding it after each action, is both faster and
/// gives shorter schedules on large circuits.
pub fn greedy_step(env: &mut Env, out: &mut Outcome) -> (u32, bool) {
    let mut applied = 0u32;
    let mut blocked: HashSet<Action> = HashSet::new();
    // Within a step lanes only get used up, so a holder whose Split could not
    // be routed cannot split again this step: every Split from it has the
    // same terminals.
    let mut no_split_from: HashSet<u32> = HashSet::new();
    let urg = urgency(env);
    loop {
        let mut progressed = false;
        for a in candidates(env, &urg) {
            if let Action::Split { s, .. } = &a {
                if no_split_from.contains(s) {
                    continue;
                }
            }
            if blocked.contains(&a) {
                continue;
            }
            match env.apply(&a) {
                Ok(()) => {
                    applied += 1;
                    out.actions += 1;
                    progressed = true;
                }
                Err(e) => {
                    out.refused += 1;
                    if let (Action::Split { s, .. }, Refusal::Unroutable) = (&a, &e) {
                        no_split_from.insert(*s);
                    }
                    // Later candidates in a pass can be stale (an earlier
                    // action used their patch); only a refusal from a fresh
                    // list of what the environment offered is a bug.
                    if let (Refusal::Illegal(m), false, false) = (e, composite(&a), progressed) {
                        out.illegal.push(format!("step {}: {a:?}: {m}", env.step));
                    }
                    blocked.insert(a);
                }
            }
        }
        if !progressed {
            break;
        }
    }
    let closable: Vec<u32> = (0..env.diagram.n() as u32)
        .filter(|&v| env.can_close(v))
        .collect();
    for s in closable {
        if env.apply(&Action::Close { s }).is_ok() {
            applied += 1;
            out.actions += 1;
        }
    }
    match env.apply(&Action::EndStep) {
        Ok(()) => {
            out.actions += 1;
            (applied + 1, true)
        }
        Err(_) => {
            out.refused += 1;
            (applied, false)
        }
    }
}
