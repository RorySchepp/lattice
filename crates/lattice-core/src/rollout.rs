//! Random legal rollouts: the M2 stress test and benchmark driver.

use std::collections::HashSet;

use crate::env::{Action, ActionKind, Env, Refusal, KINDS};
use crate::rng::Rng;

/// Relative weights of the action kinds and of End step.
#[derive(Clone, Copy, Debug)]
pub struct Weights {
    pub open: f64,
    pub split: f64,
    pub piece: f64,
    pub moves: f64,
    pub close: f64,
    pub end_step: f64,
    /// Keep this many free slots while a Piece or Close is available: Open
    /// and Split may not use them, except an Open of a spider a copy is
    /// already waiting for. A crude stand-in
    /// for the safety rule (R12, M4) so random runs deadlock less often.
    pub reserve: usize,
}

impl Default for Weights {
    fn default() -> Self {
        Weights {
            open: 2.0,
            split: 3.0,
            piece: 6.0,
            moves: 0.5,
            close: 8.0,
            end_step: 1.0,
            reserve: 3,
        }
    }
}

impl Weights {
    fn of(&self, k: ActionKind) -> f64 {
        match k {
            ActionKind::Open => self.open,
            ActionKind::Split => self.split,
            ActionKind::Piece => self.piece,
            ActionKind::Move => self.moves,
            ActionKind::Close => self.close,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    pub done: bool,
    /// Actions applied, End steps included.
    pub actions: u64,
    /// Actions refused as unroutable (then skipped for the rest of the step).
    pub unroutable: u64,
    /// Actions offered as legal but refused as illegal: always a bug.
    pub illegal: Vec<String>,
    pub steps: u32,
}

/// Play random legal actions until the diagram is done or `max_steps` pass.
pub fn random_rollout(env: &mut Env, rng: &mut Rng, w: &Weights, max_steps: u32) -> Outcome {
    let mut out = Outcome::default();
    let mut blocked: HashSet<Action> = HashSet::new();
    let mut cand: Vec<(ActionKind, Vec<Action>)> = Vec::with_capacity(5);
    while !env.is_done() && env.steps_done() < max_steps {
        cand.clear();
        for &k in &KINDS {
            let v = env.legal(k);
            if !v.is_empty() {
                cand.push((k, v));
            }
        }
        // Keep the reserve while there is other work to do.
        let busy = cand
            .iter()
            .any(|(k, _)| matches!(k, ActionKind::Piece | ActionKind::Close));
        if busy && env.free_slots() <= w.reserve {
            for (k, v) in cand.iter_mut() {
                if matches!(k, ActionKind::Open | ActionKind::Split) {
                    v.retain(|a| matches!(a, Action::Open { s, .. } if env.awaited(*s)));
                }
            }
            cand.retain(|(_, v)| !v.is_empty());
        }
        // Pick a kind by weight, then an action; drop blocked picks and retry.
        let mut pick: Option<Action> = None;
        loop {
            let total: f64 = cand.iter().map(|(k, _)| w.of(*k)).sum::<f64>() + w.end_step;
            let mut x = rng.unit() * total;
            let Some(ki) = cand.iter().position(|(k, _)| {
                x -= w.of(*k);
                x < 0.0
            }) else {
                break;
            };
            let v = &mut cand[ki].1;
            let i = rng.range(0, v.len() - 1);
            if blocked.is_empty() || !blocked.contains(&v[i]) {
                pick = Some(v.swap_remove(i));
                break;
            }
            v.swap_remove(i);
            if v.is_empty() {
                cand.swap_remove(ki);
            }
        }
        let a = pick.unwrap_or(Action::EndStep);
        match env.apply(&a) {
            Ok(()) => {
                out.actions += 1;
                if a == Action::EndStep {
                    blocked.clear();
                }
            }
            Err(Refusal::Unroutable) => {
                out.unroutable += 1;
                blocked.insert(a);
            }
            Err(Refusal::Illegal(m)) => {
                out.illegal.push(format!("step {}: {:?}: {m}", env.step, a));
                blocked.insert(a);
            }
        }
    }
    out.done = env.is_done();
    out.steps = env.steps_done();
    out
}

/// Default step cap for random rollouts: generous for a random policy.
pub fn default_max_steps(d: &crate::diagram::Diagram) -> u32 {
    40 + 4 * d.n() as u32 + 2 * d.wires.len() as u32
}
