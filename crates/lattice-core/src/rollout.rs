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
    /// Actions refused by the safety rule R12 (skipped likewise).
    pub unsafe_refused: u64,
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
        let end_blocked = blocked.contains(&Action::EndStep);
        // Pick a kind by weight, then an action; drop blocked picks and retry.
        let mut pick: Option<Action> = None;
        loop {
            let end_w = if end_blocked { 0.0 } else { w.end_step };
            let total: f64 = cand.iter().map(|(k, _)| w.of(*k)).sum::<f64>() + end_w;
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
        let a = match pick {
            Some(a) => a,
            // Nothing left but End step, and R12 refused it: the diagram
            // does not fit this board.
            None if end_blocked => break,
            None => Action::EndStep,
        };
        let r = env.apply(&a);
        match r {
            Ok(()) => {
                out.actions += 1;
                if a == Action::EndStep {
                    blocked.clear();
                } else if end_blocked {
                    // Something changed (typically a Close): try ending again.
                    blocked.remove(&Action::EndStep);
                }
            }
            Err(Refusal::Unroutable) => {
                out.unroutable += 1;
                blocked.insert(a);
            }
            Err(Refusal::Unsafe) => {
                out.unsafe_refused += 1;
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

/// Play randomly for up to `random_steps` steps, then hand over to the
/// fallback (M4). With R12 on, the hand-over always finishes.
#[derive(Clone, Debug, Default)]
pub struct HandOver {
    pub random: Outcome,
    /// Steps the fallback added, and what the replay predicted at the hand-over.
    pub fallback_steps: u32,
    pub predicted: Option<u32>,
    /// The fallback failed (always a bug with R12 on).
    pub error: Option<String>,
}

pub fn rollout_then_fallback(
    env: &mut Env,
    rng: &mut Rng,
    w: &Weights,
    random_steps: u32,
) -> HandOver {
    let mut h = HandOver {
        random: random_rollout(env, rng, w, random_steps),
        ..Default::default()
    };
    if !env.is_done() {
        h.predicted = crate::safety::predict_from(env);
        let cap = 4 * crate::safety::fallback_bound(&env.diagram, &env.board);
        match crate::safety::fallback_finish(env, cap) {
            Ok(n) => h.fallback_steps = n,
            Err(e) => h.error = Some(e),
        }
    }
    h
}

/// Default step cap for random rollouts: generous for a random policy.
pub fn default_max_steps(d: &crate::diagram::Diagram) -> u32 {
    40 + 4 * d.n() as u32 + 2 * d.wires.len() as u32
}
