//! M4: the fallback policy and the feasibility check (R12).
//!
//! Spec, "Safety: the fallback and the feasibility check". The fallback's
//! decisions are made once, by [`Abs::plan`], on an abstract state that keeps
//! everything the fallback looks at except geometry. The same plan drives
//!
//! * the exact feasibility test: [`Abs::replay`] runs the fallback to the end
//!   counting slots only, and returns the steps it takes;
//! * the real fallback: [`fallback_step`] turns each step's plan into
//!   environment actions.
//!
//! So the replay's step count is the fallback's, by construction; the tests
//! check that it is also what the environment does.
//!
//! Choices the spec leaves open:
//! * the fixed spider order is the diagram's id order (the front end numbers
//!   spiders along the flow);
//! * "whenever no wire work remains for the current spider" is read as: a T
//!   piece goes first in any step where a spider before the current one has
//!   one pending that R10 allows and a factory has in stock;
//! * the exact test is not incremental: it replays from the state and stops
//!   as soon as the quick test passes (which implies the rest fits). That
//!   keeps the average under the 5 µs target without a stored profile.
//! * R12 also checks End step: ending a step without closing what could
//!   close can leave too few slots, so a policy must close first.

use crate::board::Board;
use crate::diagram::Diagram;
use crate::env::{Action, Env, FixHandling, Leg, Refusal, NONE};

/// Debug tracing of failed replays.
pub static TRACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// One step's merge in the fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// A piece of `t` consumes the copy tagged `w` (owned by the other end).
    PieceCopy {
        t: u32,
        w: u32,
    },
    /// A piece of `t` consumes the holder of `s` on its last use, realising `w`.
    PieceHolder {
        t: u32,
        s: u32,
        w: u32,
    },
    /// Split a copy tagged `w` off the holder of `s`.
    Split {
        s: u32,
        w: u32,
    },
    Input {
        t: u32,
        q: u32,
    },
    Output {
        t: u32,
        q: u32,
    },
    S {
        t: u32,
    },
    /// A T piece of `t` from port `port`.
    T {
        t: u32,
        port: u32,
    },
}

/// What the fallback does in one step: Opens (no step cost), at most one
/// merge, then every Close allowed (done by [`Abs::apply`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub opens: Vec<u32>,
    pub op: Option<Op>,
    /// The step holds forced fixes: the fallback does nothing else.
    pub fix_step: bool,
}

/// The state as the fallback sees it, at a step boundary.
#[derive(Clone, Debug)]
pub struct Abs<'a> {
    d: &'a Diagram,
    b: &'a Board,
    reserved: bool,
    pub step: u32,
    holder: Vec<bool>,
    closed: Vec<bool>,
    t_done: Vec<bool>,
    s_done: Vec<bool>,
    fix_step: Vec<u32>,
    legs_left: Vec<u32>,
    r10_wait: Vec<u32>,
    r13_wait: Vec<u32>,
    realised: Vec<bool>,
    /// Owner spider of the copy tagged with each wire, or NONE.
    copy: Vec<u32>,
    input_left: Vec<bool>,
    output_done: Vec<bool>,
    stock: Vec<u32>,
    timer: Vec<u32>,
    /// Patches on non-output slots, and how many such slots there are.
    pub used: u32,
    pub cap: u32,
    /// First spider that may still have wire work (wire work only shrinks).
    cur: usize,
    /// Counters and worklists, so a replay step costs little more than its
    /// merge: unclosed spiders, those of them with a holder, the latest fix
    /// step, spiders still needing a T piece (in order), and spiders that
    /// only wait to close (all legs, T and S done).
    unclosed: u32,
    held: u32,
    last_fix: u32,
    pending_t: Vec<u32>,
    ready: Vec<u32>,
    in_ready: Vec<bool>,
    /// Scratch for one step's closes.
    closes: Vec<u32>,
}

impl<'a> Abs<'a> {
    fn build(env: &'a Env, end_step: bool) -> Abs<'a> {
        let d = &env.diagram;
        let n = d.n();
        let mut a = Abs {
            d,
            b: &env.board,
            reserved: env.settings.fix == FixHandling::Reserved,
            step: env.step,
            holder: (0..n)
                .map(|v| {
                    let h = env.spiders[v].holder;
                    h != NONE && !env.patches[h as usize].closing
                })
                .collect(),
            closed: env.spiders.iter().map(|s| s.closed).collect(),
            t_done: env.spiders.iter().map(|s| s.t_done).collect(),
            s_done: env.spiders.iter().map(|s| s.s_done).collect(),
            fix_step: env.spiders.iter().map(|s| s.fix_step).collect(),
            legs_left: env.spiders.iter().map(|s| s.legs_left).collect(),
            r10_wait: env.spiders.iter().map(|s| s.r10_wait).collect(),
            r13_wait: env.spiders.iter().map(|s| s.r13_wait).collect(),
            realised: env.wires.iter().map(|w| w.realised).collect(),
            copy: env
                .wires
                .iter()
                .map(|w| {
                    if w.copy == NONE {
                        NONE
                    } else {
                        env.patches[w.copy as usize].spider
                    }
                })
                .collect(),
            input_left: env.input_patch.iter().map(|&p| p != NONE).collect(),
            output_done: env.output_patch.iter().map(|&p| p != NONE).collect(),
            stock: env.factories.iter().map(|f| f.stock).collect(),
            timer: env.factories.iter().map(|f| f.timer).collect(),
            used: env.slot_patches,
            cap: env.board_slot_capacity(),
            cur: 0,
            unclosed: 0,
            held: 0,
            last_fix: 0,
            pending_t: vec![],
            ready: vec![],
            in_ready: vec![false; n],
            closes: vec![],
        };
        if end_step {
            // What the fallback does from mid-step: close what can close, then
            // End step: closing holders leave, closures count, factories tick.
            let mut closing = env.closing.clone();
            for v in 0..n as u32 {
                if env.can_close(v) {
                    a.closed[v as usize] = true;
                    a.holder[v as usize] = false;
                    a.used -= 1;
                    closing.push(v);
                }
            }
            for &v in &env.closing {
                let h = env.spiders[v as usize].holder;
                if h != NONE && env.patches[h as usize].closing {
                    a.used -= 1;
                }
            }
            for &v in &closing {
                for &w in &d.r10_succ[v as usize] {
                    a.r10_wait[w as usize] -= 1;
                }
                for &u in &d.r13_succ[v as usize] {
                    a.r13_wait[u as usize] -= 1;
                }
            }
            a.tick();
            a.step += 1;
        }
        for v in 0..n {
            if !a.closed[v] {
                a.unclosed += 1;
                a.held += a.holder[v] as u32;
                if d.needs_t(v as u32) && !a.t_done[v] {
                    a.pending_t.push(v as u32);
                }
                a.check_ready(v);
            }
            a.last_fix = a.last_fix.max(a.fix_step[v]);
        }
        a
    }

    fn check_ready(&mut self, v: usize) {
        if !self.in_ready[v]
            && self.holder[v]
            && !self.closed[v]
            && self.legs_left[v] == 0
            && self.states_done(v)
        {
            self.in_ready[v] = true;
            self.ready.push(v as u32);
        }
    }

    fn open(&mut self, v: u32) {
        self.holder[v as usize] = true;
        self.held += 1;
    }

    /// Close `v` (its holder leaves at the end of the step).
    fn close(&mut self, v: u32) {
        let v = v as usize;
        self.closed[v] = true;
        self.holder[v] = false;
        self.unclosed -= 1;
        self.held -= 1;
    }

    /// The state at the next step boundary if the current step ended now
    /// (what R12 asks about).
    pub fn after_step(env: &'a Env) -> Abs<'a> {
        Abs::build(env, true)
    }

    /// The state now, at a step boundary with nothing done in the step yet.
    pub fn now(env: &'a Env) -> Abs<'a> {
        Abs::build(env, false)
    }

    fn tick(&mut self) {
        for (i, tp) in self.b.t_ports.iter().enumerate() {
            self.timer[i] = self.timer[i].saturating_sub(1);
            if self.timer[i] == 0 {
                self.stock[i] = (self.stock[i] + 1).min(tp.storage);
                self.timer[i] = tp.rate;
            }
        }
    }

    /// The constant-time test: `S - P >= (U - H) + 1`.
    pub fn quick_ok(&self) -> bool {
        let need = self.unclosed - self.held + 1;
        self.cap >= self.used && self.cap - self.used >= need
    }

    fn pending_fix(&self, v: usize) -> bool {
        self.fix_step[v] != 0 && self.step <= self.fix_step[v]
    }

    fn r13_ok(&self, v: usize) -> bool {
        self.d.is_output[v] || self.r13_wait[v] == 0
    }

    fn states_done(&self, v: usize) -> bool {
        let vs = v as u32;
        (!self.d.needs_t(vs) || self.t_done[v]) && (!self.d.needs_s(vs) || self.s_done[v])
    }

    fn last_use_ok(&self, s: usize) -> bool {
        self.holder[s]
            && !self.closed[s]
            && self.legs_left[s] == 1
            && self.states_done(s)
            && !self.pending_fix(s)
            && self.r13_ok(s)
    }

    /// The first unrealised wire from `t` to an earlier spider.
    fn wire_to_earlier(&self, t: usize) -> Option<(u32, u32)> {
        let tt = t as u32;
        self.d.spider_wires[t].iter().find_map(|&w| {
            let s = self.d.other(w, tt);
            (s < tt && !self.realised[w as usize]).then_some((w, s))
        })
    }

    fn has_wire_work(&self, t: usize) -> bool {
        !self.closed[t]
            && (self.wire_to_earlier(t).is_some()
                || self.d.spider_inputs[t]
                    .iter()
                    .any(|&q| self.input_left[q as usize])
                || self.d.spider_outputs[t]
                    .iter()
                    .any(|&q| !self.output_done[q as usize])
                || (self.d.needs_s(t as u32) && !self.s_done[t]))
    }

    /// What the fallback does this step (spec, "The fallback").
    pub fn plan(&mut self) -> Plan {
        let n = self.d.n();
        let mut p = Plan::default();
        // Every fix step comes from the latest T piece(s).
        if self.last_fix == self.step {
            p.fix_step = true;
            return p;
        }
        while self.cur < n && !self.has_wire_work(self.cur) {
            self.cur += 1;
        }
        // T states: any pending T piece of a spider before the current one
        // (so with no wire work left) that R10 allows and a factory has in
        // stock, earliest spider first.
        if let Some(port) = self.stock.iter().position(|&s| s > 0) {
            for &tt in &self.pending_t {
                let t = tt as usize;
                if t >= self.cur {
                    break;
                }
                if self.r10_wait[t] == 0 {
                    if !self.holder[t] {
                        p.opens.push(tt);
                    }
                    p.op = Some(Op::T {
                        t: tt,
                        port: port as u32,
                    });
                    return p;
                }
            }
        }
        if self.cur == n {
            // Nothing to do but wait (factory, R10 or R13).
            return p;
        }
        let t = self.cur;
        let tt = t as u32;
        if !self.holder[t] {
            p.opens.push(tt);
        }
        p.op = Some(if let Some((w, s)) = self.wire_to_earlier(t) {
            let su = s as usize;
            let c = self.copy[w as usize];
            if c == s {
                Op::PieceCopy { t: tt, w }
            } else if c == tt {
                if !self.holder[su] {
                    p.opens.push(s);
                }
                Op::PieceCopy { t: s, w }
            } else if self.last_use_ok(su) {
                Op::PieceHolder { t: tt, s, w }
            } else if self.holder[su] {
                Op::Split { s, w }
            } else {
                Op::Split { s: tt, w }
            }
        } else if let Some(&q) = self.d.spider_inputs[t]
            .iter()
            .find(|&&q| self.input_left[q as usize])
        {
            Op::Input { t: tt, q }
        } else if let Some(&q) = self.d.spider_outputs[t]
            .iter()
            .find(|&&q| !self.output_done[q as usize])
        {
            Op::Output { t: tt, q }
        } else {
            Op::S { t: tt }
        });
        p
    }

    fn realise_wire(&mut self, w: u32) {
        let (a, b, _) = self.d.wires[w as usize];
        self.realised[w as usize] = true;
        self.legs_left[a as usize] -= 1;
        self.legs_left[b as usize] -= 1;
    }

    /// Carry out a plan and end the step. Returns false if slots run out.
    pub fn apply(&mut self, p: &Plan) -> bool {
        for &s in &p.opens {
            self.open(s);
        }
        let mut add = p.opens.len() as u32;
        if let Some(Op::Split { .. }) = p.op {
            add += 1;
        }
        self.used += add;
        if self.used > self.cap {
            return false;
        }
        let mut free = 0;
        // Spiders closed this step (their closures count from the next).
        let mut closed_now: [u32; 2] = [NONE; 2];
        let mut touched: [u32; 2] = [NONE; 2];
        match p.op {
            None => {}
            Some(Op::PieceCopy { w, .. }) => {
                self.copy[w as usize] = NONE;
                self.realise_wire(w);
                touched = [self.d.wires[w as usize].0, self.d.wires[w as usize].1];
                free += 1;
            }
            Some(Op::PieceHolder { t, s, w }) => {
                self.realise_wire(w);
                self.close(s);
                closed_now[0] = s;
                touched[0] = t;
                free += 1;
            }
            Some(Op::Split { s, w }) => self.copy[w as usize] = s,
            Some(Op::Input { t, q }) => {
                self.input_left[q as usize] = false;
                self.legs_left[t as usize] -= 1;
                touched[0] = t;
                free += 1;
            }
            Some(Op::Output { t, q }) => {
                self.output_done[q as usize] = true;
                self.legs_left[t as usize] -= 1;
                touched[0] = t;
            }
            Some(Op::S { t }) => {
                self.s_done[t as usize] = true;
                touched[0] = t;
            }
            Some(Op::T { t, port }) => {
                self.t_done[t as usize] = true;
                self.stock[port as usize] -= 1;
                if self.reserved {
                    self.fix_step[t as usize] = self.step + 1;
                    self.last_fix = self.step + 1;
                }
                let i = self.pending_t.iter().position(|&x| x == t).unwrap();
                self.pending_t.remove(i);
                touched[0] = t;
            }
        }
        for v in touched {
            if v != NONE {
                self.check_ready(v as usize);
            }
        }
        // Close every ready spider that may close now.
        let mut closes = std::mem::take(&mut self.closes);
        closes.clear();
        let mut k = 0;
        while k < self.ready.len() {
            let v = self.ready[k] as usize;
            if !self.pending_fix(v) && self.r13_ok(v) {
                self.close(v as u32);
                free += 1;
                closes.push(v as u32);
                self.in_ready[v] = false;
                self.ready.swap_remove(k);
            } else {
                k += 1;
            }
        }
        self.used -= free;
        for &v in closed_now.iter().filter(|&&v| v != NONE).chain(&closes) {
            for &w in &self.d.r10_succ[v as usize] {
                self.r10_wait[w as usize] -= 1;
            }
            for &u in &self.d.r13_succ[v as usize] {
                self.r13_wait[u as usize] -= 1;
            }
        }
        self.closes = closes;
        self.tick();
        self.step += 1;
        true
    }

    pub fn done(&self) -> bool {
        self.unclosed == 0 && self.step > self.last_fix
    }

    /// Can the board ever give what the diagram needs?
    fn resources_ok(&self) -> bool {
        let n = self.d.n() as u32;
        let needs_t = !self.pending_t.is_empty();
        let needs_s = (0..n).any(|v| self.d.needs_s(v) && !self.s_done[v as usize]);
        (!needs_t || !self.b.t_ports.is_empty())
            && (!needs_s || !self.b.s_sources.is_empty())
            && (!needs_t || !self.reserved || !self.b.s_sources.is_empty())
    }

    /// The exact test, stopping early once the quick test passes (which
    /// implies the rest of the run fits).
    pub fn feasible(mut self) -> bool {
        if !self.resources_ok() {
            return false;
        }
        let max_rate = self.b.t_ports.iter().map(|t| t.rate).max().unwrap_or(1);
        let mut idle = 0u32;
        loop {
            if self.quick_ok() || self.done() {
                return true;
            }
            let p = self.plan();
            if !self.apply(&p) {
                return false;
            }
            idle = if p.op.is_none() && !p.fix_step {
                idle + 1
            } else {
                0
            };
            if idle > self.d.n() as u32 + 2 * max_rate + 2 {
                return false;
            }
        }
    }

    /// The exact test: run the fallback to the end counting slots only.
    /// Returns the number of steps it takes, or None if slots run out (or
    /// the board lacks a port the diagram needs).
    pub fn replay(mut self) -> Option<u32> {
        if !self.resources_ok() {
            return None;
        }
        let start = self.step;
        let max_rate = self.b.t_ports.iter().map(|t| t.rate).max().unwrap_or(1);
        let mut idle = 0u32;
        while !self.done() {
            let p = self.plan();
            if !self.apply(&p) {
                if TRACE.load(std::sync::atomic::Ordering::Relaxed) {
                    eprintln!(
                        "replay overflow at step {} used {} cap {} plan {:?}",
                        self.step, self.used, self.cap, p
                    );
                }
                return None;
            }
            // A run of steps with nothing to do ends within the R13 chain
            // length plus a factory period; longer means it never will.
            idle = if p.op.is_none() && !p.fix_step {
                idle + 1
            } else {
                0
            };
            if idle > self.d.n() as u32 + 2 * max_rate + 2 {
                if TRACE.load(std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("replay idle at step {}: {:?}", self.step, self);
                }
                return None;
            }
        }
        Some(self.step - start)
    }
}

/// The quick test on the environment's own counters, as the state would be
/// at the next step boundary. Closable spiders are left open, which only
/// makes the test stricter.
fn quick_env(env: &Env) -> bool {
    let (mut u, mut h, mut leaving) = (0u32, 0u32, 0u32);
    let (mut need_t, mut need_s) = (false, false);
    for (v, sp) in env.spiders.iter().enumerate() {
        if sp.closed {
            if sp.holder != NONE && env.patches[sp.holder as usize].closing {
                leaving += 1;
            }
            continue;
        }
        u += 1;
        h += (sp.holder != NONE) as u32;
        need_t |= env.diagram.needs_t(v as u32) && !sp.t_done;
        need_s |= env.diagram.needs_s(v as u32) && !sp.s_done;
    }
    let b = &env.board;
    let reserved = env.settings.fix == FixHandling::Reserved;
    if (need_t && b.t_ports.is_empty())
        || (need_s && b.s_sources.is_empty())
        || (need_t && reserved && b.s_sources.is_empty())
    {
        return false;
    }
    let cap = env.board_slot_capacity();
    let used = env.slot_patches - leaving;
    cap >= used && cap - used > u - h
}

/// R12 for the current state: (feasible, needed the exact test). At a step
/// boundary (just after End step) the fallback starts a fresh step; in the
/// middle of a step it closes what it can and ends the step.
pub fn feasible(env: &Env, boundary: bool) -> (bool, bool) {
    if quick_env(env) {
        return (true, false);
    }
    let a = if boundary {
        Abs::now(env)
    } else {
        Abs::after_step(env)
    };
    (a.feasible(), true)
}

/// Steps the fallback takes to finish from a step boundary, from the replay
/// (None if it cannot). Counted from now: add `env.steps_done()` for the total.
pub fn predict(env: &Env) -> Option<u32> {
    Abs::now(env).replay()
}

/// Has anything happened in the current step yet?
fn step_started(env: &Env) -> bool {
    !env.closing.is_empty()
        || !env.t_now.is_empty()
        || env.merges.last().is_some_and(|m| m.step == env.step)
}

fn apply(env: &mut Env, a: Action) -> Result<(), String> {
    env.apply(&a)
        .map_err(|e: Refusal| format!("step {}: fallback action {a:?} refused: {e}", env.step))
}

/// Run one step of the fallback on the environment (ending the step). From
/// the middle of a step it just closes what it can and ends the step.
pub fn fallback_step(env: &mut Env) -> Result<(), String> {
    if !step_started(env) {
        let mut abs = Abs::now(env);
        let plan = abs.plan();
        for &s in &plan.opens {
            apply(env, Action::Open { s, slot: None })?;
        }
        if let Some(op) = plan.op {
            let a = match op {
                Op::PieceCopy { t, w } => {
                    let c = env.wires[w as usize].copy;
                    Action::Piece {
                        t,
                        legs: vec![Leg::Copy(c)],
                        t_state: false,
                        s_state: false,
                    }
                }
                Op::PieceHolder { t, s, w } => Action::Piece {
                    t,
                    legs: vec![Leg::Holder { s, wire: w }],
                    t_state: false,
                    s_state: false,
                },
                Op::Split { s, w } => Action::Split {
                    s,
                    wire: w,
                    slot: None,
                },
                Op::Input { t, q } => Action::Piece {
                    t,
                    legs: vec![Leg::Input(q)],
                    t_state: false,
                    s_state: false,
                },
                Op::Output { t, q } => Action::Piece {
                    t,
                    legs: vec![Leg::Output(q)],
                    t_state: false,
                    s_state: false,
                },
                Op::S { t } => Action::Piece {
                    t,
                    legs: vec![],
                    t_state: false,
                    s_state: true,
                },
                Op::T { t, .. } => Action::Piece {
                    t,
                    legs: vec![],
                    t_state: true,
                    s_state: false,
                },
            };
            if let Op::T { port, .. } = op {
                env.pin_t_port = Some(port);
            }
            let r = apply(env, a);
            env.pin_t_port = None;
            r?;
        }
    }
    let closable: Vec<u32> = (0..env.diagram.n() as u32)
        .filter(|&v| env.can_close(v))
        .collect();
    for s in closable {
        apply(env, Action::Close { s })?;
    }
    apply(env, Action::EndStep)
}

/// Finish with the fallback. Returns the steps it added.
pub fn fallback_finish(env: &mut Env, max_steps: u32) -> Result<u32, String> {
    let start = env.step;
    while !env.is_done() {
        if env.step - start >= max_steps {
            return Err(format!("fallback did not finish within {max_steps} steps"));
        }
        fallback_step(env)?;
    }
    Ok(env.step - start)
}

/// Steps for the fallback to finish from now, from any point in a step.
pub fn predict_from(env: &Env) -> Option<u32> {
    if step_started(env) {
        Abs::after_step(env).replay().map(|n| n + 1)
    } else {
        predict(env)
    }
}

/// A generous bound on the fallback's length from the start.
pub fn fallback_bound(d: &Diagram, b: &Board) -> u32 {
    let n = d.n() as u32;
    let rate = b.t_ports.iter().map(|t| t.rate).max().unwrap_or(1);
    2 * d.wires.len() as u32 + (d.inputs.len() + d.outputs.len()) as u32 + n * (rate + 4) + 10
}
