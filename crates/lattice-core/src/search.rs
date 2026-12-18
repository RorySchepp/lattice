//! M6: the board search (spec, "Choosing the board").
//!
//! 1. **Smallest size.** For each of the four column/row pattern pairs, the
//!    smallest slot count `M` whose near-square board passes B1--B4 and the
//!    exact feasibility test.
//! 2. **Candidates.** For each pattern pair and slack factor
//!    `sigma in {1, 1.25, 1.5, 2}`, every `(C, R)` with
//!    `sigma M <= C R < sigma M + max(C, R)`, aspect ratio of the board between
//!    1:4 and 4:1 and within the size limit, with each of the three port
//!    placements; boards failing B1--B4 or the feasibility test are dropped.
//! 3. **Screening.** Each candidate screened is compiled with the heuristic,
//!    in parallel. The full search screens every candidate. The quick search
//!    (the default) screens every candidate only when there are at most
//!    [`QUICK_ALL`] (an option); otherwise it screens seed boards (the squarest board for
//!    each pattern pair and slack), then every shape of the best seed's
//!    pattern pair and slack, then walks to better neighbouring boards (two
//!    slots either way, any placement) until none improves. A run that can
//!    no longer beat the best volume so far is abandoned.
//! 4. **Final.** The three candidates with the smallest heuristic volume are
//!    compiled with the fallback as well (and the model, once there is one).
//!    Every schedule is audited; the clean one with the smallest volume wins,
//!    ties broken by fewer steps, then by the candidate order (pattern pair,
//!    sigma, size, placement), so the result is deterministic.

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::audit::audit;
use crate::board::Board;
use crate::diagram::Diagram;
use crate::env::{Env, FixHandling, Settings};
use crate::generate::{
    family, family_size, Factory, FamilySpec, Pattern, Placement, PATTERNS, PLACEMENTS,
};
use crate::heuristic;
use crate::safety;
use crate::schedule::Schedule;

pub const SLACK: [f64; 4] = [1.0, 1.25, 1.5, 2.0];

/// By default the quick search screens every candidate when there are at
/// most this many (a fraction of a second on such small diagrams).
pub const QUICK_ALL: usize = 300;

#[derive(Clone, Debug)]
pub struct SearchOptions {
    pub n_t: usize,
    pub n_s: usize,
    pub factory: Factory,
    pub fix: FixHandling,
    /// Size limit on the board (tiles), if any.
    pub max_width: Option<usize>,
    pub max_height: Option<usize>,
    pub finalists: usize,
    /// Worker threads for screening (0: one per core).
    pub threads: usize,
    /// Full search: screen every candidate. Otherwise (the default) the
    /// quick search: seed boards and better neighbours.
    pub full: bool,
    /// The quick search screens every candidate when there are at most this
    /// many ([`QUICK_ALL`] by default).
    pub quick_all: usize,
}

impl Default for SearchOptions {
    fn default() -> Self {
        SearchOptions {
            n_t: 2,
            n_s: 1,
            factory: Factory::FREE_MAGIC,
            fix: FixHandling::Reserved,
            max_width: None,
            max_height: None,
            finalists: 3,
            threads: 0,
            full: false,
            quick_all: QUICK_ALL,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Candidate {
    pub cols: Pattern,
    pub rows: Pattern,
    pub sigma: f64,
    pub c: usize,
    pub r: usize,
    pub placement: Placement,
    pub board: Board,
    pub heuristic_steps: u32,
    pub heuristic_volume: u64,
    /// Steps the fallback takes on this board (finalists only).
    pub fallback_steps: Option<u32>,
    pub finalist: bool,
    /// The best clean schedule on this board: its steps, volume and policy.
    pub steps: u32,
    pub volume: u64,
    pub policy: String,
}

impl Candidate {
    pub fn label(&self) -> String {
        format!(
            "{}/{} {}x{} slots, {} ({}x{} tiles)",
            self.cols,
            self.rows,
            self.c,
            self.r,
            self.placement,
            self.board.width,
            self.board.height
        )
    }
}

#[derive(Clone, Debug)]
pub struct SmallestSize {
    pub cols: Pattern,
    pub rows: Pattern,
    /// Smallest slot count that fits, if any within the limits.
    pub m: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub smallest: Vec<SmallestSize>,
    /// Every screened candidate, in candidate order.
    pub candidates: Vec<Candidate>,
    /// Index of the chosen candidate.
    pub best: usize,
    /// The chosen schedule (complete, audited clean).
    pub schedule: Schedule,
    /// Every clean finalist schedule, the chosen one included.
    pub finals: Vec<Final>,
}

/// One compiled finalist: a board (candidate index), a policy, its schedule.
#[derive(Clone, Debug)]
pub struct Final {
    pub candidate: usize,
    pub policy: String,
    pub schedule: Schedule,
}

impl SearchResult {
    /// A JSON summary: smallest sizes, every candidate, the choice.
    pub fn summary(&self) -> serde_json::Value {
        use serde_json::json;
        let cands: Vec<_> = self
            .candidates
            .iter()
            .enumerate()
            .map(|(i, c)| {
                json!({
                    "index": i,
                    "cols": c.cols.to_string(),
                    "rows": c.rows.to_string(),
                    "sigma": c.sigma,
                    "c": c.c,
                    "r": c.r,
                    "placement": c.placement.to_string(),
                    "width": c.board.width,
                    "height": c.board.height,
                    "heuristic_steps": c.heuristic_steps,
                    "heuristic_volume": c.heuristic_volume,
                    "fallback_steps": c.fallback_steps,
                    "finalist": c.finalist,
                    "steps": c.steps,
                    "volume": c.volume,
                    "policy": c.policy,
                })
            })
            .collect();
        let smallest: Vec<_> = self
            .smallest
            .iter()
            .map(|s| json!({"cols": s.cols.to_string(), "rows": s.rows.to_string(), "slots": s.m}))
            .collect();
        json!({
            "smallest": smallest,
            "candidates": cands,
            "best": self.best,
            "steps": self.schedule.steps,
            "volume": self.schedule.volume,
        })
    }

    /// The fallback's schedule on the chosen board (for side-by-side viewing).
    pub fn fallback_on_best(&self) -> Option<&Schedule> {
        self.finals
            .iter()
            .find(|f| f.candidate == self.best && f.policy == "fallback")
            .map(|f| &f.schedule)
    }
}

fn even_up(x: usize, p: Pattern) -> usize {
    match p {
        Pattern::Paired => x + x % 2,
        Pattern::Single => x,
    }
}

fn spec(
    cols: Pattern,
    rows: Pattern,
    c: usize,
    r: usize,
    pl: Placement,
    d: &Diagram,
    o: &SearchOptions,
) -> FamilySpec {
    FamilySpec {
        cols,
        rows,
        c,
        r,
        n_in: d.inputs.len(),
        n_out: d.outputs.len(),
        placement: pl,
        n_t: o.n_t,
        n_s: o.n_s,
        factory: o.factory,
    }
}

fn within(w: usize, h: usize, o: &SearchOptions) -> bool {
    o.max_width.is_none_or(|m| w <= m) && o.max_height.is_none_or(|m| h <= m)
}

/// B4 for the family: input and output columns do not overlap.
fn io_ok(c: usize, r: usize, d: &Diagram) -> bool {
    r > 0 && c >= d.inputs.len().div_ceil(r) + d.outputs.len().div_ceil(r)
}

/// Build a family board and check B1--B4 and feasibility.
fn build(s: &FamilySpec, d: &Diagram, settings: Settings) -> Option<Board> {
    let b = family(s).ok()?;
    if !b.validate().is_empty() {
        return None;
    }
    let env = Env::new(b.clone(), d.clone(), settings).ok()?;
    env.fits().then_some(b)
}

fn smallest(
    cols: Pattern,
    rows: Pattern,
    d: &Diagram,
    o: &SearchOptions,
    settings: Settings,
) -> Option<usize> {
    let start = d.inputs.len() + d.outputs.len();
    let cap = start + d.n() + 16;
    for m in start.max(1)..=cap {
        let c = even_up((m as f64).sqrt().ceil() as usize, cols);
        let r = even_up(m.div_ceil(c), rows);
        if !io_ok(c, r, d) {
            continue;
        }
        let (w, h) = family_size(cols, rows, c, r);
        if !within(w, h, o) {
            continue;
        }
        if build(
            &spec(cols, rows, c, r, Placement::Spread, d, o),
            d,
            settings,
        )
        .is_some()
        {
            return Some(c * r);
        }
    }
    None
}

fn area(p: &Pending) -> u64 {
    (p.board.width * p.board.height) as u64
}

/// Compile the boards `idx` with the heuristic on `threads` threads. With a
/// volume `beat`, a run is abandoned (`None`) once its volume must exceed it.
fn screen(
    pending: &[Pending],
    idx: &[usize],
    beat: Option<u64>,
    d: &Diagram,
    settings: Settings,
    threads: usize,
) -> Result<Vec<(usize, Option<u32>)>, String> {
    let threads = threads.clamp(1, idx.len().max(1));
    let next = AtomicUsize::new(0);
    let mut out = Vec::new();
    std::thread::scope(|sc| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                sc.spawn(|| {
                    let mut got = Vec::new();
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&i) = idx.get(k) else { break };
                        let limit = beat.map_or(u32::MAX, |v| {
                            u32::try_from(v / area(&pending[i])).unwrap_or(u32::MAX)
                        });
                        let r = Env::new(pending[i].board.clone(), d.clone(), settings)
                            .and_then(|mut env| heuristic::run_limited(&mut env, limit))
                            .map(|h| h.map(|h| h.steps));
                        got.push((i, r));
                    }
                    got
                })
            })
            .collect();
        for h in handles {
            out.extend(h.join().expect("screening thread"));
        }
    });
    out.sort_by_key(|x| x.0);
    out.into_iter().map(|(i, r)| r.map(|r| (i, r))).collect()
}

/// Quick screening. Seeds: for each pattern pair and slack, the
/// squarest board with the spread placement. Then every shape of the best
/// seed's pattern pair and slack. Then, while it improves, every
/// board within two slots per side of the best (same pattern pair, any
/// placement), abandoning runs that cannot beat the best.
fn quick_screen(
    pending: &[Pending],
    d: &Diagram,
    settings: Settings,
    threads: usize,
    screened: &mut [Option<u32>],
) -> Result<(), String> {
    let mut tried = vec![false; pending.len()];
    let squareness = |p: &Pending| {
        let (w, h) = (p.board.width as f64, p.board.height as f64);
        (w / h).ln().abs()
    };
    let mut seeds: Vec<usize> = Vec::new();
    for (i, p) in pending.iter().enumerate() {
        if p.placement != Placement::Spread {
            continue;
        }
        let same = seeds.iter().position(|&j| {
            let q = &pending[j];
            (q.cols, q.rows, q.sigma) == (p.cols, p.rows, p.sigma)
        });
        match same {
            None => seeds.push(i),
            Some(k) if squareness(p) < squareness(&pending[seeds[k]]) => seeds[k] = i,
            _ => {}
        }
    }
    if seeds.is_empty() {
        seeds.push(0);
    }
    let key = |i: usize, s: u32| (area(&pending[i]) * s as u64, s, i);
    let mut best: Option<(u64, u32, usize)> = None;
    // Seeds in waves of one board per thread, smallest first, so later
    // waves are cut short by the best so far.
    seeds.sort_by_key(|&i| (area(&pending[i]), i));
    let mut waves: Vec<Vec<usize>> = seeds.chunks(threads.max(1)).map(|c| c.to_vec()).collect();
    waves.reverse();
    let mut batch = waves.pop().unwrap_or_default();
    let mut aspects_done = false;
    while !batch.is_empty() {
        for &i in &batch {
            tried[i] = true;
        }
        let beat = best.map(|b| b.0);
        for (i, r) in screen(pending, &batch, beat, d, settings, threads)? {
            screened[i] = r;
            if let Some(s) = r {
                if best.is_none_or(|b| key(i, s) < b) {
                    best = Some(key(i, s));
                }
            }
        }
        if let Some(w) = waves.pop() {
            batch = w;
            continue;
        }
        let Some((_, _, b)) = best else { break };
        let pb = &pending[b];
        if !aspects_done {
            // Every board shape of the best seed's pattern pair and slack.
            aspects_done = true;
            batch = (0..pending.len())
                .filter(|&j| {
                    let q = &pending[j];
                    !tried[j]
                        && q.placement == Placement::Spread
                        && (q.cols, q.rows, q.sigma) == (pb.cols, pb.rows, pb.sigma)
                })
                .collect();
            if !batch.is_empty() {
                continue;
            }
        }
        batch = (0..pending.len())
            .filter(|&j| {
                let q = &pending[j];
                !tried[j]
                    && (q.cols, q.rows) == (pb.cols, pb.rows)
                    && q.c.abs_diff(pb.c) <= 2
                    && q.r.abs_diff(pb.r) <= 2
            })
            .collect();
    }
    Ok(())
}

struct Pending {
    cols: Pattern,
    rows: Pattern,
    sigma: f64,
    c: usize,
    r: usize,
    placement: Placement,
    board: Board,
}

/// Run the whole search on a diagram (given as its JSON text).
pub fn search(diagram_json: &str, o: &SearchOptions) -> Result<SearchResult, String> {
    let d = Diagram::from_json(diagram_json)?;
    let settings = Settings::with_fix(o.fix);

    // 1. Smallest size per pattern pair.
    let mut sizes = Vec::new();
    for cols in PATTERNS {
        for rows in PATTERNS {
            sizes.push(SmallestSize {
                cols,
                rows,
                m: smallest(cols, rows, &d, o, settings),
            });
        }
    }
    if sizes.iter().all(|s| s.m.is_none()) {
        return Err("the diagram does not fit any board of the family within the limits".into());
    }

    // 2. Candidates.
    let mut pending: Vec<Pending> = Vec::new();
    let mut seen = HashSet::new();
    for sz in &sizes {
        let Some(m) = sz.m else { continue };
        for sigma in SLACK {
            let lo = sigma * m as f64;
            let cmax = (2.0 * lo).ceil() as usize + 2;
            for c in 1..=cmax {
                for r in 1..=cmax {
                    let (cs, rs) = (even_up(c, sz.cols), even_up(r, sz.rows));
                    if (cs, rs) != (c, r) {
                        continue;
                    }
                    let a = (c * r) as f64;
                    if a < lo || a >= lo + c.max(r) as f64 || !io_ok(c, r, &d) {
                        continue;
                    }
                    let (w, h) = family_size(sz.cols, sz.rows, c, r);
                    if w > 4 * h || h > 4 * w || !within(w, h, o) {
                        continue;
                    }
                    for pl in PLACEMENTS {
                        if !seen.insert((sz.cols, sz.rows, c, r, pl)) {
                            continue;
                        }
                        let s = spec(sz.cols, sz.rows, c, r, pl, &d, o);
                        if let Some(board) = build(&s, &d, settings) {
                            pending.push(Pending {
                                cols: sz.cols,
                                rows: sz.rows,
                                sigma,
                                c,
                                r,
                                placement: pl,
                                board,
                            });
                        }
                    }
                }
            }
        }
    }
    if pending.is_empty() {
        return Err("no candidate board passed the checks".into());
    }

    // 3. Screening with the heuristic, in parallel: every candidate, or (quick)
    // seeds and then neighbours of the best, abandoning runs that cannot win.
    let threads = if o.threads == 0 {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        o.threads
    };
    let mut screened: Vec<Option<u32>> = vec![None; pending.len()];
    if !o.full && pending.len() > o.quick_all {
        quick_screen(&pending, &d, settings, threads, &mut screened)?;
    } else {
        let all: Vec<usize> = (0..pending.len()).collect();
        for (i, r) in screen(&pending, &all, None, &d, settings, threads)? {
            screened[i] = r;
        }
    }
    let mut candidates = Vec::new();
    for (p, r) in pending.into_iter().zip(screened) {
        let Some(steps) = r else { continue };
        let v = (p.board.width * p.board.height) as u64 * steps as u64;
        candidates.push(Candidate {
            cols: p.cols,
            rows: p.rows,
            sigma: p.sigma,
            c: p.c,
            r: p.r,
            placement: p.placement,
            board: p.board,
            heuristic_steps: steps,
            heuristic_volume: v,
            fallback_steps: None,
            finalist: false,
            steps,
            volume: v,
            policy: "heuristic".into(),
        });
    }

    // 4. Final: the smallest heuristic volumes, with every policy, audited.
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by_key(|&i| {
        (
            candidates[i].heuristic_volume,
            candidates[i].heuristic_steps,
            i,
        )
    });
    let mut best: Option<(u64, u32, usize, usize)> = None; // volume, steps, candidate, final
    let mut finals: Vec<Final> = Vec::new();
    for &i in order.iter().take(o.finalists.max(1)) {
        let c = &mut candidates[i];
        c.finalist = true;
        let mut on_board: Option<(u64, u32, usize)> = None;
        for (k, policy) in ["heuristic", "fallback"].into_iter().enumerate() {
            let mut env = Env::new(c.board.clone(), d.clone(), settings)?;
            if policy == "heuristic" {
                heuristic::run(&mut env)?;
            } else {
                let cap = 4 * safety::fallback_bound(&d, &c.board) + 10;
                safety::fallback_finish(&mut env, cap)?;
                c.fallback_steps = Some(env.steps_done());
            }
            let s = Schedule::from_env(&env, diagram_json)?;
            if !(s.complete && audit(&c.board, &d, &s).is_empty()) {
                continue;
            }
            // Best on this board: smaller volume, then fewer steps, then policy order.
            if on_board.is_none_or(|b| (s.volume, s.steps, k) < b) {
                on_board = Some((s.volume, s.steps, k));
                c.steps = s.steps;
                c.volume = s.volume;
                c.policy = policy.into();
            }
            let key = (s.volume, s.steps, i);
            if best.is_none_or(|b| key < (b.0, b.1, b.2)) {
                best = Some((s.volume, s.steps, i, finals.len()));
            }
            finals.push(Final {
                candidate: i,
                policy: policy.into(),
                schedule: s,
            });
        }
    }
    let (_, _, bi, fi) = best.ok_or("no finalist produced a clean schedule (a bug)")?;
    let schedule = finals[fi].schedule.clone();
    Ok(SearchResult {
        smallest: sizes,
        candidates,
        best: bi,
        schedule,
        finals,
    })
}
