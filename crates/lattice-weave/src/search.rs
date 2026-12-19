//! The board search: which board of the family to pack a diagram on.
//!
//! 1. **Smallest size.** For each of the four column/row pattern pairs, the
//!    smallest slot count `M` whose near-square board passes B1--B4.
//! 2. **Candidates.** For each pattern pair and slack factor
//!    `sigma in {1, 1.25, 1.5, 2}`, every `(C, R)` with
//!    `sigma M <= C R < sigma M + max(C, R)`, aspect ratio of the board between
//!    1:4 and 4:1 and within the size limit, with each of the three port
//!    placements; boards failing B1--B4 are dropped.
//! 3. **Screening.** Each candidate screened is packed once, with the greedy
//!    order, in parallel. The full search screens every candidate. The quick
//!    search (the default) screens every candidate only when there are at
//!    most [`QUICK_ALL`]; otherwise it screens seed boards (the squarest
//!    board for each pattern pair and slack), then every shape of the best
//!    seed's pattern pair and slack, then walks to better neighbouring boards
//!    (two slots either way, any placement) until none improves. A packing
//!    that can no longer beat the best volume so far is cut short.
//! 4. **Final.** The candidates with the smallest screening volume (three by
//!    default) are packed with every order of the portfolio. The smallest
//!    volume wins, ties broken by fewer steps, then by the candidate order
//!    (pattern pair, sigma, size, placement), so the result is deterministic.

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::board::Board;
use crate::diagram::Diagram;
use crate::generate::{
    family, family_size, Factory, FamilySpec, Pattern, Placement, PATTERNS, PLACEMENTS,
};
use crate::place::{self, Order, PlaceOptions, Placed};

pub const SLACK: [f64; 4] = [1.0, 1.25, 1.5, 2.0];

/// By default the quick search screens every candidate when there are at
/// most this many.
pub const QUICK_ALL: usize = 300;

#[derive(Clone, Debug)]
pub struct SearchOptions {
    pub n_t: usize,
    pub n_s: usize,
    pub factory: Factory,
    /// Fixes done off the board (for comparison only).
    pub external_fixes: bool,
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
    /// Recolour spiders and give Hadamard pipes boxes (see [`PlaceOptions`]).
    pub recolour: bool,
    pub boxes: bool,
}

impl Default for SearchOptions {
    fn default() -> Self {
        SearchOptions {
            n_t: 2,
            n_s: 1,
            factory: Factory::FREE_MAGIC,
            external_fixes: false,
            max_width: None,
            max_height: None,
            finalists: 3,
            threads: 0,
            recolour: true,
            boxes: true,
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
    /// The screening packing (greedy order).
    pub screen_steps: u32,
    pub screen_volume: u64,
    pub finalist: bool,
    /// The best packing on this board: its steps, volume and order.
    pub steps: u32,
    pub volume: u64,
    pub order: String,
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
    /// Every screened candidate that packed, in candidate order.
    pub candidates: Vec<Candidate>,
    /// Index of the chosen candidate.
    pub best: usize,
    /// The chosen packing.
    pub placed: Placed,
    /// Each order's outcome on the chosen board.
    pub log: place::OrderLog,
}

impl SearchResult {
    pub fn board(&self) -> &Board {
        &self.candidates[self.best].board
    }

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
                    "screen_steps": c.screen_steps,
                    "screen_volume": c.screen_volume,
                    "finalist": c.finalist,
                    "steps": c.steps,
                    "volume": c.volume,
                    "order": c.order,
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
            "steps": self.placed.steps,
            "volume": self.placed.volume,
            "order": self.placed.order,
        })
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

/// Build a family board and check B1--B4.
fn build(s: &FamilySpec) -> Option<Board> {
    let b = family(s).ok()?;
    b.validate().is_empty().then_some(b)
}

fn smallest(cols: Pattern, rows: Pattern, d: &Diagram, o: &SearchOptions) -> Option<usize> {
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
        if build(&spec(cols, rows, c, r, Placement::Spread, d, o)).is_some() {
            return Some(c * r);
        }
    }
    None
}

fn area(p: &Pending) -> u64 {
    (p.board.width * p.board.height) as u64
}

/// Pack the boards `idx` once (greedy order) on `threads` threads. With a
/// volume `beat`, a packing is cut short (`None`) once its volume must
/// exceed it.
fn screen(
    pending: &[Pending],
    idx: &[usize],
    beat: Option<u64>,
    d: &Diagram,
    o: &SearchOptions,
    threads: usize,
) -> Vec<(usize, Option<u32>)> {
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
                        let limit =
                            beat.map_or(0, |v| u32::try_from(v / area(&pending[i])).unwrap_or(0));
                        let po = PlaceOptions {
                            order: Order::Greedy,
                            external_fixes: o.external_fixes,
                            max_steps: limit,
                            recolour: o.recolour,
                            boxes: o.boxes,
                            ..PlaceOptions::default()
                        };
                        let r = place::place(d, &pending[i].board, &po)
                            .ok()
                            .map(|p| p.steps);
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
    out
}

/// Quick screening. Seeds: for each pattern pair and slack, the
/// squarest board with the spread placement. Then every shape of the best
/// seed's pattern pair and slack. Then, while it improves, every
/// board within two slots per side of the best (same pattern pair, any
/// placement), cutting short packings that cannot beat the best.
fn quick_screen(
    pending: &[Pending],
    d: &Diagram,
    o: &SearchOptions,
    threads: usize,
    screened: &mut [Option<u32>],
) {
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
        for (i, r) in screen(pending, &batch, beat, d, o, threads) {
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

/// Run the whole search on a diagram.
pub fn search(d: &Diagram, o: &SearchOptions) -> Result<SearchResult, String> {
    // 1. Smallest size per pattern pair.
    let mut sizes = Vec::new();
    for cols in PATTERNS {
        for rows in PATTERNS {
            sizes.push(SmallestSize {
                cols,
                rows,
                m: smallest(cols, rows, d, o),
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
                    if a < lo || a >= lo + c.max(r) as f64 || !io_ok(c, r, d) {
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
                        if let Some(board) = build(&spec(sz.cols, sz.rows, c, r, pl, d, o)) {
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

    // 3. Screening: one packing per board, in parallel.
    let threads = if o.threads == 0 {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        o.threads
    };
    let mut screened: Vec<Option<u32>> = vec![None; pending.len()];
    if !o.full && pending.len() > o.quick_all {
        quick_screen(&pending, d, o, threads, &mut screened);
    } else {
        let all: Vec<usize> = (0..pending.len()).collect();
        for (i, r) in screen(&pending, &all, None, d, o, threads) {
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
            screen_steps: steps,
            screen_volume: v,
            finalist: false,
            steps,
            volume: v,
            order: Order::Greedy.label(),
        });
    }
    if candidates.is_empty() {
        return Err("no candidate board could be packed".into());
    }

    // 4. Final: every order on the best screened boards.
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by_key(|&i| (candidates[i].screen_volume, candidates[i].screen_steps, i));
    let po = PlaceOptions {
        external_fixes: o.external_fixes,
        recolour: o.recolour,
        boxes: o.boxes,
        ..PlaceOptions::default()
    };
    let mut best: Option<(u64, u32, usize, Placed, place::OrderLog)> = None;
    for &i in order.iter().take(o.finalists.max(1)) {
        let c = &mut candidates[i];
        c.finalist = true;
        let (p, log) = place::place_best(d, &c.board, &po);
        let Some(p) = p else { continue };
        c.steps = p.steps;
        c.volume = p.volume;
        c.order.clone_from(&p.order);
        if best
            .as_ref()
            .is_none_or(|b| (p.volume, p.steps, i) < (b.0, b.1, b.2))
        {
            best = Some((p.volume, p.steps, i, p, log));
        }
    }
    let (_, _, bi, placed, log) = best.ok_or("no finalist board could be packed")?;
    Ok(SearchResult {
        smallest: sizes,
        candidates,
        best: bi,
        placed,
        log,
    })
}
