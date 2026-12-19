//! The board search: which board of the family to pack a diagram on. The
//! number of T factories is given (`t_factories`); their ports sit on the
//! board's edge.
//!
//! A board is the family board for a key `(columns, rows, C, R, T)`: slot
//! patterns, slot columns and rows, and T factories. Each board tried is
//! packed once with the greedy order (in parallel), and a packing that can
//! no longer beat the best volume so far is cut short.
//!
//! 1. **Seeds.** For each column/row pattern pair, the near-square board
//!    with the fewest slots that holds the inputs and outputs.
//! 2. **Walk.** Every neighbour of the best board so far (one slot line
//!    more or fewer each way) is packed, as long as one of them improves.
//! 3. **Final.** The boards with the smallest greedy volume (three by
//!    default) are packed with every order of the portfolio. The smallest
//!    volume wins; ties go to fewer steps, then the earlier board tried.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use crate::board::Board;
use crate::board::FACTORY_PERIOD;
use crate::diagram::Diagram;
use crate::generate::{family, FamilySpec, Pattern, PATTERNS};
use crate::place::{self, Order, PlaceOptions, Placed};

#[derive(Clone, Debug)]
pub struct SearchOptions {
    /// T factories on the board (none if the diagram needs no T), and the
    /// steps each takes per T state.
    pub t_factories: usize,
    pub period: u32,
    /// Fixes done off the board (for comparison only).
    pub external_fixes: bool,
    /// Size limit on the board (tiles), if any.
    pub max_width: Option<usize>,
    pub max_height: Option<usize>,
    /// Boards packed with every order at the end.
    pub finalists: usize,
    /// Worker threads (0: one per core).
    pub threads: usize,
    /// Boards to start the walk from, in place of the built-in seeds (for
    /// a board picker that proposes them, such as a learned model). Their
    /// `n_t` is ignored: the search sets it. Seeds that make no valid
    /// board within the limits are skipped; if none is left, the built-in
    /// seeds are used.
    pub seeds: Vec<Key>,
    /// The router's height weight for every pack (see
    /// [`PlaceOptions::height_weight`]; `None`: breadth-first).
    pub height_weight: Option<f64>,
    /// Learned router costs for every pack (see
    /// [`PlaceOptions::route_costs`]).
    pub route_costs: Option<Vec<f64>>,
}

impl Default for SearchOptions {
    fn default() -> Self {
        SearchOptions {
            t_factories: 2,
            period: FACTORY_PERIOD,
            external_fixes: false,
            max_width: None,
            max_height: None,
            finalists: 3,
            threads: 0,
            seeds: Vec::new(),
            height_weight: None,
            route_costs: None,
        }
    }
}

/// A board of the family, by its parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key {
    pub cols: Pattern,
    pub rows: Pattern,
    pub c: usize,
    pub r: usize,
    pub n_t: usize,
}

#[derive(Clone, Debug)]
pub struct Candidate {
    pub key: Key,
    pub board: Board,
    /// The greedy packing's steps and volume.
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
        let k = self.key;
        format!(
            "{}/{} {}x{} slots, {} T factor{} ({}x{} tiles)",
            k.cols,
            k.rows,
            k.c,
            k.r,
            k.n_t,
            if k.n_t == 1 { "y" } else { "ies" },
            self.board.width,
            self.board.height
        )
    }
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    /// Every board that packed, in the order tried.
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

    /// A JSON summary: every board that packed and the choice.
    pub fn summary(&self) -> serde_json::Value {
        use serde_json::json;
        let cands: Vec<_> = self
            .candidates
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let k = c.key;
                json!({
                    "index": i, "cols": k.cols.to_string(), "rows": k.rows.to_string(),
                    "c": k.c, "r": k.r, "t_factories": k.n_t,
                    "width": c.board.width, "height": c.board.height,
                    "screen_steps": c.screen_steps, "screen_volume": c.screen_volume,
                    "finalist": c.finalist, "steps": c.steps, "volume": c.volume, "order": c.order,
                })
            })
            .collect();
        json!({
            "candidates": cands,
            "best": self.best,
            "label": self.candidates[self.best].label(),
            "steps": self.placed.steps,
            "volume": self.placed.volume,
            "order": self.placed.order,
        })
    }
}

fn step(p: Pattern) -> usize {
    match p {
        Pattern::Paired => 2,
        Pattern::Single => 1,
    }
}

struct Ctx<'a> {
    d: &'a Diagram,
    o: &'a SearchOptions,
    n_t: usize,
}

impl Ctx<'_> {
    fn spec(&self, k: Key) -> FamilySpec {
        FamilySpec {
            cols: k.cols,
            rows: k.rows,
            c: k.c,
            r: k.r,
            n_in: self.d.inputs.len(),
            n_out: self.d.outputs.len(),
            n_t: k.n_t,
            period: self.o.period,
        }
    }

    /// The board for a key, if it is in range, valid and within the limits.
    fn board(&self, k: Key) -> Option<Board> {
        let ok = k.c >= step(k.cols) && k.r >= step(k.rows);
        if !ok {
            return None;
        }
        let b = family(&self.spec(k)).ok()?;
        let fits = self.o.max_width.is_none_or(|m| b.width <= m)
            && self.o.max_height.is_none_or(|m| b.height <= m);
        (fits && b.validate().is_empty()).then_some(b)
    }

    /// The near-square board with at least `slots` slots (the fewest that
    /// fit) for a pattern pair.
    fn seed(&self, cols: Pattern, rows: Pattern, slots: usize) -> Option<(Key, Board)> {
        let io = self.d.inputs.len() + self.d.outputs.len();
        let even = |x: usize, p: Pattern| x.div_ceil(step(p)) * step(p);
        for m in slots.max(io).max(1)..=slots.max(io) + self.d.n() + 16 {
            let c = even((m as f64).sqrt().ceil() as usize, cols);
            let r = even(m.div_ceil(c), rows);
            let k = Key {
                cols,
                rows,
                c,
                r,
                n_t: self.n_t,
            };
            if let Some(b) = self.board(k) {
                return Some((k, b));
            }
        }
        None
    }

    fn neighbours(&self, k: Key) -> Vec<Key> {
        let (sc, sr) = (step(k.cols) as i64, step(k.rows) as i64);
        let mut out = Vec::new();
        let add = |x: usize, d: i64| (x as i64 + d).max(0) as usize;
        for dc in [-sc, 0, sc] {
            for dr in [-sr, 0, sr] {
                if (dc, dr) != (0, 0) {
                    out.push(Key {
                        c: add(k.c, dc),
                        r: add(k.r, dr),
                        ..k
                    });
                }
            }
        }
        out
    }
}

/// Pack each board once (greedy order) on `threads` threads, the biggest
/// boards first. A pack stops (`None`) once its volume must exceed `beat`,
/// which every finished pack lowers.
fn screen(
    boards: &[(Key, Board)],
    beat: &Arc<AtomicU64>,
    d: &Diagram,
    o: &SearchOptions,
    threads: usize,
) -> Vec<Option<u32>> {
    let threads = threads.clamp(1, boards.len().max(1));
    let mut todo: Vec<usize> = (0..boards.len()).collect();
    todo.sort_by_key(|&i| (std::cmp::Reverse(boards[i].1.width * boards[i].1.height), i));
    let next = AtomicUsize::new(0);
    let mut out = vec![None; boards.len()];
    std::thread::scope(|sc| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                sc.spawn(|| {
                    let mut got = Vec::new();
                    while let Some(&i) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let b = &boards[i].1;
                        let po = PlaceOptions {
                            order: Order::Greedy,
                            external_fixes: o.external_fixes,
                            max_steps: 0,
                            beat: Some(beat.clone()),
                            height_weight: o.height_weight,
                            route_costs: o.route_costs.clone(),
                        };
                        let r = place::place(d, b, &po).ok();
                        if let Some(p) = &r {
                            beat.fetch_min(p.volume, Ordering::Relaxed);
                        }
                        got.push((i, r.map(|p| p.steps)));
                    }
                    got
                })
            })
            .collect();
        for h in handles {
            for (i, r) in h.join().expect("screening thread") {
                out[i] = r;
            }
        }
    });
    out
}

/// Run the whole search on a diagram.
pub fn search(d: &Diagram, o: &SearchOptions) -> Result<SearchResult, String> {
    let needs_t = (0..d.n() as u32).any(|v| d.needs_t(v));
    if needs_t && o.t_factories == 0 {
        return Err("the diagram needs T states but there are no T factories".into());
    }
    let cx = Ctx {
        d,
        o,
        n_t: if needs_t { o.t_factories } else { 0 },
    };
    let threads = if o.threads == 0 {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        o.threads
    };

    let beat = Arc::new(AtomicU64::new(u64::MAX));
    let mut tried: HashSet<Key> = HashSet::new();
    let mut candidates: Vec<Candidate> = Vec::new();
    let mut best: Option<(u64, u32, usize)> = None;
    let mut batch: Vec<(Key, Board)> = PATTERNS
        .iter()
        .flat_map(|&c| PATTERNS.iter().map(move |&r| (c, r)))
        .flat_map(|(c, r)| {
            // The smallest board, and one with twice the slots: a roomy
            // board packs fast and gives a volume to beat at once, which
            // stops the slow packs of cramped boards early.
            let io = d.inputs.len() + d.outputs.len();
            [cx.seed(c, r, 0), cx.seed(c, r, 2 * io)]
        })
        .flatten()
        .collect();
    let given: Vec<(Key, Board)> = o
        .seeds
        .iter()
        .map(|&k| Key { n_t: cx.n_t, ..k })
        .filter_map(|k| cx.board(k).map(|b| (k, b)))
        .collect();
    if !given.is_empty() {
        batch = given;
    }
    batch.sort_by_key(|x| x.0);
    batch.dedup_by_key(|x| x.0);
    if batch.is_empty() {
        return Err("the diagram fits no board of the family within the limits".into());
    }
    while !batch.is_empty() {
        tried.extend(batch.iter().map(|x| x.0));
        let res = screen(&batch, &beat, d, o, threads);
        let before = best;
        for ((key, board), r) in batch.into_iter().zip(res) {
            let Some(steps) = r else { continue };
            let v = (board.width * board.height) as u64 * steps as u64;
            let i = candidates.len();
            if best.is_none_or(|b| (v, steps) < (b.0, b.1)) {
                best = Some((v, steps, i));
            }
            candidates.push(Candidate {
                key,
                board,
                screen_steps: steps,
                screen_volume: v,
                finalist: false,
                steps,
                volume: v,
                order: Order::Greedy.label(),
            });
        }
        let Some((_, _, bi)) = best else { break };
        if before.is_some() && before == best {
            break;
        }
        let mut next: HashMap<Key, Board> = HashMap::new();
        for k in cx.neighbours(candidates[bi].key) {
            if tried.insert(k) {
                if let Some(b) = cx.board(k) {
                    next.insert(k, b);
                }
            }
        }
        batch = next.into_iter().collect();
        batch.sort_by_key(|x| x.0);
    }
    if candidates.is_empty() {
        return Err("no board could be packed".into());
    }

    // Final: every order on the best boards, all packs in parallel. A pack
    // stops once it must exceed the best volume found so far, which cannot
    // change the winner (a pack that ties or wins is never stopped).
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by_key(|&i| (candidates[i].screen_volume, candidates[i].screen_steps, i));
    order.truncate(o.finalists.max(1));
    let orders = place::portfolio();
    let jobs: Vec<(usize, usize)> = order
        .iter()
        .flat_map(|&i| (0..orders.len()).map(move |j| (i, j)))
        .collect();
    let next = AtomicUsize::new(0);
    let mut done: Vec<(usize, usize, Result<Placed, String>)> = Vec::new();
    std::thread::scope(|sc| {
        let handles: Vec<_> = (0..threads.clamp(1, jobs.len()))
            .map(|_| {
                sc.spawn(|| {
                    let mut got = Vec::new();
                    while let Some(&(i, j)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let b = &candidates[i].board;
                        let po = PlaceOptions {
                            order: orders[j].clone(),
                            external_fixes: o.external_fixes,
                            max_steps: 0,
                            beat: Some(beat.clone()),
                            height_weight: o.height_weight,
                            route_costs: o.route_costs.clone(),
                        };
                        let r = place::place(d, b, &po);
                        if let Ok(p) = &r {
                            beat.fetch_min(p.volume, Ordering::Relaxed);
                        }
                        got.push((i, j, r));
                    }
                    got
                })
            })
            .collect();
        for h in handles {
            done.extend(h.join().expect("finalist thread"));
        }
    });
    done.sort_by_key(|x| (x.0, x.1));
    let mut won: Option<(u64, u32, usize, usize, usize)> = None;
    for &i in &order {
        candidates[i].finalist = true;
    }
    for (i, j, r) in &done {
        let Ok(p) = r else { continue };
        let key = (p.volume, p.steps, *i, p.cells_used, *j);
        if won.is_none_or(|w| key < (w.0, w.1, w.2, w.3, w.4)) {
            won = Some(key);
        }
    }
    // Each finalist's best order.
    for &i in &order {
        let mine = done
            .iter()
            .filter_map(|(k, _, r)| (*k == i).then_some(r.as_ref().ok()).flatten());
        if let Some(p) = mine.min_by_key(|p| (p.volume, p.cells_used)) {
            let c = &mut candidates[i];
            c.steps = p.steps;
            c.volume = p.volume;
            c.order.clone_from(&p.order);
        }
    }
    if won.is_none() {
        for (i, j, r) in &done {
            eprintln!(
                "DBG {i} {j} {:?} screen={}\n{}",
                r.as_ref().err(),
                candidates[*i].screen_volume,
                candidates[*i].board.render()
            );
        }
    }
    let (_, _, wi, _, wj) = won.ok_or("no finalist board could be packed")?;
    let mut placed = None;
    let mut log = Vec::new();
    for (i, j, r) in done {
        if i != wi {
            continue;
        }
        log.push((
            orders[j].label(),
            r.as_ref().map(|p| p.volume).map_err(|e| e.clone()),
        ));
        if j == wj {
            placed = r.ok();
        }
    }
    let (best, placed) = (wi, placed.expect("the winning pack"));
    Ok(SearchResult {
        candidates,
        best,
        placed,
        log,
    })
}
