//! Board generators (spec, Sections "Board" and "Board families").
//!
//! * [`family`]: the parametrised family used by the board search: single or
//!   paired column and row patterns, inputs on the left, outputs on the right,
//!   and three port placements.
//! * [`column_layout`]: the simple three-row layout.
//! * [`mixed`] and [`random_board`]: denser layouts with dead tiles and varied
//!   factories, for training data.

use std::collections::HashSet;
use std::fmt;
use std::str::FromStr;

use crate::board::{Board, Pos, SSource, TPort, Tile};
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pattern {
    /// Columns: slot, lane, slot, lane, ..., lane. Rows: slot, lane, ..., slot.
    Single,
    /// lane, slot, slot, lane, slot, slot, ..., lane.
    Paired,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Placement {
    /// Evenly around the whole edge, T ports and S sources alternating.
    Spread,
    /// T ports on the top and bottom edges, S sources on the left and right.
    TopBottom,
    /// T ports on the left half of the edge, S sources on the right half.
    NearInputs,
}

pub const PATTERNS: [Pattern; 2] = [Pattern::Single, Pattern::Paired];
pub const PLACEMENTS: [Placement; 3] = [
    Placement::Spread,
    Placement::TopBottom,
    Placement::NearInputs,
];

impl FromStr for Pattern {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "single" => Ok(Pattern::Single),
            "paired" => Ok(Pattern::Paired),
            _ => Err(format!("unknown pattern {s:?}: expected single or paired")),
        }
    }
}

impl FromStr for Placement {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "spread" => Ok(Placement::Spread),
            "top-bottom" => Ok(Placement::TopBottom),
            "near-inputs" => Ok(Placement::NearInputs),
            _ => Err(format!(
                "unknown placement {s:?}: expected spread, top-bottom or near-inputs"
            )),
        }
    }
}

impl fmt::Display for Pattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Pattern::Single => "single",
            Pattern::Paired => "paired",
        })
    }
}

impl fmt::Display for Placement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Placement::Spread => "spread",
            Placement::TopBottom => "top-bottom",
            Placement::NearInputs => "near-inputs",
        })
    }
}

/// Factory parameters shared by every T port of a generated board.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Factory {
    pub rate: u32,
    pub storage: u32,
    pub initial_stock: u32,
}

impl Factory {
    pub const FREE_MAGIC: Factory = Factory {
        rate: 1,
        storage: 1,
        initial_stock: 1,
    };
}

impl Default for Factory {
    fn default() -> Self {
        Factory::FREE_MAGIC
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilySpec {
    pub cols: Pattern,
    pub rows: Pattern,
    /// Slot columns.
    pub c: usize,
    /// Slot rows.
    pub r: usize,
    pub n_in: usize,
    pub n_out: usize,
    pub placement: Placement,
    pub n_t: usize,
    pub n_s: usize,
    pub factory: Factory,
}

/// Tile-index positions of the slot lines and the total length, for a
/// pattern with `n` slot lines along one axis.
pub fn axis(p: Pattern, n: usize) -> (Vec<usize>, usize) {
    match p {
        // slot, lane, slot, lane, ...
        Pattern::Single => ((0..n).map(|i| 2 * i).collect(), 2 * n),
        // lane, slot, slot, lane, ...
        Pattern::Paired => (
            (0..n).map(|i| 3 * (i / 2) + 1 + i % 2).collect(),
            3 * n / 2 + 1,
        ),
    }
}

/// Width and height of a family board without building it.
pub fn family_size(cols: Pattern, rows: Pattern, c: usize, r: usize) -> (usize, usize) {
    let w = axis(cols, c).1;
    let h = match rows {
        // Rows end with a slot row, not a lane row.
        Pattern::Single => 2 * r - 1,
        Pattern::Paired => axis(rows, r).1,
    };
    (w, h)
}

/// Build a board of the parametrised family. Errors explain which parameter
/// makes the board impossible.
pub fn family(spec: &FamilySpec) -> Result<Board, String> {
    let FamilySpec {
        cols,
        rows,
        c,
        r,
        n_in,
        n_out,
        ..
    } = *spec;
    if c == 0 || r == 0 {
        return Err("need at least one slot column and one slot row".into());
    }
    if cols == Pattern::Paired && c % 2 == 1 {
        return Err(format!(
            "paired columns need an even number of slot columns, got {c}"
        ));
    }
    if rows == Pattern::Paired && r % 2 == 1 {
        return Err(format!(
            "paired rows need an even number of slot rows, got {r}"
        ));
    }
    if rows == Pattern::Single && r < 2 {
        return Err(
            "single rows need at least two slot rows, so slots have a lane above or below".into(),
        );
    }
    let in_cols = n_in.div_ceil(r);
    let out_cols = n_out.div_ceil(r);
    if in_cols + out_cols > c {
        return Err(format!(
            "inputs need {in_cols} and outputs {out_cols} slot columns, but there are only {c} (B4)"
        ));
    }

    let (xs, w) = axis(cols, c);
    let (ys, _) = axis(rows, r);
    let (_, h) = family_size(cols, rows, c, r);
    let mut b = Board::filled(w, h, Tile::Lane);
    for &y in &ys {
        for &x in &xs {
            b.set(Pos(x as u32, y as u32), Tile::Slot);
        }
    }
    b.inputs = (0..n_in)
        .map(|q| Pos(xs[q / r] as u32, ys[q % r] as u32))
        .collect();
    b.outputs = (0..n_out)
        .map(|q| Pos(xs[c - 1 - q / r] as u32, ys[q % r] as u32))
        .collect();
    place_ports(&mut b, spec.placement, spec.n_t, spec.n_s, spec.factory)?;
    b.name = Some(format!(
        "family-{}-{}-c{}-r{}-{}-t{}-s{}",
        cols, rows, c, r, spec.placement, spec.n_t, spec.n_s
    ));
    Ok(b)
}

/// Edge tiles in clockwise order from the top-left corner, each once.
pub fn perimeter(w: usize, h: usize) -> Vec<Pos> {
    let mut v = Vec::new();
    let mut seen = HashSet::new();
    let mut push = |x: usize, y: usize| {
        if seen.insert((x, y)) {
            v.push(Pos(x as u32, y as u32));
        }
    };
    for x in 0..w {
        push(x, 0);
    }
    for y in 1..h {
        push(w - 1, y);
    }
    for x in (0..w.saturating_sub(1)).rev() {
        push(x, h - 1);
    }
    for y in (1..h.saturating_sub(1)).rev() {
        push(0, y);
    }
    v
}

/// Choose `k` lane tiles evenly spaced along `seg` (an ordered list of edge
/// tiles), each the free lane tile nearest its target. `cyclic` measures
/// distance around a closed loop.
fn spaced(
    b: &Board,
    seg: &[Pos],
    k: usize,
    cyclic: bool,
    taken: &mut HashSet<Pos>,
) -> Result<Vec<Pos>, String> {
    let n = seg.len();
    let mut out = Vec::with_capacity(k);
    for i in 0..k {
        let target = (i as f64 + 0.5) * n as f64 / k as f64;
        let best = seg
            .iter()
            .enumerate()
            .filter(|(_, p)| b.tile(**p) == Tile::Lane && !taken.contains(*p))
            .min_by(|(a, _), (c, _)| {
                let d = |j: usize| {
                    let d = (j as f64 + 0.5 - target).abs();
                    if cyclic {
                        d.min(n as f64 - d)
                    } else {
                        d
                    }
                };
                d(*a).partial_cmp(&d(*c)).unwrap().then(a.cmp(c))
            })
            .map(|(_, p)| *p)
            .ok_or_else(|| {
                format!("not enough free lane tiles on the chosen edge for {k} ports")
            })?;
        taken.insert(best);
        out.push(best);
    }
    Ok(out)
}

/// Place `n_t` T ports and `n_s` S sources on edge lane tiles.
pub fn place_ports(
    b: &mut Board,
    placement: Placement,
    n_t: usize,
    n_s: usize,
    f: Factory,
) -> Result<(), String> {
    let per = perimeter(b.width, b.height);
    let mut taken = HashSet::new();
    let (w, h) = (b.width, b.height);
    let (t_pos, s_pos): (Vec<Pos>, Vec<Pos>) = match placement {
        Placement::Spread => {
            let all = spaced(b, &per, n_t + n_s, true, &mut taken)?;
            // Alternate T, S, T, S while both remain, then the rest.
            let (mut t, mut s) = (Vec::new(), Vec::new());
            for p in all {
                let want_t = t.len() < n_t && (s.len() >= n_s || t.len() <= s.len());
                if want_t {
                    t.push(p)
                } else {
                    s.push(p)
                }
            }
            (t, s)
        }
        Placement::TopBottom => {
            let top: Vec<Pos> = per.iter().copied().filter(|p| p.y() == 0).collect();
            let bottom: Vec<Pos> = per
                .iter()
                .copied()
                .filter(|p| p.y() + 1 == h)
                .rev()
                .collect();
            // Left and right edges top to bottom, corners included (T ports take theirs first).
            let left: Vec<Pos> = (0..h).map(|y| Pos(0, y as u32)).collect();
            let right: Vec<Pos> = (0..h).map(|y| Pos(w as u32 - 1, y as u32)).collect();
            let mut t = spaced(b, &top, n_t.div_ceil(2), false, &mut taken)?;
            t.extend(spaced(b, &bottom, n_t / 2, false, &mut taken)?);
            let mut s = spaced(b, &left, n_s.div_ceil(2), false, &mut taken)?;
            s.extend(spaced(b, &right, n_s / 2, false, &mut taken)?);
            (t, s)
        }
        Placement::NearInputs => {
            // Contiguous halves of the loop: rotate so the left half starts at the bottom-left.
            let left_half = |p: &Pos| 2 * p.x() < w;
            let start = per.iter().position(|p| !left_half(p)).unwrap_or(0);
            let rot: Vec<Pos> = per[start..].iter().chain(&per[..start]).copied().collect();
            let right: Vec<Pos> = rot.iter().copied().filter(|p| !left_half(p)).collect();
            let left: Vec<Pos> = rot.iter().copied().filter(left_half).collect();
            let t = spaced(b, &left, n_t, false, &mut taken)?;
            let s = spaced(b, &right, n_s, false, &mut taken)?;
            (t, s)
        }
    };
    b.t_ports = t_pos
        .into_iter()
        .map(|pos| TPort {
            pos,
            rate: f.rate,
            storage: f.storage,
            initial_stock: f.initial_stock,
        })
        .collect();
    b.s_sources = s_pos.into_iter().map(|pos| SSource { pos }).collect();
    Ok(())
}

/// The simple column layout: slots in the top and bottom rows at even
/// columns, lanes everywhere else; one T port at the left end of the middle
/// row and one S source at the right end. `columns` slot columns, so
/// `2 * columns` slots. Inputs fill slots from the left (top, then bottom of
/// each column), outputs from the right.
pub fn column_layout(
    columns: usize,
    n_in: usize,
    n_out: usize,
    factory: Factory,
) -> Result<Board, String> {
    if columns < 2 {
        return Err("a column layout needs at least two slot columns".into());
    }
    let in_cols = n_in.div_ceil(2);
    let out_cols = n_out.div_ceil(2);
    if in_cols + out_cols > columns {
        return Err(format!(
            "inputs and outputs need {} slot columns, only {columns} exist (B4)",
            in_cols + out_cols
        ));
    }
    let w = 2 * columns - 1;
    let mut b = Board::filled(w, 3, Tile::Lane);
    for i in 0..columns {
        b.set(Pos(2 * i as u32, 0), Tile::Slot);
        b.set(Pos(2 * i as u32, 2), Tile::Slot);
    }
    b.inputs = (0..n_in)
        .map(|q| Pos(2 * (q / 2) as u32, 2 * (q % 2) as u32))
        .collect();
    b.outputs = (0..n_out)
        .map(|q| Pos((w - 1 - 2 * (q / 2)) as u32, 2 * (q % 2) as u32))
        .collect();
    b.t_ports = vec![TPort {
        pos: Pos(0, 1),
        rate: factory.rate,
        storage: factory.storage,
        initial_stock: factory.initial_stock,
    }];
    b.s_sources = vec![SSource {
        pos: Pos(w as u32 - 1, 1),
    }];
    b.name = Some(format!("column-{columns}"));
    Ok(b)
}

/// Make a board denser and less regular: try turning random lane tiles into
/// dead tiles or slots, keeping each change only if B1--B4 still hold.
/// `dead` and `slots` are the fractions of lane tiles to attempt for each.
pub fn mixed(base: &Board, rng: &mut Rng, dead: f64, slots: f64) -> Board {
    let mut b = base.clone();
    let ports: HashSet<Pos> = b
        .t_ports
        .iter()
        .map(|t| t.pos)
        .chain(b.s_sources.iter().map(|s| s.pos))
        .collect();
    let mut lanes: Vec<Pos> = (0..b.height)
        .flat_map(|y| (0..b.width).map(move |x| Pos(x as u32, y as u32)))
        .filter(|p| b.tile(*p) == Tile::Lane && !ports.contains(p))
        .collect();
    rng.shuffle(&mut lanes);
    let n = lanes.len() as f64;
    let (n_dead, n_slot) = ((dead * n) as usize, (slots * n) as usize);
    for (i, p) in lanes.into_iter().enumerate() {
        let to = if i < n_dead {
            Tile::Dead
        } else if i < n_dead + n_slot {
            Tile::Slot
        } else {
            break;
        };
        b.set(p, to);
        if !b.is_valid() {
            b.set(p, Tile::Lane);
        }
    }
    b.name = base.name.as_ref().map(|n| format!("{n}-mixed"));
    b
}

/// A random valid board for training data: random family, size, placement,
/// 1--4 T ports (free magic, or rate 1--10 and storage 1--3), 1--3 S sources,
/// and with probability one half, dead tiles and extra slots.
pub fn random_board(rng: &mut Rng, n_in: usize, n_out: usize) -> Board {
    loop {
        let cols = PATTERNS[rng.range(0, 1)];
        let rows = PATTERNS[rng.range(0, 1)];
        let mut r = rng.range(2, 8);
        if rows == Pattern::Paired && r % 2 == 1 {
            r += 1;
        }
        let need = n_in.div_ceil(r) + n_out.div_ceil(r);
        let mut c = rng.range(need.max(2), need.max(2) + 6);
        if cols == Pattern::Paired && c % 2 == 1 {
            c += 1;
        }
        let factory = if rng.range(0, 1) == 0 {
            Factory::FREE_MAGIC
        } else {
            let storage = rng.range(1, 3) as u32;
            Factory {
                rate: rng.range(1, 10) as u32,
                storage,
                initial_stock: rng.range(0, storage as usize) as u32,
            }
        };
        let spec = FamilySpec {
            cols,
            rows,
            c,
            r,
            n_in,
            n_out,
            placement: PLACEMENTS[rng.range(0, 2)],
            n_t: rng.range(1, 4),
            n_s: rng.range(1, 3),
            factory,
        };
        let Ok(b) = family(&spec) else { continue };
        let b = if rng.range(0, 1) == 0 {
            let (dead, slots) = (0.15 * rng.unit(), 0.15 * rng.unit());
            mixed(&b, rng, dead, slots)
        } else {
            b
        };
        debug_assert!(b.is_valid());
        return b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(cols: Pattern, rows: Pattern, c: usize, r: usize, placement: Placement) -> FamilySpec {
        FamilySpec {
            cols,
            rows,
            c,
            r,
            n_in: 2,
            n_out: 2,
            placement,
            n_t: 2,
            n_s: 1,
            factory: Factory::FREE_MAGIC,
        }
    }

    #[test]
    fn axis_patterns() {
        assert_eq!(axis(Pattern::Single, 3), (vec![0, 2, 4], 6));
        assert_eq!(axis(Pattern::Paired, 4), (vec![1, 2, 4, 5], 7));
        assert_eq!(family_size(Pattern::Single, Pattern::Single, 3, 2), (6, 3));
        assert_eq!(family_size(Pattern::Paired, Pattern::Paired, 2, 2), (4, 4));
    }

    #[test]
    fn single_single_picture() {
        let b = family(&FamilySpec {
            cols: Pattern::Single,
            rows: Pattern::Single,
            c: 3,
            r: 2,
            n_in: 2,
            n_out: 2,
            placement: Placement::Spread,
            n_t: 1,
            n_s: 1,
            factory: Factory::FREE_MAGIC,
        })
        .unwrap();
        assert_eq!(b.validate(), vec![]);
        // Inputs in the left slot column, outputs in the right one.
        assert_eq!(b.inputs, vec![Pos(0, 0), Pos(0, 2)]);
        assert_eq!(b.outputs, vec![Pos(4, 0), Pos(4, 2)]);
        let r = b.render();
        assert_eq!(r.lines().count(), 3);
        assert!(r.contains('T') && r.contains('s'));
    }

    #[test]
    fn every_family_and_placement_is_valid() {
        let mut n = 0;
        for cols in PATTERNS {
            for rows in PATTERNS {
                for placement in PLACEMENTS {
                    for c in 2..=12 {
                        for r in 2..=12 {
                            for (n_t, n_s) in [(1, 1), (2, 1), (4, 3), (3, 2)] {
                                let mut s = spec(cols, rows, c, r, placement);
                                s.n_t = n_t;
                                s.n_s = n_s;
                                s.n_in = r + 1;
                                s.n_out = r - 1;
                                let Ok(b) = family(&s) else { continue };
                                assert_eq!(b.validate(), vec![], "{s:?}\n{}", b.render());
                                assert_eq!(b.t_ports.len(), n_t);
                                assert_eq!(b.s_sources.len(), n_s);
                                assert_eq!(b.count(Tile::Slot), c * r);
                                let ports: HashSet<Pos> = b
                                    .t_ports
                                    .iter()
                                    .map(|t| t.pos)
                                    .chain(b.s_sources.iter().map(|s| s.pos))
                                    .collect();
                                assert_eq!(ports.len(), n_t + n_s, "ports must not share a tile");
                                n += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(n > 3000, "only {n} boards generated");
    }

    #[test]
    fn family_rejects_impossible_specs() {
        let s = |c, r| spec(Pattern::Paired, Pattern::Single, c, r, Placement::Spread);
        assert!(family(&s(3, 2)).unwrap_err().contains("even"));
        let mut t = spec(Pattern::Single, Pattern::Single, 4, 1, Placement::Spread);
        assert!(family(&t).unwrap_err().contains("two slot rows"));
        t.r = 2;
        t.c = 1;
        assert!(family(&t).unwrap_err().contains("B4"));
    }

    #[test]
    fn placements_put_ports_where_promised() {
        let b = family(&FamilySpec {
            n_t: 4,
            n_s: 2,
            ..spec(Pattern::Single, Pattern::Paired, 8, 4, Placement::TopBottom)
        })
        .unwrap();
        assert!(b
            .t_ports
            .iter()
            .all(|t| t.pos.y() == 0 || t.pos.y() + 1 == b.height));
        assert!(b
            .s_sources
            .iter()
            .all(|s| s.pos.x() == 0 || s.pos.x() + 1 == b.width));

        let b = family(&FamilySpec {
            n_t: 3,
            n_s: 2,
            ..spec(
                Pattern::Paired,
                Pattern::Paired,
                8,
                4,
                Placement::NearInputs,
            )
        })
        .unwrap();
        assert!(
            b.t_ports.iter().all(|t| 2 * t.pos.x() < b.width),
            "{}",
            b.render()
        );
        assert!(b.s_sources.iter().all(|s| 2 * s.pos.x() >= b.width));
    }

    #[test]
    fn column_layout_any_size() {
        for columns in 2..=60usize {
            for n_in in 0..=columns {
                let n_out = (2 * columns - 2 * n_in.div_ceil(2)).min(n_in + 1);
                let b = column_layout(columns, n_in, n_out, Factory::FREE_MAGIC).unwrap();
                assert_eq!(b.validate(), vec![], "{}", b.render());
                assert_eq!((b.width, b.height), (2 * columns - 1, 3));
                assert_eq!(b.count(Tile::Slot), 2 * columns);
            }
        }
        assert!(column_layout(1, 1, 1, Factory::FREE_MAGIC).is_err());
        assert!(column_layout(3, 4, 3, Factory::FREE_MAGIC).is_err());
    }

    #[test]
    fn large_family_board() {
        let b = family(&FamilySpec {
            n_in: 40,
            n_out: 40,
            n_t: 4,
            n_s: 3,
            ..spec(Pattern::Single, Pattern::Single, 30, 30, Placement::Spread)
        })
        .unwrap();
        assert_eq!(b.validate(), vec![]);
        assert_eq!((b.width, b.height), (60, 59));
    }

    #[test]
    fn mixed_and_random_boards_stay_valid_and_are_reproducible() {
        let mut dead_seen = false;
        for seed in 0..300 {
            let mut rng = Rng::new(seed);
            let n_in = 1 + (seed as usize % 9);
            let b = random_board(&mut rng, n_in, n_in);
            assert_eq!(b.validate(), vec![], "seed {seed}\n{}", b.render());
            dead_seen |= b.count(Tile::Dead) > 0;
            let again = random_board(&mut Rng::new(seed), n_in, n_in);
            assert_eq!(b, again, "seed {seed} not reproducible");
            assert_eq!(
                Board::from_json(&b.to_json()).unwrap(),
                b,
                "seed {seed} JSON round trip"
            );
        }
        assert!(dead_seen, "no random board had dead tiles");
    }

    #[test]
    fn perimeter_visits_each_edge_tile_once() {
        for (w, h) in [(1, 1), (1, 5), (5, 1), (2, 2), (6, 4)] {
            let p = perimeter(w, h);
            let expect = if w == 1 || h == 1 {
                w * h
            } else {
                2 * (w + h) - 4
            };
            assert_eq!(p.len(), expect, "{w}x{h}");
            assert_eq!(p.iter().collect::<HashSet<_>>().len(), p.len());
        }
    }
}
