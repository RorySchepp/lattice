//! The board family boards are chosen from.
//!
//! A board is a core of slot and lane tiles (single or paired slot columns
//! and rows), inputs on the left, and T ports spread evenly around its
//! edge on lane tiles (each T factory sits off the board, beside its port).
//! Outputs have no tiles of their own: each ends on any slot.
//!
//! ```text
//! I.S.S.S.
//! ........T
//! I.S.S.S.
//! .T......
//! ```

use std::fmt;
use std::str::FromStr;

use crate::board::{Board, Pos, TPort, Tile};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Pattern {
    /// Columns: slot, lane, slot, lane, ..., lane. Rows: slot, lane, ..., slot.
    Single,
    /// lane, slot, slot, lane, slot, slot, ..., lane.
    Paired,
}

pub const PATTERNS: [Pattern; 2] = [Pattern::Single, Pattern::Paired];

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

impl fmt::Display for Pattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Pattern::Single => "single",
            Pattern::Paired => "paired",
        })
    }
}

/// A T port at every lane tile of the board's edge, for free T states
/// ([`Board::free_t`]).
pub const EVERY_PORT: usize = usize::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FamilySpec {
    pub cols: Pattern,
    pub rows: Pattern,
    /// Slot columns.
    pub c: usize,
    /// Slot rows.
    pub r: usize,
    pub n_in: usize,
    /// T factories, their ports spread around the board's edge;
    /// `EVERY_PORT`: one at every lane tile there.
    pub n_t: usize,
    /// Steps a factory takes per T state.
    pub period: u32,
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

fn core_size(cols: Pattern, rows: Pattern, c: usize, r: usize) -> (usize, usize) {
    let w = axis(cols, c).1;
    let h = match rows {
        // Rows end with a slot row, not a lane row.
        Pattern::Single => 2 * r - 1,
        Pattern::Paired => axis(rows, r).1,
    };
    (w, h)
}

/// Width and height of a family board without building it.
pub fn family_size(s: &FamilySpec) -> (usize, usize) {
    core_size(s.cols, s.rows, s.c, s.r)
}

/// Build a board of the family. Errors explain which parameter makes the
/// board impossible.
pub fn family(spec: &FamilySpec) -> Result<Board, String> {
    let FamilySpec {
        cols,
        rows,
        c,
        r,
        n_in,
        n_t,
        period,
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
    let in_cols = n_in.div_ceil(r);
    if in_cols > c {
        return Err(format!(
            "inputs need {in_cols} slot columns, but there are only {c}"
        ));
    }
    if n_t > 0 && period == 0 {
        return Err("factory period must be at least 1".into());
    }

    let (w, h) = family_size(spec);
    let (xs, _) = axis(cols, c);
    let (ys, _) = axis(rows, r);
    let mut b = Board::filled(w, h, Tile::Lane);
    for &y in &ys {
        for &x in &xs {
            b.set(Pos(x as u32, y as u32), Tile::Slot);
        }
    }
    b.inputs = (0..n_in)
        .map(|q| Pos(xs[q / r] as u32, ys[q % r] as u32))
        .collect();

    // T ports: lane tiles on the board's edge, spread evenly around it.
    let edge = perimeter(w, h);
    b.free_t = n_t == EVERY_PORT;
    let n_t = if b.free_t {
        edge.iter().filter(|p| b.tile(**p) == Tile::Lane).count()
    } else {
        n_t
    };
    let mut taken = std::collections::HashSet::new();
    b.t_ports = spaced(&b, &edge, n_t, &mut taken)?
        .into_iter()
        .map(|pos| TPort { pos, period })
        .collect();
    b.name = Some(format!("family-{cols}-{rows}-c{c}-r{r}-t{n_t}"));
    Ok(b)
}

/// Edge tiles of a `w` by `h` rectangle in clockwise order from the
/// top-left corner, each once.
pub fn perimeter(w: usize, h: usize) -> Vec<Pos> {
    let mut v = Vec::new();
    let mut push = |x: usize, y: usize| v.push(Pos(x as u32, y as u32));
    for x in 0..w {
        push(x, 0);
    }
    for y in 1..h {
        push(w - 1, y);
    }
    if h > 1 {
        for x in (0..w.saturating_sub(1)).rev() {
            push(x, h - 1);
        }
    }
    if w > 1 {
        for y in (1..h.saturating_sub(1)).rev() {
            push(0, y);
        }
    }
    v
}

/// Choose `k` lane tiles evenly spaced around the closed loop `seg`, each
/// the free lane tile nearest its target.
fn spaced(
    b: &Board,
    seg: &[Pos],
    k: usize,
    taken: &mut std::collections::HashSet<Pos>,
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
                    d.min(n as f64 - d)
                };
                d(*a).partial_cmp(&d(*c)).unwrap().then(a.cmp(c))
            })
            .map(|(_, p)| *p)
            .ok_or_else(|| format!("not enough free lane tiles on the edge for {k} T ports"))?;
        taken.insert(best);
        out.push(best);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(cols: Pattern, rows: Pattern, c: usize, r: usize, n_t: usize) -> FamilySpec {
        FamilySpec {
            cols,
            rows,
            c,
            r,
            n_in: 3,
            n_t,
            period: crate::board::FACTORY_PERIOD,
        }
    }

    #[test]
    fn axis_patterns() {
        assert_eq!(axis(Pattern::Single, 3), (vec![0, 2, 4], 6));
        assert_eq!(axis(Pattern::Paired, 4), (vec![1, 2, 4, 5], 7));
    }

    #[test]
    fn perimeter_visits_each_edge_tile_once() {
        let p = perimeter(4, 3);
        assert_eq!(p.len(), 10);
        let set: std::collections::HashSet<Pos> = p.iter().copied().collect();
        assert_eq!(set.len(), 10);
    }

    #[test]
    fn picture_with_ports() {
        let b = family(&spec(Pattern::Single, Pattern::Single, 3, 3, 2)).unwrap();
        assert_eq!(b.validate(), vec![], "{}", b.render());
        assert_eq!(b.render(), "I.STS.\n......\nI.S.S.\n......\nITS.S.\n");
    }

    #[test]
    fn every_port_of_the_edge() {
        for cols in PATTERNS {
            for rows in PATTERNS {
                let b = family(&spec(cols, rows, 4, 4, EVERY_PORT)).unwrap();
                assert_eq!(b.validate(), vec![], "{}", b.render());
                let ports: Vec<Pos> = b.t_ports.iter().map(|t| t.pos).collect();
                for p in perimeter(b.width, b.height) {
                    assert_eq!(b.tile(p) == Tile::Lane, ports.contains(&p), "{p}");
                }
            }
        }
    }

    #[test]
    fn every_family_is_valid() {
        for cols in PATTERNS {
            for rows in PATTERNS {
                for (c, r) in [(2, 4), (4, 2), (6, 4), (8, 6)] {
                    for n_t in 0..5 {
                        let s = spec(cols, rows, c, r, n_t);
                        let b = family(&s).unwrap();
                        assert_eq!(b.validate(), vec![], "{s:?}\n{}", b.render());
                        assert_eq!((b.width, b.height), family_size(&s));
                        assert_eq!(b.t_ports.len(), n_t);
                    }
                }
            }
        }
    }

    #[test]
    fn family_rejects_impossible_specs() {
        assert!(family(&spec(Pattern::Paired, Pattern::Single, 3, 2, 1)).is_err());
        assert!(family(&spec(Pattern::Single, Pattern::Paired, 2, 3, 1)).is_err());
        assert!(family(&spec(Pattern::Single, Pattern::Single, 1, 2, 1)).is_err());
    }
}
