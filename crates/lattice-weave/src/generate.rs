//! The board family the board search draws from.
//!
//! A board is a core of slot and lane tiles (single or paired slot columns
//! and rows), inputs on the left, outputs on the right, with T factories in
//! strips above and below the core and S sources spread around its edge:
//!
//! ```text
//! FFFFF..     factory strip: each factory a block of F tiles,
//! FFFFF..     its T port the lane tile below its middle
//! FFFFF..
//! ..T....     lane row
//! I.S.S.O     core
//! s.....s
//! I.S.S.O
//! ```
//!
//! Factories take board tiles, so their footprint counts in the volume.

use std::collections::HashSet;
use std::fmt;
use std::str::FromStr;

use crate::board::{Board, Pos, SSource, TPort, Tile, FACTORY_PERIOD};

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

/// A T factory: one T state every `period` steps, occupying `width` by
/// `depth` tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FactorySpec {
    pub period: u32,
    pub width: usize,
    pub depth: usize,
}

impl Default for FactorySpec {
    fn default() -> Self {
        FactorySpec {
            period: FACTORY_PERIOD,
            width: 5,
            depth: 3,
        }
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
    /// T factories (half above the core, rounded up, half below).
    pub n_t: usize,
    /// S sources.
    pub n_s: usize,
    pub factory: FactorySpec,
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
    let (cw, ch) = core_size(s.cols, s.rows, s.c, s.r);
    let (top, bottom) = (s.n_t.div_ceil(2), s.n_t / 2);
    let w = cw.max(top * s.factory.width);
    let strip = |k: usize| if k > 0 { s.factory.depth + 1 } else { 0 };
    (w, ch + strip(top) + strip(bottom))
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
        n_out,
        n_t,
        n_s,
        factory: f,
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
    let out_cols = n_out.div_ceil(r);
    if in_cols + out_cols > c {
        return Err(format!(
            "inputs need {in_cols} and outputs {out_cols} slot columns, but there are only {c}"
        ));
    }
    if n_t > 0 && (f.width == 0 || f.depth == 0 || f.period == 0) {
        return Err("factory width, depth and period must be at least 1".into());
    }

    let (w, h) = family_size(spec);
    let (top, bottom) = (n_t.div_ceil(2), n_t / 2);
    let y0 = if top > 0 { f.depth + 1 } else { 0 };
    let (xs, _) = axis(cols, c);
    let (ys, _) = axis(rows, r);
    let (_, ch) = core_size(cols, rows, c, r);
    let mut b = Board::filled(w, h, Tile::Lane);
    for &y in &ys {
        for &x in &xs {
            b.set(Pos(x as u32, (y0 + y) as u32), Tile::Slot);
        }
    }
    b.inputs = (0..n_in)
        .map(|q| Pos(xs[q / r] as u32, (y0 + ys[q % r]) as u32))
        .collect();
    b.outputs = (0..n_out)
        .map(|q| Pos(xs[c - 1 - q / r] as u32, (y0 + ys[q % r]) as u32))
        .collect();

    // Factories: `top` in the strip above, `bottom` in the strip below, each
    // strip spread evenly across the width.
    let mut strip = |k: usize, fy: usize, py: usize| {
        let gap = (w - k * f.width) / (k + 1);
        for i in 0..k {
            let fx = gap + i * (f.width + gap);
            let mut tiles = Vec::new();
            for y in fy..fy + f.depth {
                for x in fx..fx + f.width {
                    b.set(Pos(x as u32, y as u32), Tile::Factory);
                    tiles.push(Pos(x as u32, y as u32));
                }
            }
            b.t_ports.push(TPort {
                pos: Pos((fx + f.width / 2) as u32, py as u32),
                period: f.period,
                factory: tiles,
            });
        }
    };
    if top > 0 {
        strip(top, 0, f.depth);
    }
    if bottom > 0 {
        let fy = y0 + ch + 1;
        strip(bottom, fy, fy - 1);
    }

    // S sources: spread around the core's edge, on lane tiles.
    let edge: Vec<Pos> = perimeter(w, ch)
        .into_iter()
        .map(|p| Pos(p.0, p.1 + y0 as u32))
        .collect();
    let mut taken: HashSet<Pos> = b.t_ports.iter().map(|t| t.pos).collect();
    b.s_sources = spaced(&b, &edge, n_s, &mut taken)?
        .into_iter()
        .map(|pos| SSource { pos })
        .collect();
    b.name = Some(format!("family-{cols}-{rows}-c{c}-r{r}-t{n_t}-s{n_s}"));
    Ok(b)
}

/// Edge tiles of a `w` by `h` rectangle in clockwise order from the
/// top-left corner, each once.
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

/// Choose `k` lane tiles evenly spaced around the closed loop `seg`, each
/// the free lane tile nearest its target.
fn spaced(b: &Board, seg: &[Pos], k: usize, taken: &mut HashSet<Pos>) -> Result<Vec<Pos>, String> {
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
            .ok_or_else(|| format!("not enough free lane tiles on the edge for {k} S sources"))?;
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
            n_out: 3,
            n_t,
            n_s: 2,
            factory: FactorySpec::default(),
        }
    }

    #[test]
    fn axis_patterns() {
        assert_eq!(axis(Pattern::Single, 3), (vec![0, 2, 4], 6));
        assert_eq!(axis(Pattern::Paired, 4), (vec![1, 2, 4, 5], 7));
    }

    #[test]
    fn picture_with_factories() {
        let b = family(&spec(Pattern::Single, Pattern::Single, 3, 3, 2)).unwrap();
        assert_eq!(b.validate(), vec![], "{}", b.render());
        assert_eq!(
            b.render(),
            "FFFFF.\nFFFFF.\nFFFFF.\n..T...\nI.SsO.\n......\nI.S.O.\n......\nIsS.O.\n..T...\nFFFFF.\nFFFFF.\nFFFFF.\n"
        );
        assert_eq!(
            (b.width, b.height),
            family_size(&spec(Pattern::Single, Pattern::Single, 3, 3, 2))
        );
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
                        let f = b.tiles.iter().filter(|&&t| t == Tile::Factory).count();
                        assert_eq!(f, 15 * n_t);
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

    #[test]
    fn perimeter_visits_each_edge_tile_once() {
        let p = perimeter(4, 3);
        assert_eq!(p.len(), 10);
        let set: HashSet<_> = p.iter().collect();
        assert_eq!(set.len(), 10);
    }
}
