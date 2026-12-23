//! The volume: its cells and their links, the columns, the T ports.

use super::{Pack, DOWN, NONE, SPARE, UP};
use crate::board::Tile;

/// One cell: its spider ([`NONE`], or [`super::STATE`]), its links as face
/// masks, and a frame bit per face, up to the spider's flip.
#[derive(Clone, Copy, Debug)]
pub(super) struct Cell {
    pub(super) own: u32,
    /// Links to the spider's own cells.
    pub(super) pipes: u8,
    /// Links to another spider's.
    pub(super) wires: u8,
    /// Links to a T or S state.
    pub(super) states: u8,
    /// Open ends: an input below, a column above.
    pub(super) open: u8,
    pub(super) frames: u8,
}

const EMPTY: Cell = Cell {
    own: NONE,
    pipes: 0,
    wires: 0,
    states: 0,
    open: 0,
    frames: 0,
};

impl Pack<'_> {
    /// The faces of cell `c` with a link of any kind.
    pub(super) fn mask(&self, c: u32) -> u8 {
        let c = &self.vol[c as usize];
        c.pipes | c.wires | c.states | c.open
    }

    pub(super) fn nb(&self, c: u32, f: u8) -> Option<u32> {
        let a = self.a as u32;
        match f {
            UP => (c + a < (self.cap * self.a) as u32).then_some(c + a),
            DOWN => (c >= a).then(|| c - a),
            _ => {
                let xy = c % a;
                let t = self.beside[xy as usize][f as usize];
                (t != NONE).then(|| c - xy + t)
            }
        }
    }

    pub(super) fn layer(&self, c: u32) -> usize {
        c as usize / self.a
    }

    pub(super) fn cell(&self, xy: u32, l: usize) -> u32 {
        (l * self.a) as u32 + xy
    }

    /// Allocate `cap` layers, the columns growing into the new ones.
    pub(super) fn reserve(&mut self, cap: usize) {
        if cap <= self.cap {
            return;
        }
        let old = self.cap;
        self.cap = cap;
        let n = cap * self.a;
        self.vol.resize(n, EMPTY);
        self.scratch.reserve(n);
        for xy in 0..self.a as u32 {
            let v = self.held[xy as usize];
            if v != NONE && old > 0 {
                let frame = self.vol[self.cell(xy, old - 1) as usize].frames >> UP & 1;
                self.grow_column(v, xy, old, frame);
            }
        }
    }

    /// Column cells from layer `from` to the top, linked to the cell below
    /// if it is `v`'s and open above.
    fn grow_column(&mut self, v: u32, xy: u32, from: usize, frame: u8) {
        for l in from..self.cap {
            let c = self.cell(xy, l) as usize;
            self.vol[c].own = v;
            self.sp[v as usize].cells.insert(c as u32);
            if l > 0 && self.vol[c - self.a].own == v && self.vol[c - self.a].open >> UP & 1 != 0 {
                let below = c - self.a;
                self.vol[below].open &= !(1 << UP);
                self.vol[below].pipes |= 1 << UP;
                self.vol[c].pipes |= 1 << DOWN;
                self.vol[c].frames |= frame << DOWN;
            }
            self.vol[c].open |= 1 << UP;
            self.vol[c].frames = self.vol[c].frames & !(1 << UP) | frame << UP;
        }
    }

    /// `v`'s column on `xy` from layer `l` on.
    pub(super) fn stand(&mut self, v: u32, xy: u32, l: usize, frame: u8) {
        self.held[xy as usize] = v;
        self.sp[v as usize].col = Some((xy, l));
        self.grow_column(v, xy, l, frame);
        self.sp[v as usize].top = self.sp[v as usize].top.max(l);
    }

    /// The last layer on the way through `v`'s region from its root to `to`:
    /// from then on every result that can flip what hangs on `to` is known.
    pub(super) fn known(&self, v: u32, to: u32) -> usize {
        let root = self.sp[v as usize].root;
        let mut todo = vec![(root, NONE, self.layer(root))];
        while let Some((c, from, top)) = todo.pop() {
            if c == to {
                return top;
            }
            let pipes = self.vol[c as usize].pipes;
            for f in (0..6u8).filter(|&f| pipes >> f & 1 != 0) {
                let n = self.nb(c, f).unwrap();
                if n != from {
                    todo.push((n, c, top.max(self.layer(n))));
                }
            }
        }
        unreachable!("a region is one tree")
    }

    pub(super) fn drop_cell(&mut self, c: u32) {
        let v = self.vol[c as usize].own;
        self.sp[v as usize].cells.remove(&c);
        for f in 0..6 {
            if self.vol[c as usize].pipes >> f & 1 != 0 {
                let n = self.nb(c, f).unwrap() as usize;
                self.vol[n].pipes &= !(1 << (f ^ 1));
                self.vol[n].frames &= !(1 << (f ^ 1));
            }
        }
        self.vol[c as usize] = EMPTY;
    }

    /// The highest column cell with a link besides the column's own (or its
    /// first cell): the column is loose above it.
    pub(super) fn column_need(&self, v: u32) -> Option<(u32, usize)> {
        let (xy, base) = self.sp[v as usize].col?;
        let l = (base..self.cap)
            .rev()
            .find(|&l| self.mask(self.cell(xy, l)) & 15 != 0)
            .unwrap_or(base);
        Some((xy, l))
    }

    /// Cut `v`'s column off above layer `l`.
    pub(super) fn cut_column(&mut self, v: u32, l: usize) {
        let (xy, _) = self.sp[v as usize].col.take().unwrap();
        self.held[xy as usize] = NONE;
        for k in (l + 1..self.cap).rev() {
            self.drop_cell(self.cell(xy, k));
        }
        let c = self.cell(xy, l) as usize;
        self.vol[c].open &= !(1 << UP);
        self.vol[c].frames &= !(1 << UP);
    }

    pub(super) fn restore(&mut self, v: u32, xy: u32, base: usize, need: usize, frame: u8) {
        let c = self.cell(xy, need) as usize;
        self.vol[c].open |= 1 << UP;
        self.vol[c].frames |= frame << UP;
        self.held[xy as usize] = v;
        self.sp[v as usize].col = Some((xy, base));
        self.grow_column(v, xy, need + 1, frame);
    }

    /// Is `xy` free to stand a column on: a slot, or a lane tile for a brief
    /// spider?
    pub(super) fn free_slot(&self, xy: u32) -> bool {
        let stands = match (&self.spots, self.on_lane) {
            (Some(s), true) => s[xy as usize],
            _ => self.b.tiles[xy as usize] == Tile::Slot,
        };
        stands && xy != self.leaving && self.held[xy as usize] == NONE
    }

    /// The built volume: up to the highest cell anything needs.
    pub(super) fn measure(&mut self) {
        self.built = 1 + self
            .sp
            .iter()
            .filter(|s| s.placed)
            .map(|s| s.top)
            .max()
            .unwrap_or(0);
        self.reserve(self.built + SPARE);
    }

    /// May a T be taken from port `p` in step `t`?
    pub(super) fn port_ok(&self, p: u32, t: usize) -> bool {
        let period = self.b.t_ports[p as usize].period as usize;
        let u = &self.uses[p as usize];
        !u.contains(&t)
            && u.range(..t)
                .next_back()
                .map_or(t > period, |&x| t - x >= period)
            && u.range(t + 1..).next().is_none_or(|&x| x - t >= period)
    }
}
