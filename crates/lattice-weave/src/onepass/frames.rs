//! Orientations. Every link has a frame bit (see [`crate::volume`]); a
//! spider's cells store theirs up to one flip of the whole spider, which
//! stays free until a junction, an input or an output fixes it.

use super::Pack;
use crate::volume::{enc, tc};

/// The spiders' flips: a union-find with parity over the spiders, the fixed
/// node, and one node per route.
#[derive(Clone)]
pub(super) struct Flips {
    up: Vec<(u32, u8)>,
    /// The node whose flip is 0; spiders joined to it are fixed.
    pub(super) fixed: u32,
    /// While looking for a route: a free root, and the flip tried for it.
    pub(super) assume: Option<(u32, u8)>,
}

impl Flips {
    pub(super) fn new(spiders: usize) -> Flips {
        Flips {
            up: (0..=spiders as u32).map(|i| (i, 0)).collect(),
            fixed: spiders as u32,
            assume: None,
        }
    }

    /// A new free node.
    pub(super) fn node(&mut self) -> u32 {
        let x = self.up.len() as u32;
        self.up.push((x, 0));
        x
    }

    /// The root of `x`, and flip(x) ^ flip(root).
    pub(super) fn find(&mut self, x: u32) -> (u32, u8) {
        let (mut y, mut p) = (x, 0);
        while self.up[y as usize].0 != y {
            p ^= self.up[y as usize].1;
            y = self.up[y as usize].0;
        }
        let (root, all) = (y, p);
        let mut y = x;
        while y != root {
            let (next, q) = self.up[y as usize];
            self.up[y as usize] = (root, p);
            p ^= q;
            y = next;
        }
        (root, all)
    }

    /// Set flip(x) ^ flip(y) = rel.
    pub(super) fn unite(&mut self, x: u32, y: u32, rel: u8) -> Result<(), String> {
        let ((rx, px), (ry, py)) = (self.find(x), self.find(y));
        if rx == ry {
            if px ^ py != rel {
                return Err("internal: a route broke an orientation".into());
            }
        } else if rx == self.fixed {
            self.up[ry as usize] = (rx, px ^ py ^ rel);
        } else {
            self.up[rx as usize] = (ry, px ^ py ^ rel);
        }
        Ok(())
    }

    pub(super) fn pin(&mut self, x: u32, flip: u8) -> Result<(), String> {
        self.unite(x, self.fixed, flip)
    }

    /// `v`'s flip, if fixed (or assumed).
    pub(super) fn of(&mut self, v: u32) -> Option<u8> {
        let (r, p) = self.find(v);
        if r == self.fixed {
            return Some(p);
        }
        self.assume.filter(|&(x, _)| x == r).map(|(_, f)| p ^ f)
    }

    /// Frame `x` of a route (up to `node`'s flip) as stored for spider `v`.
    pub(super) fn stored(&mut self, v: u32, node: u32, x: u8) -> u8 {
        let ((rv, pv), (rn, pn)) = (self.find(v), self.find(node));
        debug_assert_eq!(rv, rn);
        x ^ pv ^ pn
    }
}

/// What a new link at a cell's face may be.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Leg {
    No,
    /// Its frame is this.
    Fix(u8),
    /// Its frame is this, and the spider's flip becomes `flip`.
    Pin {
        frame: u8,
        flip: u8,
    },
    /// Its frame is this one xor the spider's (free) flip.
    Rel(u8),
}

impl Leg {
    pub(super) fn allows(self, frame: u8) -> bool {
        match self {
            Leg::No => false,
            Leg::Fix(x) | Leg::Pin { frame: x, .. } => x == frame,
            Leg::Rel(_) => true,
        }
    }
}

/// The axes a face mask touches, one bit each.
fn axes(m: u8) -> u8 {
    u8::from(m & 3 != 0) | u8::from(m & 12 != 0) << 1 | u8::from(m & 48 != 0) << 2
}

/// For a cell with two links on two axes, the third axis.
fn turn_normal(m: u8) -> Option<u8> {
    let (f, g) = (m.trailing_zeros() as u8 / 2, m.checked_ilog2()? as u8 / 2);
    (m.count_ones() == 2 && f != g).then(|| 3 - f - g)
}

impl Pack<'_> {
    /// A new link at face `f` of owned cell `c`, its spider's flip `flip`.
    pub(super) fn leg(&self, c: u32, f: u8, flip: Option<u8>) -> Leg {
        let m = self.mask(c);
        if m >> f & 1 != 0 {
            return Leg::No;
        }
        let all = axes(m | 1 << f);
        if all == 7 {
            return Leg::No;
        }
        if m == 0 {
            return flip.map_or(Leg::Rel(0), Leg::Fix);
        }
        let g = m.trailing_zeros() as u8;
        let fg = self.vol[c as usize].frames >> g & 1;
        if m.count_ones() == 1 {
            let r = fg ^ tc(g / 2, f / 2);
            return flip.map_or(Leg::Rel(r), |x| Leg::Fix(r ^ x));
        }
        // A junction: every link's X boundary is normal to its plane.
        let n = (0..3u8).find(|&q| all >> q & 1 == 0).unwrap();
        let (frame, want) = (enc(f / 2, n), fg ^ enc(g / 2, n));
        match flip {
            Some(x) if x == want => Leg::Fix(frame),
            Some(_) => Leg::No,
            None => Leg::Pin { frame, flip: want },
        }
    }

    /// Is a cell with these links a Z-type block? Only a two-legged turn
    /// can be X type; one whose spider's flip is still free may yet be.
    pub(super) fn z_type(&self, c: u32, m: u8, flip: Option<u8>) -> bool {
        let Some(n) = turn_normal(m) else {
            return true;
        };
        let f = m.trailing_zeros() as u8;
        flip.is_some_and(|x| self.vol[c as usize].frames >> f & 1 ^ x == enc(f / 2, n))
    }

    /// The letters of cell `c`'s boundaries (x, y, t), its spider's flip
    /// known: all its type's but on the odd axis.
    pub(super) fn letters(&self, c: u32, flip: u8) -> [u8; 3] {
        let m = self.mask(c);
        let z = self.z_type(c, m, Some(flip));
        let odd = match m.count_ones() {
            0 => 2,
            1 | 2 => turn_normal(m).unwrap_or_else(|| {
                // Along one line: the odd axis is the X boundary's.
                let f = m.trailing_zeros() as u8;
                let x = self.vol[c as usize].frames >> f & 1 ^ flip;
                (0..3).find(|&q| q != f / 2 && enc(f / 2, q) == x).unwrap()
            }),
            _ => (0..3).find(|&q| axes(m) >> q & 1 == 0).unwrap(),
        };
        let mut t = [if z { b'Z' } else { b'X' }; 3];
        t[odd as usize] = if z { b'X' } else { b'Z' };
        t
    }
}
