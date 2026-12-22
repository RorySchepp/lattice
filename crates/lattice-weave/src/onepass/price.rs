//! What a cell costs the router: seven fixed weights over what is built,
//! and on top of them, if given, a small network that also sees what is
//! still to come (where open spiders still owe wires, the slots left).

use super::{Pack, NONE, SPARE};
use crate::board::Tile;
use crate::volume::{NET_FEATURES, NET_HIDDEN, ROUTE_FEATURES};

const IN: usize = NET_FEATURES.len();
const SEEN: usize = ROUTE_FEATURES.len();
/// Features kept per tile, made anew after every operation ([`Pack::look`]).
const AHEAD: usize = 7;

/// `x` in `0..` squashed to `0..1`.
fn squash(x: f32) -> f32 {
    x / (1.0 + x)
}

/// The factor on a cell's price: 1 at 0, always positive.
fn factor(x: f32) -> f64 {
    let x = f64::from(x.clamp(-8.0, 8.0));
    if x >= 0.0 {
        1.0 + x
    } else {
        1.0 / (1.0 - x)
    }
}

/// One hidden layer: `NET_HIDDEN` rows of `IN` weights, their biases, the
/// output's weights and its bias.
fn net(w: &[f32], x: &[f32; IN]) -> f32 {
    let (rows, rest) = w.split_at(NET_HIDDEN * IN);
    let (bias, out) = rest.split_at(NET_HIDDEN);
    let mut y = out[NET_HIDDEN];
    for ((row, b), o) in rows.chunks_exact(IN).zip(bias).zip(out) {
        let h: f32 = row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + b;
        y += h.max(0.0) * o;
    }
    y
}

impl Pack<'_> {
    pub(super) fn cost_of(&self, c: u32, tmin: usize) -> (u32, f64) {
        let l = self.layer(c);
        let top = self.built - 1;
        let xy = c as usize % self.a;
        let owned = |f: u8| {
            self.nb(c, f)
                .is_some_and(|n| self.vol[n as usize].own != NONE)
        };
        let b = |x: bool| if x { 1.0 } else { 0.0 };
        let f: [f64; SEEN] = [
            l.min(top).saturating_sub(tmin) as f64 / top.saturating_sub(tmin).max(1) as f64,
            b(l == top),
            b(self.b.tiles[xy] == Tile::Slot),
            b(self.port[xy] != NONE),
            b(self.near_port[xy]),
            (0..4).filter(|&f| owned(f)).count() as f64 / 4.0,
            (4..6).filter(|&f| owned(f)).count() as f64 / 2.0,
        ];
        let x: f64 = self.o.route_costs.iter().zip(f).map(|(a, b)| a * b).sum();
        let mut price = (1.0 + x).max(0.05);
        let new = (l + 1).saturating_sub(self.built);
        if let Some(w) = self.o.price_net {
            let mut x = [0.0; IN];
            for (x, f) in x.iter_mut().zip(f) {
                *x = f as f32;
            }
            x[SEEN..SEEN + AHEAD].copy_from_slice(&self.ahead[xy]);
            x[SEEN + AHEAD] = 1.0 / (1.0 + top.saturating_sub(l) as f32);
            x[SEEN + AHEAD + 1] = new as f32 / SPARE as f32;
            price = (price * factor(net(w, &x))).max(0.05);
        }
        (new as u32, price)
    }

    /// See again what is still to come, per tile (only a network asks).
    pub(super) fn look(&mut self) {
        if self.o.price_net.is_none() {
            return;
        }
        let w = self.b.width;
        let at = |xy: u32| (xy as i32 % w as i32, xy as i32 / w as i32);
        let far = |a: (i32, i32), b: (i32, i32)| ((a.0 - b.0).abs() + (a.1 - b.1).abs()) as f32;
        // Columns that owe wires, and pairs of columns that owe one another.
        let mut owing: Vec<((i32, i32), f32)> = Vec::new();
        let mut pairs: Vec<((i32, i32), (i32, i32))> = Vec::new();
        for (v, s) in self.sp.iter().enumerate() {
            let Some((xy, _)) = s.col else { continue };
            if s.wires.is_empty() {
                continue;
            }
            owing.push((at(xy), s.wires.len() as f32));
            for &w in &s.wires {
                if self.d.wires[w as usize].0 == v as u32 {
                    if let Some((u, _)) = self.sp[self.d.other(w, v as u32) as usize].col {
                        pairs.push((at(xy), at(u)));
                    }
                }
            }
        }
        let n = self.sp.len();
        let waiting = self.sp.iter().filter(|s| !s.placed).count() as f32 / n as f32;
        let is_slot = |xy: usize| self.b.tiles[xy] == Tile::Slot;
        let slots = (0..self.a).filter(|&xy| is_slot(xy)).count();
        let taken = self.held.iter().filter(|&&v| v != NONE).count() as f32 / slots as f32;
        let (mut ts, mut t_left) = (0, 0);
        for (v, s) in self.sp.iter().enumerate() {
            if self.d.needs_t(v as u32) {
                ts += 1;
                t_left += usize::from(s.t_at.is_none());
            }
        }
        let t_left = t_left as f32 / ts.max(1) as f32;
        let ports: Vec<_> = (0..self.a as u32)
            .filter(|&xy| self.port[xy as usize] != NONE)
            .map(at)
            .collect();
        self.ahead = (0..self.a as u32)
            .map(|xy| {
                let p = at(xy);
                let demand: f32 = owing.iter().map(|&(c, k)| k / (1.0 + far(p, c))).sum();
                let between: f32 = pairs
                    .iter()
                    .map(|&(a, b)| 1.0 / (1.0 + far(p, a) + far(p, b) - far(a, b)))
                    .sum();
                let (mut near, mut free) = (0, 0);
                for y in (p.1 - 2).max(0)..(p.1 + 3).min(self.b.height as i32) {
                    for x in (p.0 - 2).max(0)..(p.0 + 3).min(w as i32) {
                        let q = y as usize * w + x as usize;
                        near += usize::from(is_slot(q));
                        free += usize::from(is_slot(q) && self.held[q] == NONE);
                    }
                }
                let beside = self.beside[xy as usize]
                    .iter()
                    .filter(|&&t| t != NONE && self.held[t as usize] != NONE)
                    .count();
                let port = ports
                    .iter()
                    .map(|&q| 1.0 / (1.0 + far(p, q)))
                    .fold(0.0, f32::max);
                [
                    squash(demand),
                    squash(between),
                    free as f32 / near.max(1) as f32,
                    beside as f32 / 4.0,
                    port * t_left,
                    waiting,
                    taken,
                ]
            })
            .collect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::NET_LEN;

    #[test]
    fn a_net_of_zeros_changes_nothing() {
        assert_eq!(factor(net(&[0.0; NET_LEN], &[1.0; IN])), 1.0);
        assert_eq!(IN, SEEN + AHEAD + 2);
    }

    #[test]
    fn the_layout_is_rows_biases_outputs_bias() {
        let mut w = [0.0; NET_LEN];
        w[IN + 2] = 2.0; // hidden 1, input 2
        w[NET_HIDDEN * IN + 1] = 1.0; // its bias
        w[NET_HIDDEN * IN + NET_HIDDEN + 1] = 0.5; // its output weight
        w[NET_LEN - 1] = 0.25;
        let mut x = [0.0; IN];
        x[2] = 3.0;
        assert_eq!(net(&w, &x), 3.75);
    }
}
