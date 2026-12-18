//! The fixed router (spec, "Environment speed: Routing").
//!
//! A merge region must contain, for each *terminal*, one of the terminal's
//! candidate lane tiles (a contact tile beside a patch, or a port tile). The
//! router grows the region one terminal at a time: a breadth-first search
//! from the region built so far to the nearest candidate of the next
//! terminal, stopping at the first one reached. Searches use stamped scratch
//! arrays, so nothing is cleared or allocated per search.

use std::collections::VecDeque;

pub struct Router {
    w: usize,
    seen: Vec<u32>,
    prev: Vec<u32>,
    target: Vec<u32>,
    in_region: Vec<u32>,
    stamp: u32,
    queue: VecDeque<u32>,
    /// Tiles reached by the last search (filled only when it fails).
    pub explored: Vec<u32>,
}

pub const NONE: u32 = u32::MAX;

/// A routed region: its tiles, and the candidate chosen for each terminal.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Route {
    pub tiles: Vec<u32>,
    pub chosen: Vec<u32>,
}

impl Router {
    pub fn new(width: usize, height: usize) -> Router {
        let n = width * height;
        Router {
            w: width,
            seen: vec![0; n],
            prev: vec![NONE; n],
            target: vec![0; n],
            in_region: vec![0; n],
            stamp: 0,
            queue: VecDeque::with_capacity(n),
            explored: Vec::new(),
        }
    }

    fn bump(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.seen.fill(0);
            self.target.fill(0);
            self.in_region.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }

    /// Route a connected region through tiles where `free(tile)` holds,
    /// touching one candidate of every terminal. Candidates that are not free
    /// are ignored. Returns `None` if some terminal cannot be reached.
    pub fn route(&mut self, terminals: &[Vec<u32>], free: &dyn Fn(u32) -> bool) -> Option<Route> {
        if terminals.is_empty() {
            return Some(Route::default());
        }
        let n = self.seen.len();
        self.explored.clear();
        let region_stamp = self.bump();
        let mut tiles: Vec<u32> = Vec::new();
        let mut chosen = Vec::with_capacity(terminals.len());

        // First terminal: start from the candidate nearest the second
        // terminal, found by the first search below. With one terminal, take
        // its first free candidate.
        let first: Vec<u32> = terminals[0].iter().copied().filter(|&t| free(t)).collect();
        if first.is_empty() {
            return None;
        }
        if terminals.len() == 1 {
            self.in_region[first[0] as usize] = region_stamp;
            return Some(Route {
                tiles: vec![first[0]],
                chosen: vec![first[0]],
            });
        }

        for (i, term) in terminals.iter().enumerate().skip(1) {
            // Already touching this terminal?
            if i > 1 {
                if let Some(&t) = term
                    .iter()
                    .find(|&&t| self.in_region[t as usize] == region_stamp)
                {
                    chosen.push(t);
                    continue;
                }
            }
            let s = self.bump();
            let mut any_target = false;
            for &t in term {
                if free(t) {
                    self.target[t as usize] = s;
                    any_target = true;
                }
            }
            if !any_target {
                return None;
            }
            self.queue.clear();
            let sources: &[u32] = if i == 1 { &first } else { &tiles };
            // `explored` records everything this search reaches; it is kept
            // only if the search fails.
            self.explored.clear();
            for &t in sources {
                self.seen[t as usize] = s;
                self.prev[t as usize] = NONE;
                self.queue.push_back(t);
                self.explored.push(t);
            }
            let mut hit = NONE;
            while let Some(t) = self.queue.pop_front() {
                if self.target[t as usize] == s {
                    hit = t;
                    break;
                }
                let (x, y) = (t as usize % self.w, t as usize / self.w);
                let mut visit = |nb: usize| {
                    if self.seen[nb] != s && free(nb as u32) {
                        self.seen[nb] = s;
                        self.prev[nb] = t;
                        self.queue.push_back(nb as u32);
                        self.explored.push(nb as u32);
                    }
                };
                if x + 1 < self.w {
                    visit(t as usize + 1);
                }
                if x > 0 {
                    visit(t as usize - 1);
                }
                if t as usize + self.w < n {
                    visit(t as usize + self.w);
                }
                if y > 0 {
                    visit(t as usize - self.w);
                }
            }
            if hit == NONE {
                return None;
            }
            // Walk back to the source, adding the path to the region.
            let mut cur = hit;
            let mut start = hit;
            while cur != NONE {
                if self.in_region[cur as usize] != region_stamp {
                    self.in_region[cur as usize] = region_stamp;
                    tiles.push(cur);
                }
                start = cur;
                cur = self.prev[cur as usize];
            }
            if i == 1 {
                chosen.push(start);
            }
            chosen.push(hit);
        }
        self.explored.clear();
        Some(Route { tiles, chosen })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(rows: &[&str]) -> (usize, Vec<bool>) {
        let w = rows[0].len();
        (
            w,
            rows.iter()
                .flat_map(|r| r.chars().map(|c| c == '.'))
                .collect(),
        )
    }

    #[test]
    fn routes_around_blocked_tiles() {
        let (w, free) = grid(&["....", ".##.", "...."]);
        let mut r = Router::new(w, 3);
        let route = r.route(&[vec![4], vec![7]], &|t| free[t as usize]).unwrap();
        // From (0,1) to (3,1) around the wall: 6 tiles.
        assert_eq!(route.tiles.len(), 6);
        assert_eq!(route.chosen, vec![4, 7]);
    }

    #[test]
    fn grows_onto_the_region_built_so_far() {
        let (w, free) = grid(&[".....", ".....", "....."]);
        let mut r = Router::new(w, 3);
        // Terminals: left end, right end, then middle of the bottom row.
        let route = r
            .route(&[vec![5], vec![9], vec![12]], &|t| free[t as usize])
            .unwrap();
        assert_eq!(route.tiles.len(), 6, "{route:?}");
        assert!(route.tiles.contains(&12));
    }

    #[test]
    fn terminal_already_in_region_costs_nothing() {
        let (w, free) = grid(&["....."]);
        let mut r = Router::new(w, 1);
        let route = r
            .route(&[vec![0], vec![4], vec![2]], &|t| free[t as usize])
            .unwrap();
        assert_eq!(route.tiles.len(), 5);
        assert_eq!(route.chosen, vec![0, 4, 2]);
    }

    #[test]
    fn unreachable_and_unfree_terminals_fail() {
        let (w, free) = grid(&["..#.."]);
        let mut r = Router::new(w, 1);
        assert!(r
            .route(&[vec![0], vec![4]], &|t| free[t as usize])
            .is_none());
        assert!(r
            .route(&[vec![2], vec![0]], &|t| free[t as usize])
            .is_none());
    }

    #[test]
    fn picks_nearest_of_several_candidates() {
        let (w, free) = grid(&["........"]);
        let mut r = Router::new(w, 1);
        let route = r
            .route(&[vec![3], vec![0, 7, 5]], &|t| free[t as usize])
            .unwrap();
        assert_eq!(route.chosen, vec![3, 5]);
        assert_eq!(route.tiles.len(), 3);
    }
}
