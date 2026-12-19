//! Boards: the file format and the validity checks B1--B4 (spec, Section "Board").
//!
//! Coordinates are `(x, y)` with `x` to the right and `y` counted downward,
//! tiles stored row-major. A board file is JSON; see `docs/formats.md`.

use std::collections::{HashSet, VecDeque};
use std::fmt;

use serde::{Deserialize, Serialize};

pub const FORMAT: &str = "lattice-board";
pub const VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tile {
    Slot,
    Lane,
    Dead,
}

impl Tile {
    pub fn to_char(self) -> char {
        match self {
            Tile::Slot => 'S',
            Tile::Lane => '.',
            Tile::Dead => '#',
        }
    }

    pub fn from_char(c: char) -> Option<Tile> {
        match c {
            'S' => Some(Tile::Slot),
            '.' => Some(Tile::Lane),
            '#' => Some(Tile::Dead),
            _ => None,
        }
    }
}

/// A tile position, serialised as `[x, y]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Pos(pub u32, pub u32);

impl Pos {
    pub fn x(self) -> usize {
        self.0 as usize
    }
    pub fn y(self) -> usize {
        self.1 as usize
    }
}

impl fmt::Display for Pos {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.0, self.1)
    }
}

/// A T port: a lane tile on the board's edge where a factory outside the board
/// delivers T states. One state every `rate` steps, at most `storage` held.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TPort {
    pub pos: Pos,
    pub rate: u32,
    pub storage: u32,
    pub initial_stock: u32,
}

impl TPort {
    /// Free magic: one T state per step.
    pub fn free_magic(pos: Pos) -> TPort {
        TPort {
            pos,
            rate: 1,
            storage: 1,
            initial_stock: 1,
        }
    }
}

/// An S source: one S state per step through its port (a lane tile).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SSource {
    pub pos: Pos,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Board {
    pub name: Option<String>,
    pub width: usize,
    pub height: usize,
    pub tiles: Vec<Tile>,
    pub inputs: Vec<Pos>,
    pub outputs: Vec<Pos>,
    pub t_ports: Vec<TPort>,
    pub s_sources: Vec<SSource>,
}

/// Which rule a violation breaks. `Format` covers malformed files.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rule {
    Format,
    B1,
    B2,
    B3,
    B4,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Violation {
    pub rule: Rule,
    pub message: String,
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.rule, self.message)
    }
}

impl Board {
    /// A board of one tile type everywhere, with no inputs, outputs or ports.
    pub fn filled(width: usize, height: usize, tile: Tile) -> Board {
        Board {
            name: None,
            width,
            height,
            tiles: vec![tile; width * height],
            inputs: vec![],
            outputs: vec![],
            t_ports: vec![],
            s_sources: vec![],
        }
    }

    pub fn in_bounds(&self, x: i64, y: i64) -> bool {
        x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height
    }

    pub fn idx(&self, p: Pos) -> usize {
        p.y() * self.width + p.x()
    }

    pub fn tile(&self, p: Pos) -> Tile {
        self.tiles[self.idx(p)]
    }

    pub fn set(&mut self, p: Pos, t: Tile) {
        let i = self.idx(p);
        self.tiles[i] = t;
    }

    /// Tile at signed coordinates, `None` outside the board.
    pub fn get(&self, x: i64, y: i64) -> Option<Tile> {
        self.in_bounds(x, y)
            .then(|| self.tiles[y as usize * self.width + x as usize])
    }

    pub fn is_lane(&self, x: i64, y: i64) -> bool {
        self.get(x, y) == Some(Tile::Lane)
    }

    pub fn on_edge(&self, p: Pos) -> bool {
        p.x() == 0 || p.y() == 0 || p.x() + 1 == self.width || p.y() + 1 == self.height
    }

    pub fn count(&self, t: Tile) -> usize {
        self.tiles.iter().filter(|&&x| x == t).count()
    }

    /// Bounding-box area W x H, the factor of the volume that the board fixes.
    pub fn area(&self) -> usize {
        self.width * self.height
    }

    /// Slots that are not reserved output tiles: `S` in the reserve test.
    pub fn free_slot_capacity(&self) -> usize {
        let outs: HashSet<Pos> = self.outputs.iter().copied().collect();
        (0..self.height)
            .flat_map(|y| (0..self.width).map(move |x| Pos(x as u32, y as u32)))
            .filter(|p| self.tile(*p) == Tile::Slot && !outs.contains(p))
            .count()
    }

    /// Check B1--B4 (and that the board is well formed). Empty means valid.
    pub fn validate(&self) -> Vec<Violation> {
        let mut v = Vec::new();
        let mut bad = |rule, message: String| v.push(Violation { rule, message });

        if self.width == 0 || self.height == 0 {
            bad(Rule::Format, "width and height must be at least 1".into());
            return v;
        }
        if self.tiles.len() != self.width * self.height {
            bad(
                Rule::Format,
                format!(
                    "{} tiles for a {}x{} board",
                    self.tiles.len(),
                    self.width,
                    self.height
                ),
            );
            return v;
        }
        let all_pos = self
            .inputs
            .iter()
            .chain(&self.outputs)
            .chain(self.t_ports.iter().map(|t| &t.pos))
            .chain(self.s_sources.iter().map(|s| &s.pos));
        let mut oob = false;
        for p in all_pos {
            if p.x() >= self.width || p.y() >= self.height {
                bad(
                    Rule::Format,
                    format!(
                        "position {p} is outside the {}x{} board",
                        self.width, self.height
                    ),
                );
                oob = true;
            }
        }
        for (i, t) in self.t_ports.iter().enumerate() {
            if t.rate == 0 || t.storage == 0 {
                bad(
                    Rule::Format,
                    format!("T port {i}: rate and storage must be at least 1"),
                );
            }
            if t.initial_stock > t.storage {
                bad(
                    Rule::Format,
                    format!(
                        "T port {i}: initial stock {} exceeds storage {}",
                        t.initial_stock, t.storage
                    ),
                );
            }
        }
        if oob {
            return v;
        }

        // B1: lane tiles connected through shared sides.
        let lanes: Vec<usize> = (0..self.tiles.len())
            .filter(|&i| self.tiles[i] == Tile::Lane)
            .collect();
        if lanes.is_empty() {
            bad(Rule::B1, "the board has no lane tiles".into());
        } else {
            let mut seen = vec![false; self.tiles.len()];
            let mut q = VecDeque::from([lanes[0]]);
            seen[lanes[0]] = true;
            let mut reached = 1;
            while let Some(i) = q.pop_front() {
                let (x, y) = ((i % self.width) as i64, (i / self.width) as i64);
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let (nx, ny) = (x + dx, y + dy);
                    if self.is_lane(nx, ny) {
                        let j = ny as usize * self.width + nx as usize;
                        if !seen[j] {
                            seen[j] = true;
                            reached += 1;
                            q.push_back(j);
                        }
                    }
                }
            }
            if reached != lanes.len() {
                let first = lanes.iter().find(|&&i| !seen[i]).unwrap();
                bad(
                    Rule::B1,
                    format!(
                        "lane tiles are not connected: {} of {} reachable; e.g. ({}, {}) is cut off",
                        reached,
                        lanes.len(),
                        first % self.width,
                        first / self.width
                    ),
                );
            }
        }

        // B2: every slot has a lane above or below, and a lane left or right.
        for y in 0..self.height as i64 {
            for x in 0..self.width as i64 {
                if self.get(x, y) != Some(Tile::Slot) {
                    continue;
                }
                let vert = self.is_lane(x, y - 1) || self.is_lane(x, y + 1);
                let horiz = self.is_lane(x - 1, y) || self.is_lane(x + 1, y);
                if !vert {
                    bad(
                        Rule::B2,
                        format!(
                            "slot ({x}, {y}) has no lane above or below (smooth edges unreachable)"
                        ),
                    );
                }
                if !horiz {
                    bad(
                        Rule::B2,
                        format!(
                            "slot ({x}, {y}) has no lane left or right (rough edges unreachable)"
                        ),
                    );
                }
            }
        }

        // B3: ports are lane tiles; T ports on the edge.
        for (i, t) in self.t_ports.iter().enumerate() {
            if self.tile(t.pos) != Tile::Lane {
                bad(
                    Rule::B3,
                    format!("T port {i} at {} is not a lane tile", t.pos),
                );
            }
            if !self.on_edge(t.pos) {
                bad(
                    Rule::B3,
                    format!("T port {i} at {} is not on the board's edge", t.pos),
                );
            }
        }
        for (i, s) in self.s_sources.iter().enumerate() {
            if self.tile(s.pos) != Tile::Lane {
                bad(
                    Rule::B3,
                    format!("S source {i} at {} is not a lane tile", s.pos),
                );
            }
        }

        // B4: inputs and outputs are slots, all distinct.
        let mut seen = HashSet::new();
        for (kind, list) in [("input", &self.inputs), ("output", &self.outputs)] {
            for (q, p) in list.iter().enumerate() {
                if self.tile(*p) != Tile::Slot {
                    bad(Rule::B4, format!("{kind} {q} at {p} is not a slot"));
                }
                if !seen.insert(*p) {
                    bad(
                        Rule::B4,
                        format!("{kind} {q} at {p} coincides with another input or output tile"),
                    );
                }
            }
        }
        v
    }

    pub fn is_valid(&self) -> bool {
        self.validate().is_empty()
    }

    /// ASCII picture: `S` slot, `.` lane, `#` dead, `I`/`O` input/output
    /// tiles, `T` T port, `s` S source.
    pub fn render(&self) -> String {
        let mut grid: Vec<Vec<char>> = (0..self.height)
            .map(|y| {
                (0..self.width)
                    .map(|x| self.tiles[y * self.width + x].to_char())
                    .collect()
            })
            .collect();
        let mut put = |p: Pos, c: char| {
            if p.x() < self.width && p.y() < self.height {
                grid[p.y()][p.x()] = c
            }
        };
        self.inputs.iter().for_each(|&p| put(p, 'I'));
        self.outputs.iter().for_each(|&p| put(p, 'O'));
        self.s_sources.iter().for_each(|s| put(s.pos, 's'));
        self.t_ports.iter().for_each(|t| put(t.pos, 'T'));
        grid.into_iter()
            .map(|r| r.into_iter().collect::<String>() + "\n")
            .collect()
    }

    // ------------------------------------------------------------- JSON

    pub fn to_json(&self) -> String {
        let f = BoardFile {
            format: FORMAT.into(),
            version: VERSION,
            name: self.name.clone(),
            width: self.width,
            height: self.height,
            tiles: (0..self.height)
                .map(|y| {
                    (0..self.width)
                        .map(|x| self.tiles[y * self.width + x].to_char())
                        .collect()
                })
                .collect(),
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
            t_ports: self.t_ports.clone(),
            s_sources: self.s_sources.clone(),
        };
        compact_leaf_arrays(&serde_json::to_string_pretty(&f).expect("board serialises"))
    }

    pub fn from_json(text: &str) -> Result<Board, String> {
        let f: BoardFile =
            serde_json::from_str(text).map_err(|e| format!("not a board file: {e}"))?;
        if f.format != FORMAT || f.version != VERSION {
            return Err(format!(
                "expected format {FORMAT:?} version {VERSION}, got {:?} version {}",
                f.format, f.version
            ));
        }
        if f.tiles.len() != f.height {
            return Err(format!(
                "{} tile rows for height {}",
                f.tiles.len(),
                f.height
            ));
        }
        let mut tiles = Vec::with_capacity(f.width * f.height);
        for (y, row) in f.tiles.iter().enumerate() {
            if row.chars().count() != f.width {
                return Err(format!(
                    "tile row {y} has {} tiles, width is {}",
                    row.chars().count(),
                    f.width
                ));
            }
            for (x, c) in row.chars().enumerate() {
                tiles.push(
                    Tile::from_char(c)
                        .ok_or_else(|| format!("tile ({x}, {y}): unknown character {c:?}"))?,
                );
            }
        }
        Ok(Board {
            name: f.name,
            width: f.width,
            height: f.height,
            tiles,
            inputs: f.inputs,
            outputs: f.outputs,
            t_ports: f.t_ports,
            s_sources: f.s_sources,
        })
    }
}

/// Put arrays that hold no arrays or objects (such as `[x, y]`) on one line.
pub fn compact_leaf_arrays(pretty: &str) -> String {
    let b = pretty.as_bytes();
    let mut out = String::with_capacity(pretty.len());
    let mut i = 0;
    let mut in_str = false;
    while i < b.len() {
        let c = b[i] as char;
        if in_str {
            out.push(c);
            if c == '\\' && i + 1 < b.len() {
                out.push(b[i + 1] as char);
                i += 1;
            } else if c == '"' {
                in_str = false;
            }
        } else if c == '"' {
            in_str = true;
            out.push(c);
        } else if c == '[' {
            // Find the matching ']' if nothing nested or quoted lies between.
            let rest = &pretty[i + 1..];
            match rest.find(['[', ']', '{', '"']) {
                Some(j) if rest.as_bytes()[j] == b']' => {
                    let inner: Vec<&str> = rest[..j]
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .collect();
                    out.push('[');
                    out.push_str(&inner.join(", "));
                    out.push(']');
                    i += j + 2;
                    continue;
                }
                _ => out.push(c),
            }
        } else {
            out.push(c);
        }
        i += 1;
    }
    out
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BoardFile {
    format: String,
    version: u32,
    #[serde(default)]
    name: Option<String>,
    width: usize,
    height: usize,
    tiles: Vec<String>,
    inputs: Vec<Pos>,
    outputs: Vec<Pos>,
    t_ports: Vec<TPort>,
    s_sources: Vec<SSource>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 5x3 column layout: slots at even columns of the top and bottom rows.
    fn small() -> Board {
        let mut b = Board::filled(5, 3, Tile::Lane);
        for x in [0, 2, 4] {
            b.set(Pos(x, 0), Tile::Slot);
            b.set(Pos(x, 2), Tile::Slot);
        }
        b.inputs = vec![Pos(0, 0)];
        b.outputs = vec![Pos(4, 2)];
        b.t_ports = vec![TPort::free_magic(Pos(0, 1))];
        b.s_sources = vec![SSource { pos: Pos(4, 1) }];
        b
    }

    fn rules(b: &Board) -> Vec<Rule> {
        let mut r: Vec<Rule> = b.validate().into_iter().map(|v| v.rule).collect();
        r.dedup();
        r
    }

    #[test]
    fn small_board_is_valid() {
        assert_eq!(small().validate(), vec![]);
    }

    #[test]
    fn b1_disconnected_lanes() {
        let mut b = small();
        b.set(Pos(1, 1), Tile::Dead);
        b.set(Pos(3, 1), Tile::Dead);
        // (2, 1) is now an island; (1,0),(3,0)... are still joined to others?
        assert!(rules(&b).contains(&Rule::B1));
    }

    #[test]
    fn b1_no_lanes() {
        let b = Board::filled(2, 2, Tile::Slot);
        assert!(rules(&b).contains(&Rule::B1));
    }

    #[test]
    fn b2_slot_without_vertical_lane() {
        let mut b = small();
        b.set(Pos(2, 1), Tile::Dead);
        let v = b.validate();
        assert!(
            v.iter()
                .any(|v| v.rule == Rule::B2 && v.message.contains("above or below")),
            "{v:?}"
        );
    }

    #[test]
    fn b2_slot_without_horizontal_lane() {
        let mut b = small();
        b.set(Pos(1, 0), Tile::Slot);
        b.set(Pos(3, 0), Tile::Slot);
        let v = b.validate();
        assert!(
            v.iter()
                .any(|v| v.rule == Rule::B2 && v.message.contains("left or right")),
            "{v:?}"
        );
    }

    #[test]
    fn b3_t_port_not_on_edge() {
        let mut b = Board::filled(5, 5, Tile::Lane);
        b.t_ports = vec![TPort::free_magic(Pos(2, 2))];
        assert_eq!(rules(&b), vec![Rule::B3]);
    }

    #[test]
    fn b3_port_on_slot() {
        let mut b = small();
        b.s_sources[0].pos = Pos(2, 0);
        assert_eq!(rules(&b), vec![Rule::B3]);
        let mut b = small();
        b.t_ports[0].pos = Pos(0, 0);
        assert_eq!(rules(&b), vec![Rule::B3]);
    }

    #[test]
    fn b4_input_on_lane_and_shared_tiles() {
        let mut b = small();
        b.inputs.push(Pos(1, 1));
        assert_eq!(rules(&b), vec![Rule::B4]);
        let mut b = small();
        b.outputs = vec![Pos(0, 0)];
        assert_eq!(rules(&b), vec![Rule::B4]);
        let mut b = small();
        b.outputs = vec![Pos(4, 2), Pos(4, 2)];
        assert_eq!(rules(&b), vec![Rule::B4]);
    }

    #[test]
    fn format_errors() {
        let mut b = small();
        b.inputs.push(Pos(9, 9));
        assert_eq!(rules(&b), vec![Rule::Format]);
        let mut b = small();
        b.t_ports[0].initial_stock = 2;
        assert!(rules(&b).contains(&Rule::Format));
        let mut b = small();
        b.t_ports[0].rate = 0;
        assert!(rules(&b).contains(&Rule::Format));
    }

    #[test]
    fn json_round_trip() {
        let mut b = small();
        b.name = Some("small".into());
        b.set(Pos(2, 1), Tile::Lane);
        let text = b.to_json();
        assert_eq!(Board::from_json(&text).unwrap(), b);
    }

    #[test]
    fn json_keeps_positions_on_one_line() {
        let text = small().to_json();
        assert!(text.contains("\"inputs\": [\n    [0, 0]\n  ]"), "{text}");
        assert!(text.contains("\"pos\": [0, 1]"), "{text}");
        assert!(text.contains("\"S.S.S\""), "{text}");
    }

    #[test]
    fn json_rejects_bad_files() {
        let good = small().to_json();
        assert!(Board::from_json(&good.replace("\"S.S.S\"", "\"S.X.S\""))
            .unwrap_err()
            .contains("unknown character"));
        assert!(Board::from_json(&good.replace("\"S.S.S\"", "\"S.S\""))
            .unwrap_err()
            .contains("width"));
        assert!(Board::from_json(&good.replace("lattice-board", "other"))
            .unwrap_err()
            .contains("expected format"));
        assert!(Board::from_json(&good.replace("\"width\"", "\"extra\": 1, \"width\"")).is_err());
    }

    #[test]
    fn render_marks_everything() {
        let r = small().render();
        assert_eq!(r, "I.S.S\nT...s\nS.S.O\n");
    }

    #[test]
    fn free_slot_capacity_excludes_outputs() {
        assert_eq!(small().free_slot_capacity(), 5);
    }
}
