//! Independent check of a schedule against its board and diagram.
//!
//! Written separately from [`crate::env`]: it trusts nothing the environment
//! computed and re-derives every rule from the patches, opens, closes and
//! merges in the file. Rules: R1--R11 and R13 (spec, "Rules"), plus the leg
//! rules of "What a piece may touch and consume" and completeness.

use std::collections::{HashMap, HashSet};

use serde::Serialize;

use crate::board::{Board, Pos, Tile};
use crate::diagram::Diagram;
use crate::env::{Edge, Effect, MergeKind, PatchKind, Realise};
use crate::schedule::{SPatch, Schedule};

/// Where a finding is: any of the step, merge (index into `merges`), patch,
/// spider and tile (row-major index) it concerns, so a viewer can open there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Loc {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub merge: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub patch: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spider: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tile: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Finding {
    pub rule: &'static str,
    pub message: String,
    pub at: Loc,
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.rule, self.message)
    }
}

/// Audit a schedule read from a file (board and diagram are embedded).
pub fn audit_file(s: &Schedule) -> Result<Vec<Finding>, String> {
    let board = Board::from_json(&s.board.to_string())?;
    let diagram = Diagram::from_json(&s.diagram.to_string())?;
    Ok(audit(&board, &diagram, s))
}

struct A {
    out: Vec<Finding>,
    /// Location attached to the findings reported now.
    at: Loc,
}

impl A {
    fn bad(&mut self, rule: &'static str, message: String) {
        if self.out.len() < 200 {
            self.out.push(Finding {
                rule,
                message,
                at: self.at,
            });
        }
    }
}

fn xy(b: &Board, p: [u32; 2]) -> Option<usize> {
    ((p[0] as usize) < b.width && (p[1] as usize) < b.height).then(|| b.idx(Pos(p[0], p[1])))
}

fn adjacent(w: usize, a: usize, b: usize, edge: Option<Edge>) -> bool {
    let (ax, ay, bx, by) = (
        (a % w) as i64,
        (a / w) as i64,
        (b % w) as i64,
        (b / w) as i64,
    );
    let (dx, dy) = ((ax - bx).abs(), (ay - by).abs());
    match edge {
        Some(Edge::Smooth) => dx == 0 && dy == 1,
        Some(Edge::Rough) => dx == 1 && dy == 0,
        None => dx + dy == 1,
    }
}

fn edge_of(h: bool) -> Edge {
    if h {
        Edge::Rough
    } else {
        Edge::Smooth
    }
}

pub fn audit(b: &Board, d: &Diagram, s: &Schedule) -> Vec<Finding> {
    let mut a = A {
        out: vec![],
        at: Loc::default(),
    };
    let n = d.n();
    let w = b.width;
    let n_steps = s.steps;
    let fixes_reserved = s.fixes == "reserved";
    if s.fixes != "reserved" && s.fixes != "external" {
        a.bad("Format", format!("unknown fix handling {:?}", s.fixes));
    }
    if s.volume != (b.width * b.height) as u64 * n_steps as u64 {
        a.bad("Format", "volume is not W*H*N".into());
    }

    // ---------------------------------------------------------------- patches
    let p: &[SPatch] = &s.patches;
    let mut tile_of = vec![0usize; p.len()];
    for (i, pt) in p.iter().enumerate() {
        a.at = Loc {
            step: Some(pt.created),
            patch: Some(i as u32),
            spider: Some(pt.spider),
            ..Loc::default()
        };
        if pt.id as usize != i {
            a.bad("Format", format!("patch {i} has id {}", pt.id));
        }
        let Some(t) = xy(b, pt.tile) else {
            a.bad("Format", format!("patch {i} is off the board"));
            continue;
        };
        tile_of[i] = t;
        if pt.spider as usize >= n {
            a.bad("Format", format!("patch {i} names spider {}", pt.spider));
            continue;
        }
        if b.tiles[t] != Tile::Slot {
            a.bad(
                "R1",
                format!("patch {i} is on a non-slot tile {:?}", pt.tile),
            );
        }
        let is_out_tile = b.outputs.iter().any(|&o| b.idx(o) == t);
        match pt.kind {
            PatchKind::Input => {
                let q = pt.qubit.unwrap_or(u32::MAX) as usize;
                if q >= b.inputs.len()
                    || b.idx(b.inputs[q]) != t
                    || pt.created != 0
                    || d.inputs[q].0 != pt.spider
                {
                    a.bad(
                        "Format",
                        format!("input patch {i} does not match its input"),
                    );
                }
            }
            PatchKind::Output => {
                let q = pt.qubit.unwrap_or(u32::MAX) as usize;
                if q >= b.outputs.len() || b.idx(b.outputs[q]) != t || d.outputs[q].0 != pt.spider {
                    a.bad("R8", format!("output patch {i} does not match its output"));
                }
                if pt.removed.is_some() {
                    a.bad("R8", format!("output patch {i} was removed"));
                }
            }
            PatchKind::Holder | PatchKind::Copy => {
                if is_out_tile {
                    a.bad("R4", format!("patch {i} created on an output tile"));
                }
                if pt.created == 0 || pt.created > n_steps.max(1) {
                    a.bad(
                        "Format",
                        format!("patch {i} created in step {}", pt.created),
                    );
                }
                if pt.kind == PatchKind::Copy {
                    match pt.wire {
                        Some(wi) if (wi as usize) < d.wires.len() => {
                            let (x, y, _) = d.wires[wi as usize];
                            if x != pt.spider && y != pt.spider {
                                a.bad(
                                    "Format",
                                    format!("copy {i} is tagged with wire {wi} of another spider"),
                                );
                            }
                        }
                        _ => a.bad("Format", format!("copy {i} has no valid wire")),
                    }
                }
            }
        }
        if let Some(r) = pt.removed {
            if r < pt.created.max(1) {
                a.bad("Format", format!("patch {i} removed before it was created"));
            }
        }
    }
    // R1/R4: one patch per tile at a time; no creation on a slot freed in the same step.
    let mut by_tile: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, &t) in tile_of.iter().enumerate() {
        by_tile.entry(t).or_default().push(i);
    }
    for (t, mut v) in by_tile {
        v.sort_by_key(|&i| (p[i].created, p[i].id));
        for pair in v.windows(2) {
            let (x, y) = (&p[pair[0]], &p[pair[1]]);
            a.at = Loc {
                step: Some(y.created),
                patch: Some(y.id),
                tile: Some(t as u32),
                ..Loc::default()
            };
            match x.removed {
                None => a.bad(
                    "R1",
                    format!("patches {} and {} share tile {t}", x.id, y.id),
                ),
                Some(r) if y.created <= r => a.bad(
                    "R4",
                    format!(
                        "patch {} created in step {} on a tile freed in step {r}",
                        y.id, y.created
                    ),
                ),
                _ => {}
            }
        }
    }
    let alive_at =
        |i: usize, step: u32| p[i].created <= step && p[i].removed.is_none_or(|r| r >= step);

    // ------------------------------------------------------- opens and closes
    let mut created_by: Vec<u32> = vec![0; p.len()];
    for (i, pt) in p.iter().enumerate() {
        if pt.kind == PatchKind::Input {
            created_by[i] = 1;
        }
    }
    let mut holders_of: Vec<Vec<usize>> = vec![vec![]; n];
    for o in &s.opens {
        let i = o.patch as usize;
        if i >= p.len()
            || p[i].kind != PatchKind::Holder
            || p[i].spider != o.spider
            || p[i].created != o.step
        {
            a.bad(
                "Format",
                format!(
                    "open of spider {} does not match patch {}",
                    o.spider, o.patch
                ),
            );
            continue;
        }
        created_by[i] += 1;
    }
    for (i, pt) in p.iter().enumerate() {
        if pt.kind == PatchKind::Holder && (pt.spider as usize) < n {
            holders_of[pt.spider as usize].push(i);
        }
    }
    let mut close_step: Vec<Option<u32>> = vec![None; n];
    let mut close_patch: Vec<Option<u32>> = vec![None; n];
    for c in &s.closes {
        let v = c.spider as usize;
        a.at = Loc {
            step: Some(c.step),
            spider: Some(c.spider),
            patch: c.patch,
            ..Loc::default()
        };
        if v >= n {
            a.bad("Format", format!("close of spider {v}"));
            continue;
        }
        if close_step[v].is_some() {
            a.bad("Format", format!("spider {v} closed twice"));
        }
        close_step[v] = Some(c.step);
        close_patch[v] = c.patch;
        if let Some(h) = c.patch {
            let h = h as usize;
            if h >= p.len()
                || p[h].kind != PatchKind::Holder
                || p[h].spider != c.spider
                || p[h].removed != Some(c.step)
            {
                a.bad(
                    "Format",
                    format!(
                        "close of spider {v}: patch {h} is not its holder removed in step {}",
                        c.step
                    ),
                );
            }
        }
    }

    // -------------------------------------------------------------- factories
    // Stock available at the start of each step (before that step's T pieces).
    let n_ports = b.t_ports.len();
    let mut t_by_step: HashMap<(u32, u32), u32> = HashMap::new();
    let mut s_by_step: HashSet<(u32, u32)> = HashSet::new();
    let mut lane_by_step: HashSet<(u32, usize)> = HashSet::new();
    let mut touched_by_step: HashSet<(u32, usize)> = HashSet::new();

    // --------------------------------------------------------------- merges
    let mut wire_done = vec![0u32; d.wires.len()];
    let mut in_done = vec![0u32; d.inputs.len()];
    let mut out_done = vec![0u32; d.outputs.len()];
    let mut t_step: Vec<Vec<u32>> = vec![vec![]; n];
    let mut s_count = vec![0u32; n];
    let mut fix_steps: Vec<Vec<u32>> = vec![vec![]; n];
    let mut last_realise: Vec<u32> = vec![0; n];
    let mut last_merge: Vec<u32> = vec![0; n];
    let mut prev_step = 0;
    for (mi, m) in s.merges.iter().enumerate() {
        let step = m.step;
        let owner = m.owner as usize;
        a.at = Loc {
            step: Some(step),
            merge: Some(mi as u32),
            spider: Some(m.owner),
            ..Loc::default()
        };
        let tag = format!("merge {mi} (step {step}, {:?} of {})", m.kind, m.owner);
        if step < prev_step || step == 0 || step > n_steps {
            a.bad("Format", format!("{tag}: step out of order or range"));
        }
        prev_step = step;
        if owner >= n {
            a.bad("Format", format!("{tag}: no such spider"));
            continue;
        }
        last_merge[owner] = last_merge[owner].max(step);
        // R2/R3: region of free lane tiles, connected, disjoint from other merges.
        let mut region: Vec<usize> = vec![];
        for &t in &m.region {
            let t = t as usize;
            if t >= b.tiles.len() || b.tiles[t] != Tile::Lane {
                a.bad("R2", format!("{tag}: region tile {t} is not a lane"));
                continue;
            }
            if !lane_by_step.insert((step, t)) {
                a.bad("R2", format!("{tag}: lane tile {t} used twice in the step"));
            }
            region.push(t);
        }
        if region.is_empty() {
            a.bad("R2", format!("{tag}: empty region"));
            continue;
        }
        {
            let set: HashSet<usize> = region.iter().copied().collect();
            let mut seen = HashSet::from([region[0]]);
            let mut stack = vec![region[0]];
            while let Some(x) = stack.pop() {
                // The four grid neighbours that are in the region.
                let nbs = [
                    (x % w + 1 < w).then(|| x + 1),
                    (x % w > 0).then(|| x - 1),
                    Some(x + w),
                    x.checked_sub(w),
                ];
                for y in nbs.into_iter().flatten() {
                    if set.contains(&y) && seen.insert(y) {
                        stack.push(y);
                    }
                }
            }
            if seen.len() != set.len() {
                a.bad("R2", format!("{tag}: region is not connected"));
            }
        }
        let touches_region = |t: usize, e: Edge| region.iter().any(|&r| adjacent(w, t, r, Some(e)));
        // Contacts.
        let mut holder_touch = None;
        let mut consumed = vec![];
        let mut created = vec![];
        for c in &m.contacts {
            let i = c.patch as usize;
            a.at.patch = Some(c.patch);
            if i >= p.len() {
                a.bad("Format", format!("{tag}: no patch {i}"));
                continue;
            }
            if !alive_at(i, step) {
                a.bad("R5", format!("{tag}: patch {i} is not on the board"));
            }
            if !touched_by_step.insert((step, i)) {
                a.bad(
                    "R5",
                    format!("{tag}: patch {i} touched by two merges in the step"),
                );
            }
            if !touches_region(tile_of[i], c.edge) {
                a.bad(
                    "R7",
                    format!(
                        "{tag}: patch {i} does not border the region on its {:?} edge",
                        c.edge
                    ),
                );
            }
            match c.effect {
                Effect::Touch => {
                    if p[i].kind == PatchKind::Holder
                        && p[i].spider == m.owner
                        && c.edge == Edge::Smooth
                    {
                        holder_touch = Some(i);
                    } else {
                        a.bad("R7", format!("{tag}: touches patch {i}, which is not its own holder on the smooth edge"));
                    }
                }
                Effect::Consume => {
                    if p[i].removed != Some(step) {
                        a.bad(
                            "Format",
                            format!("{tag}: consumes patch {i}, not recorded as removed"),
                        );
                    }
                    consumed.push((i, c.edge));
                }
                Effect::Create => {
                    if p[i].created != step {
                        a.bad(
                            "Format",
                            format!("{tag}: creates patch {i}, not recorded as created now"),
                        );
                    }
                    created_by[i] += 1;
                    created.push((i, c.edge));
                }
            }
        }
        a.at.patch = None;
        // Ports.
        if let Some(tp) = m.t_port {
            let tp = tp as usize;
            if tp >= n_ports || !region.contains(&b.idx(b.t_ports[tp].pos)) {
                a.bad("R3", format!("{tag}: T port {tp} not in the region"));
            } else {
                *t_by_step.entry((step, tp as u32)).or_default() += 1;
            }
        }
        if let Some(ss) = m.s_source {
            let ss = ss as usize;
            if ss >= b.s_sources.len() || !region.contains(&b.idx(b.s_sources[ss].pos)) {
                a.bad("R3", format!("{tag}: S source {ss} not in the region"));
            } else if !s_by_step.insert((step, ss as u32)) {
                a.bad("R6", format!("{tag}: S source {ss} used twice in the step"));
            }
        }
        match m.kind {
            MergeKind::Split | MergeKind::Move => {
                if m.t_port.is_some() || m.s_source.is_some() || !m.realises.is_empty() {
                    a.bad("R7", format!("{tag}: carries magic or realises legs"));
                }
                if consumed.len() + usize::from(holder_touch.is_some()) != 1 || created.len() != 1 {
                    a.bad("R7", format!("{tag}: wrong contacts"));
                    continue;
                }
                let (c, ce) = created[0];
                if ce != Edge::Smooth {
                    a.bad("R7", format!("{tag}: created patch not on its smooth edge"));
                }
                if m.kind == MergeKind::Split {
                    let ok = holder_touch.is_some()
                        && p[c].kind == PatchKind::Copy
                        && p[c].spider == m.owner
                        && consumed.is_empty();
                    if !ok {
                        a.bad("R7", format!("{tag}: a split touches its holder and creates one copy of the owner"));
                    }
                } else {
                    let ok = consumed.len() == 1 && {
                        let (o, oe) = consumed[0];
                        oe == Edge::Smooth
                            && matches!(p[o].kind, PatchKind::Holder | PatchKind::Copy)
                            && p[o].kind == p[c].kind
                            && p[o].spider == p[c].spider
                            && p[o].wire == p[c].wire
                            && p[o].spider == m.owner
                    };
                    if !ok {
                        a.bad(
                            "R7",
                            format!("{tag}: a move consumes a patch and creates its like"),
                        );
                    }
                }
            }
            MergeKind::Fix => {
                if holder_touch.is_none()
                    || !consumed.is_empty()
                    || !created.is_empty()
                    || m.s_source.is_none()
                    || m.t_port.is_some()
                {
                    a.bad(
                        "R9",
                        format!("{tag}: a fix touches only its holder and one S source"),
                    );
                }
                if !fixes_reserved {
                    a.bad("R9", format!("{tag}: fix merge with external fixes"));
                }
                fix_steps[owner].push(step);
            }
            MergeKind::Piece => {
                // Legs.
                let mut items: Vec<Realise> = vec![];
                for &(i, e) in &consumed {
                    let pt = &p[i];
                    match pt.kind {
                        PatchKind::Copy => {
                            let wi = pt.wire.unwrap_or(0) as usize;
                            let (x, y, h) = d.wires[wi];
                            let other = if x == pt.spider { y } else { x };
                            if other != m.owner || e != edge_of(h) {
                                a.bad(
                                    "R7",
                                    format!("{tag}: copy {i} consumed by the wrong spider or edge"),
                                );
                            }
                            items.push(Realise::Wire(wi as u32));
                        }
                        PatchKind::Holder => {
                            let ws: Vec<u32> = d.spider_wires[owner]
                                .iter()
                                .copied()
                                .filter(|&wi| d.other(wi, m.owner) == pt.spider)
                                .collect();
                            let r = m.realises.iter().find_map(|r| match r {
                                Realise::Wire(wi) if ws.contains(wi) => Some(*wi),
                                _ => None,
                            });
                            match r {
                                Some(wi) if e == edge_of(d.wires[wi as usize].2) => {
                                    items.push(Realise::Wire(wi));
                                    if close_patch[pt.spider as usize] != Some(i as u32)
                                        || close_step[pt.spider as usize] != Some(step)
                                    {
                                        a.bad("R7", format!("{tag}: holder {i} given without closing its spider"));
                                    }
                                }
                                _ => a.bad(
                                    "R7",
                                    format!("{tag}: holder {i} given for no wire to the owner"),
                                ),
                            }
                        }
                        PatchKind::Input => {
                            let q = pt.qubit.unwrap_or(0) as usize;
                            if d.inputs[q].0 != m.owner || e != edge_of(d.inputs[q].1) {
                                a.bad(
                                    "R7",
                                    format!(
                                        "{tag}: input {q} consumed by the wrong spider or edge"
                                    ),
                                );
                            }
                            items.push(Realise::Input(q as u32));
                        }
                        PatchKind::Output => a.bad("R8", format!("{tag}: consumes an output")),
                    }
                }
                for &(i, e) in &created {
                    let pt = &p[i];
                    let q = pt.qubit.unwrap_or(0) as usize;
                    if pt.kind != PatchKind::Output
                        || d.outputs[q].0 != m.owner
                        || e != edge_of(d.outputs[q].1)
                    {
                        a.bad("R8", format!("{tag}: a piece creates only its own outputs"));
                    }
                    items.push(Realise::Output(q as u32));
                }
                let mut x = items.clone();
                let mut y = m.realises.clone();
                let key = |r: &Realise| match r {
                    Realise::Wire(w) => (0, *w),
                    Realise::Input(q) => (1, *q),
                    Realise::Output(q) => (2, *q),
                };
                x.sort_by_key(key);
                y.sort_by_key(key);
                if x != y {
                    a.bad(
                        "R7",
                        format!(
                            "{tag}: realises {:?} but its contacts give {:?}",
                            m.realises, items
                        ),
                    );
                }
                for r in &m.realises {
                    match *r {
                        Realise::Wire(wi) => {
                            let (u, v, _) = d.wires[wi as usize];
                            wire_done[wi as usize] += 1;
                            last_realise[u as usize] = last_realise[u as usize].max(step);
                            last_realise[v as usize] = last_realise[v as usize].max(step);
                        }
                        Realise::Input(q) => {
                            in_done[q as usize] += 1;
                            last_realise[owner] = last_realise[owner].max(step);
                        }
                        Realise::Output(q) => {
                            out_done[q as usize] += 1;
                            last_realise[owner] = last_realise[owner].max(step);
                        }
                    }
                }
                if m.realises.is_empty() && m.t_port.is_none() && m.s_source.is_none() {
                    a.bad("R7", format!("{tag}: a piece with nothing in it"));
                }
                if m.t_port.is_some() {
                    if !d.needs_t(m.owner) {
                        a.bad(
                            "R11",
                            format!("{tag}: T state for a spider that needs none"),
                        );
                    }
                    if holder_touch.is_none() {
                        a.bad("R7", format!("{tag}: T piece without the holder"));
                    }
                    t_step[owner].push(step);
                    // R10.
                    for &sp in &d.r10_preds[owner] {
                        if close_step[sp as usize].is_none_or(|c| c >= step) {
                            a.bad("R10", format!("{tag}: T piece before spider {sp} closed"));
                        }
                    }
                }
                if m.s_source.is_some() {
                    if !d.needs_s(m.owner) {
                        a.bad(
                            "R11",
                            format!("{tag}: S state for a spider that needs none"),
                        );
                    }
                    s_count[owner] += 1;
                }
                if holder_touch.is_none() {
                    // No-holder exception: this piece completes the spider.
                    let complete = close_step[owner] == Some(step)
                        && close_patch[owner].is_none()
                        && m.realises.len() == d.legs(m.owner)
                        && !d.needs_t(m.owner)
                        && (!d.needs_s(m.owner) || m.s_source.is_some());
                    if !complete {
                        a.bad(
                            "R7",
                            format!(
                                "{tag}: piece without a holder that does not complete its spider"
                            ),
                        );
                    }
                }
            }
        }
        if let Some(h) = holder_touch {
            if close_step[owner].is_some_and(|c| step > c) {
                a.bad(
                    "R7",
                    format!("{tag}: touches holder {h} after its spider closed"),
                );
            }
        }
    }

    // R6: T port use and stock.
    for (tp, port) in b.t_ports.iter().enumerate() {
        let (mut stock, mut timer) = (port.initial_stock, port.rate);
        for step in 1..=n_steps {
            a.at = Loc {
                step: Some(step),
                tile: Some(b.idx(port.pos) as u32),
                ..Loc::default()
            };
            let used = t_by_step.get(&(step, tp as u32)).copied().unwrap_or(0);
            if used > 1 {
                a.bad(
                    "R6",
                    format!("T port {tp} used {used} times in step {step}"),
                );
            }
            if used > stock {
                a.bad("R6", format!("T port {tp} has no stock in step {step}"));
            }
            stock = stock.saturating_sub(used);
            timer = timer.saturating_sub(1);
            if timer == 0 {
                stock = (stock + 1).min(port.storage);
                timer = port.rate;
            }
        }
    }

    // Patch creation accounting.
    a.at = Loc::default();
    for (i, &c) in created_by.iter().enumerate() {
        if c != 1 {
            a.at = Loc {
                step: Some(p[i].created),
                patch: Some(i as u32),
                ..Loc::default()
            };
            a.bad("Format", format!("patch {i} created {c} times"));
        }
    }

    // Completeness and per-spider rules.
    a.at = Loc::default();
    if s.complete {
        for (wi, &c) in wire_done.iter().enumerate() {
            if c != 1 {
                a.bad("R7", format!("wire {wi} realised {c} times"));
            }
        }
        for (q, &c) in in_done.iter().enumerate() {
            if c != 1 {
                a.bad("R8", format!("input {q} consumed {c} times"));
            }
        }
        for (q, &c) in out_done.iter().enumerate() {
            if c != 1 {
                a.bad("R8", format!("output {q} created {c} times"));
            }
        }
    } else {
        for (wi, &c) in wire_done.iter().enumerate() {
            if c > 1 {
                a.bad("R7", format!("wire {wi} realised {c} times"));
            }
        }
    }
    for v in 0..n {
        let vs = v as u32;
        a.at = Loc {
            step: close_step[v],
            spider: Some(vs),
            ..Loc::default()
        };
        if t_step[v].len() > 1 || s_count[v] > 1 {
            a.bad("R11", format!("spider {v} has more than one T or S state"));
        }
        if fixes_reserved {
            let want: Vec<u32> = t_step[v].iter().map(|t| t + 1).collect();
            let complete_enough = s.complete || want.iter().all(|&f| f <= n_steps);
            if complete_enough && fix_steps[v] != want {
                a.bad(
                    "R9",
                    format!(
                        "spider {v}: T pieces in {:?} but fixes in {:?}",
                        t_step[v], fix_steps[v]
                    ),
                );
            }
        }
        match close_step[v] {
            None => {
                if s.complete {
                    a.bad("Format", format!("spider {v} never closed"));
                }
            }
            Some(c) => {
                if last_realise[v] > c || last_merge[v] > c {
                    a.bad(
                        "R7",
                        format!("spider {v} closed in step {c} before its last merge"),
                    );
                }
                if d.needs_t(vs) && t_step[v].is_empty() || d.needs_s(vs) && s_count[v] == 0 {
                    a.bad("R11", format!("spider {v} closed without its T or S state"));
                }
                if fix_steps[v].iter().any(|&f| f >= c) {
                    a.bad(
                        "R9",
                        format!("spider {v} closed in step {c}, not after its fix"),
                    );
                }
                if !d.is_output[v] {
                    for &sp in &d.r13_preds[v] {
                        if close_step[sp as usize].is_none_or(|cs| cs >= c) {
                            a.bad(
                                "R13",
                                format!("spider {v} closed in step {c} before spider {sp}"),
                            );
                        }
                    }
                }
            }
        }
        // Every leg item of a closed spider is realised by then.
        if let Some(c) = close_step[v] {
            if s.complete || c < n_steps {
                for &wi in &d.spider_wires[v] {
                    if wire_done[wi as usize] == 0 {
                        a.bad("R7", format!("spider {v} closed with wire {wi} unrealised"));
                    }
                }
            }
        }
        // Holders: one at a time, all gone at the end.
        let mut hs: Vec<usize> = holders_of[v].clone();
        hs.sort_by_key(|&i| p[i].created);
        for pair in hs.windows(2) {
            if p[pair[0]].removed.is_none_or(|r| r > p[pair[1]].created) {
                a.bad("Format", format!("spider {v} has two holders at once"));
            }
        }
        if s.complete && hs.iter().any(|&i| p[i].removed.is_none()) {
            a.bad(
                "Format",
                format!("spider {v} still has a holder at the end"),
            );
        }
    }
    if s.complete
        && p.iter()
            .any(|pt| pt.kind == PatchKind::Copy && pt.removed.is_none())
    {
        a.bad("Format", "copies left on the board at the end".into());
    }
    a.out
}
