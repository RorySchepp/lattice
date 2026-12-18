//! The schedule file (format `lattice-schedule`, version 1): a finished or
//! partial run of the environment, self-contained so that [`crate::audit`]
//! can check it without the environment. See `docs/formats.md`.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::env::{Env, Event, FixHandling, Merge, PatchKind, NONE};

pub const FORMAT: &str = "lattice-schedule";
pub const VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SPatch {
    pub id: u32,
    pub kind: PatchKind,
    pub spider: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wire: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qubit: Option<u32>,
    pub tile: [u32; 2],
    pub created: u32,
    /// Step it was consumed or measured out in; absent if alive at the end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub removed: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SOpen {
    pub step: u32,
    pub spider: u32,
    pub patch: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SClose {
    pub step: u32,
    pub spider: u32,
    /// The holder measured out (by Close) or given on its last use; absent
    /// for the no-holder exception.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Schedule {
    pub format: String,
    pub version: u32,
    /// `reserved` or `external`.
    pub fixes: String,
    pub complete: bool,
    /// Steps used, `N`.
    pub steps: u32,
    /// `W * H * N`.
    pub volume: u64,
    pub board: Value,
    pub diagram: Value,
    pub patches: Vec<SPatch>,
    pub opens: Vec<SOpen>,
    pub closes: Vec<SClose>,
    pub merges: Vec<Merge>,
}

impl Schedule {
    /// Record the run so far. `diagram_json` is the diagram file the run used.
    pub fn from_env(env: &Env, diagram_json: &str) -> Result<Schedule, String> {
        let w = env.board.width as u32;
        let board: Value = serde_json::from_str(&env.board.to_json()).map_err(|e| e.to_string())?;
        let diagram: Value = serde_json::from_str(diagram_json).map_err(|e| e.to_string())?;
        let opt = |x: u32| (x != NONE).then_some(x);
        let patches = env
            .patches
            .iter()
            .enumerate()
            .map(|(i, p)| SPatch {
                id: i as u32,
                kind: p.kind,
                spider: p.spider,
                wire: opt(p.wire),
                qubit: opt(p.qubit),
                tile: [p.tile % w, p.tile / w],
                created: p.created,
                removed: (!p.alive).then_some(p.removed),
            })
            .collect();
        let mut opens = vec![];
        let mut closes = vec![];
        for e in &env.events {
            match *e {
                Event::Open {
                    step,
                    spider,
                    patch,
                } => opens.push(SOpen {
                    step,
                    spider,
                    patch,
                }),
                Event::Close {
                    step,
                    spider,
                    patch,
                } => closes.push(SClose {
                    step,
                    spider,
                    patch: opt(patch),
                }),
                _ => {}
            }
        }
        // A run cut off right after an End step may hold that step's fixes.
        let steps = if env.merges.last().is_some_and(|m| m.step == env.step) {
            env.step
        } else {
            env.steps_done()
        };
        Ok(Schedule {
            format: FORMAT.into(),
            version: VERSION,
            fixes: match env.settings.fix {
                FixHandling::Reserved => "reserved",
                FixHandling::External => "external",
            }
            .into(),
            complete: env.is_done(),
            steps,
            volume: env.board.width as u64 * env.board.height as u64 * steps as u64,
            board,
            diagram,
            patches,
            opens,
            closes,
            merges: env.merges.clone(),
        })
    }

    pub fn to_json(&self) -> String {
        crate::board::compact_leaf_arrays(
            &serde_json::to_string_pretty(self).expect("serialisable"),
        )
    }

    pub fn from_json(text: &str) -> Result<Schedule, String> {
        let s: Schedule = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if s.format != FORMAT || s.version != VERSION {
            return Err(format!("not a {FORMAT} v{VERSION} file"));
        }
        Ok(s)
    }
}
