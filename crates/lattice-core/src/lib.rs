//! Environment core for the learned lattice-surgery router.
//!
//! M1: board format, validity checks B1--B4 and board generators.
//! M2: diagrams, the router and the environment core.
//! M4: the fallback and R12. M6: the baseline heuristic and board search.

pub mod audit;
pub mod board;
pub mod diagram;
pub mod env;
pub mod frame;
pub mod generate;
pub mod heuristic;
pub mod place;
pub mod rng;
pub mod rollout;
pub mod router;
pub mod safety;
pub mod schedule;
pub mod search;

pub use board::{Board, Pos, SSource, TPort, Tile, Violation};
