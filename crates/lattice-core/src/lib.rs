//! Environment core for the learned lattice-surgery router.
//!
//! M1: board format, validity checks B1--B4 and board generators.
//! M2: diagrams, the router and the environment core.

pub mod audit;
pub mod board;
pub mod diagram;
pub mod env;
pub mod frame;
pub mod generate;
pub mod rng;
pub mod rollout;
pub mod router;
pub mod safety;
pub mod schedule;

pub use board::{Board, Pos, SSource, TPort, Tile, Violation};
