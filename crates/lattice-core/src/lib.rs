//! Environment core for the learned lattice-surgery router.
//!
//! M1: board format, validity checks B1--B4 and board generators.

pub mod board;
pub mod generate;
pub mod rng;

pub use board::{Board, Pos, SSource, TPort, Tile, Violation};
