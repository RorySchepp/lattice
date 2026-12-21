//! Lattice Weave: a lattice-surgery spider compiler.
//!
//! Boards (format, checks B1--B4, generators), ZX diagrams, the spider
//! packer ([`place`]) and the board search that ranks boards by packing
//! ([`search`]).

pub mod board;
pub mod diagram;
pub mod fresh;
pub mod generate;
pub mod guarantee;
pub mod onepass;
pub mod place;
pub mod rng;
pub mod search;

pub use board::{Board, Pos, TPort, Tile, Violation};
