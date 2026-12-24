//! Lattice Weave: a lattice-surgery spider compiler.
//!
//! Boards (format, checks B1--B3, the family), ZX diagrams, spider orders
//! and their width ([`guarantee`]), the packer that finishes every pack
//! ([`onepass`]) and the packed volume ([`volume`]). [`api`] offers it all to
//! Python and the web page.

pub mod api;
pub mod board;
pub mod diagram;
pub mod fresh;
pub mod generate;
pub mod guarantee;
pub mod onepass;
pub mod rng;
pub mod volume;

pub use board::{Board, Pos, TPort, Tile, Violation};
