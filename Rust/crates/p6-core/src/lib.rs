//! Percept6 core: the auditable foundation of the graded graph-matching system.
//!
//! Layers, strictly one-way: `config` -> `math` -> `model` -> `schema`.
//! This crate currently ships layer 1 (`config`) only. Every later layer takes
//! `&Config` explicitly; there is no global or mutable configuration state.

pub mod config;

pub use config::{Config, ConfigError, KeypointProfile};
