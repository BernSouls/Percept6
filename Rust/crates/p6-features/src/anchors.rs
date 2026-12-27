//! Anchor namespace helpers (`lenses/_anchors.py`).
//!
//! An anchor is meaningful only inside the band of the layer that minted it.
//! The bands are disjoint: field-tiling region ids `0..base`, peak anchors
//! `base + i`, chain anchors `base + chain_offset + k`, corner anchors
//! `base + corner_offset + k`. This module resolves anchor lookups through the
//! producer's namespace and counts hits/misses per consumer.
//!
//! Python keeps the counters in a module-level `ANCHOR_RESOLUTION` dict; here
//! the caller passes an explicit `&mut AnchorResolution`, so there is no global
//! mutable state.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use p6_core::config::FeaturesParams;

/// A canonical anchor value.
///
/// `Typed` is the canonical 4-tuple role anchor `(id, surface, region, label)`.
/// Only that shape is unwrapped to its `id` by [`typed_anchor_key`]; `Keypoint`
/// and `Segment` are themselves map keys and stay unchanged.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Anchor {
    /// A plain integer anchor (region id, peak anchor, chain anchor, ...).
    Int(i64),
    /// Canonical 4-tuple role anchor `(id, surface, region, label)`.
    Typed {
        /// Unwrapped anchor id (first tuple element).
        id: i64,
        /// Surface id.
        surface: i64,
        /// Region id.
        region: i64,
        /// Label.
        label: i64,
    },
    /// Keypoint anchor key `("kp", ...)`.
    Keypoint(String, i64, i64),
    /// Segment anchor key `(u, idx)`.
    Segment(i64, i64),
}

/// Position of each anchor: `(x, y)`.
pub type AnchorPositions = BTreeMap<Anchor, [f64; 2]>;

/// A detection that can be resolved by its `alpha` anchor and may carry `rho`
/// member roles.
pub trait AnchorDetection {
    /// The detection's own anchor, if any.
    fn alpha(&self) -> Option<&Anchor>;
    /// Named role targets (`(role_name, anchor)`), in order.
    fn rho(&self) -> &[(String, Anchor)] {
        &[]
    }
}

impl<T: AnchorDetection + ?Sized> AnchorDetection for &T {
    fn alpha(&self) -> Option<&Anchor> {
        (**self).alpha()
    }
    fn rho(&self) -> &[(String, Anchor)] {
        (**self).rho()
    }
}

impl<T: AnchorDetection + ?Sized> AnchorDetection for Box<T> {
    fn alpha(&self) -> Option<&Anchor> {
        (**self).alpha()
    }
    fn rho(&self) -> &[(String, Anchor)] {
        (**self).rho()
    }
}

/// Hit and miss counts for one consumer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsumerCounts {
    /// Lookups that resolved.
    pub hit: usize,
    /// Lookups that did not resolve.
    pub miss: usize,
}

/// Explicit replacement for the Python module-level `ANCHOR_RESOLUTION` dict:
/// hits and misses per consumer name.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnchorResolution {
    /// Counts keyed by consumer name.
    pub counts: BTreeMap<String, ConsumerCounts>,
}

impl AnchorResolution {
    /// Empty resolution table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one lookup result for `name`.
    pub fn count(&mut self, name: &str, hit: bool) {
        let entry = self.counts.entry(name.to_string()).or_default();
        if hit {
            entry.hit += 1;
        } else {
            entry.miss += 1;
        }
    }

    /// Counts recorded for `name`, if any.
    pub fn get(&self, name: &str) -> Option<&ConsumerCounts> {
        self.counts.get(name)
    }

    /// Clear every count (`reset_counts`).
    pub fn clear(&mut self) {
        self.counts.clear();
    }
}

/// Unwrap the canonical 4-tuple role anchor to its id; other anchors are
/// returned unchanged (`_anchors._typed_anchor_key`).
pub fn typed_anchor_key(anchor: &Anchor) -> Anchor {
    match anchor {
        Anchor::Typed { id, .. } => Anchor::Int(*id),
        other => other.clone(),
    }
}

/// True when `anchor` is a CONTOUR_PEAK / BorderOwnership anchor
/// (`base <= anchor < base + chain_offset`).
pub fn peak_band(anchor: &Anchor, params: &FeaturesParams) -> bool {
    let base = params.peak_anchor_base as i64;
    match anchor {
        Anchor::Int(v) => base <= *v && *v < base + params.chain_anchor_offset as i64,
        _ => false,
    }
}

/// True when `anchor` is a PEAK_CHAIN anchor
/// (`base + chain_offset <= anchor < base + corner_offset`).
///
/// This reproduces the Python quirk: the upper bound uses
/// `CORNER_ANCHOR_OFFSET`, not `CHAIN_ANCHOR_OFFSET` plus anything else.
pub fn chain_band(anchor: &Anchor, params: &FeaturesParams) -> bool {
    let base = params.peak_anchor_base as i64;
    match anchor {
        Anchor::Int(v) => {
            base + params.chain_anchor_offset as i64 <= *v
                && *v < base + params.corner_anchor_offset as i64
        }
        _ => false,
    }
}

/// True when `anchor` is a field-tiling region id (`0 <= anchor < base`).
pub fn region_band(anchor: &Anchor, params: &FeaturesParams) -> bool {
    let base = params.peak_anchor_base as i64;
    match anchor {
        Anchor::Int(v) => 0 <= *v && *v < base,
        _ => false,
    }
}

/// The peak anchors a PEAK_CHAIN detection names in its `rho` member roles
/// (`_anchors.chain_member_peaks`).
pub fn chain_member_peaks<D: AnchorDetection + ?Sized>(
    det: &D,
    params: &FeaturesParams,
) -> Vec<i64> {
    let mut out = Vec::new();
    for (name, target) in det.rho() {
        let key = typed_anchor_key(target);
        if name == "member" && peak_band(&key, params) {
            if let Anchor::Int(v) = key {
                out.push(v);
            }
        }
    }
    out
}

/// Position of an anchor in `anchor_positions` (`_anchors._position`).
///
/// A typed anchor that is not itself a key is retried with its unwrapped id.
pub fn anchor_position(
    anchor_positions: Option<&AnchorPositions>,
    anchor: Option<&Anchor>,
) -> Option<[f64; 2]> {
    let map = anchor_positions?;
    if map.is_empty() {
        return None;
    }
    let anchor = anchor?;
    if let Some(&p) = map.get(anchor) {
        return Some(p);
    }
    if let Anchor::Typed { id, .. } = anchor {
        if let Some(&p) = map.get(&Anchor::Int(*id)) {
            return Some(p);
        }
    }
    None
}

/// The detection whose own anchor position is nearest `pos`
/// (`_anchors.nearest`). Strict `<` keeps the first detection on a tie.
pub fn nearest<'a, D: AnchorDetection>(
    dets: &'a [D],
    pos: Option<[f64; 2]>,
    anchor_positions: Option<&AnchorPositions>,
    name: &str,
    resolution: &mut AnchorResolution,
) -> Option<&'a D> {
    let Some(pos) = pos else {
        resolution.count(name, false);
        return None;
    };
    if dets.is_empty() {
        resolution.count(name, false);
        return None;
    }
    let mut best: Option<&'a D> = None;
    let mut best_d = f64::INFINITY;
    for det in dets {
        let Some(p) = anchor_position(anchor_positions, det.alpha()) else {
            continue;
        };
        let d = (p[0] - pos[0]).hypot(p[1] - pos[1]);
        if d < best_d {
            best_d = d;
            best = Some(det);
        }
    }
    resolution.count(name, best.is_some());
    best
}

/// Every detection at the nearest occupied position, ties kept together
/// (`_anchors.nearest_all`).
pub fn nearest_all<'a, D: AnchorDetection>(
    dets: &'a [D],
    pos: Option<[f64; 2]>,
    anchor_positions: Option<&AnchorPositions>,
    name: &str,
    resolution: &mut AnchorResolution,
) -> Vec<&'a D> {
    let Some(pos) = pos else {
        resolution.count(name, false);
        return Vec::new();
    };
    if dets.is_empty() {
        resolution.count(name, false);
        return Vec::new();
    }
    let mut by_pos: Vec<([f64; 2], Vec<&'a D>)> = Vec::new();
    let mut best_d = f64::INFINITY;
    for det in dets {
        let Some(p) = anchor_position(anchor_positions, det.alpha()) else {
            continue;
        };
        let d = (p[0] - pos[0]).hypot(p[1] - pos[1]);
        if d < best_d - 1e-9 {
            best_d = d;
        }
        if let Some((_, group)) = by_pos
            .iter_mut()
            .find(|(q, _)| q[0] == p[0] && q[1] == p[1])
        {
            group.push(det);
        } else {
            by_pos.push((p, vec![det]));
        }
    }
    if by_pos.is_empty() {
        resolution.count(name, false);
        return Vec::new();
    }
    let mut out = Vec::new();
    for (p, group) in &by_pos {
        let d = (p[0] - pos[0]).hypot(p[1] - pos[1]);
        if (d - best_d).abs() <= 1e-6 {
            out.extend(group.iter().copied());
        }
    }
    resolution.count(name, !out.is_empty());
    out
}

/// The BorderOwnership rows that belong to a PEAK_CHAIN, by membership
/// (`_anchors.bo_for_chain`).
///
/// Primary: every member peak the chain names, looked up in the peak band.
/// Fallback (a chain with no member roles, or no rows for them): the rows at
/// the position nearest the chain's own anchor.
#[allow(clippy::too_many_arguments)]
pub fn bo_for_chain<'a, 'b, 'c, D, V>(
    det: &D,
    bo_by: &'a BTreeMap<i64, Vec<V>>,
    anchor_positions: Option<&AnchorPositions>,
    bo_dets: Option<&'b [&'b V]>,
    params: &FeaturesParams,
    resolution: &mut AnchorResolution,
) -> Vec<&'c V>
where
    D: AnchorDetection + ?Sized,
    V: AnchorDetection,
    'a: 'c,
    'b: 'c,
{
    let mut membership: Vec<&'a V> = Vec::new();
    for peak in chain_member_peaks(det, params) {
        if let Some(rows) = bo_by.get(&peak) {
            membership.extend(rows.iter());
        }
    }
    if !membership.is_empty() {
        resolution.count("surface.bo", true);
        return membership.into_iter().map(|r| r as &'c V).collect();
    }
    let pos = anchor_position(anchor_positions, det.alpha());
    match bo_dets {
        Some(ds) => {
            let found: Vec<&'b V> =
                nearest_all(ds, pos, anchor_positions, "surface.bo", resolution)
                    .into_iter()
                    .copied()
                    .collect();
            found.into_iter().map(|r| r as &'c V).collect()
        }
        None => {
            let flat: Vec<&'a V> = bo_by.values().flat_map(|v| v.iter()).collect();
            let found: Vec<&'a V> =
                nearest_all(&flat, pos, anchor_positions, "surface.bo", resolution)
                    .into_iter()
                    .copied()
                    .collect();
            found.into_iter().map(|r| r as &'c V).collect()
        }
    }
}

/// The BorderOwnership row nearest a region-anchored detection
/// (`_anchors.bo_for_region`).
pub fn bo_for_region<'a, D: AnchorDetection>(
    region_anchor: Option<&Anchor>,
    bo_dets: &'a [D],
    anchor_positions: Option<&AnchorPositions>,
    name: &str,
    resolution: &mut AnchorResolution,
) -> Option<&'a D> {
    let pos = anchor_position(anchor_positions, region_anchor);
    nearest(bo_dets, pos, anchor_positions, name, resolution)
}
