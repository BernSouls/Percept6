//! Subgraph structure from `core/graph_types.py`.
//!
//! Edge identity uses typed [`EdgeKey`] values. Schema-dependent
//! `edge_params_for`, `t_junctions` and `signature_overrides` stay for the
//! schema layer.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::edge_type::EdgeType;
use crate::NodeId;

/// Typed `(src, dst, edge_type)` edge reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EdgeKey {
    /// Source node.
    pub src: NodeId,
    /// Destination node.
    pub dst: NodeId,
    /// Edge type.
    pub edge_type: EdgeType,
}

impl EdgeKey {
    /// Build an edge key in the given orientation.
    pub fn new(src: NodeId, dst: NodeId, edge_type: EdgeType) -> Self {
        Self {
            src,
            dst,
            edge_type,
        }
    }

    /// Canonical form: undirected types use `(min, max)`; directed keep order.
    pub fn canonical(self) -> Self {
        if self.edge_type.is_undirected() {
            let (src, dst) = if self.src <= self.dst {
                (self.src, self.dst)
            } else {
                (self.dst, self.src)
            };
            Self {
                src,
                dst,
                edge_type: self.edge_type,
            }
        } else {
            self
        }
    }

    /// Order used by `edge_params_for`: `(min endpoint, max endpoint, type value)`.
    pub fn sort_key(self) -> (u64, u64, u16) {
        let low = self.src.0.min(self.dst.0);
        let high = self.src.0.max(self.dst.0);
        (low, high, self.edge_type.value())
    }
}

/// Canonical edge key for a concept-graph edge store lookup.
pub fn canonical_edge_key(src: NodeId, dst: NodeId, edge_type: EdgeType) -> EdgeKey {
    EdgeKey::new(src, dst, edge_type).canonical()
}

/// Optional non-structural data excluded from `Subgraph` equality, matching
/// Python's `compare=False` fields.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Subgraph {
    /// Structural node set.
    #[serde(default)]
    pub nodes: BTreeSet<NodeId>,
    /// Structural edge set (stored keys; canonicalization is the caller's job).
    #[serde(default)]
    pub edges: BTreeSet<EdgeKey>,
    /// Edge weights for content-tier pooling.
    #[serde(default, with = "edge_weights_serde")]
    pub weights: BTreeMap<EdgeKey, f64>,
    /// Per-node mass; empty means mass 1.0 for every node.
    #[serde(default, with = "node_weights_serde")]
    pub node_weights: BTreeMap<NodeId, f64>,
    /// Optional 2D anchor per pattern node; absent means unknown.
    #[serde(default, with = "anchor_map_serde")]
    pub anchor_of_node: BTreeMap<NodeId, [f64; 2]>,
    /// Whether perceptual preparation has run.
    #[serde(default)]
    pub perceptual_prepared: bool,
}

impl Subgraph {
    /// Structural equality: nodes and edges only, like `Subgraph.__eq__`.
    pub fn structurally_eq(&self, other: &Subgraph) -> bool {
        self.nodes == other.nodes && self.edges == other.edges
    }

    /// True when the subgraph has no nodes and no edges.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty() && self.edges.is_empty()
    }
}

impl PartialEq for Subgraph {
    fn eq(&self, other: &Self) -> bool {
        self.structurally_eq(other)
    }
}

/// Lookup source for [`anchor_positions_for`]: a mapping or a single-node lookup.
pub trait AnchorSource {
    /// Position of `node`, or `None` when this source does not know it.
    fn anchor_of(&self, node: NodeId) -> Option<[f64; 2]>;
}

impl AnchorSource for BTreeMap<NodeId, [f64; 2]> {
    fn anchor_of(&self, node: NodeId) -> Option<[f64; 2]> {
        self.get(&node).copied()
    }
}

impl AnchorSource for HashMap<NodeId, [f64; 2]> {
    fn anchor_of(&self, node: NodeId) -> Option<[f64; 2]> {
        self.get(&node).copied()
    }
}

impl AnchorSource for Subgraph {
    fn anchor_of(&self, node: NodeId) -> Option<[f64; 2]> {
        self.anchor_of_node.get(&node).copied()
    }
}

/// Closure-backed single-node lookup source.
pub struct LookupSource<F>(pub F);

impl<F> AnchorSource for LookupSource<F>
where
    F: Fn(NodeId) -> Option<[f64; 2]>,
{
    fn anchor_of(&self, node: NodeId) -> Option<[f64; 2]> {
        (self.0)(node)
    }
}

/// Node -> `(x, y)` from the first source that knows the node.
///
/// Nodes with unknown geometry are absent from the result; never `(0, 0)`.
pub fn anchor_positions_for(
    nodes: &BTreeSet<NodeId>,
    sources: &[&dyn AnchorSource],
) -> BTreeMap<NodeId, [f64; 2]> {
    let mut out = BTreeMap::new();
    for &node in nodes {
        for source in sources {
            if let Some(position) = source.anchor_of(node) {
                out.insert(node, position);
                break;
            }
        }
    }
    out
}

mod edge_weights_serde {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<EdgeKey, f64>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(map.iter())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<EdgeKey, f64>, D::Error> {
        let entries = Vec::<(EdgeKey, f64)>::deserialize(deserializer)?;
        Ok(entries.into_iter().collect())
    }
}

mod node_weights_serde {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<NodeId, f64>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(
            map.iter()
                .map(|(node, weight)| (node.0.to_string(), weight)),
        )
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<NodeId, f64>, D::Error> {
        let entries = Vec::<(String, f64)>::deserialize(deserializer)?;
        let mut out = BTreeMap::new();
        for (key, value) in entries {
            let node = key.parse::<u64>().map_err(serde::de::Error::custom)?;
            out.insert(NodeId(node), value);
        }
        Ok(out)
    }
}

mod anchor_map_serde {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<NodeId, [f64; 2]>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(
            map.iter()
                .map(|(node, position)| (node.0.to_string(), position)),
        )
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<NodeId, [f64; 2]>, D::Error> {
        let entries = Vec::<(String, [f64; 2])>::deserialize(deserializer)?;
        let mut out = BTreeMap::new();
        for (key, position) in entries {
            let node = key.parse::<u64>().map_err(serde::de::Error::custom)?;
            out.insert(NodeId(node), position);
        }
        Ok(out)
    }
}
