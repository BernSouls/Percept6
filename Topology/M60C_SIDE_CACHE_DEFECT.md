# M60-C / CACHE DEFECT — two graphs over one image shared one placement Side

## The defect

`build_side` is documented as *"a pure function of (graph, image_u8, object_of,
intra_only) plus the frozen parameter bundle"*. The on-disk layer claimed to store
*"the object this function would have returned, restored by pickle"*, but its key was
the **image's** key alone:

```python
key = sha256(graph_key(image) | bundle_digest | object_of | intra_only | version)
```

`graph_key(image)` is identical for every graph built from those pixels. So the
joined/full subgraph and the places-only view of the SAME image collided.

## Why it matters

`joint_mcs` builds a side from the graph it is about to align — `places_only`. But
`placement_frontend.pair_details` and the M45/M48 callers build one from a joined
subgraph, and `Side.places` / `place_of_node` / `pool` are all read off the node set.
A collision therefore serves a payload measured on a DIFFERENT node set: a
wrong-place read that no assertion in the scorer would catch, because both sides are
individually well-formed.

## Measured on apple1-022-000.png

| graph | nodes | places in the Side |
|---|---|---|
| full subgraph | 2879 | 768 |
| places-only view | 1506 | 768 |

`build_side_cached(full)` then `build_side_cached(places_only)` returned **the same
Side object**. Same object, two different graphs.

## The fix

The key now includes a **content** identity of the graph — node set, anchor
positions, and edge set, hashed — so it survives a restart, which is the whole point
of the disk layer. `SIDE_CACHE_VERSION` moves to `m60-graph-identity`, which
invalidates every entry the old key wrote (they cannot be attributed to a graph, so
none of them can be trusted). The stale cache directory was deleted.

## Tests

`tests/test_m60c_side_cache_identity.py` — 5 tests. **Four fail on the old code**
(different graphs, different anchors, different edges, order-independence); the fifth
is the real-image end-to-end check that two structurally different graphs are not one
object.
