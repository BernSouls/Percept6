# Percept6

Percept6 compares images through graded perceptual graphs. Each view has a shared map of **Places**, with separate **boundary, colour, surface, and structure** measurements and edge types. Matching estimates one correspondence between the views and scores each channel on that same correspondence. A bag of appearances is not the fine-match score.

## Run the structural matcher

Install the pinned numerical stack with `python -m pip install -r requirements.txt`. The matcher accepts ordinary RGB images; it does not require ETH-80, segmentation masks, or a fitted classifier.

```python
import parameters as P
from matching.m70.recognition import ViewConfig, build_view, match_views

P.MATCH_M70_ENABLED = True  # opt in; does not change the historical recognizer
config = ViewConfig()      # optional: colour_constancy="grey_world", edge_graph_mode="knn"
query = build_view("query.png", view_id="query", object_id="unknown", config=config)
reference = build_view("reference.png", view_id="reference", object_id="reference", config=config)
result = match_views(query, reference)
print(result["alignment"].pairs)
print(result["scores"]["by_channel"])
```

Build gallery views once and reuse them for repeated matches. Images with too little active structure may not yield a Place map; the builder reports that instead of inventing a lattice. The front end is biologically inspired, not a validated model of the full visual system.

## Where to work

- `perception/` and `lenses/` measure local visual structure.
- `graph/` builds and reads a single perceptual graph. It shares observation geometry, lens dispatch, and graph readout with the older episode pipeline, without importing that pipeline.
- `matching/m70/` builds Places and four channel geometries, then scores their shared correspondence. Its retrieval gate and attention/depth tools are separate from the pair scorer.
- `Topology/`, `work/tools/`, `archive/`, and `docs/history/` hold research, reproducibility fixtures, and history. The [historical placement recognizer](docs/history/placement-recogniser.md) is not the M70 entry point.

See the [wiring and retention map](docs/wiring.md) for what runs, what is optional, and what was removed. To run the corpus-free end-to-end checks, install `pytest` and run `python -m pytest -q tests/test_m70_frontend_isolation.py`.
