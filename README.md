# Percept6

Percept6 compares images through graded perceptual graphs. Each view has a shared map of **Places**, with separate **boundary, colour, surface, and structure** readouts and graph geometries. The matcher estimates one correspondence and reports evidence per channel at that correspondence. It does not use a bag of appearances as the fine-match score.

## Compare two images

Install the pinned dependencies with `python -m pip install -r requirements.txt`. M70 is available directly: ordinary RGB images are enough, with no enable flag, corpus, masks, or fitted classifier.

```python
from matching.m70.recognition import ViewConfig, build_view, match_views

config = ViewConfig()  # colour_constancy="none", edge_graph_mode="all_pairs"
query = build_view("query.png", view_id="query", object_id="unknown", config=config)
reference = build_view("reference.png", view_id="reference", object_id="reference", config=config)
result = match_views(query, reference)
print(result["alignment"].pairs)
print(result["scores"]["by_channel"])
```

Reuse built views for repeated comparisons. Images with too little active structure may not yield a Place map: the builder abstains rather than inventing an anchor lattice. The front end is biologically inspired, not a validated model of the visual system.

## Code map

- `perception/` and `lenses/` measure visual cues; `dynamics/` and `orchestration/binder.py` settle and bind them into graph evidence.
- `graph/` writes and caches an image graph independently of M70. The default local cache is `.cache/graphcache`; set `PERCEPT_GRAPH_CACHE` before import to override it. Use a trusted local directory: cached graphs use Python pickle.
- `matching/m70/` builds Places and channel geometries, then matches them. Retrieval, calibration, attention and multi-view depth are optional, not steps in `match_views`.

See [wiring and defaults](docs/wiring.md) for the execution path, configuration, and retired components. To run the synthetic tests, install `pytest` and run `python -m pytest -q`. No ETH-80 dataset is required.
