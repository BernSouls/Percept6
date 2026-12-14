"""C4 focused diagnostic: raw polarity/chirality/orientation distributions."""
import os
os.environ.setdefault("MATPLOTLIB_AGG", "1")
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "work" / "tools")]
import numpy as np
from PIL import Image
import m64_c4_symmetry as C
import m58_labels as LB
from collections import Counter

img = np.asarray(Image.open(LB.image_path('data/ETH-80-master', 'apple/1', view='000-000')).convert('RGB'), dtype=np.uint8)

graphs = {}
for tag, arr in [('base', img), ('mirror', C._mirror(img)), ('invert', C._invert(img))]:
    graphs[tag] = C._build(arr, tag)

out = {}
for tag, g in graphs.items():
    pol = C._slot_values(g, 'Polarity', 'signed')
    chir = C._slot_values(g, 'Contour', 'chirality')
    th = C._slot_values(g, 'Orientation', 'theta_idx')
    out[tag] = {
        'polarity': sorted(Counter(round(v,1) for v in pol).items()),
        'chirality': sorted(Counter(round(v,1) for v in chir).items()),
        'theta_idx': sorted(Counter(round(v,1) for v in th).items()),
        'nodes': len(g.sigs), 'edges': len(g.subgraph.edges),
    }
    print(tag, 'nodes=%d edges=%d' % (len(g.sigs), len(g.subgraph.edges)))
    print('  polarity :', out[tag]['polarity'])
    print('  chirality:', out[tag]['chirality'])
    print('  theta    :', out[tag]['theta_idx'])

print()
print('polarity base     :', out['base']['polarity'])
print('polarity mirror   :', out['mirror']['polarity'])
print('polarity invert   :', out['invert']['polarity'])
print('chirality base    :', out['base']['chirality'])
print('chirality mirror  :', out['mirror']['chirality'])
Path('/tmp/c4_diag.json').write_text(json.dumps(out, indent=1))
