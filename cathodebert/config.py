"""Paths used by all CathodeBERT scripts.

Every location can be changed with an environment variable; the defaults are folders inside this repository.

  CATHODEBERT_ROOT     working root that holds data/ and results/            (default: the repository folder)
  CATHODEBERT_WEIGHTS  trained weights (default: <repository>/weights)
  CATHODEBERT_LARGE    large intermediate files that are not in the repository: the Materials Project archive,
                       Robocrystallographer caches, intermediate-task training data, embeddings, ...
                                                                            (default: <CATHODEBERT_ROOT>/large)
  CATHODEBERT_MODELS   pre-trained base models (MatSciBERT, BatteryBERT, ...), one Hugging Face folder per model
                                                                            (default: <CATHODEBERT_LARGE>/models)
  CATHODEBERT_OUT      output folder, e.g. candidate scores (default: <CATHODEBERT_ROOT>/output)

Command-line path arguments go through ``path_arg``: a relative path whose first folder is weights/, models/,
large/, data/, results/ or output/ is placed in the folder set above, so the commands in README.md follow the
environment variables (for example ``--save-model weights/CathodeBERT-Cls`` writes to $CATHODEBERT_WEIGHTS/CathodeBERT-Cls).
Any other path is used as given.

Importing this module also puts the sub-folders of cathodebert/ on sys.path, so the scripts can import each other
by module name (for example ``import paper_style``) no matter which folder they live in.
"""
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
REPO = PKG.parent
SUBDIRS = ['data_prep', 'text_gen', 'training', 'baselines', 'scoring', 'evaluation']


def _env(name, default):
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default


ROOT = _env('CATHODEBERT_ROOT', REPO)
WEIGHTS = _env('CATHODEBERT_WEIGHTS', REPO / 'weights')
LARGE = _env('CATHODEBERT_LARGE', ROOT / 'large')
MODELS = _env('CATHODEBERT_MODELS', LARGE / 'models')
OUT = _env('CATHODEBERT_OUT', ROOT / 'output')
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'

_ROOTS = {'weights': WEIGHTS, 'models': MODELS, 'large': LARGE, 'data': DATA, 'results': RESULTS, 'output': OUT}


def path_arg(p):
    """Path from the command line; weights/..., models/..., large/..., data/..., results/... and output/... follow the settings above."""
    p = Path(p).expanduser()
    if not p.is_absolute() and p.parts and p.parts[0] in _ROOTS:
        return _ROOTS[p.parts[0]].joinpath(*p.parts[1:])
    return p


def setup_path():
    """Put cathodebert/ and its sub-folders on sys.path (idempotent)."""
    for d in [PKG] + [PKG / s for s in SUBDIRS]:
        s = str(d)
        if s not in sys.path:
            sys.path.insert(1, s)


setup_path()
