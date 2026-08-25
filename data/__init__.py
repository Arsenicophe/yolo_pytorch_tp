"""Constantes partagees entre data/dataset.py et data/prepare_selfdriving.py.

Un seul endroit pour ROOT (racine du dataset prepare) et SPLITS (noms des trois
splits) : les deux modules les redefinissaient chacun de leur cote, ce qui
laissait la porte ouverte a une derive silencieuse entre les deux.
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "dataset")
SPLITS = ("train", "val", "test")
