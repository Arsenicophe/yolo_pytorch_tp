"""Ajoute la racine du projet au sys.path pour que `import config`, `from yolo...` marchent."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
