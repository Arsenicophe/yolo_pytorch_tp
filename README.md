# Mini-YOLO en PyTorch — détection multi-classes (scène routière)

Détecteur d'objets **YOLOv2-lite** implémenté en PyTorch : une seule échelle de
grille `S×S`, `B` anchors par cellule, `C` classes de scène routière (voiture
autonome). Par défaut `C = 8` : `person, bicycle, car, motorcycle, bus, truck,
traffic_light, stop_sign`. Assez léger pour s'entraîner sur Colab gratuit.

> Changer de classes = éditer `CLASSES` dans `config.py` ; tout le reste du
> code s'adapte via `C = len(CLASSES)`, et `data/download_data.py` filtre/mappe
> automatiquement les classes gardées.

## Installation

```bash
pip install -r requirements.txt
pytest -q
```

## Architecture

| Module | Rôle |
|---|---|
| `yolo/boxes.py`   | Conversions de format `(cx,cy,w,h)` ↔ coins, IoU |
| `yolo/decode.py`  | Sorties brutes du modèle → boîtes exploitables |
| `yolo/nms.py`     | Filtrage par score + Non-Max Suppression + `yolo_eval` |
| `yolo/loss.py`    | Perte YOLO : localisation + objectness + classification |
| `data/dataset.py` | Lecture images/labels + encodage de la cible sur la grille |
| `model/backbone.py`, `model/detector.py` | resnet18 pré-entraîné + tête avec passthrough |
| `engine/train.py` | Boucle d'entraînement (forward → loss → backward → step) |

## Conventions

- **Image** : carrée `IMG_SIZE=608`, normalisée dans `[0, 1]`.
- **Boîte normalisée** : `(cx, cy, w, h)` dans `[0, 1]` (relatif à l'image entière).
- **Boîte "coins"** : `(x1, y1, x2, y2)`.
- **Sortie du modèle** : tenseur `(N, B*(5+C), S, S)`, reshape en `(N, S, S, B, 5+C)`.
- **Décodage** (par cellule `(i, j)` et anchor `(pw, ph)`) :
  - `bx = (σ(tx) + j) / S`, `by = (σ(ty) + i) / S`
  - `bw = pw · e^{tw} / S`, `bh = ph · e^{th} / S`
  - `confiance = σ(obj)`, `proba classe = softmax(cls)` (classes mutuellement exclusives)
  - `score = confiance · proba_classe` ; la classe prédite est l'`argmax` sur les `C` classes

## Backbone

resnet18 pré-entraîné ImageNet (`model/backbone.py::BackbonePretrained`), gelé
par défaut (`FREEZE_BACKBONE = True` dans `config.py`) : seule la tête de
détection apprend (transfer learning classique). Converge vite, bons résultats
sur Colab gratuit.

**Passthrough / reorg (comme YOLOv2).** Le backbone renvoie deux cartes : `fine`
(2S×2S×256, ÷16) et `coarse` (S×S×512, ÷32). La tête compresse `fine` en 1×1
(→64), la replie via `reorg` (`space_to_depth`, sans perte), la concatène avec
`coarse`, puis applique `neck` + `head`. Ça réinjecte du détail fin dans la
grille finale → meilleures détections des petits objets.

## Données

`data/download_data.py` propose deux sources :

- `--source synthetic` (par défaut, **hors-ligne**) : images synthétiques où
  chaque classe a sa couleur/forme, labels YOLO exacts. Idéal pour valider la
  pipeline avant de brûler du temps GPU.
- `--source bdd` (**recommandé pour de bons résultats**) : BDD100K (Berkeley
  DeepDrive), vraies scènes de conduite (dashcam 1280×720, jour/nuit).
  Téléchargé via **kagglehub** (dataset Kaggle `solesensei/solesensei_bdd100k`,
  ~10 Go, mis en cache), puis converti en **sous-ensemble stratifié
  proportionnel** : les images sont groupées par combinaison de classes
  présentes et échantillonnées au prorata → la distribution du subset reflète
  celle du set complet, sans biais d'ordre. Tirage reproductible (`--seed`,
  défaut 0). Par défaut **8 000 train / 2 000 val**. `data/dataset/` est purgé
  avant conversion.

```bash
python -m data.download_data --source synthetic --n 400          # validation rapide

python - <<'PY'                                                  # telecharger BDD100K
import kagglehub
print(kagglehub.dataset_download("solesensei/solesensei_bdd100k"))
PY
python -m data.download_data --source bdd --bdd-dir <chemin_kagglehub>   # 8k/2k stratifie
```

**Mapping des classes BDD** : `rider` → `person`, `bike`/`motor` →
`bicycle`/`motorcycle` ; `traffic sign` est ignoré (BDD ne distingue pas les
stops), donc `stop_sign` n'est pas appris avec cette source. Attention au
déséquilibre naturel : ~65 % des instances sont des voitures (l'échantillonnage
proportionnel le préserve, par choix).

Format YOLO produit dans `data/dataset/` :

```
data/dataset/
  images/train/*.jpg        labels/train/*.txt   # "<classe> cx cy w h" normalisés, un objet par ligne
  images/val/*.jpg          labels/val/*.txt
```

## Entraîner + tester

```bash
python -m engine.train                 # entraîne, sauve model/checkpoints/best.pt
python infer.py --image chemin.jpg     # détecte et dessine les boîtes
```

Sur Colab, ouvre `notebooks/01_train_colab.ipynb` (setup + download + train + visualisation).
