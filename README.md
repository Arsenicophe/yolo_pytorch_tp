# Mini-YOLO en PyTorch — TP "Car Detection" (from scratch)

Réimplémentation **pédagogique** du TP Coursera *Autonomous Driving - Car Detection*,
mais cette fois en **PyTorch** et **from scratch** : tu codes non seulement le
post-traitement (décodage, IoU, NMS) comme dans l'original, mais **aussi** le modèle,
la fonction de perte et la boucle d'entraînement.

Le modèle est un **YOLO "v2-lite"** : une seule échelle, grille `S×S`, `B` anchors par
cellule, **`C` classes** de scène routière (voiture autonome). Par défaut `C = 8` :
`person, bicycle, car, motorcycle, bus, truck, traffic_light, stop_sign`. Assez petit
pour s'entraîner sur **Colab gratuit**.

> Changer de classes = éditer la liste `CLASSES` dans `config.py`. Tout le code s'adapte
> via `C = len(CLASSES)`, et le téléchargement du vrai dataset filtre/mappe automatiquement.

## Principe : "code à trou"

Chaque fonction importante contient un bloc :

```python
# TODO(n): <indice d'une ligne>
raise NotImplementedError
```

À toi de remplacer le `raise` par ton implémentation. **Aucun corrigé n'est fourni** :
tu valides ton travail avec les **tests unitaires**.

```bash
pip install -r requirements.txt
pytest -q            # rouge au début, vert quand tes fonctions sont correctes
pytest -q tests/test_boxes.py   # tester un module précis
```

## Ordre de travail conseillé (du concret vers l'abstrait)

| # | Fichier | Ce que tu implémentes | Test |
|---|---------|-----------------------|------|
| 1 | `yolo/boxes.py`   | IoU, conversions (cx,cy,w,h) ↔ coins | `test_boxes.py` |
| 2 | `yolo/decode.py`  | sorties brutes → boîtes (σ, offsets grille, anchors) | `test_decode.py` |
| 3 | `yolo/nms.py`     | filtrage par score + Non-Max Suppression + `yolo_eval` | `test_nms.py` |
| 4 | `data/dataset.py` | lecture images/labels + **encodage de la cible** sur la grille | `test_dataset.py` |
| 5 | `yolo/loss.py`    | perte YOLO : coord + objet + non-objet + classe | `test_loss.py` |
| 6 | `model/backbone.py`, `model/detector.py` | backbone *scratch* (optionnel) + **`reorg` + tête de détection avec passthrough** | `test_model.py` |
| 7 | `engine/train.py` | boucle : forward → loss → backward → step → validation | `test_overfit.py` |

Les étapes 1-3 correspondent exactement au TP Coursera original.
Les étapes 4-7 sont le "reste de YOLO" que Coursera te donnait déjà tout fait.

## Conventions (à garder en tête)

- **Image** : carrée `IMG_SIZE=416`, normalisée dans `[0, 1]`.
- **Boîte normalisée** : `(cx, cy, w, h)` dans `[0, 1]` (relatif à l'image entière).
- **Boîte "coins"** : `(x1, y1, x2, y2)`.
- **Sortie du modèle** : tenseur `(N, B*(5+C), S, S)`, reshape en `(N, S, S, B, 5+C)`.
- **Décodage** (par cellule `(i, j)` et anchor `(pw, ph)`) :
  - `bx = (σ(tx) + j) / S`, `by = (σ(ty) + i) / S`
  - `bw = pw · e^{tw} / S`, `bh = ph · e^{th} / S`
  - `confiance = σ(obj)`, `proba classe = σ(cls)` (un classifieur logistique par classe, style YOLOv3)
  - `score = confiance · proba_classe` ; la classe prédite est l'`argmax` sur les `C` classes

## Backbone : transfer learning (recommandé) ou *from scratch*

`config.py` choisit l'extracteur de features :

- `BACKBONE = "pretrained"` (défaut) : **resnet18 pré-entraîné ImageNet** (fourni,
  `model/backbone.py::BackbonePretrained`). `FREEZE_BACKBONE = True` gèle ses poids : seule
  **ta tête de détection** apprend. Converge vite, bien meilleurs résultats sur Colab gratuit.
- `BACKBONE = "scratch"` : notre petit CNN entraîné de zéro (`Backbone`, **à compléter**).
  Pédagogique pour comprendre un CNN de bout en bout, mais résultats plus modestes.

Dans les **deux** cas, tu codes toi-même la **tête** (`detector.py`), la **loss**, le
**décodage** et la **NMS** — le cœur de YOLO. Seul le backbone change.

**Passthrough / reorg (comme YOLOv2).** Le backbone renvoie deux cartes : `fine`
(26×26×256, ÷16) et `coarse` (13×13×512, ÷32). La tête compresse `fine` en 1×1 (→64),
la replie via `reorg` (`space_to_depth` : 26×26×64 → 13×13×256, sans perte), la
**concatène** avec `coarse` (→13×13×768), puis applique `neck` + `head`. Ça réinjecte
du détail fin dans la grille finale → meilleures détections des **petits objets**.
Tu implémentes `reorg` et le câblage (`detector.py`), validés par `test_model.py`.

> **Idée d'expérience (ablation) :** entraîne la même tête avec `"pretrained"` puis
> `"scratch"`, compare les courbes de val et les détections. Tu *mesures* l'apport du
> transfer learning — c'est la vraie leçon.

Note : `"pretrained"` nécessite `torchvision` et télécharge les poids resnet18 au 1er usage
(OK sur Colab). Le backbone pré-entraîné applique lui-même la normalisation ImageNet.

## Données

`data/download_data.py` propose deux sources :

- `--source synthetic` (par défaut, **hors-ligne**) : images synthétiques où **chaque
  classe a sa couleur/forme**, labels YOLO **exacts**. Idéal pour valider la pipeline avant
  de brûler du temps GPU.
- `--source bdd` (**recommandé pour de bons résultats**) : **BDD100K** (Berkeley
  DeepDrive), vraies scènes de conduite (dashcam 1280×720, jour/nuit). Téléchargé via
  **kagglehub** (dataset Kaggle `solesensei/solesensei_bdd100k`, ~10 Go, mis en cache),
  puis converti en **sous-ensemble stratifié proportionnel** : les images sont groupées
  par combinaison de classes présentes et échantillonnées au prorata → la distribution
  du subset reflète celle du set complet, sans biais d'ordre. Tirage reproductible
  (`--seed`, défaut 0). Par défaut **8 000 train / 2 000 val**. `data/dataset/` est
  purgé avant conversion.

```bash
python -m data.download_data --source synthetic --n 400          # validation rapide

python - <<'PY'                                                  # telecharger BDD100K
import kagglehub
print(kagglehub.dataset_download("solesensei/solesensei_bdd100k"))
PY
python -m data.download_data --source bdd --bdd-dir <chemin_kagglehub>   # 8k/2k stratifie
```

**Mapping des classes BDD** : `rider` → `person`, `bike`/`motor` → `bicycle`/`motorcycle` ;
`traffic sign` est ignoré (BDD ne distingue pas les stops), donc la classe `stop_sign`
n'est pas apprise avec cette source. Attention au déséquilibre naturel : ~65 % des
instances sont des voitures (l'échantillonnage proportionnel le préserve, par choix).

Format YOLO produit dans `data/dataset/` :

```
data/dataset/
  images/train/*.jpg        labels/train/*.txt   # "<classe> cx cy w h" normalisés, un objet par ligne
  images/val/*.jpg          labels/val/*.txt
```

## Entraîner + tester

Une fois tous les TODO remplis :

```bash
python -m engine.train                 # entraîne, sauve model/checkpoints/best.pt
python infer.py --image chemin.jpg     # détecte et dessine les boîtes
```

Sur Colab, ouvre `notebooks/01_train_colab.ipynb` (setup + download + train + visualisation).

## Objectifs pédagogiques

À la fin tu sauras expliquer, code à l'appui :
- comment YOLO encode des boîtes dans une grille avec des anchors ;
- comment décoder ces sorties en boîtes exploitables ;
- pourquoi et comment on filtre par score puis par NMS ;
- comment est construite la cible d'entraînement (assignation cellule/anchor) ;
- comment la loss combine localisation, objectness et classification ;
- comment entraîner le tout et voir la loss chuter.
