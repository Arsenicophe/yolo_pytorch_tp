# Mini-YOLO en PyTorch — détection multi-classes (scène routière)

Détecteur d'objets **YOLOv2-lite** implémenté en PyTorch : une seule échelle de
grille `S=16`, `B=5` anchors par cellule, `C=11` classes issues du dataset
Roboflow **« Self Driving Car »** (voiture, piéton, cycliste, camion, feux de
signalisation par couleur/direction). Backbone **resnet18 pré-entraîné**
ImageNet, gelé par défaut. Assez léger pour s'entraîner sur Colab gratuit.

> Changer de classes = éditer `classes` dans `configs/base.yaml` ; tout le
> reste du code s'adapte via `cfg.c = len(cfg.classes)`.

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
| `data/prepare_selfdriving.py` | Split physique train/val/test depuis l'export Roboflow |
| `model/backbone.py`, `model/detector.py` | resnet18 pré-entraîné + tête avec passthrough |
| `engine/train.py`  | Boucle d'entraînement (forward → loss → backward → step) |
| `engine/metrics.py` | AP par classe (protocole VOC) et mAP |
| `engine/tracking.py` | Suivi d'une expérience : TensorBoard + `metrics.csv` + `config.yaml` |
| `scripts/kmeans_anchors.py` | k-means IoU sur le dataset → anchors |

## Backbone

resnet18 pré-entraîné ImageNet (`model/backbone.py::BackbonePretrained`), gelé
par défaut (`freeze_backbone: true` dans `configs/base.yaml`) : seule la tête de
détection apprend (transfer learning classique). Converge vite, bons résultats
sur Colab gratuit. Un dégel partiel (`layer3`/`layer4`, LR réduit) démarre à
`unfreeze_epoch` (`configs/base.yaml`, `unfreeze_epoch: 3`) ; `configs/frozen.yaml`
est le bras de comparaison qui garde le backbone gelé de bout en bout
(`unfreeze_epoch: null`), toutes choses égales par ailleurs.

**Passthrough / reorg (comme YOLOv2).** Le backbone renvoie deux cartes : `fine`
(2S×2S×256, ÷16) et `coarse` (S×S×512, ÷32). La tête compresse `fine` en 1×1
(→64), la replie via `reorg` (`space_to_depth`, sans perte), la concatène avec
`coarse`, puis applique `neck` + `head`. Ça réinjecte du détail fin dans la
grille finale → meilleures détections des petits objets.

## Conventions

- **Image** : carrée `IMG_SIZE=512` — c'est la taille native de l'export, donc
  aucun rééchantillonnage (contrairement à une résolution plus petite, qui
  sous-échantillonnerait, ou plus grande, qui sur-échantillonnerait).
  Normalisée dans `[0, 1]`.
- **Boîte normalisée** : `(cx, cy, w, h)` dans `[0, 1]` (relatif à l'image entière).
- **Boîte "coins"** : `(x1, y1, x2, y2)`.
- **Sortie du modèle** : tenseur `(N, B*(5+C), S, S)`, reshape en `(N, S, S, B, 5+C)`.
- **Décodage** (par cellule `(i, j)` et anchor `(pw, ph)`) :
  - `bx = (σ(tx) + j) / S`, `by = (σ(ty) + i) / S`
  - `bw = pw · e^{tw} / S`, `bh = ph · e^{th} / S`
  - `confiance = σ(obj)`, `proba classe = softmax(cls)` (classes mutuellement exclusives)
  - `score = confiance · proba_classe` ; la classe prédite est l'`argmax` sur les `C` classes

## Données

Avant la première commande : télécharger soi-même l'export Roboflow
« Self Driving Car » (format **YOLO Darknet / YOLO v3**) et le décompresser
pour obtenir l'arborescence suivante :

```
data/Self Driving Car/export/
    _darknet.labels
    <id>_jpg.rf.<hash>.jpg
    <id>_jpg.rf.<hash>.txt
```

`_darknet.labels` doit lister exactement les 11 classes de `configs/base.yaml`,
dans le même ordre : `prepare_selfdriving` refuse de s'exécuter sinon, en
nommant la première différence rencontrée. Cette vérification existe parce
que le projet a déjà subi une dérive silencieuse de la liste des classes.

Le dataset est l'export Roboflow « Self Driving Car » (15 000 images 512×512,
97 942 boîtes, format YOLO Darknet).

L'export contient **deux variantes du même dataset**, distinguables par le
format du hash dans `<id>_jpg.rf.<hash>.jpg` : `precise` (base62, 15 000
images, coordonnées à pleine précision) et `quantized` (32 hex minuscules,
14 800 images, coordonnées arrondies sur la grille 512×512). Seule `precise`
est utilisée — l'autre n'apporte aucune scène nouvelle.

```bash
python -m data.prepare_selfdriving --src "data/Self Driving Car/export"
# -> data/dataset/{images,labels}/{train,val,test}  =  10 500 / 2 250 / 2 250

# une fois le split verifie, liberer ~600 Mo :
python -m data.prepare_selfdriving --purge-quantized --src "data/Self Driving Car/export"
```

Le split est stratifié par combinaison de classes présentes et groupé par id
de base, donc sans fuite entre splits. Il est rejouable : `split_manifest.json`
enregistre l'assignation, la graine et les comptages.

**Déséquilibre à connaître** : `car` représente 65,8 % des boîtes,
`pedestrian` 11,0 %, et `trafficLight-YellowLeft` n'en compte que 14 au total
(soit ~2 en val). L'AP de cette classe est du bruit statistique, pas une
mesure — c'est pourquoi `n_gt/<classe>` est reporté à côté de chaque AP.

Format YOLO produit dans `data/dataset/` :

```
data/dataset/
  images/train/*.jpg        labels/train/*.txt   # "<classe> cx cy w h" normalisés, un objet par ligne
  images/val/*.jpg          labels/val/*.txt
  images/test/*.jpg         labels/test/*.txt
```

## Anchors

Les anchors livrées avec le TP (YOLOv2-VOC) ne collent pas à ce dataset : 88 %
des boîtes tombaient sur un seul anchor (avg IoU 0,356). Un k-means à distance
IoU, mesuré sur les 97 942 boîtes, monte à 0,606 — le niveau du papier YOLOv2 —
et rend les 5 anchors réellement utiles. Les anchors sont un hyperparamètre,
pas un artefact régénéré en silence à chaque run : le script affiche le
résultat, à recopier dans le YAML.

```bash
python -m scripts.kmeans_anchors --src "data/Self Driving Car/export"
```

## Expériences

Une expérience = un fichier YAML. `configs/base.yaml` porte toutes les
valeurs par défaut ; les autres n'écrivent que leurs différences.

```bash
python -m engine.train --config configs/base.yaml
python -m engine.train --config configs/base.yaml --override name=lr3e4 lr=3e-4 epochs=30
```

Chaque run écrit dans `runs/<name>_seed<seed>/` : `config.yaml` (rejouable),
`metrics.csv`, `best.pt`, `test_metrics.json` et les événements TensorBoard.
Le dossier refuse d'être écrasé sans `--force`.

```bash
tensorboard --logdir runs
```

- **SCALARS** : la loss décomposée en `coord`/`obj`/`noobj`/`class`, la mAP,
  l'AP par classe, le LR. Si `noobj` écrase les trois autres termes, ça se
  voit ici.
- **IMAGES** : des images de val avec les boîtes prédites, toutes les
  `log_images_every` epochs.
- **HPARAMS** : une ligne par run, triable par mAP finale. C'est le tableau
  de comparaison des expériences.

Le checkpoint est sélectionné sur la **mAP**, pas sur la val loss : avec
1 280 anchors par image dont la quasi-totalité sont vides, la val loss est
dominée par le terme `noobj` (99,7 % de la loss à l'initialisation) et peut
baisser pendant que rien n'est détecté.

Le split **test** n'est évalué qu'une fois, à la fin, avec le meilleur
checkpoint.

## Tester sur une image

```bash
python infer.py --image chemin.jpg --ckpt runs/base_seed0/best.pt \
    --config runs/base_seed0/config.yaml
```

Le config du run (`runs/<name>_seed<seed>/config.yaml`), pas `configs/base.yaml` :
c'est le config resolu qui a produit ce checkpoint, celui garanti de matcher
ses anchors — rien ne verifie qu'un autre config le fait aussi.

## Reproductibilité

`cfg.seed` sème `random`, `numpy`, `torch` et les workers du DataLoader : sans
ça, deux runs diffèrent par l'initialisation de la tête et l'ordre des
batches, et un écart de mAP entre deux hyperparamètres serait inattribuable.
Le non-déterminisme cuDNN résiduel reste : deux runs identiques peuvent
différer de quelques millièmes de mAP. L'augmentation est déterministe par
index d'image, donc identique à chaque epoch — c'est le prix délibéré de
runs comparables.

## Limites connues

- **Détection mono-échelle.** Une seule grille `S=16`. Les objets dont le
  centre tombe dans la même cellule se disputent les 5 anchors. La règle
  naïve (un seul objet par couple cellule+anchor, le reste silencieusement
  ignoré) perdait 15 497 des 97 942 boîtes — 15,8 %, dont 29 % de tous les
  piétons. Le repli sur le prochain anchor libre par IoU largeur/hauteur
  décroissante ramène ce chiffre à 44. Ces anchors perdus n'étaient pas
  neutres : ils étaient aussi comptés dans le masque `noobj`, donc le réseau
  était activement entraîné à ne pas voir ces objets.
- **`trafficLight-YellowLeft`** compte 14 instances : son AP n'est pas
  interprétable.
- **Deux simplifications par rapport à YOLOv2** subsistent : la loss de
  coordonnées régresse `sqrt(w)`/`sqrt(h)` façon YOLOv1 plutôt que `tw`/`th`
  directement, et la normalisation de la loss se fait par image et non par
  objet.

## Sur Colab

Ouvrir `notebooks/01_train_colab.ipynb` (installation + tests + données +
entraînement + comparaison d'expériences + visualisation).
