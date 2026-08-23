# Mini-YOLO : config d'expérience, métriques, LR decay, split train/val/test

Design validé le 2026-08-23.

## Problème

Le projet entraîne un YOLOv2-lite mais ne permet ni de mesurer si ça marche, ni
de comparer deux réglages.

1. **La classification ne peut pas apprendre.** `data/dataset.py:58` écrit
   `target[i,j,a,5] = cls` — l'indice de classe atterrit dans le slot one-hot de
   la classe 0. La loss fait ensuite `target[..., 5:][obj].argmax(-1)`, qui
   renvoie donc toujours 0. `tests/test_dataset.py::test_build_targets_single_box`
   échoue déjà sur ce point.
2. **La seule métrique est la val loss, et elle ment.** Avec `S=16`, `B=5`, il y a
   1 280 anchors par image pour ~7 objets ; le terme `noobj` domine la somme.
   La val loss peut baisser régulièrement pendant que le modèle ne détecte rien.
3. **Aucun découpage test.** Il n'existe que train/val, et le dataset réel
   n'est chargé par aucun code.
4. **La config est un jeu de constantes globales lues à l'import.** Impossible de
   lancer deux expériences dans un même processus, ni de surcharger un
   hyperparamètre : `def filter_boxes(..., threshold=SCORE_THRESHOLD)` fige la
   valeur au moment de l'import.
5. **`config.CLASSES` a dérivé sans que le reste suive.** Les 11 classes Roboflow
   sont correctes et correspondent exactement à `_darknet.labels`, mais
   `data/download_data.py` connaît encore les 8 anciens noms COCO : ses deux
   sources lèvent une exception avant de produire quoi que ce soit.

## Décisions prises

| Question | Décision | Écarté |
|---|---|---|
| Config agnostique | Dataclass `Config` gelée + YAML, injectée explicitement | Globales mutables ; Hydra |
| mAP | VOC faite main, sans dépendance | torchmetrics ; les deux |
| Variante du dataset | export `b62` seul, `hex32` purgé après le split | garder les deux |
| Split | 70/15/15 par id de base, **copie physique** | symlinks ; 80/10/10 |
| `IMG_SIZE` | **512 / `S=16`** — résolution native, aucun rééchantillonnage | 416 / `S=13` ; 608 / `S=19` |
| Anchors | **k-means IoU sur le dataset** | ceux de YOLOv2-VOC |
| Augmentation | flip horizontal + jitter couleur, train seulement | — |
| Assignation des cibles | repli sur l'anchor libre suivant | jeter la boîte (règle actuelle) |
| Objectness | cible = `IoU(prédite, vraie)`, comme YOLOv2 | cible constante `1.0` (YOLOv1) |
| `noobj` | seuil d'ignore à `IoU > 0.6` | punir tout anchor non responsable |
| Backbone | gelé puis `layer3`/`layer4` dégelés à `lr × 0.1` | gelé du début à la fin |
| NMS | par classe (`batched_nms`) | class-agnostic |
| Source BDD100K | supprimée | — |

## Le dataset

`data/Self Driving Car/export/` (Roboflow, non versionné) : 29 800 images au
format YOLO Darknet, 512×512, et un `_darknet.labels` de 11 classes identique à
`config.CLASSES`, dans le même ordre.

### Deux exports superposés

Le dossier contient **deux exports Roboflow du même dataset**, distinguables par
le format du hash dans `<id>_jpg.rf.<hash>.jpg` :

| | `b62` (20 car. mixtes) | `hex32` (32 hex minuscules) |
|---|---:|---:|
| Images | **15 000** | 14 800 |
| Boîtes | **97 942** | 96 597 |
| Dimensions | 512×512 | 512×512 |
| Dénominateurs des coordonnées | 1920, 1200, 960, 600, 320 | 1024, 512, 256 (100 % puissances de 2) |

Les coordonnées `b62` ont pour dénominateurs les dimensions natives des photos
Udacity (1920×1200) : précision pleine. Les `hex32` sont arrondies sur la grille
512×512 après redimensionnement — `0.8703124999999999` devient `0.8701171875`,
soit exactement 891/1024. Vérifié sur 30 paires : mêmes classes, même nombre de
boîtes, seules les coordonnées changent ; les images sont les mêmes scènes
ré-encodées en JPEG (écart pixel max médian de 20).

**`b62` domine donc strictement `hex32`** : plus d'images (les 200 ids sans paire
sont tous `b62`), plus de boîtes, coordonnées non arrondies. Garder les deux
n'apporterait aucune scène nouvelle — seulement un doublement du temps d'epoch
pour ré-entraîner sur les mêmes photos avec des labels plus grossiers. Le
dataset de travail est donc `b62` seul : **15 000 images, 97 942 boîtes**.

### Déséquilibre des classes

| classe | boîtes | part |
|---|---:|---:|
| car | 64 399 | 65,8 % |
| pedestrian | 10 806 | 11,0 % |
| trafficLight-Red | 6 870 | 7,0 % |
| trafficLight-Green | 5 465 | 5,6 % |
| truck | 3 623 | 3,7 % |
| trafficLight | 2 568 | 2,6 % |
| biker | 1 864 | 1,9 % |
| trafficLight-RedLeft | 1 751 | 1,8 % |
| trafficLight-GreenLeft | 310 | 0,3 % |
| trafficLight-Yellow | 272 | 0,3 % |
| trafficLight-YellowLeft | 14 | 0,014 % |

Toute métrique agrégée sera dominée par `car` ; l'AP par classe est donc
obligatoire. `trafficLight-YellowLeft` compte 14 boîtes en tout, soit ~2 en val
et ~2 en test : son AP sera du bruit pur quel que soit le modèle. À signaler
dans le rapport, pas à corriger. 1 761 images n'ont aucune boîte — elles sont
conservées, ce sont des négatifs utiles pour le terme `noobj`.

### Résolution et anchors : ce que la mesure impose

Les anchors sont exprimés en cellules de grille, donc leur adéquation dépend de
`S`. Mesuré par k-means IoU sur les 97 942 boîtes de la variante `precise` :

| `S` | résolution | avg IoU anchors VOC | avg IoU k-means | % de boîtes sur un seul anchor (VOC) |
|---:|---:|---:|---:|---:|
| 13 | 416 | 0,296 | **0,606** | 92 % |
| 16 | **512** | 0,356 | **0,606** | 88 % |
| 19 | 608 | 0,409 | **0,606** | 84 % |

Deux conclusions.

**Les anchors VOC sont inutilisables sur ce dataset.** À `S=16`, 88 % des boîtes
tombent sur le même anchor : `wh_iou` assigne presque tout à l'anchor 0 et les
autres ne sont quasiment jamais responsables. `B=5` se comporte comme `B≈1` — on
paie cinq anchors en calcul pour en utiliser un, et le rappel plafonne
précisément sur les petits objets (feux, piétons) qui constituent la traîne.

**Le k-means rend le choix de `S` indépendant des anchors** (0,606 à toutes les
résolutions : il s'adapte à l'échelle par construction). La résolution se choisit
donc sur le seul critère qui reste : **512 est la taille native des images de
l'export**. 416 les réduirait, 608 les agrandirait sans ajouter d'information.
`512 / S=16` est le seul réglage sans rééchantillonnage.

Anchors retenus, `S=16` :

```
[[0.42, 0.88], [1.03, 1.43], [1.97, 2.36], [3.29, 4.58], [5.82, 8.10]]
```

Verticaux et petits — la forme attendue pour un dataset de piétons et de feux
tricolores. Ils deviennent le défaut de `configs/base.yaml`.

### `scripts/kmeans_anchors.py`

```
python -m scripts.kmeans_anchors --src "data/Self Driving Car/export" --k 5 --s 16
```

k-means à distance IoU (`1 - IoU(box, cluster)`), initialisation seedée,
convergence sur stabilité des centres. N'écrit rien : affiche les anchors triés
par aire et l'avg IoU obtenue, à recopier dans le YAML. Garder l'étape manuelle
est délibéré — les anchors sont un hyperparamètre de l'expérience, pas un
artefact régénéré silencieusement à chaque run.

Sert aussi d'outil de diagnostic : relancé avec `--anchors` il évalue un jeu
existant, ce qui permet de vérifier un YAML avant de brûler du GPU.

## Architecture

```
config.py                  Config (dataclass gelée) + from_yaml + overrides
configs/base.yaml          valeurs par défaut de l'expérience de référence
configs/*.yaml             une expérience = un fichier, `extends: base.yaml`

data/prepare_selfdriving.py   export Roboflow -> data/dataset/{train,val,test}
scripts/kmeans_anchors.py     k-means IoU -> anchors à recopier dans le YAML
                              (data/download_data.py est supprimé)
data/dataset.py               YoloDataset(split, cfg) + augmentation + yolo_collate

yolo/boxes.py              inchangé (géométrie pure)
yolo/decode.py             decode_predictions(pred, cfg)
yolo/nms.py                yolo_eval(pred, cfg, image_shape)
yolo/loss.py               YoloLoss(cfg) -> (total, terms)

model/backbone.py          BackbonePretrained(freeze)
model/detector.py          TinyYOLO(cfg)

engine/metrics.py          mAP VOC + precision/recall
engine/tracking.py         SummaryWriter + metrics.csv + config résolu
engine/train.py            CLI --config/--override, scheduler, boucle
infer.py                   CLI --config
```

Le principe : **aucun module n'importe de constante de config**. Le `Config` est
construit une fois au point d'entrée et descend par les constructeurs et les
signatures. `yolo/boxes.py` reste sans cfg — c'est de la géométrie pure, et cette
absence de dépendance est un test de la qualité du découpage.

---

## 1. `Config`

```python
@dataclass(frozen=True)
class Config:
    name: str = "base"
    seed: int = 0

    # données / grille
    classes: tuple[str, ...] = DEFAULT_CLASSES     # 11 classes Roboflow
    img_size: int = 512
    s: int = 16
    b: int = 5
    anchors: tuple[tuple[float, float], ...] = DEFAULT_ANCHORS

    # backbone
    freeze_backbone: bool = True
    unfreeze_epoch: int | None = 3   # None -> gele tout du long
    unfreeze_layers: tuple[str, ...] = ("layer3", "layer4")
    backbone_lr_mult: float = 0.1

    # entraînement
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 0.0
    epochs: int = 10
    num_workers: int = 2
    device: str | None = None        # None -> auto cuda/cpu

    # décroissance du LR
    scheduler: str = "cosine"        # none | cosine | step | plateau
    warmup_epochs: int = 1
    lr_min: float = 1e-5
    step_size: int = 10              # scheduler=step
    gamma: float = 0.1               # scheduler=step
    plateau_patience: int = 3        # scheduler=plateau

    # loss
    lambda_coord: float = 5.0
    lambda_obj: float = 1.0
    lambda_noobj: float = 0.5
    lambda_class: float = 1.0
    ignore_iou: float = 0.6          # seuil d'ignore sur noobj

    # post-traitement (inference / affichage)
    score_threshold: float = 0.3
    iou_threshold: float = 0.5
    max_boxes: int = 50

    # post-traitement (calcul de la mAP) — voir "Deux jeux de seuils"
    eval_score_threshold: float = 0.001
    eval_max_boxes: int = 100

    # augmentation (train uniquement)
    hflip: float = 0.5
    color_jitter: float = 0.2

    # évaluation
    map_iou: float = 0.5
    eval_max_images: int | None = 1000
    eval_every: int = 1
    log_images_every: int = 5

    @property
    def c(self) -> int:
        return len(self.classes)

    def anchors_tensor(self, device=None) -> torch.Tensor: ...   # (b, 2), mis en cache
```

`__post_init__` valide :

- `s == img_size // 32` — cohérence avec le stride du backbone
- `len(anchors) == b`, chaque anchor de longueur 2 et strictement positif
- `scheduler` dans `{none, cosine, step, plateau}`
- `0 <= hflip <= 1`, `0 <= color_jitter`, seuils dans `[0, 1]`
- `classes` non vide et sans doublon

C'est exactement le contrôle qui manquait : la dérive de `CLASSES` aurait été
attrapée au chargement au lieu de casser silencieusement.

`anchors_tensor` délègue à une fonction libre de module décorée
`@functools.lru_cache`, prenant `(anchors_tuple, device_str)`. Le dataclass étant
gelé et le tuple hashable, le cache est correct sans état d'instance.

### Chargement

```python
Config.from_yaml("configs/exp.yaml")          # suit `extends:` récursivement
Config.from_yaml(path, overrides=["lr=3e-4", "epochs=30", "scheduler=plateau"])
```

- `extends: base.yaml` — chemin relatif au fichier qui l'écrit, fusion peu
  profonde, une seule chaîne d'héritage (pas de listes de bases). Cycle détecté →
  erreur.
- Les overrides sont convertis d'après les annotations de la dataclass
  (`int`/`float`/`bool`/`str`). Une clé inconnue est une erreur, pas un
  avertissement — une faute de frappe dans un sweep doit s'arrêter tout de suite.
- `to_yaml()` sérialise le config résolu dans le dossier du run.

### Fichiers d'expérience

`configs/base.yaml` porte toutes les valeurs par défaut explicitement (il sert de
documentation lisible). Les autres n'écrivent que leurs différences :

```yaml
# configs/lr_3e4_plateau.yaml
extends: base.yaml
name: lr_3e4_plateau
lr: 3.0e-4
scheduler: plateau
```

## 2. Découpage train/val/test

`data/prepare_selfdriving.py` :

```
python -m data.prepare_selfdriving \
    --src "data/Self Driving Car/export" \
    --ratios 0.70 0.15 0.15 --seed 0 --variant precise --mode copy
```

1. Lit `_darknet.labels` et **exige** l'égalité stricte, ordre compris, avec
   `cfg.classes`. Sinon : erreur nommant la première différence.
2. Regroupe les fichiers par id de base via
   `^(?P<id>.+)_jpg\.rf\.(?P<hash>[0-9A-Za-z]+)\.(jpg|txt)$`. Un fichier qui ne
   matche pas est compté et signalé, pas ignoré en silence.
3. Classe chaque fichier par variante et ne garde que `precise` :

   ```python
   def variant(hash_str: str) -> str:
       """32 hex minuscules -> export quantifie ; sinon -> export pleine precision."""
       return "quantized" if (len(hash_str) == 32
                              and hash_str.islower()
                              and all(c in "0123456789abcdef" for c in hash_str)) else "precise"
   ```

   `--variant precise` (défaut) | `quantized` | `all`. Le script vérifie les
   comptages attendus (15 000 `precise` / 14 800 `quantized`) et s'arrête si
   l'export change — un dataset re-téléchargé sous une autre forme ne doit pas
   passer en silence.
4. Strate = `frozenset` des classes présentes dans le label de l'id. Allocation
   proportionnelle de chaque strate aux trois splits, tirage seedé. Les restes
   d'arrondi sont réattribués depuis les ids non encore choisis. Les images sans
   boîte forment leur propre strate (`frozenset()`) et sont donc réparties
   proportionnellement elles aussi.
5. Écrit `data/dataset/{images,labels}/{train,val,test}/` — **10 500 / 2 250 /
   2 250**. Le groupement par id de base est conservé bien qu'il n'y ait plus de
   doublons : c'est ce qui empêchera la fuite si `--variant all` est utilisé.
6. `--mode copy` (défaut) : de vrais fichiers, pas des liens. Le split est
   autonome et survit à une archive vers Colab. `--mode symlink` reste
   disponible pour économiser ~600 Mo en local.
7. Écrit `data/dataset/split_manifest.json` : `{id: split}`, variante, ratios,
   seed, comptages. Le split devient auditable et rejouable.
8. Affiche la distribution des classes par split, en instances et en %.

`data/dataset/` est purgé au préalable : les 120 images synthétiques qui s'y
trouvent ont été générées avec l'ancien mapping de classes et leurs indices sont
faux.

### Purge de la variante `quantized`

Étape **séparée et postérieure**, jamais faite par le split lui-même :

```
python -m data.prepare_selfdriving --purge-quantized --src "data/Self Driving Car/export"
```

Supprime les 29 600 fichiers `hex32` (~600 Mo). Refuse de s'exécuter si
`data/dataset/split_manifest.json` est absent ou si ses comptages ne
correspondent pas à ce qui est sur le disque : la source n'est effacée qu'une
fois le split vérifié, sinon il faut re-télécharger 1,2 Go.

Empreinte disque : 1,2 Go → 1,8 Go après la copie → 1,2 Go après la purge. Le
dossier `export/` entier peut ensuite être supprimé à la main (600 Mo), le split
ne le référence plus en mode `copy`.

### Suppression de `data/download_data.py`

Le fichier entier est supprimé, pas réparé. Ses deux sources sont mortes avec les
classes actuelles (`--source synthetic` lève `IndexError`, `--source bdd` lève
`ValueError`), les données réelles sont déjà téléchargées, et seul le notebook
l'appelle — aucun test n'en dépend. `prepare_selfdriving.py` devient l'unique
point d'entrée des données. `kagglehub` sort des dépendances.

## 3. `YoloDataset`

```python
YoloDataset(split: str, cfg: Config, root: str = ROOT, augment: bool | None = None)
# augment=None -> True si split == "train"
__getitem__ -> (image, target, labels)
yolo_collate(batch) -> (images, targets, list[labels])
```

Le troisième élément est nécessaire : `build_targets` peut encore perdre des
boîtes, et mesurer la mAP contre le tenseur `target` reviendrait à la mesurer
contre une vérité terrain amputée. `labels` est de longueur variable, d'où le
`collate_fn` qui le garde en liste plutôt que de l'empiler.

`build_targets(labels, cfg)` corrige deux choses.

**a) L'encodage de la classe :**

```python
target[i, j, a, 5 + cls] = 1.0     # au lieu de target[i, j, a, 5] = cls
```

**b) Le repli sur l'anchor libre suivant.** La règle actuelle — un seul objet par
couple (cellule, anchor), les suivants jetés en silence — coûte très cher sur ce
dataset. Mesuré sur les 97 942 boîtes à `S=16` avec les anchors k-means :

| règle | boîtes perdues | plafond de rappel |
|---|---:|---:|
| actuelle | 15 497 (15,8 %) | 84,2 % |
| **repli sur l'anchor libre suivant** | **44 (0,0 %)** | **100 %** |

Par classe, la règle actuelle perdait 29,0 % des `pedestrian`, 22,9 % des
`trafficLight-Green`, 13,0 % des `car`. Aucun réglage d'entraînement n'aurait pu
récupérer ces objets : ils n'atteignaient jamais la cible, et pire, leur anchor
était compté dans le masque `noobj` — le modèle était donc activement entraîné à
ne pas les voir.

```python
order = wh_iou(box_wh, anchors).argsort(descending=True)   # anchors du meilleur au pire
for a in order:
    if target[i, j, a, 4] == 0:
        ...  # encode ici
        break
# aucun anchor libre dans la cellule -> la boite est perdue (44 cas sur 97 942)
```

### Augmentation

Appliquée avant `build_targets`, sur les boîtes normalisées, train uniquement,
tirée depuis un `random.Random` semé par `(cfg.seed, idx, epoch)` pour rester
reproductible entre workers.

- **Flip horizontal**, probabilité `cfg.hflip` : image miroir, `cx -> 1 - cx`,
  classes inchangées. Légitime ici car aucune classe n'est chirale —
  `GreenLeft`/`RedLeft` désignent la flèche affichée par le feu, pas une
  orientation dans l'image.
- **Jitter couleur**, amplitude `cfg.color_jitter` : luminosité, contraste,
  saturation multipliés par `1 + U(-a, a)`. Géométrie inchangée, donc boîtes
  inchangées.

## 4. Loss : décomposition par terme

```python
YoloLoss(cfg).forward(pred, target) -> tuple[Tensor, dict[str, float]]
# (total, {"coord": …, "obj": …, "noobj": …, "class": …})
```

Le total reste le tenseur scalaire différentiable ; les termes sont des floats
détachés, destinés au logging. Retour explicite plutôt qu'un attribut
`self.last_terms` : pas d'état caché dans un module partagé.

### Cible d'objectness = IoU

Actuellement la cible de l'anchor responsable est la constante `1.0` : la
confiance apprend « y a-t-il un objet ici », oui ou non. YOLOv2 utilise
`IoU(boîte prédite, boîte vraie)` : la confiance apprend « à quel point ma boîte
est juste ».

```python
iou = box_iou_grid(pred_boxes, target_boxes)          # en unites de grille
obj_loss = BCE(obj_logit[obj], iou.detach()[obj])     # detach : obligatoire
```

Le `detach()` n'est pas cosmétique — sans lui, le gradient du terme d'objectness
remonte dans les coordonnées, et le réseau peut réduire la loss en dégradant ses
boîtes pour faire baisser la cible.

Pourquoi ça compte : à l'inférence, `score = confiance × proba_classe` sert à
**trier** les boîtes pour la NMS. Avec une cible constante, une boîte mal
localisée peut sortir à 0,9 et écraser une boîte bien localisée à 0,7. Avec la
cible IoU, la confiance devient une estimation de qualité et la NMS garde la
meilleure.

### Seuil d'ignore sur `noobj`

Actuellement `noobj = ~obj` : tout anchor non responsable est poussé vers 0. Un
anchor voisin qui prédit une boîte recouvrant l'objet à 80 % est donc puni,
alors que sa prédiction est bonne — il a seulement eu le tort de ne pas être
désigné.

```python
ignore = (best_iou_with_any_gt > cfg.ignore_iou) & ~obj
noobj  = ~obj & ~ignore        # ni recompense, ni puni
```

`cfg.ignore_iou: float = 0.6`. Les boîtes vraies sont reconstruites depuis le
tenseur `target` (les anchors avec `obj == 1`) — grâce au repli d'anchor elles
couvrent désormais la quasi-totalité de la vérité terrain, donc la loss garde sa
signature `(pred, target)` sans avoir besoin des `labels` bruts.

C'est la cause du symptôme documenté dans le `config.py` actuel :

```python
SCORE_THRESHOLD = 0.3  # 0.5 masque trop de vraies detections (confiance sature lentement)
```

Le réseau recevait des signaux contradictoires — bonne prédiction, punition —
donc la confiance montait lentement. Le seuil abaissé traitait le symptôme.

### `box_iou` par lot

Les deux points ci-dessus ont besoin d'une IoU sur des tenseurs de forme
`(N, S, S, B, 4)`, alors que `yolo/boxes.py::box_iou` n'accepte que du `(N, 4)`.
Ajout de `box_iou_pairwise(a, b)` (même forme, IoU élément par élément, pour la
cible d'objectness) et généralisation de `box_iou` à `(..., 4)` via broadcast
(pour l'ignore, chaque prédiction contre toutes les GT de son image).
`yolo/boxes.py` reste sans dépendance au `cfg`.

C'est le diagnostic le plus rentable du projet. Il rend visible d'un coup d'œil
que `noobj` écrase les trois autres termes au démarrage, et que `class` ne bouge
pas tant que le bug d'encodage n'est pas corrigé.

`tests/test_loss.py` est mis à jour : la somme des quatre termes doit égaler le
total à `1e-5` près.

### Dégel progressif du backbone

Geler resnet18 en entier est la pratique standard en **classification**, beaucoup
moins en **détection** sur un domaine éloigné d'ImageNet. Les features viennent
d'un réseau entraîné sur des objets centrés en gros plan ; on lui demande de
localiser des feux tricolores de 15 px dans une scène de conduite. La tête ne
peut pas compenser des features jamais adaptées à la tâche — c'est le plafond
principal sur la mAP.

Schéma retenu : geler pendant `unfreeze_epoch` epochs (la tête, initialisée au
hasard, se stabilise sans détruire le backbone par des gradients énormes), puis
dégeler `layer3` et `layer4` avec un LR multiplié par `backbone_lr_mult`.

Mécanique :

- L'optimiseur est construit dès le départ avec **deux groupes de paramètres** —
  tête à `lr`, backbone à `lr * backbone_lr_mult`. Les paramètres gelés ont
  `requires_grad=False`, donc `grad=None`, et Adam les ignore. Pas besoin de
  reconstruire l'optimiseur en cours de route, ce qui perdrait ses moments.
- Au dégel : `requires_grad=True` sur les couches listées, **et**
  `backbone.set_frozen(False)` pour que les BatchNorm repassent en mode `train`
  et reprennent la mise à jour de leurs statistiques. Oublier ce second point est
  l'erreur classique : les poids se dégèlent, mais les BN restent figées sur les
  statistiques d'ImageNet.
- Le scheduler agit sur les deux groupes ; le ratio `backbone_lr_mult` est
  préservé puisque `CosineAnnealingLR` multiplie chaque `initial_lr`.

`unfreeze_epoch: null` reproduit le comportement actuel, ce qui en fait une
expérience comparable en une ligne de YAML.

Prérequis : la correction de `model/backbone.py` (§9). Aujourd'hui le
`@torch.no_grad()` sur `forward` bloque tout gradient, donc `freeze_backbone:
false` ne dégèlerait rien — en silence.

### Reproductibilité

`cfg.seed` existe mais n'est utilisé nulle part aujourd'hui. Pour du tuning
d'hyperparamètres c'est disqualifiant : si deux runs diffèrent par le bruit
d'initialisation et l'ordre des batches, un écart de mAP ne peut pas être
attribué à l'hyperparamètre qu'on teste.

`seed_everything(cfg.seed)` au démarrage : `random`, `numpy`, `torch`,
`torch.cuda`, plus un `generator` explicite sur le `DataLoader` et un
`worker_init_fn` qui sème chaque worker à `cfg.seed + worker_id`. Le
non-déterminisme cuDNN restant est accepté (le rendre strict coûte trop en
vitesse) et signalé dans le README : deux runs identiques peuvent différer de
quelques millièmes de mAP, pas plus.

## 5. `engine/metrics.py`

```python
match_detections(pred_boxes, pred_scores, gt_boxes, iou_thr) -> (tp, fp)
average_precision(tp, fp, n_gt) -> float
class MeanAveragePrecision:
    def __init__(self, cfg, iou_threshold=None)
    def update(self, preds_per_image, gts_per_image) -> None
    def compute(self) -> dict[str, float]
```

Protocole VOC, une classe à la fois :

1. Toutes les détections de la classe, sur tout le dataset, triées par score
   décroissant.
2. Matching greedy par IoU ≥ `map_iou`, une GT ne peut être matchée qu'une fois ;
   une détection sur une GT déjà prise est un faux positif.
3. Precision/recall cumulés, AP par interpolation tous points (VOC 2010+ / COCO).
4. Une classe sans aucune GT est exclue de la moyenne — elle serait sinon
   comptée 0 et écraserait la mAP.

`compute()` renvoie :

```
mAP@0.5, AP/<classe> ×11, n_gt/<classe> ×11, precision, recall
```

`precision` et `recall` sont micro-moyennés au seuil `cfg.score_threshold` : ce
sont les chiffres qui décrivent le comportement réel à l'inférence, alors que
l'AP intègre sur tous les seuils.

### Deux jeux de seuils

L'AP intègre la courbe précision-rappel **sur toute la plage de scores**. La
calculer sur des détections déjà filtrées à `score_threshold = 0.3` tronquerait
la courbe à droite et sous-estimerait l'AP — on ne verrait jamais le rappel
qu'atteindrait le modèle à seuil bas.

D'où deux jeux, volontairement distincts :

| | seuil de score | max boîtes | usage |
|---|---|---|---|
| `score_threshold` / `max_boxes` | 0,3 | 50 | inférence, `infer.py`, images loguées |
| `eval_score_threshold` / `eval_max_boxes` | 0,001 | 100 | calcul de la mAP |

`max_boxes` passe aussi de 20 à 50. Mesuré sur les 15 000 images : médiane 6
boîtes, p99 22, **max 32**. À 20, 244 images sont tronquées et 817 boîtes GT
(0,83 %) deviennent inatteignables — un plafond de rappel gratuit. À 50, zéro.

`n_gt` par classe est exposé délibérément : sans lui, un `AP/trafficLight-YellowLeft`
de 0,00 se lit comme un échec du modèle alors qu'il porte sur ~4 boîtes.

**Coût.** Décoder puis NMS sur 2 250 images de val à chaque epoch est lourd.
`cfg.eval_max_images` sous-échantillonne — sous-ensemble **fixe** (les N premiers
après un tri déterministe), pas retiré à chaque epoch, sinon les courbes sont
bruitées par le changement d'échantillon. La mAP complète est calculée une fois
sur **test**, à la fin, avec le meilleur checkpoint.

## 6. `engine/tracking.py`

```python
Tracker(cfg, out_dir="runs", force=False)
  .log_scalars(step, dict) / .log_images(step, images) / .log_hparams(metrics)
  .close()
```

Dossier `runs/<cfg.name>_seed<seed>/`. Existe déjà et non vide → erreur, sauf
`--force` : écraser silencieusement les résultats d'une expérience précédente est
la façon la plus simple de perdre un résultat.

Écrit trois choses, volontairement redondantes :

- **TensorBoard** (`SummaryWriter`) : `loss/{train,val}/{total,coord,obj,noobj,class}`,
  `metrics/{mAP@0.5,precision,recall}`, `AP/<classe>`, `lr`. Tous les
  `cfg.log_images_every` epochs, une grille de 8 images de val avec les boîtes
  prédites via `add_image`.
- **`add_hparams`** au démarrage, complété par les métriques finales. C'est le
  livrable central du tuning : l'onglet HPARAMS donne un tableau triable de
  toutes les expériences (lr × scheduler × lambdas → mAP finale).
- **`metrics.csv` et `config.yaml`** dans le dossier du run, pour relire les
  résultats sans dépendre de TensorBoard.

Sur Colab : `%load_ext tensorboard` puis `%tensorboard --logdir runs`.

## 7. Décroissance du LR

```python
build_scheduler(cfg, optimizer) -> (scheduler, steps_on_metric: bool)
```

- `cosine` (défaut) — warmup linéaire sur `cfg.warmup_epochs` puis
  `CosineAnnealingLR` jusqu'à `lr_min`, assemblés par `SequentialLR`.
- `step` — `StepLR(step_size, gamma)`.
- `plateau` — `ReduceLROnPlateau(mode="max", patience=plateau_patience)` sur la
  **mAP**, pas sur la val loss. `steps_on_metric=True` : la boucle lui passe la
  métrique au lieu de l'appeler à vide.
- `none` — pas de scheduler.

Le warmup n'est pas cosmétique. Au premier batch, la quasi-totalité des 1 280
anchors sont « pas d'objet » (une image médiane porte 6 boîtes) ; le gradient
initial du terme `noobj` est énorme et un LR plein dès le départ pousse le modèle
vers l'optimum dégénéré « ne prédire aucun objet ».

## 8. Boucle d'entraînement

```
python -m engine.train --config configs/base.yaml [--override k=v ...] [--force]
```

Par epoch : train → (tous les `eval_every`) éval sur val avec loss décomposée +
mAP → log → scheduler → checkpoint.

**Le checkpoint est sélectionné sur la mAP, pas sur la val loss** — c'est la
conséquence directe du problème 2. `best.pt` est écrit dans le dossier du run
(plus dans `model/checkpoints/`, pour que deux expériences ne s'écrasent pas), et
contient le state dict, l'epoch, les métriques et le config sérialisé, afin qu'un
checkpoint soit rechargeable sans son YAML.

Corollaire de `eval_every > 1` : le checkpoint n'est envisagé que sur les epochs
où l'éval tourne, et `plateau` ne reçoit sa métrique que sur ces epochs-là. La
dernière epoch est toujours évaluée, quel que soit `eval_every`.

À la fin : rechargement de `best.pt`, mAP complète sur **test**, écriture de
`test_metrics.json`. Le split test n'est touché qu'à ce moment.

## 9. Corrections

| Fichier | Correction |
|---|---|
| `data/dataset.py:58` | `target[i,j,a,5+cls] = 1.0` — débloque la classification |
| `model/backbone.py:47` | `@torch.no_grad()` retiré du décorateur ; `torch.no_grad()` appliqué à l'intérieur de `forward` seulement si `self.frozen`. Le gain mémoire est conservé et `freeze_backbone: false` redevient fonctionnel au lieu d'échouer en silence |
| `yolo/nms.py` | **NMS par classe** : `torchvision.ops.batched_nms(boxes, scores, classes, iou_thr)` au lieu de `nms(boxes, scores, iou_thr)`. La version actuelle est class-agnostic — deux boîtes de classes différentes qui se recouvrent à plus de `iou_thr` (une voiture derrière un camion, un piéton devant une voiture) et l'une des deux est supprimée |
| `yolo/nms.py` | boîtes clampées dans `[0,1]` avant mise à l'échelle image ; plus de `boxes[:, [0,2]] *= width` in-place |
| `yolo/nms.py` | `image_shape` devient **obligatoire**. Son défaut actuel `(720, 1280)` est un reste du TP Coursera : appeler `yolo_eval(pred)` sans le préciser rend silencieusement des boîtes à une échelle qui n'a rien à voir avec le dataset (512×512) |
| `.gitignore` | `data/Self Driving Car/`, `runs/` |
| `notebooks/01_train_colab.ipynb` | cellule 14 : `sorted(glob.glob(...))[]` → `[0]` (SyntaxError) ; notebook réécrit pour le nouveau CLI, `%tensorboard`, split test |
| `README.md` | réécrit — il décrit encore 8 classes COCO et BDD100K, tous deux disparus |
| `requirements.txt` | `+ tensorboard`, `+ pyyaml`, `- kagglehub` |

Note d'environnement : `torchvision` est déjà dans `requirements.txt` mais absent
de l'environnement local, ce qui empêche `test_model.py`, `test_nms.py` et
`test_overfit.py` d'être seulement collectés.

## Tests

Nouveaux :

- `test_config.py` — chargement YAML, `extends`, overrides typés, clé inconnue
  rejetée, chaque validation de `__post_init__`, aller-retour `to_yaml`.
- `test_metrics.py` — AP sur cas jouets calculés à la main : détecteur parfait →
  1,0 ; un faux positif ; une GT manquée ; l'ordre des scores change l'AP ; deux
  détections sur une même GT → 1 TP + 1 FP ; classe sans GT exclue de la moyenne.
- `test_split.py` — aucun id de base présent dans deux splits ; ratios dans la
  tolérance ; même seed → même manifest ; `_darknet.labels` divergent → erreur.
- `test_augment.py` — flip : `cx -> 1-cx`, classes et `w/h` inchangés ; jitter :
  boîtes strictement inchangées ; `augment=False` sur val et test.
- `test_kmeans_anchors.py` — sur des boîtes synthétiques groupées en `k` amas
  connus, les centres retrouvés sont ceux attendus ; l'avg IoU des anchors
  k-means est supérieure à celle d'un jeu arbitraire ; même seed → même sortie.
- `test_nms.py` (étendu) — deux boîtes superposées de **classes différentes**
  survivent toutes les deux ; deux boîtes superposées de même classe → une seule.
- `test_backbone.py` — `unfreeze_epoch` atteint : les paramètres de `layer3`/`layer4`
  ont `requires_grad=True` et reçoivent un gradient non nul ; les BatchNorm de ces
  couches sont repassées en mode `train` ; `stem`/`layer1`/`layer2` restent gelés.

Mis à jour : tous les tests existants pour la signature `cfg` ;
`test_dataset.py::test_build_targets_single_box` (échoue actuellement) ;
`test_loss.py` pour le retour `(total, terms)` et la somme des termes, plus deux
cas neufs — cible d'objectness égale à l'IoU sur une prédiction parfaite, et un
anchor voisin au-dessus de `ignore_iou` exclu du terme `noobj` ;
`test_dataset.py` pour le repli d'anchor (trois boîtes forcées sur la même
cellule et le même meilleur anchor → les trois encodées sur trois anchors) ;
`test_overfit.py`, qui reste le test capstone de bout en bout.

## Séquencement

| Phase | Contenu | Pourquoi à ce moment |
|---|---|---|
| **P0** | Corrections §9 + `.gitignore` + `requirements` | Sans le one-hot, aucune métrique ne veut rien dire |
| **P1** | `Config` + refactor de l'injection + `test_config` | Tout le reste prend `cfg` en paramètre |
| **P2** | `prepare_selfdriving` + `kmeans_anchors` + `YoloDataset` + augmentation | Fournit les vraies données, le split test et les anchors mesurés |
| **P3** | `engine/metrics.py` + décomposition de la loss | Nécessite P2 pour être validé sur du réel |
| **P4** | Scheduler + dégel du backbone + seeding + `tracking.py` + boucle | Consomme P3 pour la sélection de checkpoint |
| **P5** | README + notebook | Documente l'état final |

## Hors périmètre

Décidé explicitement, à ne pas ajouter en chemin : mAP@[.5:.95], mosaic/mixup,
entraînement multi-échelle, early stopping, sweeps automatisés (les expériences
se lancent une par une via `--config`/`--override`), reprise d'un entraînement
interrompu.
