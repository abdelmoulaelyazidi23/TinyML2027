# TP02 — Entraînement et évaluation du modèle

Compte rendu du [TP02 du cours TinyML2027](https://github.com/wld-code/TinyML2027/tree/main/labs/02-model-training). Il s'agit de reconnaître les trois gestes du TP01 à partir de leurs quatre caractéristiques, puis de mesurer les performances sur une session réservée au test.

**Parcours A**, avec nos propres captures du [TP01](../tp01-sensor-data/) : 255 fenêtres valides, 5 sessions, carte originale.

## Environnement

| Élément | Valeur |
|---|---|
| Poste | MacBook Air Apple Silicon, macOS |
| Python | 3.12.16, TensorFlow 2.21.0, NumPy 2.5.5 (environnement `uv` du cours) |
| Outils du cours | [`wld-code/TinyML2027`](https://github.com/wld-code/TinyML2027) (scripts Python, notebook) |
| Données | `results/tp01/features.csv` du TP01, source `hardware` (mesures réelles) |
| Graine aléatoire | 2027, avec 300 époques, Adam (lr = 0,01) et des lots de 16 |

## Contenu du dossier

| Chemin | Contenu |
|---|---|
| [`results/metrics.json`](results/metrics.json) | Scores de la validation croisée et du test, par modèle et par classe (**livrable**) |
| [`results/test_predictions.csv`](results/test_predictions.csv) | Prédiction et probabilités du réseau pour les 51 fenêtres de test (**livrable**) |
| [`results/preprocessing.json`](results/preprocessing.json) | Ordre des entrées, moyennes et écarts-types de standardisation |
| [`results/training_config.json`](results/training_config.json) | Configuration et versions |
| [`artifacts/`](artifacts/) | Copie complète de `artifacts/motion/`, réutilisée au TP03 |
| [`notebook/tp02-entrainement.ipynb`](notebook/tp02-entrainement.ipynb) | Notebook exécuté de bout en bout sur notre poste, avec ses sorties |
| [`figures/`](figures/) | Figures extraites du notebook |
| [`captures/`](captures/) | Captures d'écran du terminal et de JupyterLab |

## 1. De la donnée au modèle

### Étapes 1 à 3 : environnement, table et contrôle des données

```sh
uv run python -c "import tinyml2027, tensorflow as tf; print('TensorFlow', tf.__version__)"
uv run python -m tinyml2027.build_features
uv run python -m tinyml2027.plot_tp01 features
```

```text
TensorFlow 2.21.0
255 fenêtres, 255 valides
condition   impact  periodic  stationary
s01             17        17          17
...
s05             17        17          17
```

Chaque session contient les trois gestes. Le rapport qualité du TP01 ne montre aucune lacune, et la cadence mesurée varie de 116,6 à 116,9 Hz selon les enregistrements.

![Distribution des caractéristiques par geste](figures/etape1_features_boites.png)

![Nuages de points des caractéristiques](figures/etape1_features_nuages.png)

Le glissement est isolé sur `rms_g` et `band_power_g2`. Les recouvrements concernent `stationary` et `impact` : certaines fenêtres immobiles ont un facteur de crête de 11 à 12 et une RMS proche de 0,01 g, à cause des essais perturbés s02 et s03 relevés au TP01. **Ce sont ces deux gestes que le modèle risque de confondre.**

### Étape 4 : choix de la session de test

La session de test, **`s05`**, a été choisie **avant** l'entraînement. Les sessions `s01` à `s04` servent à l'entraînement. Ce choix n'a pas été modifié après la lecture des scores.

### Étape 5 : entraînement

```sh
uv run python -m tinyml2027.train_motion --test-session s05
```

```text
train : sessions ['s01', 's02', 's03', 's04'], 204 fenêtres ; test : s05, 51 fenêtres
  CV dummy    : macro-F1 par pli [0.167, 0.167, 0.167, 0.167], moyenne 0.167
  CV logistic : macro-F1 par pli [0.98, 0.9, 0.961, 0.98], moyenne 0.955
  CV dense    : macro-F1 par pli [0.961, 0.9, 0.901, 0.961], moyenne 0.930
  TEST dummy    : accuracy 0.333, macro-F1 0.167
  TEST logistic : accuracy 0.980, macro-F1 0.980
  TEST dense    : accuracy 0.961, macro-F1 0.961
matrice de confusion du réseau sur le test (lignes = vrai, colonnes = prédit, ordre ['stationary', 'periodic', 'impact']) :
  stationary [16, 0, 1]
  periodic   [0, 17, 0]
  impact     [1, 0, 16]
artefacts : artifacts/motion
```

![Sortie de train_motion dans le terminal](captures/terminal_train_motion.png)

**Contrôle.** La première ligne liste uniquement les sessions d'entraînement : `s05` n'y figure pas.

### Étape 6 : fichiers produits

```text
calibration_train.npy  labels.json  metrics.json  model.keras  model_fp32.tflite
preprocessing.json  test_predictions.csv  training_config.json
```

Les 8 fichiers attendus sont présents.

### Variante JupyterLab

Le notebook `tp02-entrainement.ipynb` a été exécuté entièrement (*Kernel → Restart Kernel and Run All Cells*) sur notre poste. L'étape 0 indique `racine du dépôt : /Users/mac/TinyML2027` et `données : data`. Le récapitulatif de l'étape 5 confirme :

- 255 fenêtres valides sur 255, source `hardware` ;
- entraînement sur `s01` à `s04` : 204 fenêtres, dont 68 par geste ;
- test sur `s05` : 51 fenêtres ;
- un prétraitement ajusté uniquement sur les sessions d'entraînement.

**Étape 6, entraînement observé avec `s04` en validation** (11,6 s, 67 paramètres) :

![Courbes de perte et d'accuracy](figures/etape6_courbes_validation.png)

La perte d'entraînement décroît jusqu'à la fin, d'environ 0,7 à 0,045. La perte de validation atteint son minimum à l'**époque 22**, vers 0,10, puis se stabilise un peu au-dessus (environ 0,105). L'écart entre les deux courbes correspond à ce que le réseau a appris des sessions d'entraînement et qui ne se retrouve pas dans la session de validation. L'accuracy de validation finale vaut 0,961.

**Étape 7, validation croisée** : la même table que dans la commande.

| Modèle | s01 | s02 | s03 | s04 | Moyenne |
|---|---|---|---|---|---|
| dummy | 0,167 | 0,167 | 0,167 | 0,167 | 0,167 |
| logistic | 0,980 | 0,900 | 0,961 | 0,980 | **0,955** |
| dense | 0,961 | 0,900 | 0,901 | 0,961 | **0,930** |

**Étape 8, entraînement final** sur les quatre sessions (8,1 s) :

![Entraînement final](figures/etape8_entrainement_final.png)

**Étape 9, évaluation unique sur le test** :

![Matrice de confusion sur s05](figures/etape9_confusion_test.png)

**Étape 10, export et vérification** : la cellule relance la commande et compare ses prédictions à celles du notebook.

```text
mêmes classes prédites : True ; écart maximal des scores : 6.18e-07
Le notebook et la commande donnent le même modèle. Passez au TP03 avec artifacts/motion/.
```

![Étape 10 dans JupyterLab](captures/notebook_etape10_egalite.png)

## 2. Prétraitement

D'après `preprocessing.json`, les quatre entrées sont, dans l'ordre :

1. `log10(rms_g + 1e-6)`
2. `crest_factor`
3. `dominant_hz`
4. `log10(band_power_g2 + 1e-12)`

Paramètres de standardisation, calculés uniquement sur l'entraînement (`fitted_on_sessions` = `s01`, `s02`, `s03`, `s04`) :

| Entrée | Moyenne | Écart-type |
|---|---|---|
| log10(rms_g) | −2,1170 | 0,8494 |
| crest_factor | 5,0476 | 2,9111 |
| dominant_hz | 5,0971 | 3,4086 |
| log10(band_power_g2) | −4,7653 | 1,9536 |

![Entrées avant et après standardisation](figures/etape3_pretraitement.png)

Le logarithme ramène la RMS et la puissance de bande, qui couvrent plusieurs ordres de grandeur, à des étendues comparables aux deux autres entrées. La session de test n'intervient pas dans ces paramètres. Le TP03 les réutilisera tels quels sur la carte.

## 3. Validation croisée

- **Modèle de référence (`dummy`)** : 0,167 sur tous les plis. Il prédit toujours la même classe : rappel 1 pour celle-ci, 0 pour les deux autres, d'où un macro-F1 de 0,5 / 3. C'est le score minimal à dépasser.
- **Régression logistique : 0,955**, et **réseau dense : 0,930**. Ces deux scores sont nettement au-dessus de la référence du cours (0,898 et 0,864).
- **Plis les plus faibles : `s02` et `s03`**, à 0,90 pour les deux modèles. Ce sont précisément les deux sessions dont l'essai `stationary` contient des chocs (voir le TP01). Validées sur ces sessions, des fenêtres étiquetées `stationary` ressemblent à des tapotements : facteur de crête élevé, RMS d'environ 0,01 g. Elles sont donc probablement classées `impact`. Cette baisse s'explique par le **recouvrement entre `stationary` et `impact`** créé par ces perturbations. Le glissement, lui, reste bien séparé des deux autres gestes sur toutes les figures.
- Le cours signalait un pli `s03` à 0,556 sur ses données, à cause du recouvrement entre tapotements forts et glissements. Nos données ne présentent pas ce problème : le glissement n'est jamais confondu.

## 4. Test et exports

Sur les 51 fenêtres de `s05`, le réseau atteint une **accuracy de 0,961 (49 fenêtres sur 51)**, et la régression logistique 0,980 (50 sur 51). Le glissement est reconnu sans erreur (17 sur 17).

| Classe | Précision | Rappel | F1 |
|---|---|---|---|
| stationary | 0,941 | 0,941 | 0,941 |
| periodic | 1,000 | 1,000 | 1,000 |
| impact | 0,941 | 0,941 | 0,941 |

**Les deux erreurs du réseau** (`test_predictions.csv`), comparées aux médianes du rapport qualité du TP01 :

| Fenêtre | Vrai → prédit | Confiance | rms_g | crest_factor | Médianes du vrai geste |
|---|---|---|---|---|---|
| `s05_stationary_t01`, mesures 2048 à 2303 | stationary → **impact** | 1,000 | 0,0027 g | **11,8** | stationary : 0,00085 g et 3,37 |
| `s05_impact_t01`, mesures 128 à 383 | impact → **stationary** | 0,732 | 0,0093 g | **6,1** | impact : 0,0045 g et 8,29 |

1. **La première fenêtre** a un facteur de crête de 11,8, au-dessus de la médiane des tapotements (8,3). Un choc a eu lieu pendant l'essai immobile de s05, comme dans s02 et s03. Le réseau a reconnu un tapotement avec une confiance de 100 %, donc le signal ressemble vraiment à un tapotement. L'erreur vient de l'**étiquette**, pas du modèle.
2. **La deuxième fenêtre** a un facteur de crête de 6,1, bas pour un tapotement. Sa RMS de 0,0093 g correspond à celle des fenêtres immobiles perturbées de s02 et s03, que le réseau a appris à étiqueter `stationary`. Le réseau hésite (73 %). Le bruit d'étiquetage de l'entraînement explique probablement cette confusion.

Conformément à l'énoncé, le modèle n'a pas été modifié à cause de ces erreurs. Le score de test sert au bilan.

**Fichiers exportés** dans `artifacts/motion/` :

- `model.keras` et `model_fp32.tflite` : le réseau 4 → 8 (ReLU) → 3 (softmax), soit 67 paramètres. Le fichier TFLite fait environ 2 Ko.
- `preprocessing.json` et `labels.json` : le prétraitement, et l'ordre des classes `stationary`, `periodic`, `impact`.
- `calibration_train.npy` : les entrées d'entraînement standardisées, qui serviront à fixer l'échelle INT8 au TP03.
- `metrics.json`, `test_predictions.csv` et `training_config.json` : les scores, les prédictions et la configuration.

## Questions

**1. Quelle information du test pourrait se retrouver dans l'entraînement si l'on répartissait les fenêtres au hasard ?**

Deux fenêtres voisines partagent 128 mesures sur 256. Avec une répartition au hasard, une fenêtre de test aurait presque toujours une voisine dans l'entraînement : le modèle aurait déjà vu la moitié de ses mesures. De plus, toutes les fenêtres d'une même session partagent les mêmes conditions : l'emplacement et l'orientation de la carte sur la table, le rythme et la force du geste ce jour-là, et même les perturbations. Par exemple, les chocs pendant l'immobilité de s02 se retrouveraient des deux côtés. Le score mesurerait alors la capacité à reconnaître une session déjà vue, pas un nouvel enregistrement. Il serait trop optimiste. Réserver une session entière supprime ces deux fuites.

**2. La régression logistique obtient un meilleur score que le réseau sur `s05`. Quels arguments justifient le choix du réseau pour le TP03 ? Que compareriez-vous pour choisir un modèle à déployer ?**

L'écart est faible : 50 fenêtres bien classées contre 49, sur 51. Une seule fenêtre ne permet pas de conclure. Le réseau est retenu pour le TP03 parce qu'il sert à étudier la chaîne de déploiement : la conversion FP32 → INT8, le prétraitement embarqué et l'exécution avec TensorFlow Lite Micro. Avec 67 paramètres, il tient sans difficulté dans la mémoire de la Nano. Pour choisir un modèle à déployer, il faudrait comparer :

- les erreurs par classe et leur gravité ;
- la stabilité sur plusieurs sessions indépendantes (moyenne et dispersion de la validation croisée : 0,955 contre 0,930 ici, avec le même pli faible `s02`) ;
- la perte de qualité après quantification INT8 ;
- sur la carte : l'occupation de la Flash et de la RAM, la latence et la consommation.

**3. Que permettent de conclure les 51 fenêtres d'une seule session sur les performances avec une autre personne, une autre table ou une Rev2 ?**

Presque rien. Les 51 fenêtres viennent d'une seule session : même personne, même table, même carte, même jour. De plus, elles se recouvrent deux à deux, donc elles ne sont pas indépendantes. Chaque fenêtre pèse environ 2 % de l'accuracy, et une seule perturbation suffit à faire varier le score. Avec une autre personne, la vitesse du glissement et la force des tapotements changent. Avec une autre table, la transmission des chocs change. La Rev2 utilise un autre capteur (BMI270) et une autre cadence (100 Hz au lieu de 116 Hz), ce qui modifie les fréquences et le bruit. Le modèle classe d'ailleurs toujours une fenêtre dans l'une des trois classes, même pour un mouvement inconnu. Pour conclure, il faudrait de nouvelles sessions enregistrées dans ces conditions.

**4. Dans `preprocessing.json`, relevez la moyenne utilisée pour `crest_factor`. Pour une ligne de `test_predictions.csv`, comparez la valeur standardisée avec cette moyenne puis avec une moyenne supposée nulle. Expliquez l'effet d'une erreur de ce type sur l'entrée du réseau.**

La moyenne vaut **5,0476**, et l'écart-type 2,9111. Prenons la fenêtre `s05_stationary_t01` qui commence à la mesure 128, avec `crest_factor` = 3,3325 :

- avec la bonne moyenne : (3,3325 − 5,0476) / 2,9111 = **−0,589** ;
- avec une moyenne supposée nulle : 3,3325 / 2,9111 = **+1,145**.

L'erreur décale l'entrée de **1,73 écart-type**. Une fenêtre immobile, dont le facteur de crête est **sous** la moyenne de l'entraînement, se retrouve **au-dessus**, du côté des tapotements (médiane 8,3, soit une valeur standardisée d'environ +1,1). Le réseau reçoit alors une entrée qu'il n'a jamais vue pour ce geste, et ses scores, calculés à partir de ces valeurs, peuvent basculer vers `impact`. C'est pourquoi le TP03 doit appliquer exactement les mêmes moyennes et écarts-types sur la carte.

## Livrables

| Livrable demandé | Fichier |
|---|---|
| `metrics.json` | [`results/metrics.json`](results/metrics.json) |
| `test_predictions.csv` | [`results/test_predictions.csv`](results/test_predictions.csv) |
| Réponses aux questions | Section « Questions » ci-dessus |
| `artifacts/motion/`, conservé pour le TP03 | [`artifacts/`](artifacts/) (copie), et l'original dans le dépôt du cours sur le poste |
