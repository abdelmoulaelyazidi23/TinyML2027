# TP03 — Quantification et déploiement TinyML

Compte rendu du [TP03 du cours TinyML2027](https://github.com/wld-code/TinyML2027/tree/main/labs/03-embedded-inference). Le réseau du [TP02](../tp02-model-training/) est converti en INT8, puis déployé sur la Nano 33 BLE Sense. On vérifie ensuite que ses décisions et ses calculs concordent avec les références Python, avant de reconnaître les gestes en direct.

## Environnement et version du modèle

| Élément | Valeur |
|---|---|
| Carte | Arduino Nano 33 BLE Sense **originale**, IMU LSM9DS1, `arduino:mbed_nano:nano33ble@4.6.0` |
| Firmware | `infer_nano` 0.1.0, TensorFlow Lite Micro (`Arduino_TensorFlowLite @7948b85e`, INT8 par tenseur) |
| Poste | MacBook Air Apple Silicon, macOS, Python 3.12.16, TensorFlow 2.21.0 |
| Modèle | `motion-local` : réseau 4 → 8 (ReLU) → 3 (softmax), 67 paramètres, entraîné au TP02 sur `s01` à `s04` |
| SHA-256 du modèle INT8 | `3bbe3711326c0234d6b67a693386128ac7d79cd8de02f3f21b5b3226141c0787` |
| SHA-256 du modèle FP32 | `d55d2c43c714f778fdd5cb5b07e47e3ae9d8c2595f292fce6c985074c43a3636` |
| Données | nos captures du TP01 (`data/`), session de test `s05` |

## Contenu du dossier

| Chemin | Contenu |
|---|---|
| [`results/comparison.json`](results/comparison.json) | FP32 contre INT8 sur les 51 fenêtres de test (**livrable**) |
| [`results/quant_study_summary.csv`](results/quant_study_summary.csv) | Étude des sept réseaux, une ligne par réseau (**livrable**) ; le détail par pli est dans `quant_study.csv` |
| [`results/release_manifest.json`](results/release_manifest.json) | Manifeste : empreintes, paramètres INT8, tolérances (**livrable**) |
| [`results/logs/`](results/logs/) | Journaux de rejeu (`replay-*.txt`) et des essais en direct (`live-*.txt`) (**livrables**) |
| [`artifacts/`](artifacts/) | `model_int8.tflite`, `model_fp32.tflite`, `golden_vectors.npz`, prétraitement et classes |
| [`firmware_headers/`](firmware_headers/) | `model_data.h`, `model_params.h` et `golden.h`, générés pour le firmware |
| [`notebook/`](notebook/) | Notebook du TP exécuté de bout en bout avec la carte (`CARTE = True`) |
| [`figures/`](figures/) | Figures produites par les scripts et le notebook |
| [`captures/`](captures/) | Captures d'écran du terminal |

## 1. Quantification du modèle

```sh
uv run python -m tinyml2027.quantize_motion
```

```text
FP32 2064 octets, INT8 2192 octets ; opérateurs ['FULLY_CONNECTED', 'FULLY_CONNECTED', 'SOFTMAX']
entrée int8 scale=0.0157202 zp=-33 ; sortie int8 scale=0.00390625 zp=-128
test s05 : accuracy FP32 0.961, INT8 0.961, accord 1.000, écart max de score 0.0152, entrées saturées 0
8 golden vectors ; version motion-local ; en-têtes écrits dans labs/03-embedded-inference/firmware/infer_nano
```

![Sortie de quantize_motion](captures/01_quantize_motion.png)

- **Calibration** sur les 204 fenêtres d'entraînement standardisées : les entrées vont de −1,492 à 2,517. L'échelle vaut donc (2,517 + 1,492) / 255 = **0,01572**, et le zéro **−33**. La sortie softmax utilise une échelle de 1/256 et un zéro de −128.
- **Sur le test `s05`**, les modèles FP32 et INT8 ont la même accuracy (0,961) et prédisent **la même classe pour les 51 fenêtres**. Le plus grand écart de score vaut 0,0152, soit environ 3,9 crans de 1/256. Aucune entrée n'est saturée.
- **Taille** : le fichier INT8 fait **2 192 octets**, contre **2 064** pour le FP32 (+6,2 %). Les poids seuls passent de 224 à 56 octets, mais pour un réseau de 67 paramètres cette économie ne compense pas le reste du format : métadonnées, paramètres de quantification, biais en int32.

![Scores FP32 et INT8 sur le test](figures/C1_scores_fp32_int8.png)

## 2. Quantification de plusieurs réseaux

```sh
uv run python -m tinyml2027.quant_study
```

| Réseau | Paramètres | FP32 (o) | INT8 (o) | INT8 / FP32 | Accuracy FP32 | Accuracy INT8 | Accord |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| 4-3 (logistique) | 15 | 1 360 | 1 520 | +11,8 % | 0,931 | 0,926 | 0,995 |
| 4-4-3 | 35 | 1 904 | 2 120 | +11,3 % | 0,941 | 0,941 | 1,000 |
| **4-8-3 (TP02)** | 67 | 2 040 | 2 176 | +6,7 % | 0,931 | 0,931 | 1,000 |
| 4-16-3 | 131 | 2 316 | 2 272 | −1,9 % | 0,941 | 0,941 | 1,000 |
| 4-32-3 | 259 | 2 832 | 2 456 | −13,3 % | 0,926 | 0,926 | 1,000 |
| 4-64-3 | 515 | 3 856 | 2 808 | −27,2 % | 0,926 | 0,926 | 1,000 |
| 4-16-16-3 | 403 | 3 868 | 3 160 | −18,3 % | 0,917 | 0,912 | 0,995 |

```text
7 réseaux x 4 plis en 126 s ; session s05 exclue des plis
accord FP32/INT8 minimal 0.995 ; écart max entre la simulation NumPy et LiteRT : 0 LSB
```

![Sept réseaux en FP32 et en INT8](figures/quant_study.png)

- **La simulation NumPy de l'inférence entière reproduit exactement LiteRT** : 0 LSB d'écart pour tous les réseaux et tous les plis.
- **La quantification ne change presque aucune décision.** Sur 28 couples FP32/INT8 (7 réseaux × 4 plis, 1 428 fenêtres), seules **deux fenêtres** changent de classe : une avec la régression logistique et une avec le 4-16-16-3, soit un accord de 0,995 pour chacun de ces deux réseaux. La référence du cours n'en comptait qu'une, avec la régression logistique. Le 4-16-16-3 a aussi le plus grand écart de score (0,25), ce qui s'explique probablement par sa deuxième couche cachée, qui ajoute une étape d'arrondi.
- **Le fichier INT8 devient plus petit que le FP32 entre 8 et 16 neurones cachés**, comme dans la référence. Il gagne jusqu'à 27 % avec le 4-64-3, qui a le plus de poids à compresser.
- Notre 4-8-3 obtient 0,931 en validation croisée, en FP32 comme en INT8, contre 0,892 dans la référence.

## 3. Caractéristiques en C++ sur l'ordinateur

```sh
uv run pytest tests/test_features_cpp.py -v
```

```text
tests/test_features_cpp.py::test_cpp_features_match_python PASSED      [100%]
1 passed in 1.47s
```

La plus grande erreur relative entre le C++ en float32 et Python en float64 vaut **9,9 × 10⁻⁷**, pour une tolérance de 10⁻⁴. L'écart maximal sur `dominant_hz` est de **0 Hz**, pour une tolérance d'une case, soit environ 0,456 Hz.

## 4. Compilation et téléversement

```sh
./scripts/compile.sh labs/03-embedded-inference/firmware/infer_nano
./scripts/upload.sh  labs/03-embedded-inference/firmware/infer_nano
```

| Ressource | Utilisé | Disponible | Part |
|---|--:|--:|--:|
| Flash (programme et modèle) | 183 896 octets | 983 040 octets | 18 % |
| RAM statique (variables globales, arena comprise) | 61 792 octets | 262 144 octets | 23 % |
| Arena TensorFlow Lite Micro | **788 octets** | 4 096 octets | 19 % |

Aucune ligne `ERREUR` n'apparaît à l'initialisation.

## 5. Rejeu des fenêtres témoins sur la carte

```sh
uv run python -m tinyml2027.board replay
```

```text
carte : infer_nano 0.1.0 original LSM9DS1, modèle motion-local 2192 octets, arena 788/4096 octets
                    nom features   xq   yq     classe    attendu  feat_us  invoke_us statut
   s05_stationary_t01@0       OK 0lsb 0lsb stationary stationary      666        108     OK
s05_stationary_t01@1024       OK 0lsb 0lsb stationary stationary      621         90     OK
     s05_periodic_t01@0       OK 0lsb 0lsb   periodic   periodic      639        118     OK
  s05_periodic_t01@1024       OK 0lsb 0lsb   periodic   periodic      668         91     OK
       s05_impact_t01@0       OK 0lsb 0lsb     impact     impact      664        108     OK
    s05_impact_t01@1024       OK 0lsb 0lsb     impact     impact      647        107     OK
  synthetique_constante       OK 0lsb 0lsb stationary stationary      173         91     OK
  synthetique_sinus_2hz       OK 0lsb 0lsb   periodic   periodic      668        100     OK
rejeu : 8/8 OK, statut OK
SHA-256 du modèle sur la carte 3bbe3711326c0234…, quantize_motion 3bbe3711326c0234… : même modèle
```

![Compilation, téléversement et rejeu](captures/04_compile_upload_replay.png)

- **8 témoins sur 8 validés** : les 4 caractéristiques, les codes INT8 d'entrée (`xq`) et de sortie (`yq`) et la classe sont identiques à la référence Python, avec **0 LSB d'écart**.
- **L'empreinte annoncée par la carte est celle du modèle généré** : la carte exécute donc bien notre modèle.
- **Le rejeu a été refait depuis le notebook**, après une nouvelle compilation et un nouveau téléversement, avec le même résultat : « REJEU ACCEPTÉ ».

Journaux : [`replay-20261228T205959Z.txt`](results/logs/replay-20261228T205959Z.txt) (terminal) et [`replay-20261228T212834Z.txt`](results/logs/replay-20261228T212834Z.txt) (notebook).

## 6. Reconnaissance des gestes en direct

```sh
uv run python -m tinyml2027.board live --gesture stationary --seconds 20
uv run python -m tinyml2027.board live --gesture periodic   --seconds 20
uv run python -m tinyml2027.board live --gesture impact     --seconds 20
uv run python -m tinyml2027.board summary results/tp03/live-*.txt
```

| Geste | Fenêtres | Correctes | Incertaines | Meilleur score moyen | Prédictions |
|---|--:|--:|--:|--:|---|
| `stationary` | 17 | **17** | 0 | 1,00 | stationary 17 |
| `periodic` | 17 | **17** | 0 | 1,00 | periodic 17 |
| `impact` | 17 | **4** | 4 | 0,72 | stationary 7, periodic 6, impact 4 |

Un deuxième essai `stationary`, lancé depuis le notebook (partie F2), donne aussi **17/17**, avec une fenêtre incertaine (0,5 / 0,5) au moment où la RMS a légèrement augmenté (0,0014 g).

![Scores et RMS en direct](figures/F3_scores_direct.png)

![Les trois essais dans le terminal](captures/05_live_trois_gestes.png)

**Analyse.** L'immobilité et le glissement sont reconnus sans erreur, avec un score de 1,00. Pendant le glissement, la fréquence dominante reste à **0,92 Hz**, comme dans les données d'entraînement.

Les tapotements sont mal reconnus, et les valeurs mesurées en direct expliquent pourquoi :

| | RMS des tapotements | Facteur de crête |
|---|---|---|
| Entraînement (TP01), médiane | **0,0045 g** (maximum 0,013 g) | 8,3 |
| En direct | **0,013 à 0,037 g** | 8 à 14 |

Le facteur de crête correspond bien à des chocs. En revanche, la RMS est **3 à 8 fois plus élevée** qu'à l'entraînement : les tapotements en direct étaient plus forts, ou plus proches de la carte, que pendant la capture. Ces fenêtres sortent du domaine appris par le modèle :

- certaines ont une RMS proche de celle des fenêtres immobiles perturbées de s02 et s03 (environ 0,01 g, crête élevée), étiquetées `stationary` à l'entraînement, et sont donc classées `stationary` ;
- les plus fortes se rapprochent de la RMS du glissement et sont classées `periodic`, parfois avec un score élevé (0,92 à 0,98).

Ce résultat montre deux limites du modèle. Il ne reconnaît bien que des gestes **exécutés comme à la capture** : l'énoncé demande d'ailleurs de reprendre la position et la force utilisées au TP01. Et **un score élevé ne garantit pas une bonne réponse** pour une entrée éloignée de l'entraînement.

## 7. Ressources et temps de calcul

| Mesure | Rejeu | Direct |
|---|---|---|
| Caractéristiques, prétraitement et quantification (`feat_us`) | 621 à 668 µs (173 µs pour la fenêtre constante) | 613 à 662 µs |
| Inférence (`invoke_us`) | 90 à 118 µs | 90 à 136 µs |
| Intervalle entre deux décisions | — | 128 / 117,3 Hz ≈ **1,09 s** |

Le calcul complet d'une décision prend au plus environ 0,8 ms, soit **0,07 %** de l'intervalle entre deux décisions. L'inférence seule (136 µs au plus) en représente 0,012 %. La carte a donc une très large marge. La fenêtre constante est traitée plus vite (173 µs), probablement parce que le contrat fixe directement ses caractéristiques à zéro quand la RMS est inférieure à 10⁻⁶ g.

## Exercices du notebook

**A1. Où sont stockés le modèle et les activations pendant l'inférence ?**
Le modèle (`g_model` dans `model_data.h`, 2 192 octets) est une constante compilée dans la **Flash**. Les activations et les tenseurs de travail sont en **SRAM**, dans l'*arena* de l'interpréteur : 788 octets utilisés sur 4 096.

**A2. Quantifiez et déquantifiez 0,0093. Son code indique-t-il une saturation ?**
Avec l'échelle de l'exemple, 0,0093 représente environ 0,5 cran. Le code arrondi vaut **−57**, c'est-à-dire le zéro, et sa déquantification redonne **0** (erreur de −0,0093). Ce n'est pas une saturation : le code brut est déjà dans [−128, 127]. C'est une erreur d'**arrondi**, inférieure à un demi-cran.

**A3. Calculez l'échelle et le zéro pour la plage [−0,5 ; 2,05].**
Échelle = (2,05 − (−0,5)) / 255 = 2,55 / 255 = **0,01**. Zéro = round(−128 − (−0,5) / 0,01) = −128 + 50 = **−78**. Le code −128 représente donc −0,5, et le code 127 représente 2,05.

**A4. Pourquoi la bibliothèque et la configuration du convertisseur doivent-elles correspondre ?**
Le firmware doit savoir lire le fichier produit : son schéma (version 3), ses types de tenseurs (INT8 par tenseur) et ses opérateurs. Notre fichier n'utilise que `FULLY_CONNECTED` et `SOFTMAX`, qui sont enregistrés dans le firmware. Un opérateur absent, ou une quantification non prise en charge, ferait échouer l'initialisation sur la carte.

**A5. Combien de paramètres et de multiplications-accumulations les deux couches utilisent-elles par fenêtre ?**
Couche 1 : 8 × 4 = 32 poids et 8 biais. Couche 2 : 3 × 8 = 24 poids et 3 biais. Cela fait **67 paramètres** et **56 multiplications-accumulations** (32 + 24) par fenêtre.

**B1. Quelle sortie donnerait le même neurone avec un biais de −0,75 ?**
La somme pondérée vaut 0,625. Avec ce biais, la valeur avant ReLU est 0,625 − 0,75 = −0,125, et la ReLU donne **0**.

**B2. Avec un biais de −0,75, quel code obtient-on après ReLU ?**
Le biais devient −12 dans l'échelle de l'accumulateur. L'accumulateur vaut alors −2, soit −1 cran de sortie, ce qui donne le code intermédiaire 4. La ReLU le ramène au code du zéro, **5**, qui se déquantifie en **0** : on retrouve le résultat FP32.

**B3. Quel tableau comparer d'abord si les quatre codes d'entrée concordent et que les sorties divergent ?**
Il faut d'abord comparer la **couche cachée** : ses accumulateurs, puis ses codes après ReLU. Un écart à cet endroit se propage aux logits, puis aux scores. Dans notre cas, la fenêtre `s05_impact_t01@128` donne des codes softmax identiques à la main et avec LiteRT ([56, −128, −56]), et l'écart vaut **0 LSB sur les 51 fenêtres** de test.

**C1. Combien de fenêtres les deux modèles classent-ils mal ensemble ?**
Sur nos 51 fenêtres de test, **2**, les mêmes pour les deux modèles puisque l'accord est de 100 % : la fenêtre immobile avec un choc (`s05_stationary_t01@2048`, prédite `impact`) et la fenêtre de tapotement faible (`s05_impact_t01@128`, prédite `stationary`).

**C2. De combien le fichier FP32 dépasse-t-il le budget de ses paramètres ?**
Les 67 paramètres FP32 occupent 268 octets, et le fichier en fait 2 064. Il dépasse donc ce budget de **1 796 octets**. Ce surplus correspond à la structure du format : tenseurs, opérateurs, métadonnées et signatures. En INT8, les paramètres n'occupent que 100 octets, mais le fichier en fait 2 192, car il ajoute en plus les paramètres de quantification de chaque tenseur.

**C3. Pourquoi le nombre de codes extrêmes ne suffit-il pas à compter les écrêtages ?**
Un arrondi peut tomber exactement sur −128 ou 127 sans qu'il y ait écrêtage. Pour compter les vrais écrêtages, il faut comparer le code brut avant bornage au code après bornage. Sur notre test, **aucune entrée** n'atteint un code extrême : le tableau est vide et `input_saturation` vaut 0.

**C4. Pourquoi exclure s05 des plis, même pour étudier un écart de taille ?**
`s05` est réservée à l'évaluation finale du modèle choisi au TP02. Si on l'utilisait pour comparer des architectures ou leur quantification, on prendrait des décisions au vu du test, qui ne serait plus indépendant. La validation croisée sur `s01` à `s04` suffit pour mesurer l'effet de la quantification.

**D1. Le rejeu peut-il réussir pour un témoin que LiteRT a mal classé ?**
Oui. Le rejeu vérifie que la carte reproduit la prédiction de **LiteRT** : mêmes caractéristiques, mêmes codes et même classe. Il ne vérifie pas que cette prédiction est juste. Un témoin mal classé par LiteRT passe donc le rejeu, si la carte se trompe de la même façon.

**D2. Pourquoi la vérification de l'empreinte du modèle doit-elle être complétée par un rejeu ?**
Le SHA-256 ne garantit que les **octets du modèle**. Le prétraitement (moyennes, écarts-types, epsilons dans `model_params.h`), le calcul des caractéristiques en C++ et le capteur sont hors du modèle. Seul le rejeu vérifie toute la chaîne, du signal à la classe.

**D3. Pourquoi la fenêtre constante demande-t-elle un traitement distinct dans la vérification relative ?**
Pour une fenêtre constante, les caractéristiques de référence valent 0 : une erreur relative, qui divise par la référence, n'y est pas définie. Le contrat de données prévoit une branche dédiée : quand la RMS est inférieure à 10⁻⁶ g, les trois autres caractéristiques valent zéro. Le rejeu le vérifie avec le témoin `synthetique_constante`, qui donne les codes d'entrée [−128, −128, −128, −128].

**E1. Où le firmware refuse-t-il des intervalles irréguliers en direct ?**
Dans `snapshot_window`, appelé par `live_step` avant `classify`. La fenêtre est rejetée si les horodatages ne sont pas strictement croissants, ou si un intervalle dépasse 1,5 fois la médiane des intervalles, comme dans le contrôle qualité Python du TP01.

**E2. Que risque une arena de 512 octets pour le build qui utilise 788 octets ?**
L'allocation des tenseurs échoue, puisqu'il manque 276 octets. Le firmware affiche alors `ERREUR init=AllocateTensors`, et aucune inférence n'est possible.

**E3. Quelle bibliothèque de capteur vérifier si l'en-tête annonce BMI270 sur une V1 ?**
Le firmware a été compilé pour la Rev2 (`NANO_REV2`, bibliothèque `Arduino_BMI270_BMM150`). Sur une carte originale, il faut recompiler sans `REV=rev2` pour utiliser **`Arduino_LSM9DS1`**. Notre en-tête annonce bien `original LSM9DS1`.

**E4. Que faut-il vérifier si tous les écarts sont nuls mais que le SHA-256 diffère ?**
La carte exécute alors un autre modèle que celui du manifeste. Il faut vérifier qu'on interroge le bon port, comparer l'empreinte au `model_int8_sha256` du manifeste, puis respecter l'ordre : générer les en-têtes, compiler, téléverser. Dans notre cas, les deux empreintes concordent (`3bbe3711326c0234…`).

**F1. Avec un pas de 64, quel serait le recouvrement et l'intervalle entre décisions ?**
Le recouvrement serait de (256 − 64) / 256 = **75 %**. L'intervalle entre décisions serait de 64 / 116,2 ≈ **0,55 s**, au lieu de 1,10 s avec un pas de 128.

**F2. Geste absent de l'entraînement : quelle classe et quel score ? Pourquoi le seuil de 0,6 ne suffit-il pas ?**
Nos tapotements trop forts (RMS 3 à 8 fois supérieure à celle de l'entraînement) jouent le rôle d'un geste hors du domaine appris. Ils ont été classés `periodic` avec des scores de **0,92, 0,93 et 0,98**, et `stationary` avec des scores de 0,66 à 0,78. Seules 4 fenêtres sur 17 sont passées sous le seuil de 0,6. Le softmax répartit toujours un total de 1 entre les trois classes connues : il n'existe pas de classe « inconnu », et une entrée éloignée de l'entraînement peut obtenir un score élevé. Le seuil ne repère que les hésitations entre classes, pas les gestes inconnus.

**F3. Quel pourcentage de 1,1 s représente 130 µs ?**
130 × 10⁻⁶ / 1,1 ≈ **0,012 %**. Avec le calcul des caractéristiques (environ 660 µs), une décision complète prend moins de 0,8 ms, soit environ 0,07 % de l'intervalle.

**G. Quels fichiers permettent de reproduire et de vérifier votre résultat ?**
- Le modèle : `model_int8.tflite`, avec son empreinte dans `release_manifest.json`.
- Le prétraitement et les classes : `preprocessing.json` et `labels.json`.
- Les en-têtes compilés : `model_data.h`, `model_params.h` et `golden.h`.
- Les témoins : `golden_vectors.npz`.
- Les comparaisons : `comparison.json` et `quant_study_summary.csv`.
- Les journaux de rejeu et de direct, dont l'en-tête rappelle le firmware, la carte, la version et le SHA-256 du modèle.

Le SHA-256 relie le modèle du manifeste à celui exécuté par la carte. Le champ `acceptance_status` du manifeste reste « non testé sur carte », car il est écrit avant le rejeu : c'est le journal de rejeu, avec la même empreinte, qui établit l'acceptation matérielle.

## Questions de synthèse

1. **Pourquoi calibrer avec l'entraînement ? Quand une entrée est-elle écrêtée ?** La calibration fixe les plages INT8 : elle fait partie du modèle et doit rester indépendante du test. Une entrée est écrêtée quand son code arrondi sort de [−128, 127]. Sur notre test, aucune ne l'est.
2. **Pourquoi comparer les codes si la classe est identique ?** Une erreur de prétraitement peut modifier les codes sans changer la classe gagnante sur quelques témoins, puis la changer sur d'autres fenêtres. Le premier code qui diffère indique où chercher : entrée (caractéristiques, prétraitement) ou sortie (modèle, bibliothèque).
3. **Geste absent de l'entraînement ?** Le score est une sortie softmax, toujours répartie entre les classes connues. Comme vu en F2, il peut être élevé pour une entrée inconnue. Le seuil de 0,6 ne signale que les hésitations.
4. **Arena de 512 octets ?** L'allocation échoue (`ERREUR init=AllocateTensors`), car le modèle a besoin de 788 octets.
5. **Pourquoi le 4-8-3 est-il plus gros en INT8, et le 4-64-3 plus petit ?** Pour le 4-8-3, l'économie sur les poids (168 octets) ne compense pas les paramètres de quantification ajoutés et le reste du format. Le 4-64-3 a beaucoup plus de poids à compresser : son fichier INT8 est 27,2 % plus petit.
6. **Pourquoi écarter la session de test de l'étude des sept réseaux ?** Pour que le test reste une évaluation indépendante du 4-8-3 retenu au TP02. La validation croisée suffit pour mesurer l'effet de la quantification.

## Livrables

| Livrable demandé | Fichier |
|---|---|
| `comparison.json` | [`results/comparison.json`](results/comparison.json) |
| `quant_study_summary.csv` | [`results/quant_study_summary.csv`](results/quant_study_summary.csv) |
| Réponses aux exercices | Sections « Exercices du notebook » et « Questions de synthèse » |
| Résultat du test C++ hôte | Section 3 : `1 passed` |
| Journal du rejeu | [`results/logs/`](results/logs/) : `replay-*.txt`, 8/8 OK |
| Prédictions en direct | [`results/logs/`](results/logs/) : `live-*.txt` |
| Mesures de ressources | Sections 4 et 7 |
| Manifeste | [`results/release_manifest.json`](results/release_manifest.json) |
| Révision, versions, empreinte | Section « Environnement et version du modèle » |
