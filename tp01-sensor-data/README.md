# TP01 — Du capteur au jeu de données

Compte rendu du [TP01 du cours TinyML2027](https://github.com/wld-code/TinyML2027/tree/main/labs/01-sensor-data) : enregistrement de trois gestes avec l'accéléromètre de la Nano 33 BLE Sense, contrôle qualité, fenêtrage et calcul de quatre caractéristiques par fenêtre.

## Environnement

| Élément | Valeur |
|---|---|
| Carte | Arduino Nano 33 BLE Sense **originale** (ABX00031), `board_id=eee781c7` |
| IMU | LSM9DS1, cadence nominale 119 Hz |
| Firmware | `imu_capture` 0.1.0 (compilé avec `arduino:mbed_nano@4.6.0`) |
| Poste | MacBook Air Apple Silicon, macOS (Darwin 25.4.0) |
| Python | 3.12.16 (environnement `uv` du cours), TensorFlow 2.21.0, NumPy 2.5.5 |
| Dépôt du cours | `wld-code/TinyML2027`, commit `ff8c754` (30/11/2026) pour les sections 1 à 6, commit `31dc3b5` (04/12/2026) pour la section 7 |
| Date des acquisitions | 1er décembre 2026 |

Identification de la carte (sketch `board_identify` du tutoriel 02) :

```text
i2c_devices=0x1E,0x39,0x5C,0x6B
lsm9ds1_whoami=0x68
lsm9ds1m_whoami=0x3D
bmi270_chipid=none
verdict=nano33ble_sense_original
```

## Contenu du dossier

| Chemin | Contenu |
|---|---|
| [`data/manifest.csv`](data/manifest.csv) | Registre des 15 enregistrements (session, geste, cadence mesurée, validité) |
| [`data/raw/`](data/raw/) | Les 15 CSV bruts (`seq`, `t_us`, `ax_g`, `ay_g`, `az_g`) et leur fiche JSON de contrôle qualité |
| [`results/features.csv`](results/features.csv) | Une ligne par fenêtre : position, validité, `fs_win_hz` et les 4 caractéristiques |
| [`results/quality_report.md`](results/quality_report.md) | Rapport produit par `build_features` |
| [`results/sections4_5_sortie.txt`](results/sections4_5_sortie.txt) | Sortie du recalcul à la main des sections 4 et 5 |
| [`figures/`](figures/) | Signaux, fenêtre de Hann et PSD, nuage des caractéristiques, anomalies |
| [`figures/plot_tp01/`](figures/plot_tp01/) | Figures produites par `tinyml2027.plot_tp01` (section 7) |
| [`scripts/`](scripts/) | Scripts d'analyse ajoutés pour ce compte rendu |

## 1. Firmware d'acquisition

```sh
./scripts/compile.sh labs/01-sensor-data/firmware/imu_capture
./scripts/upload.sh  labs/01-sensor-data/firmware/imu_capture
uv run python -m tinyml2027.capture info
```

Le firmware occupe 95 736 octets de Flash (9 %) et 46 048 octets de RAM (17 %). Réponse obtenue :

```text
INFO firmware=imu_capture 0.1.0 board_revision=original imu=LSM9DS1 odr_nominal_hz=119.00
```

## 2. Enregistrement des gestes

Cinq sessions (`s01` à `s05`), trois gestes de 20 s par session :

| Geste | Consigne suivie |
|---|---|
| `stationary` | Carte à plat, immobile |
| `periodic` | Glissement dans le sens du câble (axe x), environ un aller-retour par seconde |
| `impact` | Tapotements sur la table à 10 cm de la carte, une à deux fois par seconde |

```sh
uv run python -m tinyml2027.capture guided --session s01   # puis s02 … s05
```

Entre deux sessions, la carte a été déplacée et tournée d'un quart de tour, et le rythme du geste a légèrement varié.

**Contrôle qualité.** Les 15 essais sont `VALIDE` :

| Indicateur | Résultat sur les 15 essais |
|---|---|
| Échantillons | 2 371 par essai, sur 20,3 s |
| Cadence mesurée | 116,60 à 116,92 Hz (119 Hz nominaux) |
| Irrégularité des intervalles (CV) | ≈ 0,03 |
| Ruptures de séquence, horodatages non croissants | 0 |
| Lacunes, NaN, saturations à ±4 g | 0 |
| Fenêtres de 256 mesures sans lacune | 17 par essai |

## 3. Lecture des signaux

![Signaux bruts de la session s01](figures/mes_signaux_s01.png)

*Session s01, axe z décalé de −1 g.*

- **`stationary`** : les trois axes sont plats. La pesanteur apparaît sur z (`az_g` ≈ 0,96 g, soit un biais d'environ −0,04 g, comme sur la carte de référence du cours).
- **`periodic`** : `ax_g` oscille fortement (entre −0,25 et +0,15 g environ). Le geste a commencé avec un peu de retard (signal plat pendant environ 1,7 s au début).
- **`impact`** : une vingtaine de pics brefs, réguliers (environ 1,1 tapotement par seconde), surtout sur `az_g`.

## 4. Fenêtrage

Fenêtres de N = 256 mesures, décalées de 128 mesures. Avec 2 371 mesures : ⌊(2371 − 256) / 128⌋ + 1 = **17 fenêtres** par essai.

Recalcul à la main sur `s01_periodic_t01` ([script](scripts/tp01_s45.py), [sortie](results/sections4_5_sortie.txt)) :

```text
fenetre    0- 255 : duree 2.19 s, fs_win 116.59 Hz, dt max/median 1.08 (<1.5 ?) -> VALIDE
Nyquist = fs/2 = 58.3 Hz ; resolution FFT = fs/N = 0.455 Hz
```

- **`fs_win`** = (N − 1) / ((t_us[N−1] − t_us[0]) · 10⁻⁶) se calcule sur les horodatages de la carte, pas sur la cadence nominale. Avec 119 Hz, toutes les fréquences seraient surestimées d'environ 2 %.
- **Validité d'une fenêtre** : `seq` consécutif, `t_us` strictement croissant, et aucun intervalle supérieur à 1,5 fois la médiane. Ici, le plus grand intervalle vaut 1,08 fois la médiane.
- **Fréquence de Nyquist** : environ 58 Hz. Une vibration plus rapide serait repliée vers une fréquence plus basse, et aucun filtrage après acquisition ne pourrait la corriger.
- **Résolution spectrale** : fs/N ≈ 0,455 Hz. Les fréquences dominantes tombent sur ce pas : 0,913 Hz = 2 × 0,455 Hz.

## 5. Les quatre caractéristiques

Calculées sur l'axe x, après centrage de la fenêtre (c = x − moyenne).

| Caractéristique | Formule | Unité |
|---|---|---|
| `rms_g` | √(moyenne de c²) | g |
| `crest_factor` | max(\|c\|) / rms | — |
| `dominant_hz` | fréquence du pic de la PSD entre 0,5 et 10 Hz | Hz |
| `band_power_g2` | puissance de la PSD intégrée entre 0,5 et 10 Hz | g² |

Les valeurs recalculées à la main avec NumPy (fenêtre de Hann, FFT, PSD une face) sont **identiques** à celles du module officiel `tinyml2027.features`. Exemple sur la fenêtre du milieu de chaque essai de s01 :

```text
stationary rms=0.00050 crest=3.691 dom=2.733 Hz bp=2.884e-08  | module: 0.00050 3.691 2.733 2.884e-08
periodic   rms=0.05173 crest=3.474 dom=1.822 Hz bp=1.123e-03  | module: 0.05173 3.474 1.822 1.123e-03
impact     rms=0.00241 crest=8.913 dom=8.656 Hz bp=7.589e-07  | module: 0.00241 8.913 8.656 7.589e-07
```

![Fenêtre de Hann et PSD](figures/sections4_5.png)

*À gauche : signal centré (bleu) et signal pondéré par la fenêtre de Hann (orange), qui ramène les bords à zéro et limite les fuites spectrales. À droite : PSD en g²/Hz, la bande 0,5–10 Hz en gris et le pic retenu en rouge.*

## 6. Table de caractéristiques

```sh
uv run python -m tinyml2027.build_features
```

```text
255 fenêtres, 255 valides -> results/tp01/features.csv
condition   impact  periodic  stationary
s01             17        17          17
s02             17        17          17
s03             17        17          17
s04             17        17          17
s05             17        17          17
```

Le recalcul depuis `data/raw/` redonne un `features.csv` identique octet pour octet.

**Déciles des caractéristiques (10 % / médiane / 90 %)** :

| Geste | `rms_g` (g) | `crest_factor` | `dominant_hz` (Hz) | `band_power_g2` (g²) |
|---|---|---|---|---|
| `impact` | 0,0024 / **0,0045** / 0,0089 | 6,7 / **8,29** / 9,9 | 5,2 / **8,67** / 9,6 | 6,1·10⁻⁷ / **2,9·10⁻⁶** / 9,9·10⁻⁶ |
| `periodic` | 0,052 / **0,123** / 0,155 | 2,0 / **2,43** / 3,3 | 0,913 / **0,913** / 1,64 | 2,0·10⁻³ / **1,24·10⁻²** / 2,4·10⁻² |
| `stationary` | 0,0005 / **0,00085** / 0,0030 | 2,7 / **3,37** / 5,3 | 3,6 / **6,39** / 9,6 | 3,7·10⁻⁸ / **1,8·10⁻⁷** / 4,1·10⁻⁶ |

![Nuage des caractéristiques](figures/features_nuage.png)

### Point d'attention : essais immobiles perturbés

Le contrôle qualité vérifie l'acquisition (séquence, horodatages, lacunes), **pas l'exécution du geste**. Le nuage montre une quinzaine de fenêtres `stationary` mêlées aux `impact` (RMS > 0,002 g, crest factor jusqu'à 12). Elles viennent de deux essais :

![Perturbations dans les essais immobiles](figures/anomalies_stationary.png)

- **`s02_stationary_t01`** : trois chocs nets vers 0,6 s, 5 s et 12,3 s (table heurtée ou câble touché) ;
- **`s03_stationary_t01`** : une perturbation vers 6,5–10 s.

Ces fenêtres portent l'étiquette `stationary` alors que le signal ressemble à un tapotement. Ce bruit d'étiquetage peut gêner le TP02. Il faudra soit les réenregistrer, soit en tenir compte dans l'analyse des erreurs.

## 7. Tracé des signaux et des caractéristiques

Section ajoutée à l'énoncé le 4 décembre 2026. Figures produites avec le script du cours, sur nos propres données :

```sh
uv run python -m tinyml2027.plot_tp01 signal s01_stationary_t01
uv run python -m tinyml2027.plot_tp01 signal s01_periodic_t01
uv run python -m tinyml2027.plot_tp01 signal s01_impact_t01
uv run python -m tinyml2027.plot_tp01 features
```

```text
17 fenêtres, 17 valides -> results/tp01/figures/signal_s01_stationary_t01.png
17 fenêtres, 17 valides -> results/tp01/figures/signal_s01_periodic_t01.png
17 fenêtres, 17 valides -> results/tp01/figures/signal_s01_impact_t01.png
-> results/tp01/figures/features_boites.png
-> results/tp01/figures/features_nuages.png
```

### Signaux de la session s01

Chaque figure montre les trois axes, la bande des 17 fenêtres de 256 mesures (toutes vertes, donc valides) et l'évolution des quatre caractéristiques calculées sur l'axe x, avec un point au centre de chaque fenêtre. Le titre rappelle l'origine des données (`MESURE`), la cadence mesurée (116,6 Hz) et le verdict du contrôle qualité (`VALIDE`).

![Signal s01 stationary](figures/plot_tp01/signal_s01_stationary_t01.png)

![Signal s01 periodic](figures/plot_tp01/signal_s01_periodic_t01.png)

*Glissement : la première fenêtre a une RMS nettement plus faible (environ 0,02 g contre 0,045 à 0,06 g ensuite), car le geste a démarré environ 1,7 s après le début de l'enregistrement. La fréquence dominante vaut 0,91 Hz sur la plupart des fenêtres, avec quelques sauts vers 1,8 à 4 Hz quand le rythme du geste est moins régulier.*

![Signal s01 impact](figures/plot_tp01/signal_s01_impact_t01.png)

### Distribution des caractéristiques par geste

![Boîtes à moustaches des caractéristiques](figures/plot_tp01/features_boites.png)

![Nuages de points des caractéristiques](figures/plot_tp01/features_nuages.png)

Ces figures confirment la réponse à la question 2 :

- `rms_g` et `band_power_g2` séparent le glissement des deux autres gestes, sans recouvrement des boîtes.
- `crest_factor` sépare les tapotements (médiane 8,3) de l'immobilité (médiane 3,4).
- `dominant_hz` est très concentrée autour de 0,91 Hz pour le glissement, mais très dispersée pour l'immobilité et les tapotements.
- Les points isolés de `stationary` (crest factor de 11 à 12, RMS proche de 0,01 g) correspondent aux essais perturbés s02 et s03.

## Questions de compréhension

**1. Pourquoi faisons-nous glisser la carte dans le sens du câble ?**

Les quatre caractéristiques sont calculées uniquement sur `ax_g`. Sur la Nano, l'axe x est orienté dans la longueur de la carte, donc dans le sens du câble USB. Glisser dans cette direction produit une oscillation forte sur `ax_g` (entre −0,25 et +0,15 g sur nos signaux) et une RMS médiane de 0,123 g. En glissant en travers, le mouvement porterait surtout sur l'axe y, que les caractéristiques ignorent, et le geste `periodic` ressemblerait à `stationary`.

**2. Quelles caractéristiques distinguent le mieux le glissement des autres gestes, et les tapotements de l'immobilité ?**

- **Glissement face aux deux autres gestes** : `rms_g` et `band_power_g2` suffisent. La plus petite RMS de `periodic` (0,023 g) dépasse la plus grande RMS de `impact` (0,013 g), donc aucun recouvrement sur nos 255 fenêtres. La puissance de bande est environ 4 000 fois plus élevée. `dominant_hz` vaut 0,913 Hz en médiane, soit le rythme d'environ un aller-retour par seconde demandé (référence du cours : 0,91 Hz).
- **Tapotements face à l'immobilité** : le `crest_factor` est le meilleur indicateur, avec une médiane de 8,29 contre 3,37 (référence : 6,04 et 3,22). Un choc bref est un pic isolé très au-dessus du niveau moyen. `rms_g` aide aussi (environ 5 fois plus élevée). En revanche, `dominant_hz` n'est pas fiable pour ces deux gestes : en `stationary`, le pic vient du bruit du capteur et se répartit entre 3,6 et 9,6 Hz ; en `impact`, un choc bref étale son énergie sur une large bande, donc le pic (8,7 Hz) ne correspond pas au rythme des tapotements.
- **Limite** : la séparation `impact` / `stationary` n'est pas parfaite. Le crest factor de `stationary` monte jusqu'à 12,4, contre un minimum de 5,6 pour `impact`, à cause des essais perturbés s02 et s03 décrits plus haut.

**3. Quels défauts le contrôle qualité peut-il repérer alors qu'ils sont difficiles à voir sur une courbe ?**

Une courbe relie les points entre eux et masque :

- une mesure perdue ou dupliquée (rupture de `seq`) ;
- un horodatage qui recule ou stagne ;
- une lacune, c'est-à-dire un intervalle anormalement long, alors que le tracé reste continu ;
- une valeur non numérique, ou une saturation à ±4 g qui ressemble à un simple plateau ;
- un écart entre cadence réelle et cadence annoncée (116,6 Hz mesurés contre 119 Hz nominaux).

Le contrôle qualité vérifie `seq`, `t_us` et les valeurs ligne par ligne. Sur nos 15 essais, il ne relève aucun de ces défauts. À l'inverse, il ne voit pas un geste mal exécuté (cas s02 et s03) : seule l'inspection des signaux et des caractéristiques le révèle.

## Tests et essai de dépannage

Tests d'acquisition lancés sur le Mac du poste de travail :

```sh
uv run pytest tests/test_recording.py tests/test_capture_protocol.py
```

```text
tests/test_recording.py .......                                          [ 46%]
tests/test_capture_protocol.py ........                                  [100%]
============================== 15 passed in 0.35s ==============================
```

Ces tests couvrent notamment les pertes d'échantillons et le protocole série.

**Essai de dépannage.** Avec la carte branchée, nous avons interrogé le firmware pendant que le Serial Monitor de l'Arduino IDE était ouvert sur le même port, puis après l'avoir fermé.

1. Serial Monitor ouvert :

   ```text
   ERREUR : la carte répond : ERREUR commande_inconnue uv rl.pyINFO
   ```

2. Serial Monitor fermé :

   ```text
   /dev/cu.usbmodem1101 : INFO firmware=imu_capture 0.1.0 board_revision=original imu=LSM9DS1 odr_nominal_hz=119.00
   ```

L'énoncé prévoit une erreur à l'ouverture du port. Sous macOS, l'Arduino IDE ne réserve pas le port pour lui seul : le script a donc pu l'ouvrir, et les deux programmes ont partagé la liaison série. Du texte provenant du moniteur (`uv rl.py`) s'est mêlé à la commande `INFO`, et le firmware a répondu `commande_inconnue`. Le symptôme diffère, mais la conclusion est la même : un seul programme doit utiliser le port à la fois. Une fois le moniteur fermé, `capture info` répond de nouveau par une ligne `INFO` correcte.

## Reproduire

Depuis la racine du dépôt du cours, avec ces données copiées dans `data/` :

```sh
uv run python -m tinyml2027.build_features
uv run python tp01_s45.py                      # sections 4 et 5
uv run python -m tinyml2027.plot_tp01 signal s01_periodic_t01   # section 7
uv run python -m tinyml2027.plot_tp01 features
cd <ce dossier> && python scripts/analyse_tp01.py   # déciles, nuage, anomalies
```
