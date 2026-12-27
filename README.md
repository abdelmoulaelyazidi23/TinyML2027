# TinyML 2027 — Travaux pratiques

Comptes rendus des TP du module **TinyML 2027**, réalisés sur une Arduino Nano 33 BLE Sense (originale, IMU LSM9DS1).
Énoncés : [wld-code/TinyML2027](https://github.com/wld-code/TinyML2027).

| TP | Sujet | État |
|---|---|---|
| [TP01 — Du capteur au jeu de données](tp01-sensor-data/) | Enregistrer 3 gestes, contrôler la qualité, calculer 4 caractéristiques par fenêtre | ✅ Rendu |
| TP02 — Entraînement et évaluation du modèle | Comparer trois modèles, évaluation sur la session réservée s05 | ⏳ À venir |
| TP03 — Quantification et inférence sur la Nano | Conversion INT8, rejeu des fenêtres témoins, test en direct | ⏳ À venir |
| Projet | Sujet à préciser | ⏳ À venir |

## Résultat principal du TP01

255 fenêtres valides sur 255 (5 sessions × 3 gestes × 17 fenêtres), cadence mesurée de 116,6 à 116,9 Hz pour 119 Hz nominaux.

| Geste | `rms_g` médiane | `crest_factor` médian | `dominant_hz` médiane |
|---|---|---|---|
| `stationary` | 0,00085 g | 3,37 | (bruit) |
| `periodic` | 0,123 g | 2,43 | 0,913 Hz |
| `impact` | 0,0045 g | 8,29 | (large bande) |
