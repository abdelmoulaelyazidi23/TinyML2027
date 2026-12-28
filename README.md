# TinyML 2027 — Travaux pratiques

Travaux pratiques du module **TinyML 2027** : reconnaissance de gestes à partir de l'accéléromètre d'une Arduino Nano 33 BLE Sense (originale, IMU LSM9DS1), de l'acquisition des données jusqu'à l'entraînement du modèle.

Énoncés et outils du cours : [wld-code/TinyML2027](https://github.com/wld-code/TinyML2027).

## Sommaire

| TP | Contenu | Résultat clé |
|---|---|---|
| [TP01 — Du capteur au jeu de données](tp01-sensor-data/) | Acquisition de trois gestes sur cinq sessions, contrôle qualité, fenêtrage et calcul de quatre caractéristiques | 255 fenêtres valides sur 255, cadence mesurée de 116,6 Hz |
| [TP02 — Entraînement et évaluation du modèle](tp02-model-training/) | Prétraitement, comparaison de trois modèles par validation croisée, test sur une session réservée, export du réseau | Réseau 4-8-3 (67 paramètres) : accuracy de 0,961 sur la session de test |

Chaque dossier contient le compte rendu (`README.md`), les données ou résultats produits, les figures et les réponses aux questions de l'énoncé.
