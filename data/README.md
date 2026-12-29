# Données

`archive/` contient les images sources locales et `data/processed/` les images
128 × 128 réparties en entraînement, validation et test. Les deux emplacements
sont exclus du contrôle de version.

## Source et licence déclarées

Le jeu utilisé est [Moroccan Zellige, version 1 sur Kaggle](https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige).
Les métadonnées publiques de Kaggle nomment **Anass Iguedmi** comme créateur
du jeu et déclarent **ODbL 1.0 pour la base** et **DbCL 1.0 pour le contenu**.
Les licences sont consultables sur
[Open Data Commons ODbL](https://opendatacommons.org/licenses/odbl/1-0/) et
[Open Data Commons DbCL](https://opendatacommons.org/licenses/dbcl/1-0/).

Le fichier `sources.csv` fournit une ligne par fichier source local (1 560 fichiers)
et reprend ces métadonnées de collection. La page du jeu ne donne pas les auteurs
ni les URL originelles de chaque image ; l'attribution image par image reste donc
à compléter avant toute redistribution publique.

## Composition et nettoyage

L'archive d'origine provient d'un jeu binaire :
- `true` : 983 images (motifs géométriques de zellige marocain et rosaces) ;
- `false` : 577 images (autres carreaux décoratifs / azulejos, dont quelques
  images portant des filigranes de banques d'images).

Avant le découpage aléatoire (graine `42`, proportions `70 / 15 / 15`), la
préparation (`notebooks/01_donnees.ipynb`) :
1. vérifie l'empreinte **SHA-256** et élimine **2 doublons exacts** ;
2. calcule le **pHash DCT 8×8** (seuil de Hamming ≤ 5) et élimine **86 quasi-doublons** ;
3. recadre au centre en carré et redimensionne en **128 × 128 RGB** (bicubique).

Partition finale active : **1 472 images uniques** (`1 030` entraînement,
`220` validation, `222` test). Les masques fixes d'évaluation (carré, central,
irrégulier × 10 %, 20 %, 40 %, graine `123`) sont générés dans `data/masks_test/`.

## Téléchargement

Installer et configurer Kaggle CLI hors du dépôt, puis utiliser au choix :
- `.\data\download_dataset.ps1` (PowerShell) ;
- `python data/download_data.py` (Python, extrait dans `archive/moroccan-zellige`).

Générer ensuite l'inventaire avec `.\data\build_sources_manifest.ps1`.
Les anciens résultats produits avant dédoublonnage sont archivés séparément
dans `results/legacy/` et ne doivent pas être comparés aux résultats courants.
