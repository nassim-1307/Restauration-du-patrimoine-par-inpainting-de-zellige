# Fiche modèle — restauration de motifs de zellige

## Résumé

Le projet compare des méthodes de remplissage d'images : une couleur moyenne,
les méthodes classiques OpenCV Telea et Navier–Stokes, un GAN de type U-Net /
PatchGAN, puis une représentation VQ-VAE avec un PixelCNN autorégressif.
L'entrée est une image RGB et un masque binaire (1 = pixels manquants).

## Usage prévu

Prototypage pédagogique de restauration visuelle sur des motifs de zellige.
Les sorties sont des propositions synthétiques destinées à l'exploration, pas
des restaurations historiques authentifiées ni des preuves de l'apparence
originale d'une œuvre.

## Données d'entraînement et évaluation

- Jeu indiqué : Moroccan Zellige, version 1 sur Kaggle.
- Découpage préparé localement : 1 050 entraînement, 225 validation, 225 test.
- Résolution : 128 × 128.
- Masques d'évaluation fixes : carré, central et irrégulier, à 10 %, 20 % et
  40 %.
- Métadonnées de licence et réserves d'attribution : voir `data/README.md` et
  `data/sources.csv`.

## Résultats actuellement vérifiables

La baseline classique, le GAN et le VQ-VAE + PixelCNN ont été évalués sur les
neuf configurations fixes du nouveau jeu de test dédupliqué. Téléa atteint
19,097 dB PSNR global contre 18,879 dB pour le GAN et 16,296 dB pour
VQ-VAE + PixelCNN. Les poids sont dans `results/` et les anciennes sorties sont
dans `results/legacy/`.

## Limites et risques

- Les motifs et les répétitions peuvent rendre PSNR/SSIM peu représentatifs de
  la qualité perçue ou de la fidélité culturelle.
- Les données ne documentent pas l'auteur individuel de chaque image; voir les
  réserves de provenance.
- Un modèle peut inventer une géométrie plausible mais historiquement fausse.
- Les scores ne remplacent pas une validation par un spécialiste du patrimoine.
- Les mesures de consommation VRAM restent à enregistrer lors d'une exécution
  des notebooks sur GPU.

## État

Fiche de travail, mise à jour le 17 décembre 2026. Le réentraînement et
l'évaluation des modèles appris, la mesure VRAM, les poids et la validation
finale de licence sont encore requis avant une publication présentée comme
complète.
