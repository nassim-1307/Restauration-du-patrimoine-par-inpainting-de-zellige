# Fiche modèle — restauration de motifs de zellige

## Résumé

Le projet compare trois familles de méthodes d'inpainting :
1. **Baselines classiques** : couleur moyenne, OpenCV Téléa (r=3, 5, 7) et
   Navier–Stokes (r=3, 5, 7).
2. **GAN conditionnel** : générateur U-Net (`base_channels=64`) et discriminateur
   PatchGAN spectral, entraîné avec BCE + L1 pondérée (`λ=20`) + LPIPS (`λ=5`).
3. **VQ-VAE + PixelCNN** : quantification EMA (`K=512, D=64, channels=128`) et
   PixelCNN autorégressif (12 couches masquées, dropout `0.1`, early stopping),
   échantillonnage `temperature=0.75, top_k=50`.

## Usage prévu

Prototypage pédagogique de restauration visuelle sur des motifs de zellige.
Les sorties sont des **propositions synthétiques** destinées à l'exploration,
jamais des restaurations historiques authentifiées.

## Données d'entraînement et évaluation

- Source : *Moroccan Zellige* v1 (Kaggle, Anass Iguedmi, ODbL 1.0 / DbCL 1.0).
- Dédoublonnage SHA-256 (2 doublons) + pHash DCT 8×8 (86 quasi-doublons).
- Découpage fixe (graine `42`) : **1 030 train / 220 val / 222 test** (1 472 img).
- Résolution : `128 × 128` RGB.
- Masques fixes de test (graine `123`) : carré, central, irrégulier × `10 %`,
  `20 %`, `40 %`.

## Résultats vérifiés (split unifié, 222 images de test)

| Méthode | PSNR global (dB) | PSNR zone (dB) | SSIM | LPIPS ↓ | Pic VRAM |
|---|---:|---:|---:|---:|---:|
| Téléa (r=7) | 19.051 | 12.056 | 0.789 | 0.229 | CPU |
| Navier–Stokes (r=7) | 18.890 | 11.894 | 0.790 | 0.226 | CPU |
| Moyenne | 18.869 | 11.873 | 0.774 | 0.233 | CPU |
| **GAN (ép. 31/35)** | 18.745 | 11.750 | 0.787 | **0.156** | **0.48 Gio** |
| **VQ-VAE + PixelCNN (ép. 18/23)** | 16.165 | 9.171 | 0.759 | **0.181** | **0.17 / 0.33 Gio** |

- **Reconstruction VQ-VAE sans masque** : `20.67 dB` PSNR, `0.818` SSIM.
- **Diversité LPIPS (4 propositions, masque 40 %)** : `0.2264` (carré),
  `0.2099` (irrégulier), `0.2306` (central) — moyenne **`0.2223`**.
- **Matériel** : NVIDIA GeForce RTX 3050 Laptop GPU (`4,0 Gio` VRAM), PyTorch
  `2.11.0+cu128` — bien sous le plafond de `12 Gio`.

## Limites et risques

- Les motifs répétitifs rendent PSNR/SSIM peu représentatifs de la qualité
  visuelle perçue.
- Le dataset Kaggle ne liste pas les auteurs individuels et inclut une classe
  `false` contenant quelques images filigranées.
- Sur les grands masques (40 % carré/central), le GAN présente des artefacts de
  grille et le PixelCNN perd en cohérence géométrique globale.
- L'inférence VQ-VAE + PixelCNN est séquentielle (~2,3 s/image en moyenne).
- Toute sortie nécessite la validation d'un spécialiste du patrimoine.

## État

Fiche finalisée le 27 décembre 2026 à partir de `results/run_metadata.json` et
`results/comparaison_globale.csv`.
