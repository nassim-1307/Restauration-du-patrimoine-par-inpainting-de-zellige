# Restauration du patrimoine par inpainting de zellige

**Rapport final — Projet 1 (IA Générative Visuelle)**  
Version unifiée et mise à jour : 27 décembre 2026  
Version PDF mise en page : [`report/rapport_projet1.pdf`](rapport_projet1.pdf)

## Résumé

Ce projet étudie le remplissage de zones manquantes dans des motifs de zellige
marocain. Il prépare **1 472 images uniques** (128 × 128 RGB), dédupliquées par
SHA-256 et pHash avant découpage (`1 030 train / 220 val / 222 test`), puis
évalue de façon strictement comparable des baselines classiques, un **GAN
conditionnel** (U-Net + PatchGAN) et un modèle **VQ-VAE + PixelCNN** sur les
9 mêmes configurations fixes de masques.

- Meilleure fidélité pixel en zone manquante : **Téléa (r=7)** (`12.056 dB` PSNR zone).
- Meilleure qualité perceptuelle et vitesse : **GAN** (`LPIPS = 0.156`, soit −30 % face aux baselines, `2.2 ms/img` GPU).
- Seule méthode multimodale : **VQ-VAE + PixelCNN** (`LPIPS = 0.181`, diversité LPIPS moyenne de **`0.2223`** sur 4 propositions à 40 % de masque).
- Empreinte GPU : max **`0.48 Gio` VRAM** (limite exigée : `12 Go`).

## 1. Jeu de données et préparation

- Archive Kaggle *Moroccan Zellige* v1 (1 560 fichiers : 983 `true` + 577 `false`).
- Nettoyage : 2 doublons exacts (SHA-256) + 86 quasi-doublons perceptuels (pHash, distance Hamming ≤ 5) retirés.
- Split fixe (graine 42) : 1 030 train (70 %), 220 val (15 %), 222 test (15 %).
- Masques fixes (graine 123) : carré, irrégulier et central × 10 %, 20 %, 40 %.
- Réserves : auteurs individuels non listés par Kaggle ; quelques images `false` comportent des filigranes. Aucune image brute n'est suivie dans Git.

## 2. Méthodes et entraînement

- **Baselines classiques** : couleur moyenne, Téléa (r=3, 5, 7), Navier–Stokes (r=3, 5, 7).
- **GAN (U-Net + PatchGAN spectral)** : 35 époques (`λ_L1=20`, `λ_LPIPS=5`), meilleur checkpoint validation LPIPS à l'**époque 31** (`val_LPIPS = 0.1616`), pic VRAM **`0.483 Gio`**.
- **VQ-VAE** : codebook `K=512, D=64, channels=128`, 50 époques (`L1 + LPIPS + VQ`), perplexité finale `421`, reconstruction sans masque **`20.67 dB` / SSIM `0.818`**, pic VRAM **`0.172 Gio`**.
- **PixelCNN** : 12 couches masquées, dropout `0.1`, early stopping `patience=5` déclenché à l'époque `23`, meilleur modèle conservé à l'**époque 18** (`val_loss = 4.9087`), pic VRAM **`0.335 Gio`**, échantillonnage `temperature=0.75, top_k=50`.

## 3. Résultats globaux (222 images × 9 masques)

| Méthode | PSNR global (dB) | PSNR zone (dB) | SSIM | LPIPS ↓ | Temps (ms/img) |
|---|---:|---:|---:|---:|---:|
| Téléa (r=7) | 19.051 | 12.056 | 0.789 | 0.229 | 25.9 |
| Téléa (r=5) | 18.936 | 11.940 | 0.789 | 0.229 | 17.5 |
| Navier–Stokes (r=7) | 18.890 | 11.894 | 0.790 | 0.226 | 27.0 |
| Moyenne | 18.869 | 11.873 | 0.774 | 0.233 | 8.4 |
| Navier–Stokes (r=5) | 18.826 | 11.831 | 0.790 | 0.225 | 17.9 |
| **GAN (U-Net / PatchGAN)** | 18.745 | 11.750 | 0.787 | **0.156** | **2.2** |
| Téléa (r=3) | 18.709 | 11.714 | 0.790 | 0.226 | 11.8 |
| Navier–Stokes (r=3) | 18.707 | 11.712 | 0.790 | 0.223 | 11.8 |
| **VQ-VAE + PixelCNN** | 16.165 | 9.171 | 0.759 | **0.181** | 2259.1 |

Diversité LPIPS (VQ-VAE + PixelCNN, 4 propositions, masque 40 %) :
- `carre` : `0.2264`
- `irregulier` : `0.2099`
- `central` : `0.2306`
- **Moyenne** : **`0.2223`**

## 4. Démonstration, éthique et conclusion

L'application Streamlit (`demo/app.py`) permet de comparer toutes les méthodes
et de générer **4 propositions diverses** avec réglage de température/top-k et
export ZIP (vidéo : `demo/demo_inpainting.mp4`). Toutes les sorties sont
identifiées comme synthétiques et ne remplacent pas une validation par des
spécialistes du patrimoine.

Pour la version complète avec toutes les figures, courbes et tableaux détaillés,
consulter [`report/rapport_projet1.pdf`](rapport_projet1.pdf).
