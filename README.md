# Restauration du patrimoine par inpainting

Projet 1 du guide d'IA générative visuelle : compléter des zones manquantes de
motifs de zellige et comparer des méthodes classiques, un GAN conditionnel
(U-Net / PatchGAN) et un modèle VQ-VAE + PixelCNN capable de générer **quatre
propositions diverses**.

## État d'avancement

- **Données préparées et dédupliquées** : `1 472` images uniques `128 × 128`
  (SHA-256 + pHash DCT 8×8), réparties en `1 030` entraînement, `220` validation
  et `222` test (graine `42`).
- **9 masques fixes de test** : carré, irrégulier et central × `10 %`, `20 %`,
  `40 %` (graine `123`).
- **Évaluation unifiée** : baselines classiques, GAN (meilleur checkpoint
  validation LPIPS, époque `31/35`) et VQ-VAE (`50` époques) + PixelCNN (early
  stopping à l'époque `23`, meilleur checkpoint époque `18`) tous entraînés et
  évalués sur le **même découpage dédupliqué**.
- **Limite VRAM respectée (< 12 Go)** : pics mesurés sur RTX 3050 Laptop GPU
  de `0,48 Gio` (GAN), `0,17 Gio` (VQ-VAE) et `0,33 Gio` (PixelCNN).
- **Démo interactive et vidéo** : application Streamlit (`demo/app.py`) avec
  mode comparaison **et** mode **4 propositions diverses (VQ-VAE + PixelCNN)**,
  plus vidéo de démonstration (`demo/demo_inpainting.mp4`).
- **Rapport et soutenance** : rapport final mis en page
  (`report/rapport_projet1.pdf`, `report/rapport_projet1.md`), trame et slides
  de 10 minutes (`report/soutenance_10_minutes.pdf`).
- **Tests unitaires** : 9/9 tests passent (`tests/test_inpainting.py`,
  `tests/test_learned_models.py`).

## Résultats principaux (moyenne des 9 configurations, 222 images de test)

| Méthode | PSNR global (dB) | PSNR zone (dB) ↑ | SSIM global ↑ | LPIPS ↓ | Temps (ms/img) |
|---|---:|---:|---:|---:|---:|
| Téléa (r=7) | 19.051 | **12.056** | 0.789 | 0.229 | 25.9 |
| Téléa (r=5) | 18.936 | 11.940 | 0.789 | 0.229 | 17.5 |
| Navier–Stokes (r=7) | 18.890 | 11.894 | **0.790** | 0.226 | 27.0 |
| Moyenne couleur | 18.869 | 11.873 | 0.774 | 0.233 | 8.4 |
| Navier–Stokes (r=5) | 18.826 | 11.831 | **0.790** | 0.225 | 17.9 |
| **GAN (U-Net / PatchGAN)** | 18.745 | 11.750 | 0.787 | **0.156** | **2.2** |
| Téléa (r=3) | 18.709 | 11.714 | **0.790** | 0.226 | 11.8 |
| Navier–Stokes (r=3) | 18.707 | 11.712 | **0.790** | 0.223 | 11.8 |
| **VQ-VAE + PixelCNN** | 16.165 | 9.171 | 0.759 | **0.181** | 2259.1 |

- **Qualité perceptuelle (LPIPS ↓)** : le GAN surpasse nettement toutes les
  baselines classiques (`0.156` contre `0.223–0.233`, soit **−30 %**), et
  VQ-VAE + PixelCNN fait également mieux (`0.181`).
- **Diversité LPIPS (4 propositions, masque 40 %)** : carré `0.2264`,
  irrégulier `0.2099`, central `0.2306` (**moyenne `0.2223`** ; `0` pour GAN
  et méthodes classiques).
- **Reconstruction VQ-VAE (sans masque)** : `20.67 dB` PSNR, `0.818` SSIM.

Les résultats antérieurs au dédoublonnage sont archivés séparément dans
`results/legacy/` et ne sont pas comparables.

## Installation et lancement

Depuis la racine du dépôt (`projet_ai_generative/`) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Lancer la démo interactive
```powershell
streamlit run demo/app.py --server.address 127.0.0.1
```

### Rejouer le pipeline complet
```powershell
python data/download_data.py
# Exécuter notebooks/01_donnees.ipynb puis notebooks/02_baseline.ipynb
python src/train_and_eval.py
python demo/record_demo_video.py
python report/build_deliverables.py
```

### Lancer les tests
```powershell
python -m unittest discover -s tests -v
```

## Organisation du dépôt

- `configs/project1.json` — hyperparamètres communs et plafond VRAM (12 Gio).
- `notebooks/` — `01_donnees.ipynb`, `02_baseline.ipynb`, `03_gan.ipynb`,
  `04_vqvae_pixelcnn.ipynb`, `05_evaluation.ipynb`.
- `src/` — `inpainting.py`, `learned_models.py`, `project_core.py`,
  `train_and_eval.py`.
- `data/` — scripts de téléchargement, `sources.csv` et `DATA_CARD.md` / `README.md`.
- `results/` — CSV, courbes, comparaisons visuelles, `run_metadata.json` et
  `legacy/`.
- `demo/` — application Streamlit (`app.py`) et vidéo (`demo_inpainting.mp4`).
- `report/` — rapport PDF (`rapport_projet1.pdf`), source Markdown et slides
  de soutenance (`soutenance_10_minutes.pdf`).
- `docs/` — fiche modèle, éthique/limites et guide de reproductibilité.
- `tests/` — tests unitaires (`test_inpainting.py`, `test_learned_models.py`).

## Données et licences

La page Kaggle *Moroccan Zellige* identifie **Anass Iguedmi** comme créateur et
déclare **ODbL 1.0** (base) et **DbCL 1.0** (contenu). L'archive brute inclut
983 images `true` et 577 images `false` (dont quelques motifs filigranés), sans
auteurs individuels par image ; aucune image brute ni poids `.pt` n'est suivi
par Git. Voir [data/README.md](data/README.md) et
[docs/ethique_et_limites.md](docs/ethique_et_limites.md).
