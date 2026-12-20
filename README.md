# Restauration du patrimoine par inpainting

Projet 1 du guide d'IA générative visuelle : compléter des zones manquantes de
motifs de zellige et comparer une baseline classique, un GAN et un VQ-VAE +
PixelCNN.

## État d'avancement

- Préparation des données exécutée : 1 500 images redimensionnées en 128 × 128,
  réparties en 1 050 entraînement, 225 validation et 225 test.
- Les fichiers identiques ont été dédupliqués avant le découpage; les
  partitions préparées ne contiennent aucun doublon SHA-256 exact.
- Masques de test disponibles : carré, central et irrégulier, pour des zones de
  10 %, 20 % et 40 %.
- Baselines classiques recalculées sur les données dédupliquées; les neuf
  configurations par méthode sont dans `results/baseline.csv`.
- Le GAN a été réentraîné sur 21 époques GPU; ses poids, métriques, courbes et
  exemples sont conservés dans `results/`.
- Le VQ-VAE et le PixelCNN ont été entraînés pendant 40 époques CUDA. Les
  métriques d'inpainting et la diversité LPIPS sont dans `results/`.
- Les anciens résultats antérieurs au dédoublonnage sont archivés dans
  `results/legacy/` et ne sont pas comparables aux résultats actuels.
- Les cellules d'entraînement VQ-VAE et PixelCNN sauvegardent désormais un
  checkpoint à chaque époque et reprennent automatiquement si le fichier est
  présent dans `results/`.
- Démo interactive locale disponible pour comparer les baselines aux modèles
  GAN et VQ-VAE + PixelCNN entraînés.
- Les paramètres expérimentaux communs et la limite VRAM de 12 Gio sont
  centralisés dans `configs/project1.json`; les notebooks GAN et VQ enregistrent
  le pic de mémoire GPU par époque lorsqu'ils tournent sur CUDA.

## Installation et lancement

Depuis la racine du projet :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run demo/app.py --server.address 127.0.0.1
```

Ouvrir ensuite l'adresse locale affichée par Streamlit. La démo accepte une
image, un masque généré ou un PNG de masque (blanc = zone manquante), affiche
quatre propositions et calcule PSNR global, PSNR sur la zone manquante et SSIM.
Ces mesures sur une image chargée sont illustratives ; l'évaluation scientifique
doit être faite sur le jeu de test.

Pour télécharger les données, installer et configurer Kaggle CLI sans placer
ses identifiants dans le dépôt, puis exécuter
`.\data\download_dataset.ps1`. Extraire l'archive dans
`archive\moroccan-zellige`, puis générer l'inventaire avec
`.\data\build_sources_manifest.ps1`. Les dépendances complémentaires sont
listées dans `requirements-models.txt`. Colab/Kaggle fournit normalement
PyTorch; sur une machine locale, installer PyTorch et torchvision avec le
sélecteur officiel adapté à la version CUDA de la carte, puis installer
`requirements-models.txt`.

## Notebooks et résultats

Les notebooks numérotés sont dans `notebooks/` :

1. `notebooks/01_donnees.ipynb` — préparation, masques et chargeur de données.
2. `notebooks/02_baseline.ipynb` — remplissage par moyenne, Téléa et Navier–Stokes.
3. `notebooks/03_gan.ipynb` — entraînement et évaluation du GAN.
4. `notebooks/04_vqvae_pixelcnn.ipynb` — entraînement VQ-VAE + PixelCNN,
   évaluation d'inpainting et mesure de diversité LPIPS.

Lancer Jupyter depuis la racine du projet afin que les chemins `data/`,
`archive/` et `results/` restent valides. Une exécution de GAN ou VQ-VAE est
prévue sur Colab/Kaggle avec GPU ; le temps d'entraînement ne doit pas être
confondu avec l'exécution locale de la démo.

Les mesures baseline courantes sont dans `results/baseline.csv`. Les anciens
résultats sont conservés séparément dans `results/legacy/`; ils provenaient
d'un découpage contenant des doublons exacts entre partitions et ne doivent pas
être utilisés comme résultats finaux. Les checkpoints `.pt`/`.pth`, les
données brutes et les images prétraitées sont exclus de Git par `.gitignore`.

Moyenne des neuf configurations (3 formes de masque × 3 tailles), sur le jeu
de test :

| Méthode | PSNR global (dB) | PSNR zone manquante (dB) | SSIM global |
|---|---:|---:|---:|
| Moyenne couleur | 19.020 | 12.026 | 0.774 |
| Téléa | 19.097 | 12.103 | 0.789 |
| Navier–Stokes | 18.980 | 11.986 | 0.789 |
| GAN, 21 époques GPU | 18.879 | 11.886 | 0.786 |
| VQ-VAE + PixelCNN, 40 époques | 16.296 | 9.303 | 0.753 |

La diversité LPIPS moyenne du VQ-VAE + PixelCNN à 40 % de masque est de
0,187. La VRAM maximale enregistrée est 0,52 Gio pour le GAN, 0,16 Gio pour
le VQ-VAE et 0,33 Gio pour le PixelCNN.

## Données et droits

La page Kaggle identifie Anass Iguedmi comme créateur et indique ODbL 1.0 pour
la base et DbCL 1.0 pour le contenu. L'inventaire de 1 560 fichiers et les
réserves d'attribution sont dans `data/sources.csv` et [data/README.md](data/README.md).
Les auteurs individuels ne sont pas indiqués par la page, et l'identité de
l'archive locale n'a pas été vérifiée par empreinte. Ne pas republier les images
avant d'avoir confirmé ces points et les obligations des licences.

Une fiche modèle, les limites éthiques, la reproductibilité, un rapport de
travail et une trame de soutenance sont disponibles dans `docs/` et `report/`.
Le rapport reste provisoire tant que les modèles appris ne sont pas réentraînés
et évalués sur ce nouveau découpage, et que la mesure VRAM n'est pas ajoutée.

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Prochaines étapes scientifiques

1. Confirmer l'attribution des images et l'identité de la version de l'archive.
2. Réentraîner les modèles sur GPU, conserver les checkpoints et enregistrer le
   pic VRAM; les notebooks vérifient le plafond configuré de 12 Gio.
3. Exécuter l'évaluation d'inpainting et LPIPS du VQ-VAE + PixelCNN, puis
   intégrer un modèle appris à la démo.
4. Finaliser le rapport, les exemples visuels et la soutenance après ces mesures.
