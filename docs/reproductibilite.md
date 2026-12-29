# Reproductibilité

## Environnement

1. Installer Python 3.10+ et créer un environnement virtuel :
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```
   Pour l'accélération GPU, installer PyTorch/torchvision adaptés à la version
   CUDA locale (Google Colab et Kaggle les fournissent déjà).

2. Télécharger *Moroccan Zellige* (Kaggle v1) dans `archive/moroccan-zellige/`
   via `.\data\download_dataset.ps1` ou `python data/download_data.py`.

## Exécution complète de bout en bout

Les hyperparamètres communs et la limite VRAM (`12 Gio`) sont centralisés dans
`configs/project1.json`. Graine de découpage : `42` ; graine des masques de test : `123`.

1. **Préparation & masques** : exécuter `notebooks/01_donnees.ipynb`
   (dédoublonnage SHA-256 + pHash → `1 030 train / 220 val / 222 test`, 9 masques
   fixes dans `data/masks_test/`).
2. **Baselines classiques** : exécuter `notebooks/02_baseline.ipynb`
   (génère `results/baseline.csv`).
3. **Modèles appris (GAN + VQ-VAE + PixelCNN) et comparaisons globales** :
   ```powershell
   python src/train_and_eval.py
   ```
   (Équivalent reproductible et unifié des notebooks `03_gan.ipynb` et
   `04_vqvae_pixelcnn.ipynb` ; enregistre les meilleurs checkpoints, les courbes,
   le pic VRAM GPU et `results/run_metadata.json`.)
4. **Analyse et synthèse** : ouvrir `notebooks/05_evaluation.ipynb`.
5. **Démo interactive et vidéo** :
   ```powershell
   streamlit run demo/app.py --server.address 127.0.0.1
   python demo/record_demo_video.py
   ```
6. **Rapport PDF (6–8 pages) et slides de soutenance (10 min)** :
   ```powershell
   python report/build_deliverables.py
   ```
7. **Tests unitaires** :
   ```powershell
   python -m unittest discover -s tests -v
   ```

Les sorties antérieures au dédoublonnage sont archivées dans `results/legacy/`
et ne doivent pas être comparées aux résultats finaux.
