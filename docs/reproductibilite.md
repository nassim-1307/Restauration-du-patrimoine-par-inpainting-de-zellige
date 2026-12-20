# Reproductibilité

1. Obtenir la version 1 du jeu Moroccan Zellige à partir de la page Kaggle
   référencée dans `data/sources.csv`, après lecture des licences.
2. Placer les images sources dans `archive/moroccan-zellige/`.
3. Depuis la racine du projet, exécuter les cellules de
   `notebooks/01_donnees.ipynb`, puis `notebooks/02_baseline.ipynb`.
4. Pour le GAN ou le VQ-VAE + PixelCNN, sélectionner un runtime GPU Colab/Kaggle,
   transférer les dossiers de données préparées et exécuter le notebook
   correspondant.
5. Les paramètres centraux se trouvent dans `configs/project1.json`. Les poids
   et les données ne sont pas destinés au dépôt Git.
6. Exécuter `python -m unittest discover -s tests -v` pour vérifier la logique
   de masques, la baseline de la démo et ses métriques.

La graine du découpage est 42; celle des masques de test est 123. La préparation
déduplique les images par SHA-256 avant le découpage. Les mesures de temps entre
processeurs différents ne sont pas directement comparables. Enregistrer le nom
du GPU, la VRAM totale et maximale utilisée, les versions Python/PyTorch, les
paramètres et le checkpoint de chaque expérience publiée.

`results/baseline.csv`, `results/gan.csv` et
`results/vqvae_pixelcnn.csv` contiennent les résultats actuels après
dédoublonnage. Le GAN a été exécuté sur 21 époques CUDA, VQ-VAE et PixelCNN sur
40 époques CUDA. Les checkpoints sont dans `results/`; les sorties historiques
restent séparées dans `results/legacy/`.
