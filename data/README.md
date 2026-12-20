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

Le fichier `sources.csv` fournit une ligne par fichier source local et reprend
ces métadonnées de collection. La page du jeu ne donne pas les auteurs ou URL
originelles de chaque image; l'attribution image par image reste donc à
compléter ou à faire confirmer avant redistribution. La taille et le nombre de
fichiers du RAR local ne suffisent pas à prouver qu'il est identique à la
version Kaggle : aucune vérification par empreinte n'a été effectuée.

Les masques fixes d'évaluation sont écrits dans `data/masks_test/` par
`notebooks/01_donnees.ipynb` ; les masques d'entraînement sont générés à la volée.

La préparation calcule les SHA-256 avant de répartir les images. Les 1 500
images préparées sont uniques; les deux doublons exacts trouvés parmi les
sources ont été ignorés. Après cette correction, la baseline a été recalculée.
Les anciens résultats issus du découpage précédent sont conservés dans
`results/legacy/` et ne doivent pas être comparés aux résultats courants.
