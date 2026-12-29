# Éthique, patrimoine et limites

Ce système génère des propositions visuelles synthétiques à partir du contexte
local d'une image. Il ne retrouve pas la vérité historique d'une partie
manquante. Toutes les sorties doivent être identifiées comme **synthétiques**
et ne doivent jamais être présentées comme des restaurations authentiques sans
validation par des spécialistes du patrimoine.

## Provenance et licences

Le jeu *Moroccan Zellige* est attribué à Anass Iguedmi sur Kaggle, qui déclare
**ODbL 1.0** pour la base et **DbCL 1.0** pour le contenu. Toutefois :
- la fiche ne documente pas les photographes ou auteurs individuels de chaque
  image ;
- le dossier `false` (577 images sur 1 560) inclut des carreaux décoratifs non
  zellige dont certaines images comportent des filigranes visibles (ex. `123RF`).

Aucune image brute n'est donc republiée dans Git. Avant toute diffusion publique,
il convient de filtrer strictement les sources autorisées (par ex. Wikimedia
Commons avec auteur, URL et licence individuelle vérifiés dans un CSV).

## Biais et limites des métriques

Le jeu peut surreprésenter certains styles, couleurs et symétries. Les scores
automatiques (PSNR global, PSNR zone manquante, SSIM et LPIPS) mesurent une
similarité avec une image de référence masquée artificiellement : ils ne
mesurent ni l'authenticité historique, ni la qualité artisanale, ni
l'acceptabilité culturelle d'une proposition.

Les images téléversées dans la démo Streamlit sont traitées localement ; ne pas
y importer de contenu confidentiel ou protégé sans autorisation.
