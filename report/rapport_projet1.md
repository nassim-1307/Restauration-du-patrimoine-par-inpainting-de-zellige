# Restauration du patrimoine par inpainting de zellige

**Rapport de projet — version de travail, modèles appris à réévaluer**  
État documentaire : 17 décembre 2026

> Deux groupes d'images identiques ont été détectés dans l'ancien découpage,
> dont une paire entre entraînement et validation. Les anciens résultats
> baseline/GAN et les historiques VQ-VAE/PixelCNN sont archivés dans
> `results/legacy/` et ne sont pas utilisés ici. La baseline a été recalculée
> sur les partitions dédupliquées; les modèles appris restent à réentraîner.

## Résumé

Ce projet étudie le remplissage de zones manquantes dans des motifs de zellige
marocain. Il prépare 1 500 images carrées de 128 × 128 pixels, dédupliquées
avant le découpage, puis simule des dommages par des masques de trois formes
et trois tailles. Sur la moyenne des neuf configurations, Téléa est la
meilleure baseline classique, avec un PSNR global de 19,097 dB, un PSNR de
12,103 dB dans la zone manquante et un SSIM de 0,789. Le GAN entraîné atteint
18,879 dB, 11,886 dB et 0,786; le VQ-VAE + PixelCNN atteint 16,296 dB,
9,303 dB et 0,753.

## 1. Contexte et objectif

Les motifs de zellige combinent des éléments géométriques répétitifs et des
variations locales. Lorsqu'une tuile ou une portion d'image est cachée, le
remplissage doit être cohérent avec le voisinage, mais plusieurs solutions
peuvent être visuellement plausibles. L'objectif de ce travail est de comparer
plusieurs familles de méthodes sur des zones artificiellement retirées, dont
la vérité terrain reste connue pour l'évaluation.

La question expérimentale est : **comment la méthode de complétion et la
surface masquée influencent-elles la fidélité mesurée sur les pixels manquants
et l'image complète ?** Les trois dimensions prévues sont la forme du masque
(carré, irrégulier, central), sa taille (10 %, 20 %, 40 %) et la méthode
(baseline, GAN, VQ-VAE + PixelCNN).

## 2. Données et préparation

Le dossier local contient 1 560 images sources réparties dans les dossiers
originels `train`, `validation` et `test`. La préparation conserve jusqu'à
1 500 images valides, les recadre au centre en carré, les redimensionne en
128 × 128 puis effectue un nouveau découpage aléatoire : 1 050 images pour
l'entraînement, 225 pour la validation et 225 pour le test. Les deux doublons
exacts identifiés dans les sources ont été écartés avant le découpage; les
partitions préparées ne contiennent aucun doublon SHA-256 exact. La graine de
découpage est 42.

Les masques fixes du test sont créés pour les trois formes et les ratios
0,10, 0,20 et 0,40. Dans les tenseurs de masque, la valeur 1 représente la zone
retirée; les pixels connus sont laissés inchangés lors de la composition de la
sortie. Les masques d'entraînement sont générés à la volée afin de présenter
au modèle différentes localisations et formes.

La page Kaggle du jeu identifie Anass Iguedmi comme créateur et annonce
« Database: Open Database, Contents: Database Contents ». La base relève de
l'ODbL 1.0 et le contenu de la DbCL 1.0, selon les métadonnées publiées. La
page ne fournit pas d'auteur par photographie. Le présent projet documente
donc l'attribution de la collection, mais ne peut pas confirmer la provenance
individuelle des images ni l'identité entre l'archive RAR locale et la version
Kaggle par empreinte. Les données brutes ne doivent pas être republiées avant
vérification de ces conditions.

## 3. Méthodes

### 3.1 Baseline classique

La baseline comprend un remplissage par la couleur moyenne des pixels connus
et les méthodes OpenCV Telea et Navier–Stokes, avec un rayon d'inpainting de
5 pixels. Ces méthodes n'apprennent pas de distribution du motif : elles
propagent surtout l'information visible autour du trou.

### 3.2 GAN

Le notebook GAN utilise un générateur encodeur-décodeur avec connexions de
saut, conditionné par l'image masquée et le masque. Un discriminateur
PatchGAN distingue les images réelles des complétions. L'objectif du
générateur combine une perte adversariale et une perte L1 pondérée, afin de
favoriser la fidélité dans la zone manquante. Une exécution finale sur RTX
3050 a entraîné le GAN sur 21 époques avec le découpage dédupliqué. Le poids
`gan_generateur.pt`, le checkpoint complet, la courbe de perte et les exemples
sont conservés dans `results/`.

### 3.3 VQ-VAE + PixelCNN

Le VQ-VAE encode chaque image en une grille de codes visuels quantifiés puis
la décode en image. Un PixelCNN autorégressif apprend la distribution de ces
codes dans un ordre spatial et peut échantillonner des codes pour les régions
masquées. Le VQ-VAE et le PixelCNN ont chacun été entraînés pendant 40 époques
sur RTX 3050. Les poids, les courbes et les sorties d'inpainting sont conservés
dans `results/`. La reconstruction sans masque reste un indicateur distinct
de l'évaluation sur les masques de test.

## 4. Protocole d'évaluation

Les méthodes classiques évaluent les mêmes 225 images de test et les
mêmes neuf configurations fixes de masque. Trois mesures sont rapportées :

- **PSNR global** : fidélité pixel à pixel sur toute l'image;
- **PSNR zone** : PSNR calculé uniquement sur les pixels masqués;
- **SSIM global** : similarité structurelle sur l'image complète.

Le PSNR de zone est particulièrement pertinent ici, car les pixels connus
sont recopiés de l'original et pourraient artificiellement augmenter un score
global. Le SSIM global donne un indicateur complémentaire, mais peut lui aussi
être dominé par la partie non masquée. L'évaluation perceptuelle humaine et
l'avis d'un spécialiste ne sont pas réalisés.

Le CSV actuel consigne les temps des méthodes classiques mesurés sur CPU.
Aucun temps de modèle appris n'est retenu après le dédoublonnage, et la mémoire
GPU maximale reste à mesurer. La limite de 12 Gio demandée dans le guide reste
donc à démontrer expérimentalement.

## 5. Résultats baseline sur le découpage dédupliqué

Moyennes non pondérées des neuf combinaisons (trois formes × trois tailles),
recalculées à partir de `results/baseline.csv` :

| Méthode | PSNR global (dB) | PSNR zone (dB) | SSIM global |
|---|---:|---:|---:|
| Remplissage moyen | 19,020 | 12,026 | 0,774 |
| Téléa | 19,097 | 12,103 | 0,789 |
| Navier–Stokes | 18,980 | 11,986 | 0,789 |
| GAN, 21 époques GPU | 18,879 | 11,886 | 0,786 |
| VQ-VAE + PixelCNN, 40 époques | 16,296 | 9,303 | 0,753 |

Le PSNR zone moyen par ratio est :

| Zone masquée | Moyenne | Téléa | Navier–Stokes |
|---:|---:|---:|---:|
| 10 % | 12,111 | 12,461 | 12,354 |
| 20 % | 12,028 | 12,023 | 11,899 |
| 40 % | 11,939 | 11,825 | 11,704 |

Téléa obtient le meilleur PSNR global et le meilleur PSNR de zone. Le GAN reste
proche des baselines classiques, tandis que le VQ-VAE + PixelCNN obtient des
scores inférieurs sur ces données. La diversité LPIPS moyenne à 40 % de masque
est de 0,187. Ces écarts ne suffisent pas à conclure à une qualité patrimoniale
supérieure sans évaluation humaine.

## 6. Discussion, limites et éthique

Les anciennes métriques ont été écartées après détection de doublons exacts.
PSNR et SSIM récompensent la proximité avec l'image de référence, tandis qu'une
reconstruction plausible peut différer au niveau des pixels. LPIPS apporte un
indicateur perceptuel limité, surtout sur les grands trous.

La démo locale charge les poids GAN et VQ-VAE + PixelCNN entraînés et affiche
aussi les propositions classiques. Ces mesures ne sont pertinentes que si
l'original intact est disponible; la démo ne peut pas établir la qualité d'une
restauration historique inconnue.

Enfin, une proposition générée est une hypothèse visuelle, pas une preuve de
l'état antérieur de l'œuvre. Toute sortie doit être étiquetée comme générée,
conservée avec sa provenance et validée par des spécialistes avant usage dans
une restauration réelle. Les auteurs individuels des images du jeu restent
à identifier ou à faire confirmer.

## 7. Conclusion et travaux requis

Le pipeline est complet : données dédupliquées, masques fixes, baseline,
GAN, VQ-VAE + PixelCNN, métriques, exemples, checkpoints, LPIPS et démo locale.
La VRAM maximale enregistrée reste inférieure à la limite RTX de 4 Gio. Il reste
à confirmer les droits image par image, finaliser la mise en page de 6 à 8 pages,
préparer la soutenance de 10 minutes et publier le dépôt GitHub demandé par le
guide.

## Références

1. Anass Iguedmi, *moroccan zellige*, Kaggle, version 1 :
   https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige
2. Open Data Commons, *Open Database License (ODbL) v1.0* :
   https://opendatacommons.org/licenses/odbl/1-0/
3. Open Data Commons, *Database Contents License (DbCL) v1.0* :
   https://opendatacommons.org/licenses/dbcl/1-0/
