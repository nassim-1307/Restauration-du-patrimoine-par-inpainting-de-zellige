# Soutenance — trame de 10 minutes

Cette trame reflète les résultats actuellement disponibles. Les anciens scores
GAN et baseline ont été écartés après détection de doublons exacts entre les
partitions; ne pas les présenter comme résultats. Les modèles appris doivent
être réévalués sur le découpage dédupliqué.

| Temps | Contenu |
|---|---|
| 0:00–1:00 | Problème : zones manquantes dans un zellige; une complétion plausible n'est pas une vérité historique. |
| 1:00–2:00 | Jeu de données : 1 500 images, 128×128, split 70/15/15; réserves de provenance et licence. |
| 2:00–3:00 | Masques : carré, irrégulier, central; 10 %, 20 %, 40 %. |
| 3:00–4:30 | Baseline : moyenne, Telea et Navier–Stokes; GAN U-Net/PatchGAN; principe VQ-VAE et PixelCNN. |
| 4:30–6:00 | Protocole : mêmes images et masques, PSNR global, PSNR zone, SSIM; limites de mesure. |
| 6:00–7:30 | Résultats actuels : comparer Téléa, GAN et VQ-VAE/PixelCNN; montrer les exemples et le tableau. |
| 7:30–8:30 | Limites : PSNR/SSIM, diversité LPIPS, VRAM 4 Gio, provenance à confirmer. |
| 8:30–9:30 | Éthique : sorties synthétiques, validation par spécialiste, attribution des images. |
| 9:30–10:00 | Conclusion et prochaines étapes vérifiables. |

## Démonstration

Ouvrir l'application avec `streamlit run demo/app.py`, choisir une image
autorisée, sélectionner un masque de 20 %, puis comparer les quatre méthodes
classiques. Expliquer que cette démo valide l'interface, pas les modèles
appris. Ne pas montrer des scores mesurés sur une image téléversée comme s'il
s'agissait de la moyenne du jeu de test.
