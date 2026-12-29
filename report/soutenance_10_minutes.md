# Soutenance — trame de 10 minutes

Support visuel PDF : [`report/soutenance_10_minutes.pdf`](soutenance_10_minutes.pdf)

| Temps | Slide | Contenu |
|---|---|---|
| 0:00–1:00 | 1–2 | Problème : compléter un zellige abîmé ; une complétion plausible n'est pas une vérité historique. |
| 1:00–2:30 | 3 | Données : Moroccan Zellige (1 560 → **1 472 images uniques** après SHA-256 + pHash), split `1 030 / 220 / 222`, 9 masques fixes, réserves de licences/filigranes. |
| 2:30–4:00 | 4 | Modèles & VRAM : baselines, GAN (ép. 31/35, `0.48 Gio`), VQ-VAE (50 ép., `0.17 Gio`) + PixelCNN (early stopping ép. 18/23, `0.33 Gio`). |
| 4:00–5:00 | 5 | Protocole : même jeu de test (222 images), PSNR zone, SSIM, LPIPS, diversité LPIPS. |
| 5:00–6:30 | 6 | Résultats : Téléa r=7 meilleur PSNR zone (`12.056 dB`), **GAN meilleur LPIPS (`0.156`) et le plus rapide (`2.2 ms/img`)**, VQ-VAE + PixelCNN (`LPIPS = 0.181`, diversité `0.222`). |
| 6:30–8:00 | 7–8 | Effet de la taille (10 % → 40 %) et de la forme ; comparaison visuelle directe. |
| 8:00–9:00 | 9 | Démo : 4 propositions diverses VQ-VAE + PixelCNN, interface Streamlit et vidéo `demo/demo_inpainting.mp4`. |
| 9:00–10:00 | 10 | Éthique, limites et pistes futures (filtrage `true` + Wikimedia, 256×256, MaskGIT). |

## Démonstration en direct

```powershell
streamlit run demo/app.py --server.address 127.0.0.1
```

Choisir un exemple du jeu de test (ou importer une image), sélectionner un masque
de 20 % ou 40 %, montrer d'abord le mode **« Comparer toutes les méthodes »**,
puis basculer sur **« 4 propositions diverses (VQ-VAE + PixelCNN) »** et tester
le curseur de température.
