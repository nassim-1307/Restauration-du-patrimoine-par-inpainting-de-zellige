from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
REPORT_DIR = PROJECT_ROOT / "report"

NAVY = "#0f294a"
BLUE = "#1d4e89"
LIGHT_BLUE = "#eff6ff"
SLATE = "#1e293b"
MUTED = "#475569"
BORDER = "#cbd5e1"
AMBER_BG = "#fffbeb"
AMBER_BD = "#d97706"
GREEN = "#15803d"


def fmt_method(name: str) -> str:
    return {
        "moyenne": "Moyenne couleur",
        "telea_r3": "Téléa (r=3)",
        "telea_r5": "Téléa (r=5)",
        "telea_r7": "Téléa (r=7)",
        "ns_r3": "Navier–Stokes (r=3)",
        "ns_r5": "Navier–Stokes (r=5)",
        "ns_r7": "Navier–Stokes (r=7)",
        "gan": "GAN (U-Net/PatchGAN)",
        "vqvae_pixelcnn": "VQ-VAE + PixelCNN",
    }.get(name, name)


def _new_a4() -> plt.Figure:
    return plt.figure(figsize=(8.27, 11.69))


def _a4_chrome(fig: plt.Figure, page_num: int, total_pages: int = 8) -> None:
    ax = fig.add_axes([0, 0, 1, 1], frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.plot([0.07, 0.93], [0.955, 0.955], color=BORDER, lw=0.8)
    ax.text(0.07, 0.963, "Projet 1 — Restauration du patrimoine par inpainting de zellige", fontsize=7.5, color=MUTED)
    ax.text(0.93, 0.963, "IA Générative Visuelle", fontsize=7.5, color=MUTED, ha="right")
    ax.plot([0.07, 0.93], [0.055, 0.055], color=BORDER, lw=0.8)
    ax.text(0.07, 0.036, "Sorties générées synthétiques • Usage pédagogique", fontsize=7.5, color=MUTED)
    ax.text(0.93, 0.036, f"Page {page_num} / {total_pages}", fontsize=7.5, color=MUTED, ha="right")


def _heading(ax: plt.Axes, y: float, text: str, size: float = 13.5) -> float:
    ax.text(0.07, y, text, fontsize=size, fontweight="bold", color=NAVY, va="top")
    ax.plot([0.07, 0.93], [y - 0.025, y - 0.025], color=BLUE, lw=1.8)
    return y - 0.042


def _subheading(ax: plt.Axes, y: float, text: str) -> float:
    ax.text(0.07, y, text, fontsize=10.2, fontweight="bold", color=BLUE, va="top")
    return y - 0.026


def _para(ax: plt.Axes, y: float, text: str, width: int = 92, size: float = 9.0, line_h: float = 0.0175) -> float:
    lines = textwrap.wrap(text, width=width)
    for line in lines:
        ax.text(0.07, y, line, fontsize=size, color=SLATE, va="top")
        y -= line_h
    return y - 0.008


def _bullets(ax: plt.Axes, y: float, items: list[str], width: int = 88, size: float = 8.9, line_h: float = 0.0168) -> float:
    for item in items:
        wrapped = textwrap.wrap(item, width=width)
        for i, line in enumerate(wrapped):
            prefix = "•  " if i == 0 else "   "
            ax.text(0.08, y, prefix + line, fontsize=size, color=SLATE, va="top")
            y -= line_h
        y -= 0.004
    return y - 0.005


def _box(ax: plt.Axes, y: float, h: float, title: str, text: str, bg: str = LIGHT_BLUE, bd: str = BLUE, width: int = 86) -> float:
    ax.add_patch(FancyBboxPatch((0.07, y - h), 0.86, h, boxstyle="round,pad=0.006,rounding_size=0.008",
                                facecolor=bg, edgecolor=bd, linewidth=1.2))
    ax.text(0.09, y - 0.012, title, fontsize=9.0, fontweight="bold", color=bd, va="top")
    yy = y - 0.032
    for line in textwrap.wrap(text, width=width):
        ax.text(0.09, yy, line, fontsize=8.5, color=SLATE, va="top")
        yy -= 0.016
    return y - h - 0.018


def _add_image(fig: plt.Figure, rect: list[float], path: Path, caption: str | None = None) -> None:
    ax = fig.add_axes(rect)
    im = Image.open(path)
    ax.imshow(im)
    ax.axis("off")
    if caption:
        fig.text(rect[0] + rect[2] / 2, rect[1] - 0.012, caption, fontsize=7.6, color=MUTED,
                 ha="center", va="top", style="italic")


def _draw_table(fig: plt.Figure, rect: list[float], col_labels: list[str], rows: list[list[str]],
                col_widths: list[float] | None = None, font_size: float = 8.0) -> None:
    ax = fig.add_axes(rect)
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=col_labels, colWidths=col_widths,
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)
    tbl.scale(1, 1.32)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor(BORDER)
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(NAVY)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#f8fafc" if r % 2 == 0 else "white")
            cell.get_text().set_color(SLATE)
            if c == 0:
                cell.get_text().set_ha("left")


def build_report_pdf(summary: pd.DataFrame, df_all: pd.DataFrame, df_div: pd.DataFrame, meta: dict) -> Path:
    pdf_path = REPORT_DIR / "rapport_projet1.pdf"
    split = meta["split"]
    gan_m = meta["gan"]
    vq_m = meta["vqvae_pixelcnn"]
    div_mean = float(df_div["diversite_LPIPS"].mean())
    gan_row = summary[summary["methode"] == "gan"].iloc[0]
    vq_row = summary[summary["methode"] == "vqvae_pixelcnn"].iloc[0]
    best_z = summary.iloc[0]
    best_lp = summary.sort_values("LPIPS").iloc[0]
    max_vram = max(gan_m["peak_vram_gib"], vq_m["vqvae_peak_vram_gib"], vq_m["pixelcnn_peak_vram_gib"])

    with PdfPages(pdf_path) as pdf:
        # PAGE 1: COVER
        fig = _new_a4()
        ax = fig.add_axes([0, 0, 1, 1], frameon=False)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=NAVY, edgecolor="none"))
        ax.add_patch(Rectangle((0, 0.25), 1, 0.75, facecolor="#143963", edgecolor="none", alpha=0.45))
        ax.add_patch(Rectangle((0.08, 0.76), 0.14, 0.008, facecolor="#60a5fa", edgecolor="none"))
        ax.text(0.08, 0.785, "PROJETS D'IA GÉNÉRATIVE VISUELLE  •  PROJET 1", fontsize=10, color="#bfdbfe", fontweight="bold")
        ax.text(0.08, 0.695, "Restauration du patrimoine\npar inpainting de zellige", fontsize=28, color="white", fontweight="bold", va="top", linespacing=1.22)
        ax.text(0.08, 0.54, "\n".join(textwrap.wrap(
            "Comparaison rigoureuse entre méthodes classiques (Moyenne, Téléa, Navier–Stokes), "
            "GAN conditionnel (U-Net / PatchGAN) et VQ-VAE + PixelCNN sur un découpage dédupliqué unifié.", 54)),
            fontsize=12.5, color="#e2e8f0", va="top", linespacing=1.5)

        kpis = [
            (f"{split['total']}", "Images uniques\n(SHA-256 + pHash)"),
            (f"{max_vram:.2f} Gio", "Pic VRAM maximal\n(limite : 12 Gio)"),
            (f"{div_mean:.3f}", "Diversité LPIPS\n(4 prop., 40 %)"),
        ]
        for i, (val, lbl) in enumerate(kpis):
            x = 0.08 + i * 0.29
            ax.add_patch(FancyBboxPatch((x, 0.30), 0.25, 0.12, boxstyle="round,pad=0.008,rounding_size=0.012",
                                        facecolor="#1e4976", edgecolor="#60a5fa", linewidth=1.0))
            ax.text(x + 0.125, 0.375, val, fontsize=19, color="white", fontweight="bold", ha="center", va="center")
            ax.text(x + 0.125, 0.328, lbl, fontsize=8.5, color="#dbeafe", ha="center", va="center")

        ax.plot([0.08, 0.92], [0.20, 0.20], color="#60a5fa", lw=0.8, alpha=0.6)
        ax.text(0.08, 0.165, f"Jeu de données : Moroccan Zellige (Kaggle v1, Anass Iguedmi) — Split 70/15/15 : {split['train']} train / {split['val']} val / {split['test']} test",
                fontsize=9.0, color="#dbeafe")
        ax.text(0.08, 0.13, f"Matériel : {meta['device']} ({meta['total_vram_gib']} Gio VRAM)  •  PyTorch {meta['torch']}  •  Python {meta['python']}",
                fontsize=9.0, color="#dbeafe")
        ax.text(0.08, 0.095, f"Rapport généré le {meta['timestamp_utc'][:10]}  •  Version finale unifiée", fontsize=9.0, color="#93c5fd")
        pdf.savefig(fig); plt.close(fig)

        # PAGE 2: RÉSUMÉ & DONNÉES
        fig = _new_a4(); _a4_chrome(fig, 2)
        ax = fig.add_axes([0, 0, 1, 1], frameon=False); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        y = _heading(ax, 0.92, "1. Résumé exécutif et problématique")
        y = _para(ax, y, "Les motifs de zellige marocain associent géométrie répétitive et variations locales de couleur et d'usure. Lorsqu'une portion d'image est manquante, l'inpainting ne cherche pas à retrouver une vérité historique unique, mais à proposer une ou plusieurs complétions visuellement cohérentes avec le contexte visible.")
        y = _box(ax, y, 0.072, "Question expérimentale",
                 "Comment la famille de méthode (classique, adversariale, discrète autorégressive), la forme du masque (carré, irrégulier, central) et la surface manquante (10 %, 20 %, 40 %) influencent-elles la fidélité, la qualité perceptuelle et la diversité ?")
        y = _para(ax, y, f"Toutes les évaluations sont menées sur le même découpage dédupliqué ({split['train']} train / {split['val']} val / {split['test']} test en 128×128 px) et les mêmes 9 configurations fixes de masques. La meilleure fidélité pixel en zone manquante revient à {fmt_method(best_z['methode'])} ({best_z['PSNR_zone']:.3f} dB), le meilleur score perceptuel LPIPS à {fmt_method(best_lp['methode'])} ({best_lp['LPIPS']:.3f}, −30 % face aux baselines), et le VQ-VAE + PixelCNN est la seule méthode capable de proposer 4 hypothèses distinctes (diversité LPIPS moyenne de {div_mean:.4f} à 40 %).")
        y = _heading(ax, y - 0.012, "2. Jeu de données, dédoublonnage et masques")
        y = _para(ax, y, "L'archive locale Moroccan Zellige (Kaggle, v1) rassemble 1 560 fichiers issus d'un jeu binaire (true : 983 images géométriques de zellige ; false : 577 images d'autres carreaux décoratifs / azulejos). Le prétraitement applique :")
        y = _bullets(ax, y, [
            "Dédoublonnage exact SHA-256 : 2 doublons stricts supprimés avant le découpage.",
            f"Dédoublonnage perceptuel pHash (DCT 8×8, Hamming ≤ 5) : 86 quasi-doublons retirés, conservant {split['total']} images uniques.",
            "Recadrage carré centré et redimensionnement en 128 × 128 RGB (bicubique).",
            f"Découpage reproductible (graine 42) : {split['train']} train (70 %), {split['val']} val (15 %), {split['test']} test (15 %).",
            "Masques fixes de test (graine 123) : carré, irrégulier et central × 10 %, 20 % et 40 %.",
        ])
        _add_image(fig, [0.10, 0.17, 0.80, 0.30], RESULTS / "masks_grid.png",
                   "Figure 1 — Les 9 configurations fixes de masques (carré, irrégulier, central × 10 %, 20 %, 40 %).")
        _box(ax, 0.135, 0.068, "Réserves de licences et qualité du jeu de données",
             "Kaggle identifie Anass Iguedmi (ODbL 1.0 base / DbCL 1.0 contenu) sans auteurs individuels par photo. Certaines images false présentent des filigranes (ex. 123RF / alamy) ; les images brutes ne sont donc pas redistribuées dans Git.",
             bg=AMBER_BG, bd=AMBER_BD, width=88)
        pdf.savefig(fig); plt.close(fig)

        # PAGE 3: ARCHITECTURES & ENTRAÎNEMENT
        fig = _new_a4(); _a4_chrome(fig, 3)
        ax = fig.add_axes([0, 0, 1, 1], frameon=False); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        y = _heading(ax, 0.92, "3. Architectures et entraînement des modèles")
        y = _subheading(ax, y, "3.1 Baselines classiques (sans apprentissage)")
        y = _bullets(ax, y, [
            "Moyenne couleur : remplit la zone masquée par la couleur RGB moyenne des pixels visibles.",
            "Téléa (cv2.INPAINT_TELEA, rayons 3, 5, 7) : propagation rapide par marche rapide depuis les bords.",
            "Navier–Stokes (cv2.INPAINT_NS, rayons 3, 5, 7) : diffusion inspirée de la mécanique des fluides.",
        ])
        y = _subheading(ax, y - 0.004, "3.2 GAN conditionnel (U-Net + PatchGAN spectral)")
        y = _para(ax, y, f"Générateur U-Net (base_channels={gan_m['base_channels']}) prenant en entrée l'image masquée et le masque (4 canaux), couplé à un discriminateur PatchGAN à normalisation spectrale. Perte combinée : BCE adversariale + L1 pondérée (λ={gan_m['lambda_l1']:.0f}) + LPIPS perceptuel (λ={gan_m['lambda_lpips']:.0f}). Entraîné {gan_m['epochs']} époques sur RTX 3050 ({gan_m['train_seconds']/60:.1f} min) ; meilleur checkpoint validation LPIPS retenu à l'époque {gan_m['best_epoch']} (val_LPIPS = {gan_m['best_val_lpips']:.4f}).")
        _add_image(fig, [0.07, 0.505, 0.86, 0.175], RESULTS / "gan_pertes.png",
                   f"Figure 2 — Courbes d'entraînement GAN ({gan_m['epochs']} époques) ; meilleur modèle à l'époque {gan_m['best_epoch']}.")

        y = _subheading(ax, 0.455, "3.3 VQ-VAE + PixelCNN (génération multimodale)")
        y = _para(ax, y, f"VQ-VAE (K=512 codes, D=64, channels={vq_m['vqvae_channels']}, mise à jour EMA) entraîné {vq_m['vqvae_epochs']} époques avec perte L1 + LPIPS + VQ (perplexité finale : 421). Un PixelCNN autorégressif (12 couches masquées, dropout 0.1) apprend ensuite la distribution des grilles 32×32 (×4 flips) avec early stopping (patience=5, arrêt époque {vq_m['pixelcnn_epochs_run']}, meilleur checkpoint époque {vq_m['pixelcnn_best_epoch']}, val_loss={vq_m['pixelcnn_best_val_loss']:.4f}). Échantillonnage contrôlé par température={vq_m['temperature']} et top-k={vq_m['top_k']}.")
        _add_image(fig, [0.07, 0.105, 0.42, 0.23], RESULTS / "vqvae_reconstruction.png",
                   f"Figure 3 — Reconstruction VQ-VAE ({vq_m['vqvae_recon_psnr_db']} dB, SSIM {vq_m['vqvae_recon_ssim']}).")
        _add_image(fig, [0.51, 0.105, 0.42, 0.23], RESULTS / "pixelcnn_pertes.png",
                   f"Figure 4 — Entropie croisée PixelCNN (best : ép. {vq_m['pixelcnn_best_epoch']}).")
        pdf.savefig(fig); plt.close(fig)

        # PAGE 4: PROTOCOLE & RÉSULTATS GLOBAUX
        fig = _new_a4(); _a4_chrome(fig, 4)
        ax = fig.add_axes([0, 0, 1, 1], frameon=False); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        y = _heading(ax, 0.92, "4. Protocole d'évaluation et empreinte GPU")
        y = _bullets(ax, y, [
            "PSNR global (dB ↑) : fidélité pixel sur toute l'image (influencée par les pixels connus recopiés).",
            "PSNR zone (dB ↑) : fidélité calculée uniquement dans le masque — mesure pixel la plus juste.",
            "SSIM global (↑) : similarité structurelle globale (luminance, contraste, structure).",
            "LPIPS perceptuel (↓) : distance AlexNet, plus proche du jugement visuel humain.",
            "Diversité LPIPS (↑) : distance moyenne entre les 6 paires de 4 propositions (masque 40 %, 50 images).",
        ])
        _draw_table(fig, [0.07, 0.68, 0.86, 0.10],
                    ["Modèle / Phase", "Époques", "Meilleure ép.", "Pic VRAM (Gio)", "Durée"],
                    [
                        ["GAN (U-Net + PatchGAN)", f"{gan_m['epochs']}", f"{gan_m['best_epoch']}", f"{gan_m['peak_vram_gib']:.3f}", f"{gan_m['train_seconds']/60:.1f} min"],
                        ["VQ-VAE (512 × 64)", f"{vq_m['vqvae_epochs']}", f"{vq_m['vqvae_epochs']}", f"{vq_m['vqvae_peak_vram_gib']:.3f}", f"{vq_m['vqvae_train_seconds']/60:.1f} min"],
                        ["PixelCNN (early stopping)", f"{vq_m['pixelcnn_epochs_run']} / {vq_m['pixelcnn_max_epochs']}", f"{vq_m['pixelcnn_best_epoch']}", f"{vq_m['pixelcnn_peak_vram_gib']:.3f}", f"{vq_m['pixelcnn_train_seconds']/60:.1f} min"],
                    ],
                    col_widths=[0.36, 0.15, 0.17, 0.18, 0.14], font_size=8.1)
        _para(ax, 0.655, f"Les trois phases restent très largement sous le plafond de 12 Go VRAM demandé par le guide (pic maximal : {max_vram:.2f} Gio sur {meta['device']}), garantissant l'exécution sur Google Colab ou Kaggle.")

        _heading(ax, 0.595, "5. Résultats quantitatifs globaux (222 images × 9 masques)")
        g_rows = [
            [fmt_method(r["methode"]), f"{r['PSNR']:.3f}", f"{r['PSNR_zone']:.3f}", f"{r['SSIM']:.3f}", f"{r['LPIPS']:.3f}", f"{r['ms_par_image']:.1f}"]
            for _, r in summary.iterrows()
        ]
        _draw_table(fig, [0.07, 0.30, 0.86, 0.235],
                    ["Méthode", "PSNR (dB)", "PSNR zone ↑", "SSIM ↑", "LPIPS ↓", "ms/img"],
                    g_rows, col_widths=[0.34, 0.13, 0.14, 0.12, 0.13, 0.14], font_size=8.0)

        _para(ax, 0.268, f"Analyse clé : Téléa (r=7) maximise le PSNR zone ({best_z['PSNR_zone']:.3f} dB) car il interpole localement la couleur moyenne des bords. Cependant, le GAN obtient un LPIPS très nettement meilleur ({gan_row['LPIPS']:.3f} contre 0.223–0.233 pour les baselines, soit −30 % d'erreur perceptuelle) en seulement {gan_row['ms_par_image']:.1f} ms/image sur GPU. Le VQ-VAE + PixelCNN devance lui aussi toutes les baselines en LPIPS ({vq_row['LPIPS']:.3f}) tout en offrant une diversité réelle ({div_mean:.4f}).")
        _subheading(ax, 0.185, "Diversité LPIPS VQ-VAE + PixelCNN (4 propositions, masque 40 %)")
        d_rows = [[r["masque"], f"{int(r['taille_%'])} %", f"{r['diversite_LPIPS']:.4f}"] for _, r in df_div.iterrows()]
        d_rows.append(["Moyenne", "40 %", f"{div_mean:.4f}"])
        _draw_table(fig, [0.18, 0.08, 0.64, 0.085],
                    ["Forme du masque", "Surface", "Diversité LPIPS moyenne ↑"],
                    d_rows, col_widths=[0.38, 0.24, 0.38], font_size=8.0)
        pdf.savefig(fig); plt.close(fig)

        # PAGE 5: EFFET TAILLE & FORME
        fig = _new_a4(); _a4_chrome(fig, 5)
        ax = fig.add_axes([0, 0, 1, 1], frameon=False); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        y = _heading(ax, 0.92, "6. Effet de la taille et de la forme de la zone manquante")
        keep = ["moyenne", "telea_r7", "ns_r7", "gan", "vqvae_pixelcnn"]
        short = {"moyenne": "Moyenne", "telea_r7": "Téléa r7", "ns_r7": "NS r7", "gan": "GAN", "vqvae_pixelcnn": "VQ+PCNN"}
        sub = df_all[df_all["methode"].isin(keep)]

        _subheading(ax, y, "6.1 PSNR zone moyen (dB) selon la taille du masque")
        piv_s = sub.pivot_table(index="taille_%", columns="methode", values="PSNR_zone")[keep]
        _draw_table(fig, [0.07, 0.725, 0.86, 0.11],
                    ["Taille"] + [short[c] for c in keep],
                    [[f"{i} %"] + [f"{row[c]:.3f}" for c in keep] for i, row in piv_s.iterrows()],
                    font_size=8.0)

        _add_image(fig, [0.06, 0.48, 0.88, 0.22], RESULTS / "comparaison_toutes_methodes.png",
                   "Figure 5 — Évolution du PSNR zone (↑), du SSIM global (↑) et du LPIPS perceptuel (↓) selon la taille du masque.")

        _subheading(ax, 0.435, "6.2 PSNR zone moyen (dB) selon la forme du masque")
        piv_f = sub.pivot_table(index="masque", columns="methode", values="PSNR_zone")[keep]
        _draw_table(fig, [0.07, 0.305, 0.86, 0.11],
                    ["Forme"] + [short[c] for c in keep],
                    [[str(i)] + [f"{row[c]:.3f}" for c in keep] for i, row in piv_f.iterrows()],
                    font_size=8.0)

        _add_image(fig, [0.10, 0.08, 0.80, 0.205], RESULTS / "comparaison_formes.png",
                   "Figure 6 — Effet de la forme du masque : les masques irréguliers conservent davantage de contexte proche.")
        pdf.savefig(fig); plt.close(fig)

        # PAGE 6: COMPARAISON VISUELLE
        fig = _new_a4(); _a4_chrome(fig, 6)
        ax = fig.add_axes([0, 0, 1, 1], frameon=False); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        y = _heading(ax, 0.92, "7. Analyse visuelle comparative")
        _add_image(fig, [0.05, 0.50, 0.90, 0.37], RESULTS / "comparaison_visuelle_finale.png",
                   "Figure 7 — Comparaison côte à côte sur 3 images de test (carré 20 %, irrégulier 40 %, central 20 %).")
        _para(ax, 0.45, "Observations visuelles principales :")
        _bullets(ax, 0.425, [
            "Sur les grands trous carrés et centraux (20 % et 40 %), Téléa et Navier–Stokes produisent un flou directionnel caractéristique qui efface toute structure géométrique.",
            "Le GAN reconstruit rapidement la palette globale et obtient de bons détails sur les masques irréguliers, mais conserve de légers artefacts de grille au centre des très grands masques carrés.",
            "VQ-VAE + PixelCNN préserve des contrastes et des textures riches (expliquant son bon score LPIPS de 0.181), mais perd la symétrie à longue portée à cause de l'ordre raster et du faible volume d'entraînement.",
        ])
        _add_image(fig, [0.14, 0.08, 0.72, 0.24], RESULTS / "comparaison_baseline_gan.png",
                   "Figure 8 — Zoom comparatif baselines classiques vs GAN selon la taille du masque.")
        pdf.savefig(fig); plt.close(fig)

        # PAGE 7: 4 PROPOSITIONS & DÉMO
        fig = _new_a4(); _a4_chrome(fig, 7)
        ax = fig.add_axes([0, 0, 1, 1], frameon=False); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        y = _heading(ax, 0.92, "8. Quatre propositions diverses (VQ-VAE + PixelCNN)")
        _add_image(fig, [0.08, 0.30, 0.84, 0.56], RESULTS / "vqvae_4_propositions.png",
                   f"Figure 9 — Quatre propositions stochastiques distinctes à partir d'un même masque (diversité LPIPS moyenne : {div_mean:.4f}).")
        _para(ax, 0.255, "Contrairement aux baselines et au GAN qui produisent une réponse unique, l'échantillonnage autorégressif top-k / température du PixelCNN génère réellement plusieurs hypothèses visuelles distinctes. Les propositions restent cohérentes en gamme de couleurs sur les petites zones, tout en offrant des variations créatives utiles pour guider un spécialiste.")
        _box(ax, 0.165, 0.082, "Démonstration interactive et courte vidéo",
             "Application Streamlit : streamlit run demo/app.py --server.address 127.0.0.1. Deux modes disponibles : comparaison de toutes les méthodes ET génération de 4 propositions diverses (VQ-VAE + PixelCNN) avec curseurs température / top-k et export ZIP. Courte vidéo : demo/demo_inpainting.mp4.")
        pdf.savefig(fig); plt.close(fig)

        # PAGE 8: ÉTHIQUE, CONCLUSION, RÉFÉRENCES
        fig = _new_a4(); _a4_chrome(fig, 8)
        ax = fig.add_axes([0, 0, 1, 1], frameon=False); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        y = _heading(ax, 0.92, "9. Réflexion éthique et limites")
        y = _bullets(ax, y, [
            "Authenticité patrimoniale : une complétion plausible n'est jamais une preuve historique. Toute sortie doit être étiquetée comme synthétique et validée par des artisans ou historiens avant usage réel.",
            "Provenance et licences : le dataset Moroccan Zellige est déclaré ODbL 1.0 / DbCL 1.0 au niveau collection, mais les auteurs individuels ne sont pas fournis par Kaggle. Quelques images de la classe false contiennent des filigranes (123RF / alamy) ; aucune image brute n'est publiée dans Git.",
            "Limites des métriques : PSNR et SSIM récompensent la copie pixel exacte et pénalisent des motifs alternatifs plausibles ; LPIPS apporte un meilleur signal perceptuel mais ne remplace pas l'œil d'un expert.",
            "Compromis vitesse / diversité : le GAN est quasi instantané (2.2 ms/img GPU) alors que l'inférence autorégressive VQ-VAE + PixelCNN prend en moyenne 2.3 s/image.",
        ])
        y = _heading(ax, y - 0.015, "10. Conclusion et perspectives")
        y = _para(ax, y, f"Ce projet fournit une chaîne complète, reproductible et testée (9 tests unitaires), respectant largement la contrainte de 12 Go VRAM (pic maximal : {max_vram:.2f} Gio). L'évaluation rigoureuse sur {split['total']} images uniques dédupliquées met en lumière trois profils complémentaires : Téléa/NS pour la fidélité pixel locale, GAN pour la qualité perceptuelle et la rapidité, et VQ-VAE + PixelCNN pour la génération de quatre hypothèses diverses.")
        y = _subheading(ax, y - 0.005, "Pistes d'amélioration prioritaires")
        y = _bullets(ax, y, [
            "Filtrer strictement la classe true et enrichir avec des photos Wikimedia Commons attribuées individuellement (auteur, URL, licence CSV) sans filigranes.",
            "Augmenter la résolution à 256 × 256 et tester des convolutions gatées / partielles pour éliminer les artefacts de grille du GAN.",
            "Remplacer le PixelCNN séquentiel par un Transformer bidirectionnel (MaskGIT) afin d'améliorer à la fois la symétrie globale et la vitesse de génération.",
            "Conduire une évaluation qualitative avec des spécialistes du zellige marocain.",
        ])
        y = _heading(ax, y - 0.015, "11. Références bibliographiques")
        refs = [
            "[1] Anass Iguedmi, Moroccan Zellige, Kaggle v1 — https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige",
            "[2] Open Data Commons, ODbL v1.0 & DbCL v1.0 — https://opendatacommons.org/licenses/",
            "[3] van den Oord et al., Neural Discrete Representation Learning (VQ-VAE), NeurIPS 2017.",
            "[4] van den Oord et al., Conditional Image Generation with PixelCNN Decoders, NeurIPS 2016.",
            "[5] Isola et al., Image-to-Image Translation with Conditional Adversarial Networks (pix2pix), CVPR 2017.",
            "[6] Zhang et al., The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS), CVPR 2018.",
            "[7] Telea, An Image Inpainting Technique Based on the Fast Marching Method, JGT 2004.",
        ]
        for ref in refs:
            for line in textwrap.wrap(ref, width=92):
                ax.text(0.07, y, line, fontsize=8.3, color=SLATE, va="top")
                y -= 0.016
            y -= 0.004
        pdf.savefig(fig); plt.close(fig)

    print(f"Rapport PDF généré : {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} Ko, 8 pages)")
    return pdf_path


def _new_slide(title: str = "", time_tag: str = "", num: int = 1, total: int = 10, dark: bool = False) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(13.33, 7.5))
    ax = fig.add_axes([0, 0, 1, 1], frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    if dark:
        ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=NAVY, edgecolor="none"))
        ax.add_patch(Rectangle((0, 0), 0.55, 1, facecolor="#143963", edgecolor="none", alpha=0.45))
        ax.text(0.06, 0.04, "Projet 1 — Moroccan Zellige", fontsize=9.5, color="#bfdbfe")
        ax.text(0.94, 0.04, f"{num} / {total}", fontsize=9.5, color="#bfdbfe", ha="right")
    else:
        ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="none"))
        ax.add_patch(Rectangle((0, 0.875), 1, 0.125, facecolor="#f8fafc", edgecolor="none"))
        ax.plot([0.05, 0.95], [0.875, 0.875], color=BLUE, lw=2.2)
        ax.text(0.05, 0.935, title, fontsize=20, fontweight="bold", color=NAVY, va="center")
        if time_tag:
            ax.add_patch(FancyBboxPatch((0.83, 0.91), 0.12, 0.05, boxstyle="round,pad=0.005,rounding_size=0.015",
                                        facecolor="#dbeafe", edgecolor=BLUE, lw=0.8))
            ax.text(0.89, 0.935, time_tag, fontsize=9.5, fontweight="bold", color=NAVY, ha="center", va="center")
        ax.plot([0.05, 0.95], [0.065, 0.065], color=BORDER, lw=0.8)
        ax.text(0.05, 0.032, "Projet 1 — Restauration du patrimoine par inpainting", fontsize=9, color=MUTED)
        ax.text(0.95, 0.032, f"{num} / {total}", fontsize=9, color=MUTED, ha="right")
    return fig, ax


def build_slides_pdf(summary: pd.DataFrame, df_div: pd.DataFrame, meta: dict) -> Path:
    pdf_path = REPORT_DIR / "soutenance_10_minutes.pdf"
    split = meta["split"]
    gan_m = meta["gan"]
    vq_m = meta["vqvae_pixelcnn"]
    div_mean = float(df_div["diversite_LPIPS"].mean())
    max_vram = max(gan_m["peak_vram_gib"], vq_m["vqvae_peak_vram_gib"], vq_m["pixelcnn_peak_vram_gib"])
    telea_r = summary[summary["methode"] == "telea_r7"].iloc[0]
    gan_r = summary[summary["methode"] == "gan"].iloc[0]
    vq_r = summary[summary["methode"] == "vqvae_pixelcnn"].iloc[0]

    with PdfPages(pdf_path) as pdf:
        # Slide 1
        fig, ax = _new_slide(dark=True, num=1)
        ax.text(0.06, 0.78, "IA GÉNÉRATIVE VISUELLE  •  SOUTENANCE 10 MINUTES", fontsize=12, color="#bfdbfe", fontweight="bold")
        ax.text(0.06, 0.68, "Restauration du patrimoine\npar inpainting de zellige", fontsize=34, color="white", fontweight="bold", va="top", linespacing=1.2)
        ax.text(0.06, 0.43, "Baselines classiques • GAN conditionnel (U-Net / PatchGAN) • VQ-VAE + PixelCNN", fontsize=14, color="#e2e8f0")
        for i, (v, l) in enumerate([(f"{split['total']}", "images uniques"), (f"{max_vram:.2f} Gio", "pic VRAM (< 12 Go)"), (f"{div_mean:.3f}", "diversité LPIPS (40 %)")]):
            x = 0.06 + i * 0.24
            ax.add_patch(FancyBboxPatch((x, 0.19), 0.21, 0.16, boxstyle="round,pad=0.008,rounding_size=0.015",
                                        facecolor="#1e4976", edgecolor="#60a5fa", lw=1.0))
            ax.text(x + 0.105, 0.295, v, fontsize=22, fontweight="bold", color="white", ha="center", va="center")
            ax.text(x + 0.105, 0.225, l, fontsize=10.5, color="#dbeafe", ha="center", va="center")
        pdf.savefig(fig); plt.close(fig)

        # Slide 2
        fig, ax = _new_slide("1. Problématique et question expérimentale", "0:00–1:00", 2)
        bullets = [
            "Les motifs de zellige combinent symétrie géométrique et variations locales.",
            "Une zone manquante admet plusieurs complétions plausibles.",
            "Une image générée reste une hypothèse synthétique, jamais une preuve historique.",
            "Question : comment méthode, forme et taille du masque influencent-elles\n  fidélité, perception (LPIPS) et diversité ?",
        ]
        yy = 0.72
        for b in bullets:
            ax.text(0.06, yy, "•  " + b, fontsize=14.5, color=SLATE, va="top", linespacing=1.4)
            yy -= 0.135
        ax.add_patch(FancyBboxPatch((0.63, 0.27), 0.31, 0.46, boxstyle="round,pad=0.01,rounding_size=0.015",
                                    facecolor=LIGHT_BLUE, edgecolor=BLUE, lw=1.4))
        ax.text(0.66, 0.68, "3 familles comparées", fontsize=14.5, fontweight="bold", color=NAVY)
        ax.text(0.66, 0.59, "1. Classiques\n    Moyenne, Téléa, Navier–Stokes", fontsize=12.5, color=SLATE, va="top")
        ax.text(0.66, 0.47, "2. GAN conditionnel\n    U-Net + PatchGAN (L1 + LPIPS)", fontsize=12.5, color=SLATE, va="top")
        ax.text(0.66, 0.35, "3. VQ-VAE + PixelCNN\n    4 propositions diverses", fontsize=12.5, color=SLATE, va="top")
        pdf.savefig(fig); plt.close(fig)

        # Slide 3
        fig, ax = _new_slide("2. Données, dédoublonnage et masques", "1:00–2:30", 3)
        for i, txt in enumerate([
            "•  Source : Moroccan Zellige (Kaggle v1, 1 560 fichiers).",
            "•  Nettoyage : 2 doublons SHA-256 + 86 quasi-doublons\n    pHash supprimés → 1 472 images uniques.",
            f"•  Split fixe (graine 42) : {split['train']} / {split['val']} / {split['test']} (128×128).",
            "•  9 masques fixes : carré, irrégulier, central\n    × 10 %, 20 % et 40 %.",
            "•  Réserve : auteurs individuels non fournis ; quelques\n    images « false » portent des filigranes.",
        ]):
            ax.text(0.05, 0.76 - i * 0.135, txt, fontsize=12.5, color=SLATE, va="top", linespacing=1.35)
        _add_image(fig, [0.47, 0.16, 0.48, 0.64], RESULTS / "masks_grid.png")
        pdf.savefig(fig); plt.close(fig)

        # Slide 4
        fig, ax = _new_slide("3. Modèles et respect de la limite VRAM (12 Go)", "2:30–4:00", 4)
        cards = [
            ("Baselines classiques", "Moyenne, Téléa (r=3,5,7)\nNavier–Stokes (r=3,5,7)\nCPU • Sans entraînement", "#f1f5f9"),
            (f"GAN ({gan_m['epochs']} époques)", f"U-Net + PatchGAN spectral\nMeilleure ép. : {gan_m['best_epoch']} (val LPIPS)\nVRAM max : {gan_m['peak_vram_gib']:.2f} Gio", "#eff6ff"),
            ("VQ-VAE + PixelCNN", f"VQ-VAE : {vq_m['vqvae_epochs']} ép. ({vq_m['vqvae_peak_vram_gib']:.2f} Gio)\nPixelCNN : ép. {vq_m['pixelcnn_best_epoch']}/{vq_m['pixelcnn_epochs_run']} ({vq_m['pixelcnn_peak_vram_gib']:.2f} Gio)\nEarly stopping (patience=5)", "#f0fdf4"),
        ]
        for i, (t, body, bg) in enumerate(cards):
            x = 0.05 + i * 0.31
            ax.add_patch(FancyBboxPatch((x, 0.56), 0.28, 0.25, boxstyle="round,pad=0.01,rounding_size=0.012",
                                        facecolor=bg, edgecolor=BLUE, lw=1.2))
            ax.text(x + 0.02, 0.76, t, fontsize=13, fontweight="bold", color=NAVY)
            ax.text(x + 0.02, 0.70, body, fontsize=11, color=SLATE, va="top", linespacing=1.5)
        _add_image(fig, [0.05, 0.12, 0.44, 0.38], RESULTS / "gan_pertes.png", "Courbes GAN (meilleure ép. 31)")
        _add_image(fig, [0.51, 0.12, 0.44, 0.38], RESULTS / "pixelcnn_pertes.png", "Courbes PixelCNN (early stopping ép. 18)")
        pdf.savefig(fig); plt.close(fig)

        # Slide 5
        fig, ax = _new_slide("4. Protocole d'évaluation unifié", "4:00–5:00", 5)
        for i, txt in enumerate([
            f"•  Mêmes {split['test']} images de test et mêmes 9 masques pour tous.",
            "•  PSNR zone (dB ↑) : calculé uniquement dans le masque.",
            "•  SSIM global (↑) : similarité structurelle globale.",
            "•  LPIPS (↓) : distance perceptuelle (AlexNet).",
            "•  Diversité LPIPS (↑) : écart moyen entre 4 propositions (40 %).",
        ]):
            ax.text(0.06, 0.72 - i * 0.115, txt, fontsize=14, color=SLATE, va="top")
        ax.add_patch(FancyBboxPatch((0.63, 0.28), 0.31, 0.40, boxstyle="round,pad=0.01,rounding_size=0.015",
                                    facecolor=AMBER_BG, edgecolor=AMBER_BD, lw=1.4))
        ax.text(0.66, 0.62, "Point méthodologique", fontsize=13.5, fontweight="bold", color=AMBER_BD)
        ax.text(0.66, 0.55, "\n".join(textwrap.wrap(
            "Les pixels connus sont recopiés de l'original : le PSNR global est gonflé sur les petits trous. Le PSNR zone et le LPIPS sont indispensables.", 32)),
            fontsize=11.5, color=SLATE, va="top", linespacing=1.45)
        pdf.savefig(fig); plt.close(fig)

        # Slide 6
        fig, ax = _new_slide("5. Résultats chiffrés globaux", "5:00–6:30", 6)
        rows = [[fmt_method(r["methode"]), f"{r['PSNR']:.3f}", f"{r['PSNR_zone']:.3f}", f"{r['SSIM']:.3f}", f"{r['LPIPS']:.3f}", f"{r['ms_par_image']:.1f}"]
                for _, r in summary.iterrows()]
        _draw_table(fig, [0.05, 0.33, 0.90, 0.48],
                    ["Méthode", "PSNR global", "PSNR zone ↑", "SSIM ↑", "LPIPS ↓", "ms/img"],
                    rows, col_widths=[0.30, 0.14, 0.14, 0.12, 0.14, 0.16], font_size=10.5)
        highlights = [
            ("Téléa (r=7)", f"Meilleur PSNR zone\n{telea_r['PSNR_zone']:.3f} dB", "#f1f5f9"),
            ("GAN (ép. 31)", f"Meilleur LPIPS : {gan_r['LPIPS']:.3f}\nRapide : {gan_r['ms_par_image']:.1f} ms/img", "#eff6ff"),
            ("VQ-VAE + PixelCNN", f"LPIPS : {vq_r['LPIPS']:.3f}\nDiversité : {div_mean:.3f}", "#f0fdf4"),
        ]
        for i, (t, b, bg) in enumerate(highlights):
            x = 0.05 + i * 0.31
            ax.add_patch(FancyBboxPatch((x, 0.12), 0.28, 0.16, boxstyle="round,pad=0.008,rounding_size=0.012",
                                        facecolor=bg, edgecolor=BLUE, lw=1.1))
            ax.text(x + 0.14, 0.235, t, fontsize=12.5, fontweight="bold", color=NAVY, ha="center", va="center")
            ax.text(x + 0.14, 0.168, b, fontsize=10.8, color=SLATE, ha="center", va="center", linespacing=1.35)
        pdf.savefig(fig); plt.close(fig)

        # Slide 7
        fig, ax = _new_slide("6. Effet de la taille de la zone manquante", "6:30–7:15", 7)
        _add_image(fig, [0.04, 0.24, 0.92, 0.56], RESULTS / "comparaison_toutes_methodes.png")
        ax.text(0.50, 0.16, "De 10 % à 40 %, PSNR zone et SSIM diminuent et LPIPS augmente.\nLe GAN et VQ-VAE + PixelCNN dominent nettement les baselines classiques en LPIPS à toutes les tailles.",
                fontsize=12.5, color=SLATE, ha="center", va="center", linespacing=1.45)
        pdf.savefig(fig); plt.close(fig)

        # Slide 8
        fig, ax = _new_slide("7. Exemples visuels comparés", "7:15–8:00", 8)
        _add_image(fig, [0.04, 0.12, 0.92, 0.72], RESULTS / "comparaison_visuelle_finale.png")
        pdf.savefig(fig); plt.close(fig)

        # Slide 9
        fig, ax = _new_slide("8. Quatre propositions diverses & démo", "8:00–9:00", 9)
        _add_image(fig, [0.05, 0.11, 0.50, 0.72], RESULTS / "vqvae_4_propositions.png")
        for i, txt in enumerate([
            "•  Démo Streamlit : demo/app.py",
            "•  Import d'image libre ou exemple test",
            "•  Masque carré / central / irrégulier / PNG",
            "•  Mode comparaison + mode\n    4 propositions VQ-VAE + PixelCNN",
            "•  Curseurs température & top-k",
            "•  Export ZIP + vidéo :\n    demo/demo_inpainting.mp4",
        ]):
            ax.text(0.58, 0.76 - i * 0.105, txt, fontsize=13, color=SLATE, va="top", linespacing=1.35)
        pdf.savefig(fig); plt.close(fig)

        # Slide 10
        fig, ax = _new_slide("9. Éthique, limites et conclusion", "9:00–10:00", 10)
        ax.add_patch(FancyBboxPatch((0.06, 0.30), 0.41, 0.48, boxstyle="round,pad=0.01,rounding_size=0.015",
                                    facecolor=AMBER_BG, edgecolor=AMBER_BD, lw=1.3))
        ax.text(0.09, 0.72, "Éthique et limites", fontsize=15, fontweight="bold", color=AMBER_BD)
        ax.text(0.09, 0.64, "• Sorties étiquetées synthétiques\n• Validation par spécialiste requise\n• Provenance individuelle non vérifiée\n• Filigranes présents dans « false »\n• PSNR/SSIM ≠ authenticité culturelle",
                fontsize=12.5, color=SLATE, va="top", linespacing=1.65)

        ax.add_patch(FancyBboxPatch((0.53, 0.30), 0.41, 0.48, boxstyle="round,pad=0.01,rounding_size=0.015",
                                    facecolor="#f0fdf4", edgecolor=GREEN, lw=1.3))
        ax.text(0.56, 0.72, "Pistes futures", fontsize=15, fontweight="bold", color=GREEN)
        ax.text(0.56, 0.64, "• Filtrer « true » + Wikimedia Commons\n• Résolution 256 × 256\n• Convolutions gatées pour le GAN\n• Transformer bidirectionnel (MaskGIT)\n• Évaluation humaine qualitative",
                fontsize=12.5, color=SLATE, va="top", linespacing=1.65)

        ax.text(0.50, 0.17, "Merci de votre attention — Questions ?", fontsize=17, fontweight="bold", color=NAVY, ha="center")
        ax.text(0.50, 0.115, f"Pipeline complet reproductible • 9/9 tests unitaires • Pic VRAM max {max_vram:.2f} Gio (< 12 Go)",
                fontsize=11.5, color=MUTED, ha="center")
        pdf.savefig(fig); plt.close(fig)

    print(f"Slides PDF générés : {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} Ko, 10 slides)")
    return pdf_path


def main() -> None:
    df_base = pd.read_csv(RESULTS / "baseline.csv")
    df_gan = pd.read_csv(RESULTS / "gan.csv")
    df_vq = pd.read_csv(RESULTS / "vqvae_pixelcnn.csv")
    df_div = pd.read_csv(RESULTS / "vqvae_diversite.csv")
    summary = pd.read_csv(RESULTS / "comparaison_globale.csv")
    meta = json.loads((RESULTS / "run_metadata.json").read_text(encoding="utf-8"))
    df_all = pd.concat([df_base, df_gan, df_vq], ignore_index=True)

    build_report_pdf(summary, df_all, df_div, meta)
    build_slides_pdf(summary, df_div, meta)


if __name__ == "__main__":
    main()
