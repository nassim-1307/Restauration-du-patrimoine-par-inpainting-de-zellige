from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inpainting import evaluate_candidate, inpaint_candidates
from src.learned_models import inpaint_gan, inpaint_vq


W, H = 1280, 720
FPS = 12


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _canvas(title: str, subtitle: str = "") -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 92], fill=(24, 52, 92))
    draw.text((40, 20), title, font=_font(30, True), fill=(248, 250, 252))
    if subtitle:
        draw.text((42, 58), subtitle, font=_font(18), fill=(191, 219, 254))
    draw.text(
        (40, H - 34),
        "Projet 1 — IA Générative Visuelle • Sorties synthétiques (usage pédagogique)",
        font=_font(14),
        fill=(148, 163, 184),
    )
    return img, draw


def _paste_card(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    arr: np.ndarray,
    x: int,
    y: int,
    size: int,
    label: str,
    note: str = "",
) -> None:
    draw.rounded_rectangle([x - 8, y - 8, x + size + 8, y + size + 58], radius=12, fill=(30, 41, 59))
    tile = Image.fromarray(arr).resize((size, size), Image.Resampling.NEAREST)
    canvas.paste(tile, (x, y))
    draw.text((x + 2, y + size + 8), label, font=_font(17, True), fill=(241, 245, 249))
    if note:
        draw.text((x + 2, y + size + 32), note, font=_font(14), fill=(148, 163, 184))


def _write_frames(writer: cv2.VideoWriter, pil_img: Image.Image, seconds: float) -> None:
    frame = cv2.cvtColor(np.asarray(pil_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    for _ in range(max(1, round(seconds * FPS))):
        writer.write(frame)


def main() -> None:
    results_dir = PROJECT_ROOT / "results"
    masks_dir = PROJECT_ROOT / "data" / "masks_test"
    test_files = sorted((PROJECT_ROOT / "data" / "processed" / "test").glob("*.png"))
    if not test_files:
        raise FileNotFoundError("Images de test absentes dans data/processed/test")

    out_path = PROJECT_ROOT / "demo" / "demo_inpainting.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, FPS, (W, H))

    # Slide 1: Intro
    img, draw = _canvas(
        "Restauration du patrimoine — Inpainting de zellige",
        "Démonstration interactive • Projet 1 d'IA générative visuelle",
    )
    draw.text((40, 150), "Objectif", font=_font(26, True), fill=(96, 165, 250))
    draw.text(
        (40, 192),
        "Compléter une zone manquante d'un motif de zellige et proposer",
        font=_font(22),
        fill=(226, 232, 240),
    )
    draw.text(
        (40, 224),
        "plusieurs reconstitutions plausibles à comparer aux méthodes classiques.",
        font=_font(22),
        fill=(226, 232, 240),
    )
    for i, text in enumerate([
        "• Baselines classiques : couleur moyenne, Téléa, Navier–Stokes",
        "• GAN conditionnel : U-Net + discriminateur PatchGAN (perte L1 + LPIPS + adv.)",
        "• Modèle diversifié : VQ-VAE + PixelCNN (échantillonnage top-k / température)",
        "• Protocole : 1 472 images dédupliquées, split 70/15/15, 9 masques fixes",
    ]):
        draw.text((55, 295 + i * 44), text, font=_font(20), fill=(203, 213, 225))
    # Preview 3 test tiles
    for k in range(3):
        sample = np.asarray(Image.open(test_files[k * 5]).convert("RGB"))
        _paste_card(img, draw, sample, 40 + k * 210, 495, 140, f"Test #{k * 5}")
    _write_frames(writer, img, 3.0)

    # Slide 2 & 3: Method comparisons on 2 examples
    for img_idx, mtype, ratio in [(0, "carre", 20), (10, "irregulier", 40)]:
        ref = np.asarray(Image.open(test_files[img_idx]).convert("RGB"))
        mask = np.load(masks_dir / f"{mtype}_{ratio}.npy")[img_idx] > 0.5
        damaged = ref.copy()
        damaged[mask] = 0
        cands = inpaint_candidates(ref, mask)
        gan_res = inpaint_gan(ref, mask)
        vq_res = inpaint_vq(ref, mask, n_proposals=1, seed=42)

        slide, d = _canvas(
            f"Comparaison des méthodes — masque {mtype} ({ratio} %)",
            f"Image de test #{img_idx} (128 × 128 px) • Zone masquée : {mask.mean():.1%}",
        )
        cards = [
            ("Original", ref, "Vérité terrain"),
            ("Image abîmée", damaged, f"{mtype} {ratio}%"),
            ("Téléa (r=7)", cands["Téléa (rayon 7)"], f"PSNRz {evaluate_candidate(ref, cands['Téléa (rayon 7)'], mask)['PSNR zone manquante (dB)']:.1f} dB"),
            ("GAN (U-Net)", gan_res, f"PSNRz {evaluate_candidate(ref, gan_res, mask)['PSNR zone manquante (dB)']:.1f} dB"),
            ("VQ-VAE+PixelCNN", vq_res, f"PSNRz {evaluate_candidate(ref, vq_res, mask)['PSNR zone manquante (dB)']:.1f} dB"),
        ]
        for idx, (lbl, arr, note) in enumerate(cards):
            _paste_card(slide, d, arr, 40 + idx * 242, 195, 210, lbl, note)

        # Zoom bottom callout
        d.text(
            (40, 505),
            "Observation : Téléa lisse la zone depuis le bord ; le GAN infère une texture globale ;",
            font=_font(19),
            fill=(203, 213, 225),
        )
        d.text(
            (40, 536),
            "VQ-VAE + PixelCNN permet d'échantillonner plusieurs hypothèses différentes.",
            font=_font(19),
            fill=(203, 213, 225),
        )
        _write_frames(writer, slide, 4.0)

    # Slide 4: 4 diverse proposals from VQ-VAE + PixelCNN
    ref = np.asarray(Image.open(test_files[0]).convert("RGB"))
    mask = np.load(masks_dir / "irregulier_40.npy")[0] > 0.5
    damaged = ref.copy()
    damaged[mask] = 0
    props = inpaint_vq(ref, mask, n_proposals=4, seed=42)

    slide, d = _canvas(
        "4 propositions diverses — VQ-VAE + PixelCNN",
        "Échantillonnage stochastique (top-k et température depuis configs/project1.json)",
    )
    _paste_card(slide, d, ref, 40, 145, 200, "Original", "Référence")
    _paste_card(slide, d, damaged, 40, 415, 200, "Zone manquante", "irrégulier 40%")
    for k in range(4):
        col = k % 2
        row = k // 2
        p_metrics = evaluate_candidate(ref, props[k], mask)
        _paste_card(
            slide,
            d,
            props[k],
            340 + col * 430,
            145 + row * 270,
            200,
            f"Proposition {k + 1}",
            f"PSNRz {p_metrics['PSNR zone manquante (dB)']:.1f} dB",
        )
    _write_frames(writer, slide, 4.5)

    # Slide 5: Summary table
    summary_path = results_dir / "comparaison_globale.csv"
    meta_path = results_dir / "run_metadata.json"
    slide, d = _canvas(
        "Résultats globaux sur le jeu de test",
        "Moyenne des 9 configurations de masques (3 formes × 3 tailles)",
    )
    if summary_path.exists():
        df = pd.read_csv(summary_path)
        header = f"{'Méthode':<18} {'PSNR':>8} {'PSNR_z':>8} {'SSIM':>8} {'LPIPS':>8} {'ms/img':>9}"
        d.text((60, 140), header, font=_font(22, True), fill=(96, 165, 250))
        d.line([(60, 175), (1180, 175)], fill=(71, 85, 105), width=2)
        for i, row in df.iterrows():
            y = 192 + i * 44
            line = (
                f"{row['methode']:<18} {row['PSNR']:>8.3f} {row['PSNR_zone']:>8.3f} "
                f"{row['SSIM']:>8.3f} {row['LPIPS']:>8.3f} {row['ms_par_image']:>9.1f}"
            )
            d.text((60, y), line, font=_font(21), fill=(241, 245, 249))
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        split = meta.get("split", {})
        gan_vram = meta.get("gan", {}).get("peak_vram_gib", "?")
        vq_vram = meta.get("vqvae_pixelcnn", {}).get("vqvae_peak_vram_gib", "?")
        pc_vram = meta.get("vqvae_pixelcnn", {}).get("pixelcnn_peak_vram_gib", "?")
        d.text(
            (60, 560),
            f"Split unifié : {split.get('train', '?')} train / {split.get('val', '?')} val / {split.get('test', '?')} test",
            font=_font(18),
            fill=(191, 219, 254),
        )
        d.text(
            (60, 592),
            f"VRAM max GPU : GAN {gan_vram} Gio • VQ-VAE {vq_vram} Gio • PixelCNN {pc_vram} Gio (limite : 12 Go)",
            font=_font(18),
            fill=(134, 239, 172),
        )
    _write_frames(writer, slide, 4.0)

    writer.release()
    print(f"Vidéo générée : {out_path} ({out_path.stat().st_size / 1024:.0f} Ko)")


if __name__ == "__main__":
    main()
