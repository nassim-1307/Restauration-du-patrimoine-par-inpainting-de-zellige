from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
REPORT_DIR = PROJECT_ROOT / "report"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def img_data_uri(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def print_pdf(html_path: Path, pdf_path: Path) -> None:
    if not EDGE.exists():
        raise FileNotFoundError(f"Edge introuvable : {EDGE}")
    import tempfile
    with tempfile.TemporaryDirectory() as profile:
        cmd = [
            str(EDGE),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile}",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True)
    if pdf_path.exists():
        print(f"PDF généré : {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} Ko)")
    else:
        print(f"ATTENTION : {pdf_path} non créé")


def _fmt_method(name: str) -> str:
    return {
        "moyenne": "Moyenne couleur",
        "telea_r3": "Téléa (r=3)",
        "telea_r5": "Téléa (r=5)",
        "telea_r7": "Téléa (r=7)",
        "ns_r3": "Navier–Stokes (r=3)",
        "ns_r5": "Navier–Stokes (r=5)",
        "ns_r7": "Navier–Stokes (r=7)",
        "gan": "GAN (U-Net + PatchGAN)",
        "vqvae_pixelcnn": "VQ-VAE + PixelCNN",
    }.get(name, name)


def build_report(summary: pd.DataFrame, df_all: pd.DataFrame, df_div: pd.DataFrame, meta: dict) -> None:
    split = meta["split"]
    gan_m = meta["gan"]
    vq_m = meta["vqvae_pixelcnn"]
    div_mean = float(df_div["diversite_LPIPS"].mean())

    rows_html = []
    for _, r in summary.iterrows():
        rows_html.append(
            f"<tr><td>{_fmt_method(r['methode'])}</td>"
            f"<td class='num'>{r['PSNR']:.3f}</td>"
            f"<td class='num'>{r['PSNR_zone']:.3f}</td>"
            f"<td class='num'>{r['SSIM']:.3f}</td>"
            f"<td class='num'>{r['LPIPS']:.3f}</td>"
            f"<td class='num'>{r['ms_par_image']:.1f}</td></tr>"
        )
    table_global = "\n".join(rows_html)

    keep = ["moyenne", "telea_r7", "ns_r7", "gan", "vqvae_pixelcnn"]
    piv_size = df_all[df_all["methode"].isin(keep)].pivot_table(
        index="taille_%", columns="methode", values="PSNR_zone"
    )[[c for c in keep if c in df_all["methode"].unique()]]
    size_rows = []
    for pct, row in piv_size.iterrows():
        cells = "".join(f"<td class='num'>{row[c]:.3f}</td>" for c in piv_size.columns)
        size_rows.append(f"<tr><td>{pct} %</td>{cells}</tr>")
    size_header = "".join(f"<th class='num'>{_fmt_method(c)}</th>" for c in piv_size.columns)

    piv_shape = df_all[df_all["methode"].isin(keep)].pivot_table(
        index="masque", columns="methode", values="PSNR_zone"
    )[[c for c in keep if c in df_all["methode"].unique()]]
    shape_rows = []
    for sh, row in piv_shape.iterrows():
        cells = "".join(f"<td class='num'>{row[c]:.3f}</td>" for c in piv_shape.columns)
        shape_rows.append(f"<tr><td>{sh}</td>{cells}</tr>")

    div_rows = "\n".join(
        f"<tr><td>{r['masque']}</td><td class='num'>{int(r['taille_%'])} %</td><td class='num'>{r['diversite_LPIPS']:.4f}</td></tr>"
        for _, r in df_div.iterrows()
    )

    best_psnr_z = summary.iloc[0]
    gan_row = summary[summary["methode"] == "gan"].iloc[0]
    vq_row = summary[summary["methode"] == "vqvae_pixelcnn"].iloc[0]
    best_lpips = summary.sort_values("LPIPS").iloc[0]

    figs = {
        "masks": img_data_uri(RESULTS / "masks_grid.png"),
        "gan_loss": img_data_uri(RESULTS / "gan_pertes.png"),
        "pc_loss": img_data_uri(RESULTS / "pixelcnn_pertes.png"),
        "vq_rec": img_data_uri(RESULTS / "vqvae_reconstruction.png"),
        "comp_all": img_data_uri(RESULTS / "comparaison_toutes_methodes.png"),
        "comp_shapes": img_data_uri(RESULTS / "comparaison_formes.png"),
        "comp_vis": img_data_uri(RESULTS / "comparaison_visuelle_finale.png"),
        "vq_4": img_data_uri(RESULTS / "vqvae_4_propositions.png"),
    }

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>Rapport — Projet 1 : Restauration du patrimoine par inpainting</title>
<style>
  @page {{ size: A4; margin: 18mm 16mm 18mm 16mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1e293b; font-size: 9.8pt; line-height: 1.48; margin: 0; }}
  .cover {{ background: linear-gradient(135deg, #0f294a 0%, #1d4e89 100%); color: #fff; padding: 55px 38px; border-radius: 10px; margin-bottom: 18px; page-break-after: always; min-height: 245mm; display: flex; flex-direction: column; justify-content: space-between; box-sizing: border-box; }}
  .cover h1 {{ font-size: 27pt; margin: 10px 0 14px; line-height: 1.18; }}
  .cover .tag {{ font-size: 10pt; letter-spacing: 1.5px; text-transform: uppercase; color: #bfdbfe; font-weight: 600; }}
  .cover .sub {{ font-size: 13pt; color: #e2e8f0; max-width: 520px; }}
  .cover .kpi-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 26px; }}
  .kpi {{ background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.2); border-radius: 8px; padding: 14px; }}
  .kpi .v {{ font-size: 18pt; font-weight: 700; color: #fff; }}
  .kpi .l {{ font-size: 8.6pt; color: #dbeafe; margin-top: 4px; }}
  .cover-meta {{ border-top: 1px solid rgba(255,255,255,0.25); padding-top: 16px; font-size: 9.5pt; color: #dbeafe; }}
  h2 {{ color: #0f294a; font-size: 14pt; border-bottom: 2px solid #1d4e89; padding-bottom: 4px; margin-top: 20px; margin-bottom: 10px; page-break-after: avoid; }}
  h3 {{ color: #1d4e89; font-size: 11pt; margin-top: 14px; margin-bottom: 6px; page-break-after: avoid; }}
  p {{ margin: 0 0 8px; text-align: justify; }}
  ul {{ margin: 4px 0 10px 18px; padding: 0; }}
  li {{ margin-bottom: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0 14px; font-size: 8.9pt; }}
  th {{ background: #0f294a; color: #fff; text-align: left; padding: 6px 8px; }}
  td {{ padding: 5.5px 8px; border-bottom: 1px solid #cbd5e1; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .callout {{ background: #eff6ff; border-left: 4px solid #1d4e89; padding: 10px 14px; margin: 10px 0 14px; border-radius: 0 6px 6px 0; font-size: 9.3pt; }}
  .warn {{ background: #fffbeb; border-left: 4px solid #d97706; padding: 10px 14px; margin: 10px 0 14px; border-radius: 0 6px 6px 0; font-size: 9.3pt; }}
  figure {{ margin: 12px 0 14px; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 4px; }}
  figcaption {{ font-size: 8.4pt; color: #475569; margin-top: 4px; font-style: italic; }}
  .page-break {{ page-break-before: always; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
</style>
</head>
<body>

<div class="cover">
  <div>
    <div class="tag">Projets d'IA Générative Visuelle • Projet 1</div>
    <h1>Restauration du patrimoine<br>par inpainting de zellige</h1>
    <p class="sub">Comparaison rigoureuse entre méthodes classiques (Moyenne, Téléa, Navier–Stokes), GAN conditionnel (U-Net / PatchGAN) et modèle autorégressif diversifié (VQ-VAE + PixelCNN).</p>
    <div class="kpi-grid">
      <div class="kpi"><div class="v">{split['total']}</div><div class="l">Images uniques (pHash + SHA-256)</div></div>
      <div class="kpi"><div class="v">{gan_m['peak_vram_gib']:.2f} Gio</div><div class="l">Pic VRAM max (limite : 12 Gio)</div></div>
      <div class="kpi"><div class="v">{div_mean:.3f}</div><div class="l">Diversité LPIPS VQ-VAE (40 %)</div></div>
    </div>
  </div>
  <div class="cover-meta">
    <strong>Jeu de données :</strong> Moroccan Zellige (Kaggle, Anass Iguedmi) — Split fixe 70 / 15 / 15 ({split['train']} train / {split['val']} val / {split['test']} test)<br>
    <strong>Matériel d'exécution :</strong> {meta['device']} ({meta['total_vram_gib']} Gio VRAM) • PyTorch {meta['torch']}<br>
    <strong>Date du rapport :</strong> {meta['timestamp_utc'][:10]} • Version finale unifiée
  </div>
</div>

<h2>1. Résumé et problématique</h2>
<p>Les motifs de zellige marocain associent symétries géométriques répétitives et variations locales de couleur et d'usure. Lorsqu'une portion d'image est manquante, l'objectif de l'inpainting n'est pas de deviner une « vérité historique unique », mais de proposer une ou plusieurs complétions visuellement cohérentes avec le contexte visible.</p>
<div class="callout">
  <strong>Question expérimentale :</strong> comment la famille de méthode (classique, adversariale, discrète autorégressive), la <strong>forme</strong> du masque (carré, irrégulier, central) et la <strong>surface manquante</strong> (10 %, 20 %, 40 %) influencent-elles la fidélité mesurée, la qualité perceptuelle et la diversité des propositions ?
</div>
<p>Toutes les évaluations présentées dans ce rapport sont strictement comparables : les modèles ont été entraînés, validés et testés sur le <strong>même découpage dédupliqué</strong> ({split['train']} / {split['val']} / {split['test']} images en 128 × 128 px) et les <strong>mêmes 9 configurations fixes de masques</strong>. Sur la moyenne des 9 configurations, la meilleure fidélité pixel en zone manquante est obtenue par <strong>{_fmt_method(best_psnr_z['methode'])}</strong> ({best_psnr_z['PSNR_zone']:.3f} dB), le meilleur score perceptuel LPIPS par <strong>{_fmt_method(best_lpips['methode'])}</strong> ({best_lpips['LPIPS']:.3f}), tandis que le <strong>VQ-VAE + PixelCNN</strong> est la seule approche capable de générer 4 propositions distinctes (diversité LPIPS moyenne de <strong>{div_mean:.4f}</strong> à 40 % de masque).</p>

<h2>2. Jeu de données, dédoublonnage et masques</h2>
<p>L'archive locale du jeu <em>Moroccan Zellige</em> (Kaggle, version 1) rassemble 1 560 fichiers répartis en deux classes d'origine (<code>true</code> : 983 images géométriques de zellige ; <code>false</code> : 577 images d'autres carreaux décoratifs / azulejos). Avant tout découpage, le pipeline applique :</p>
<ul>
  <li><strong>Filtrage et dédoublonnage exact (SHA-256)</strong> : 2 doublons stricts supprimés afin d'éviter toute fuite entre entraînement et test.</li>
  <li><strong>Dédoublonnage perceptuel (pHash DCT 8×8, seuil de Hamming ≤ 5)</strong> : 86 quasi-doublons retirés, laissant <strong>{split['total']} images uniques</strong>.</li>
  <li><strong>Recadrage carré centré et redimensionnement</strong> en 128 × 128 RGB (bicubique).</li>
  <li><strong>Découpage reproductible</strong> (graine 42) : {split['train']} entraînement (70 %), {split['val']} validation (15 %) et {split['test']} test (15 %).</li>
</ul>
<figure>
  <img src="{figs['masks']}" alt="Grille des masques">
  <figcaption>Figure 1 — Exemples des 9 configurations fixes de masques : carré, irrégulier et central pour 10 %, 20 % et 40 % de surface manquante (graine 123).</figcaption>
</figure>
<div class="warn">
  <strong>Limites et licences du jeu de données :</strong> la page Kaggle identifie <em>Anass Iguedmi</em> comme créateur et déclare ODbL 1.0 (base) et DbCL 1.0 (contenu). Les auteurs et URL individuels de chaque photographie ne sont pas fournis par Kaggle ; de plus, certaines images de la classe <code>false</code> présentent des filigranes de banques d'images. Les images brutes ne sont donc pas versionnées dans Git et leur attribution reste documentée dans <code>data/sources.csv</code>.
</div>

<div class="page-break"></div>

<h2>3. Architectures et protocole d'entraînement</h2>
<div class="two-col">
  <div>
    <h3>3.1 Baselines classiques</h3>
    <p>Trois approches sans apprentissage servent de référence, en conservant strictement les pixels connus :</p>
    <ul>
      <li><strong>Moyenne couleur</strong> : remplit le trou avec la moyenne RGB des pixels visibles.</li>
      <li><strong>Téléa</strong> (<code>cv2.INPAINT_TELEA</code>, rayons 3, 5, 7) : propagation rapide par marche rapide depuis les bords.</li>
      <li><strong>Navier–Stokes</strong> (<code>cv2.INPAINT_NS</code>, rayons 3, 5, 7) : propagation inspirée de la dynamique des fluides.</li>
    </ul>

    <h3>3.2 GAN conditionnel (U-Net + PatchGAN)</h3>
    <p>Le générateur U-Net (<code>base_channels={gan_m['base_channels']}</code>) reçoit l'image masquée et le masque binaire (4 canaux) et prédit la complétion via connexions de saut. Le discriminateur PatchGAN à normalisation spectrale distingue les images réelles des complétions.</p>
    <p>La fonction de perte combine perte adversariale BCE, perte L1 pondérée sur le trou (<code>λ_L1={gan_m['lambda_l1']}</code>) et perte perceptuelle LPIPS (<code>λ_LPIPS={gan_m['lambda_lpips']}</code>). Entraîné pendant <strong>{gan_m['epochs']} époques</strong>, le meilleur modèle est sélectionné sur la validation LPIPS (époque <strong>{gan_m['best_epoch']}</strong>, LPIPS val = <strong>{gan_m['best_val_lpips']:.4f}</strong>).</p>
  </div>
  <div>
    <h3>3.3 VQ-VAE + PixelCNN</h3>
    <p>Ce modèle en deux étapes vise la <strong>multimodalité</strong> (plusieurs complétions cohérentes) :</p>
    <ul>
      <li><strong>VQ-VAE</strong> (dictionnaire K=512, D=64, <code>channels={vq_m['vqvae_channels']}</code>) : compresse chaque image 128×128 en une grille 32×32 de codes discrets (mise à jour EMA). Entraîné {vq_m['vqvae_epochs']} époques avec perte L1 + LPIPS + engagement VQ.</li>
      <li><strong>PixelCNN autorégressif</strong> (12 couches masquées, dropout 0.1) : prédit chaque code manquant à partir des codes précédents sur les versions retournées (4× augmentation). Un <strong>early stopping (patience=5)</strong> a arrêté l'entraînement à l'époque {vq_m['pixelcnn_epochs_run']} et conservé le meilleur checkpoint (époque <strong>{vq_m['pixelcnn_best_epoch']}</strong>, perte val = <strong>{vq_m['pixelcnn_best_val_loss']:.4f}</strong>).</li>
      <li><strong>Échantillonnage contrôlé</strong> : température <code>{vq_m['temperature']}</code> et filtrage <code>top-k={vq_m['top_k']}</code>.</li>
    </ul>
  </div>
</div>

<figure>
  <img src="{figs['gan_loss']}" alt="Courbes de perte GAN">
  <figcaption>Figure 2 — Historique d'entraînement du GAN ({gan_m['epochs']} époques). La ligne rouge indique le meilleur checkpoint sur la validation LPIPS (époque {gan_m['best_epoch']}).</figcaption>
</figure>

<div class="two-col">
  <figure>
    <img src="{figs['vq_rec']}" alt="Reconstruction VQ-VAE">
    <figcaption>Figure 3 — Plafond de reconstruction du VQ-VAE sans masque (PSNR {vq_m['vqvae_recon_psnr_db']} dB, SSIM {vq_m['vqvae_recon_ssim']}).</figcaption>
  </figure>
  <figure>
    <img src="{figs['pc_loss']}" alt="Courbes PixelCNN">
    <figcaption>Figure 4 — Entropie croisée PixelCNN avec early stopping (meilleur modèle conservé à l'époque {vq_m['pixelcnn_best_epoch']}).</figcaption>
  </figure>
</div>

<div class="page-break"></div>

<h2>4. Protocole d'évaluation et empreinte matérielle</h2>
<p>Chaque méthode est évaluée sur les <strong>{split['test']} images du jeu de test</strong> et les 9 fichiers fixes de <code>data/masks_test/</code>. Quatre métriques complémentaires sont rapportées :</p>
<ul>
  <li><strong>PSNR global (dB ↑)</strong> : fidélité pixel à pixel sur toute l'image (influencée par les pixels connus recopiés).</li>
  <li><strong>PSNR zone (dB ↑)</strong> : fidélité mesurée <em>exclusivement</em> dans la zone manquante — métrique la plus discriminante.</li>
  <li><strong>SSIM global (↑)</strong> : similarité structurelle globale (luminance, contraste, structure).</li>
  <li><strong>LPIPS (↓)</strong> : distance perceptuelle (AlexNet), mieux corrélée à la perception humaine que la simple erreur L2.</li>
  <li><strong>Diversité LPIPS (↑)</strong> : distance perceptuelle moyenne entre les 6 paires de 4 propositions générées à partir d'un même masque (40 %, 50 images de test).</li>
</ul>

<table>
  <thead><tr><th>Modèle / phase</th><th class="num">Époques</th><th class="num">Meilleure ép.</th><th class="num">Pic VRAM (Gio)</th><th class="num">Durée d'entraîn.</th></tr></thead>
  <tbody>
    <tr><td>GAN (U-Net + PatchGAN)</td><td class="num">{gan_m['epochs']}</td><td class="num">{gan_m['best_epoch']}</td><td class="num">{gan_m['peak_vram_gib']:.2f}</td><td class="num">{gan_m['train_seconds']/60:.1f} min</td></tr>
    <tr><td>VQ-VAE (codebook 512×64)</td><td class="num">{vq_m['vqvae_epochs']}</td><td class="num">{vq_m['vqvae_epochs']}</td><td class="num">{vq_m['vqvae_peak_vram_gib']:.2f}</td><td class="num">{vq_m['vqvae_train_seconds']/60:.1f} min</td></tr>
    <tr><td>PixelCNN (early stopping)</td><td class="num">{vq_m['pixelcnn_epochs_run']} / {vq_m['pixelcnn_max_epochs']}</td><td class="num">{vq_m['pixelcnn_best_epoch']}</td><td class="num">{vq_m['pixelcnn_peak_vram_gib']:.2f}</td><td class="num">{vq_m['pixelcnn_train_seconds']/60:.1f} min</td></tr>
  </tbody>
</table>
<p>Toutes les phases restent largement sous le plafond de <strong>12 Go de VRAM</strong> exigé par le guide (pic maximal : {max(gan_m['peak_vram_gib'], vq_m['vqvae_peak_vram_gib'], vq_m['pixelcnn_peak_vram_gib']):.2f} Gio sur une RTX 3050 Laptop 4 Gio), ce qui garantit une exécution confortable sur Google Colab (T4) ou Kaggle.</p>

<h2>5. Résultats quantitatifs globaux</h2>
<table>
  <thead>
    <tr><th>Méthode</th><th class="num">PSNR global (dB)</th><th class="num">PSNR zone (dB)</th><th class="num">SSIM global</th><th class="num">LPIPS ↓</th><th class="num">Temps (ms/img)</th></tr>
  </thead>
  <tbody>
    {table_global}
  </tbody>
</table>
<p><em>Lecture :</em> sur le protocole pixel, les méthodes classiques à diffusion locale (Téléa r=7, Navier–Stokes r=7) restent très compétitives car elles propagent la couleur exacte de la bordure, et le GAN obtient un compromis proche (PSNR zone <strong>{gan_row['PSNR_zone']:.3f} dB</strong>, LPIPS <strong>{gan_row['LPIPS']:.3f}</strong>) avec un temps d'inférence GPU de seulement <strong>{gan_row['ms_par_image']:.1f} ms/image</strong>. Le VQ-VAE + PixelCNN affiche un PSNR zone inférieur (<strong>{vq_row['PSNR_zone']:.3f} dB</strong>) et un temps plus élevé (<strong>{vq_row['ms_par_image']:.0f} ms/img</strong>, génération séquentielle 32×32), ce qui est attendu : il échantillonne des codes variés au lieu de régresser la moyenne pixel.</p>

<h3>5.1 Effet de la taille et de la forme de la zone manquante (PSNR zone, dB)</h3>
<div class="two-col">
  <table>
    <thead><tr><th>Taille</th>{size_header}</tr></thead>
    <tbody>{"".join(size_rows)}</tbody>
  </table>
  <table>
    <thead><tr><th>Forme</th>{size_header}</tr></thead>
    <tbody>{"".join(shape_rows)}</tbody>
  </table>
</div>

<h3>5.2 Diversité des propositions (VQ-VAE + PixelCNN, masque 40 %)</h3>
<table>
  <thead><tr><th>Forme du masque</th><th class="num">Surface</th><th class="num">Diversité LPIPS moyenne (↑)</th></tr></thead>
  <tbody>{div_rows}</tbody>
</table>

<figure>
  <img src="{figs['comp_all']}" alt="Comparaison selon la taille">
  <figcaption>Figure 5 — Évolution du PSNR zone (↑), du SSIM global (↑) et du LPIPS perceptuel (↓) en fonction de la taille de la zone manquante.</figcaption>
</figure>

<div class="page-break"></div>

<h2>6. Analyse visuelle et étude des comportements</h2>
<figure>
  <img src="{figs['comp_shapes']}" alt="Effet de la forme">
  <figcaption>Figure 6 — Effet de la forme du masque sur le PSNR zone moyen. Les masques irréguliers sont plus faciles pour les méthodes de diffusion car chaque pixel manquant reste proche de pixels connus.</figcaption>
</figure>
<figure>
  <img src="{figs['comp_vis']}" alt="Comparaison visuelle finale">
  <figcaption>Figure 7 — Comparaison visuelle directe sur trois images du jeu de test (carré 20 %, irrégulier 40 %, central 20 %).</figcaption>
</figure>
<p>Sur les grandes zones (40 % carré ou central), l'information de bordure s'éloigne du centre du trou : les méthodes locales (Téléa et Navier–Stokes) produisent un dégradé flou caractéristique. Le GAN préserve mieux la gamme chromatique globale et génère instantanément sur GPU, tandis que le VQ-VAE + PixelCNN génère des textures contrastées et réellement différentes d'un tirage à l'autre, au prix d'une perte de cohérence géométrique à longue portée liée à l'ordre raster et à la taille limitée du jeu d'entraînement.</p>

<div class="page-break"></div>

<h2>7. Génération de quatre propositions (VQ-VAE + PixelCNN)</h2>
<figure>
  <img src="{figs['vq_4']}" alt="4 propositions VQ-VAE">
  <figcaption>Figure 8 — Quatre propositions générées indépendamment pour un même masque (40 % de surface manquante). Diversité LPIPS moyenne mesurée sur 50 images : {div_mean:.4f} (GAN déterministe = 0).</figcaption>
</figure>
<p>Contrairement aux baselines et au GAN déterministe qui produisent une réponse unique, le couplage VQ-VAE + PixelCNN offre un véritable outil d'exploration d'hypothèses : l'application Streamlit (<code>demo/app.py</code>) expose un mode dédié « <strong>4 propositions diverses</strong> » avec réglage interactif de la température et du filtrage top-k, ainsi qu'un export ZIP.</p>

<h2>8. Démonstration interactive, éthique et limites</h2>
<h3>8.1 Démonstration locale</h3>
<ul>
  <li>Lancement : <code>streamlit run demo/app.py --server.address 127.0.0.1</code></li>
  <li>Fonctionnalités : import d'image libre ou sélection d'une image de test, masque carré / central / irrégulier ou masque PNG importé, mode comparaison (classiques + GAN + VQ-VAE) et mode 4 propositions diverses (VQ-VAE + PixelCNN), export ZIP des résultats et affichage des métriques illustratives.</li>
  <li>Courte vidéo de démonstration : <code>demo/demo_inpainting.mp4</code>.</li>
</ul>

<h3>8.2 Réflexion éthique et limites patrimoniales</h3>
<ul>
  <li><strong>Authenticité :</strong> une complétion plausible n'est jamais une preuve historique. Toute sortie doit porter la mention « synthétique » et ne peut servir qu'à l'aide à la décision avec validation par des historiens ou artisans restaurateurs.</li>
  <li><strong>Biais de données et provenance :</strong> le jeu contient à la fois des zelliges marocains (<code>true</code>) et d'autres carreaux décoratifs (<code>false</code>, dont certains filigranés). L'attribution image par image n'étant pas fournie par Kaggle, aucune image brute n'est redistribuée dans Git.</li>
  <li><strong>Limites des métriques automatiques :</strong> PSNR et SSIM pénalisent toute solution différente de l'image de référence, même si elle est géométriquement et esthétiquement plausible.</li>
</ul>

<h2>9. Conclusion et perspectives</h2>
<p>Ce projet met en place une chaîne complète, reproductible et vérifiée par tests unitaires (9 tests), fonctionnant largement sous la limite de 12 Go de VRAM. Sur un découpage dédupliqué unifié ({split['total']} images), les trois familles d'approches illustrent un compromis clair entre fidélité pixel locale (Téléa / Navier–Stokes), rapidité et rendu global (GAN), et diversité des hypothèses (VQ-VAE + PixelCNN).</p>
<p><strong>Pistes d'amélioration :</strong> filtrer strictement la classe <code>true</code> (complétée par des photos Wikimedia Commons dûment attribuées et sans filigranes), passer en 256 × 256, entraîner le GAN avec des convolutions partielles/gatées et un discriminateur multi-échelle, remplacer le PixelCNN raster par un Transformer bidirectionnel (MaskGIT) pour une cohérence géométrique globale et mener une évaluation humaine avec des spécialistes du patrimoine.</p>

<h2>Références</h2>
<ol style="font-size:8.7pt; margin-left:18px; padding:0;">
  <li>Anass Iguedmi, <em>Moroccan Zellige</em> (Kaggle, v1) : https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige</li>
  <li>Open Data Commons, <em>ODbL v1.0</em> &amp; <em>DbCL v1.0</em> : https://opendatacommons.org/licenses/</li>
  <li>van den Oord et al., <em>Neural Discrete Representation Learning (VQ-VAE)</em>, NeurIPS 2017.</li>
  <li>van den Oord et al., <em>Conditional Image Generation with PixelCNN Decoders</em>, NeurIPS 2016.</li>
  <li>Isola et al., <em>Image-to-Image Translation with Conditional Adversarial Networks (pix2pix)</em>, CVPR 2017.</li>
  <li>Zhang et al., <em>The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS)</em>, CVPR 2018.</li>
  <li>Telea, <em>An Image Inpainting Technique Based on the Fast Marching Method</em>, JGT 2004.</li>
</ol>
</body>
</html>"""

    html_path = REPORT_DIR / "rapport_projet1.html"
    pdf_path = REPORT_DIR / "rapport_projet1.pdf"
    html_path.write_text(html, encoding="utf-8")
    print_pdf(html_path, pdf_path)


def build_slides(summary: pd.DataFrame, df_div: pd.DataFrame, meta: dict) -> None:
    split = meta["split"]
    gan_m = meta["gan"]
    vq_m = meta["vqvae_pixelcnn"]
    div_mean = float(df_div["diversite_LPIPS"].mean())
    gan_row = summary[summary["methode"] == "gan"].iloc[0]
    vq_row = summary[summary["methode"] == "vqvae_pixelcnn"].iloc[0]
    telea_row = summary[summary["methode"] == "telea_r7"].iloc[0]

    figs = {
        "masks": img_data_uri(RESULTS / "masks_grid.png"),
        "comp_all": img_data_uri(RESULTS / "comparaison_toutes_methodes.png"),
        "comp_vis": img_data_uri(RESULTS / "comparaison_visuelle_finale.png"),
        "vq_4": img_data_uri(RESULTS / "vqvae_4_propositions.png"),
        "gan_loss": img_data_uri(RESULTS / "gan_pertes.png"),
        "pc_loss": img_data_uri(RESULTS / "pixelcnn_pertes.png"),
    }

    rows_html = "\n".join(
        f"<tr><td>{_fmt_method(r['methode'])}</td><td class='n'>{r['PSNR']:.3f}</td><td class='n'>{r['PSNR_zone']:.3f}</td><td class='n'>{r['SSIM']:.3f}</td><td class='n'>{r['LPIPS']:.3f}</td><td class='n'>{r['ms_par_image']:.1f}</td></tr>"
        for _, r in summary.iterrows()
    )

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>Soutenance 10 min — Projet 1</title>
<style>
  @page {{ size: 297mm 167mm; margin: 0; }}
  body {{ margin: 0; font-family: 'Segoe UI', Arial, sans-serif; color: #1e293b; }}
  .slide {{ width: 297mm; height: 167mm; box-sizing: border-box; padding: 16mm 18mm 14mm; position: relative; page-break-after: always; overflow: hidden; background: #fff; }}
  .slide.dark {{ background: linear-gradient(135deg, #0f294a 0%, #1d4e89 100%); color: #fff; display: flex; flex-direction: column; justify-content: center; }}
  .hdr {{ color: #0f294a; font-size: 23pt; font-weight: 700; border-bottom: 3px solid #1d4e89; padding-bottom: 6px; margin: 0 0 12px; }}
  .time {{ position: absolute; top: 17mm; right: 18mm; background: #dbeafe; color: #1e3a8a; font-weight: 600; font-size: 10pt; padding: 4px 10px; border-radius: 12px; }}
  .ftr {{ position: absolute; bottom: 7mm; left: 18mm; right: 18mm; font-size: 9pt; color: #64748b; display: flex; justify-content: space-between; }}
  .dark .ftr {{ color: #bfdbfe; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: center; }}
  .grid3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 14px; }}
  .card {{ background: #f1f5f9; border-left: 5px solid #1d4e89; border-radius: 6px; padding: 14px 16px; font-size: 12.5pt; }}
  .kpi {{ background: rgba(255,255,255,0.14); border-radius: 10px; padding: 18px; }}
  .kpi b {{ font-size: 26pt; display: block; }}
  ul {{ font-size: 13pt; line-height: 1.55; margin: 8px 0 0 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11pt; margin-top: 8px; }}
  th {{ background: #0f294a; color: #fff; padding: 7px 10px; text-align: left; }}
  td {{ padding: 6px 10px; border-bottom: 1px solid #cbd5e1; }}
  .n {{ text-align: right; }}
  img.fit {{ max-width: 100%; max-height: 112mm; object-fit: contain; display: block; margin: 0 auto; border-radius: 4px; }}
</style>
</head>
<body>

<div class="slide dark">
  <div style="font-size:12pt; letter-spacing:2px; color:#bfdbfe; text-transform:uppercase;">IA Générative Visuelle • Soutenance 10 minutes</div>
  <h1 style="font-size:38pt; margin:12px 0;">Restauration du patrimoine<br>par inpainting de zellige</h1>
  <p style="font-size:16pt; color:#e2e8f0; max-width:760px;">Comparaison entre méthodes classiques, GAN conditionnel (U-Net / PatchGAN) et VQ-VAE + PixelCNN sur un découpage unifié et dédupliqué.</p>
  <div class="grid3" style="max-width:760px;">
    <div class="kpi"><b>{split['total']}</b>images uniques (128×128)</div>
    <div class="kpi"><b>{max(gan_m['peak_vram_gib'], vq_m['vqvae_peak_vram_gib'], vq_m['pixelcnn_peak_vram_gib']):.2f} Gio</b>pic VRAM (&lt; 12 Go)</div>
    <div class="kpi"><b>{div_mean:.3f}</b>diversité LPIPS (40 %)</div>
  </div>
  <div class="ftr"><span>Projet 1 — Moroccan Zellige</span><span>{meta['timestamp_utc'][:10]}</span></div>
</div>

<div class="slide">
  <div class="hdr">1. Problématique et question expérimentale</div><div class="time">0:00 – 1:00</div>
  <div class="grid2" style="margin-top:24px;">
    <ul>
      <li>Les motifs de zellige combinent <strong>géométrie répétitive</strong> et <strong>variations locales</strong>.</li>
      <li>Une zone manquante admet <strong>plusieurs complétions plausibles</strong>.</li>
      <li>Une image générée reste une <strong>hypothèse visuelle</strong>, jamais une preuve historique.</li>
      <li>Objectif : comparer 3 familles de méthodes et étudier l'<strong>effet de la taille et de la forme du masque</strong>.</li>
    </ul>
    <div class="card">
      <strong>3 familles comparées :</strong>
      <ul style="font-size:12pt;">
        <li>Classiques : Moyenne, Téléa, Navier–Stokes</li>
        <li>GAN : U-Net + PatchGAN (déterministe)</li>
        <li>VQ-VAE + PixelCNN (4 propositions diverses)</li>
      </ul>
    </div>
  </div>
  <div class="ftr"><span>Projet 1 — Restauration du patrimoine</span><span>2 / 10</span></div>
</div>

<div class="slide">
  <div class="hdr">2. Données, dédoublonnage et masques</div><div class="time">1:00 – 2:30</div>
  <div class="grid2">
    <ul>
      <li>Source : <strong>Moroccan Zellige</strong> (Kaggle, v1, 1 560 fichiers).</li>
      <li>Nettoyage : 2 doublons SHA-256 + 86 quasi-doublons pHash supprimés → <strong>{split['total']} images uniques</strong>.</li>
      <li>Split fixe (graine 42) : <strong>{split['train']} train / {split['val']} val / {split['test']} test</strong>.</li>
      <li>9 masques fixes : carré, irrégulier, central × <strong>10 %, 20 %, 40 %</strong>.</li>
      <li>Réserve éthique : auteurs individuels non listés sur Kaggle ; quelques images <code>false</code> filigranées.</li>
    </ul>
    <img class="fit" style="max-height:105mm;" src="{figs['masks']}">
  </div>
  <div class="ftr"><span>Projet 1 — Restauration du patrimoine</span><span>3 / 10</span></div>
</div>

<div class="slide">
  <div class="hdr">3. Modèles et contrôle de la mémoire GPU</div><div class="time">2:30 – 4:00</div>
  <div class="grid3">
    <div class="card"><strong>Baselines</strong><p style="font-size:11pt;">Moyenne couleur, Téléa (r=3, 5, 7) et Navier–Stokes (r=3, 5, 7). Sans apprentissage.</p></div>
    <div class="card"><strong>GAN ({gan_m['epochs']} ép.)</strong><p style="font-size:11pt;">U-Net + PatchGAN spectral. Perte BCE + L1 + LPIPS. Meilleur checkpoint val LPIPS : époque {gan_m['best_epoch']}.<br><strong>VRAM : {gan_m['peak_vram_gib']:.2f} Gio</strong></p></div>
    <div class="card"><strong>VQ-VAE + PixelCNN</strong><p style="font-size:11pt;">VQ-VAE (512 codes, {vq_m['vqvae_epochs']} ép., recon {vq_m['vqvae_recon_psnr_db']} dB) + PixelCNN avec early stopping (ép. {vq_m['pixelcnn_best_epoch']}).<br><strong>VRAM : {max(vq_m['vqvae_peak_vram_gib'], vq_m['pixelcnn_peak_vram_gib']):.2f} Gio</strong></p></div>
  </div>
  <div class="grid2" style="margin-top:16px;">
    <img class="fit" style="max-height:56mm;" src="{figs['gan_loss']}">
    <img class="fit" style="max-height:56mm;" src="{figs['pc_loss']}">
  </div>
  <div class="ftr"><span>Projet 1 — Restauration du patrimoine</span><span>4 / 10</span></div>
</div>

<div class="slide">
  <div class="hdr">4. Protocole d'évaluation unifié</div><div class="time">4:00 – 5:00</div>
  <div class="grid2" style="margin-top:20px;">
    <ul>
      <li><strong>Même jeu de test</strong> ({split['test']} images) et mêmes 9 masques pour toutes les méthodes.</li>
      <li><strong>PSNR zone (dB ↑)</strong> : mesuré uniquement sur les pixels masqués.</li>
      <li><strong>SSIM global (↑)</strong> : similarité structurelle.</li>
      <li><strong>LPIPS (↓)</strong> : distance perceptuelle (AlexNet).</li>
      <li><strong>Diversité LPIPS (↑)</strong> : écart moyen entre 4 propositions (masque 40 %).</li>
    </ul>
    <div class="card">
      <strong>Point clé méthodologique :</strong>
      <p style="font-size:12pt;">Les pixels connus sont toujours recopiés de l'original : le PSNR global est donc artificiellement gonflé sur les petits masques (10 %). Le <strong>PSNR zone</strong> et le <strong>LPIPS</strong> sont indispensables pour comparer honnêtement les modèles.</p>
    </div>
  </div>
  <div class="ftr"><span>Projet 1 — Restauration du patrimoine</span><span>5 / 10</span></div>
</div>

<div class="slide">
  <div class="hdr">5. Résultats chiffrés globaux</div><div class="time">5:00 – 6:30</div>
  <table>
    <thead><tr><th>Méthode</th><th class="n">PSNR global</th><th class="n">PSNR zone ↑</th><th class="n">SSIM ↑</th><th class="n">LPIPS ↓</th><th class="n">ms/img</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
  <div class="grid3" style="margin-top:16px;">
    <div class="card"><strong>Téléa (r=7)</strong><br>{telea_row['PSNR_zone']:.3f} dB PSNR zone<br>LPIPS {telea_row['LPIPS']:.3f}</div>
    <div class="card"><strong>GAN (best val)</strong><br>{gan_row['PSNR_zone']:.3f} dB PSNR zone<br>Rapide ({gan_row['ms_par_image']:.1f} ms/img GPU)</div>
    <div class="card"><strong>VQ-VAE + PixelCNN</strong><br>{vq_row['PSNR_zone']:.3f} dB PSNR zone<br><strong>Diversité {div_mean:.3f}</strong></div>
  </div>
  <div class="ftr"><span>Projet 1 — Restauration du patrimoine</span><span>6 / 10</span></div>
</div>

<div class="slide">
  <div class="hdr">6. Effet de la taille de la zone manquante</div><div class="time">6:30 – 7:15</div>
  <img class="fit" style="max-height:92mm; margin-top:14px;" src="{figs['comp_all']}">
  <p style="text-align:center; font-size:12pt; margin-top:10px;">Plus la zone masquée grandit (10 % → 40 %), plus SSIM et PSNR zone diminuent et plus LPIPS augmente.<br>Les masques irréguliers restent plus simples grâce à la proximité permanente des bords connus.</p>
  <div class="ftr"><span>Projet 1 — Restauration du patrimoine</span><span>7 / 10</span></div>
</div>

<div class="slide">
  <div class="hdr">7. Exemples visuels comparés</div><div class="time">7:15 – 8:00</div>
  <img class="fit" style="max-height:112mm;" src="{figs['comp_vis']}">
  <div class="ftr"><span>Projet 1 — Restauration du patrimoine</span><span>8 / 10</span></div>
</div>

<div class="slide">
  <div class="hdr">8. Quatre propositions diverses &amp; démonstration</div><div class="time">8:00 – 9:00</div>
  <div class="grid2">
    <img class="fit" style="max-height:112mm;" src="{figs['vq_4']}">
    <ul>
      <li><strong>Démo Streamlit</strong> (<code>demo/app.py</code>) :</li>
      <li>Import d'image ou exemple de test.</li>
      <li>Masque carré / central / irrégulier / PNG.</li>
      <li>Mode comparaison <strong>ET</strong> mode <strong>4 propositions VQ-VAE + PixelCNN</strong>.</li>
      <li>Réglages température / top-k + export ZIP.</li>
      <li>Vidéo prête : <code>demo/demo_inpainting.mp4</code>.</li>
    </ul>
  </div>
  <div class="ftr"><span>Projet 1 — Restauration du patrimoine</span><span>9 / 10</span></div>
</div>

<div class="slide">
  <div class="hdr">9. Éthique, limites et conclusion</div><div class="time">9:00 – 10:00</div>
  <div class="grid2" style="margin-top:20px;">
    <div class="card">
      <strong>Éthique et limites</strong>
      <ul style="font-size:11.5pt;">
        <li>Sorties étiquetées <strong>synthétiques</strong>.</li>
        <li>Validation indispensable par des spécialistes.</li>
        <li>Provenance individuelle des photos non vérifiée.</li>
        <li>PSNR/SSIM ne mesurent pas l'authenticité culturelle.</li>
      </ul>
    </div>
    <div class="card">
      <strong>Prochaines améliorations</strong>
      <ul style="font-size:11.5pt;">
        <li>Filtrer la classe <code>true</code> + Wikimedia Commons.</li>
        <li>Passer en 256×256 avec convolutions gatées.</li>
        <li>Remplacer PixelCNN par un Transformer (MaskGIT).</li>
        <li>Évaluation humaine qualitative.</li>
      </ul>
    </div>
  </div>
  <p style="margin-top:24px; font-size:13pt; text-align:center;"><strong>Merci — Questions ?</strong> • Pipeline complet reproductible et vérifié (&lt; 12 Go VRAM)</p>
  <div class="ftr"><span>Projet 1 — Restauration du patrimoine</span><span>10 / 10</span></div>
</div>

</body>
</html>"""

    html_path = REPORT_DIR / "soutenance_10_minutes.html"
    pdf_path = REPORT_DIR / "soutenance_10_minutes.pdf"
    html_path.write_text(html, encoding="utf-8")
    print_pdf(html_path, pdf_path)


def main() -> None:
    df_base = pd.read_csv(RESULTS / "baseline.csv")
    df_gan = pd.read_csv(RESULTS / "gan.csv")
    df_vq = pd.read_csv(RESULTS / "vqvae_pixelcnn.csv")
    df_div = pd.read_csv(RESULTS / "vqvae_diversite.csv")
    summary = pd.read_csv(RESULTS / "comparaison_globale.csv")
    meta = json.loads((RESULTS / "run_metadata.json").read_text(encoding="utf-8"))
    df_all = pd.concat([df_base, df_gan, df_vq], ignore_index=True)

    build_report(summary, df_all, df_div, meta)
    build_slides(summary, df_div, meta)


if __name__ == "__main__":
    main()
