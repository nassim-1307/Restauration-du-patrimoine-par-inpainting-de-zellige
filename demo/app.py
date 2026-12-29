from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inpainting import create_mask, evaluate_candidate, inpaint_candidates
from src.learned_models import inpaint_gan, inpaint_vq


CONFIG_PATH = PROJECT_ROOT / "configs" / "project1.json"
DEFAULT_TEMP = 0.75
DEFAULT_TOP_K = 50
if CONFIG_PATH.exists():
    with CONFIG_PATH.open("r", encoding="utf-8") as _f:
        _cfg = json.load(_f)
        DEFAULT_TEMP = float(_cfg.get("pixelcnn", {}).get("temperature", 0.75))
        DEFAULT_TOP_K = int(_cfg.get("pixelcnn", {}).get("top_k", 50))


st.set_page_config(page_title="Restauration du zellige", page_icon="🧩", layout="wide")
st.title("Restauration du patrimoine — inpainting de zellige")
st.write(
    "Chargez une image (ou choisissez un exemple du jeu de test), définissez la zone "
    "manquante et obtenez des propositions par méthodes classiques, GAN et VQ-VAE + PixelCNN."
)
st.info(
    "⚠️ Les sorties générées sont des **hypothèses visuelles synthétiques**, "
    "et non des restaurations historiques authentifiées. Elles doivent être validées par un spécialiste."
)

# Source image selection: uploaded file or local test sample
sample_files = sorted((PROJECT_ROOT / "data" / "processed" / "test").glob("*.png"))
source_mode = st.radio(
    "Source de l'image",
    ["Importer une image", "Exemple du jeu de test"] if sample_files else ["Importer une image"],
    horizontal=True,
)

image: Image.Image | None = None
if source_mode == "Importer une image":
    uploaded_image = st.file_uploader(
        "Image à restaurer", type=["png", "jpg", "jpeg", "webp"]
    )
    if uploaded_image is None:
        st.stop()
    try:
        image = Image.open(uploaded_image).convert("RGB")
    except (OSError, ValueError) as exc:
        st.error(f"Impossible de lire cette image : {exc}")
        st.stop()
else:
    chosen = st.selectbox(
        "Image de test",
        sample_files[:30],
        format_func=lambda p: p.name,
    )
    image = Image.open(chosen).convert("RGB")

max_edge = 512
if max(image.size) > max_edge:
    scale = max_edge / max(image.size)
    image = image.resize(
        (round(image.width * scale), round(image.height * scale)),
        Image.Resampling.LANCZOS,
    )
    st.caption(f"Image réduite à {max_edge} pixels sur son plus grand côté pour une inférence rapide.")

image_array = np.asarray(image, dtype=np.uint8)
height, width = image_array.shape[:2]

left, right = st.columns(2)
with left:
    mode = st.radio(
        "Mode de génération",
        [
            "Comparer toutes les méthodes (classiques + GAN + VQ-VAE)",
            "4 propositions diverses (VQ-VAE + PixelCNN)",
        ],
    )
    mask_shape = st.selectbox(
        "Forme du masque",
        ["Carré", "Central", "Irrégulier", "Importer un masque"],
    )
    if mask_shape != "Importer un masque":
        ratio = st.select_slider(
            "Zone manquante",
            options=[0.10, 0.20, 0.40],
            value=0.20,
            format_func=lambda value: f"{int(value * 100)} %",
        )
        if mask_shape == "Carré":
            x_percent = st.slider("Position horizontale", 0, 100, 50)
            y_percent = st.slider("Position verticale", 0, 100, 50)
        else:
            x_percent = y_percent = 50
        seed = st.number_input("Graine du masque / génération", 0, 999999, 42)
        mask = create_mask(
            {"Carré": "square", "Central": "central", "Irrégulier": "irregular"}[
                mask_shape
            ],
            ratio,
            height,
            width,
            seed=int(seed),
            position_x=x_percent / 100,
            position_y=y_percent / 100,
        )
    else:
        seed = 42
        uploaded_mask = st.file_uploader(
            "Masque PNG (blanc = zone à compléter)",
            type=["png"],
            key="mask",
        )
        if uploaded_mask is None:
            st.warning("Ajoutez un masque PNG blanc/noir pour continuer.")
            st.stop()
        try:
            mask_image = Image.open(uploaded_mask).convert("L")
            mask_image = mask_image.resize((width, height), Image.Resampling.NEAREST)
            mask = np.asarray(mask_image) >= 128
            if not mask.any() or mask.all():
                raise ValueError("Le masque doit contenir des pixels blancs et noirs.")
        except (OSError, ValueError) as exc:
            st.error(f"Masque invalide : {exc}")
            st.stop()

    with st.expander("Paramètres d'échantillonnage VQ-VAE + PixelCNN"):
        temperature = st.slider("Température", 0.3, 1.5, float(DEFAULT_TEMP), 0.05)
        top_k = st.slider("Top-k", 5, 256, int(DEFAULT_TOP_K), 5)

masked_image = image_array.copy()
masked_image[mask] = 0
with right:
    st.image(masked_image, caption="Image avec zone manquante en noir", use_container_width=True)
    st.caption(f"Dimensions : {width} × {height} px — Zone masquée : {mask.mean():.1%} de l'image.")

candidates: dict[str, np.ndarray] = {}
with st.spinner("Génération des propositions..."):
    if mode.startswith("4 propositions"):
        try:
            props = inpaint_vq(
                image_array,
                mask,
                n_proposals=4,
                temperature=temperature,
                top_k=top_k,
                seed=int(seed),
            )
            for idx, prop in enumerate(props, start=1):
                candidates[f"Proposition {idx} (VQ-VAE+PixelCNN)"] = prop
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            st.error(f"VQ-VAE + PixelCNN indisponible : {exc}")
            st.stop()
    else:
        try:
            candidates = inpaint_candidates(image_array, mask)
        except (ValueError, cv2.error) as exc:
            st.error(f"Le traitement a échoué : {exc}")
            st.stop()

        try:
            candidates["GAN entraîné"] = inpaint_gan(image_array, mask)
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            st.caption(f"GAN entraîné indisponible : {exc}")

        try:
            candidates["VQ-VAE + PixelCNN"] = inpaint_vq(
                image_array,
                mask,
                n_proposals=1,
                temperature=temperature,
                top_k=top_k,
                seed=int(seed),
            )
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            st.caption(f"VQ-VAE + PixelCNN indisponible : {exc}")

st.subheader("Propositions générées")
max_cols = min(len(candidates), 4)
rows = []
archive = io.BytesIO()
items = list(candidates.items())
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
    for start in range(0, len(items), max_cols):
        chunk = items[start : start + max_cols]
        columns = st.columns(len(chunk))
        for column, (name, result) in zip(columns, chunk):
            with column:
                st.image(result, caption=f"{name} (synthétique)", use_container_width=True)
                metrics = evaluate_candidate(image_array, result, mask)
                rows.append({"Méthode": name, **metrics})
                buffer = io.BytesIO()
                Image.fromarray(result).save(buffer, format="PNG")
                safe_name = (
                    name.lower()
                    .replace(" ", "_")
                    .replace("(", "")
                    .replace(")", "")
                    .replace("+", "plus")
                )
                bundle.writestr(f"{safe_name}.png", buffer.getvalue())

st.subheader("Évaluation sur l'image affichée")
st.caption(
    "Mesures illustratives calculées par rapport à l'image originale complète ; "
    "l'évaluation scientifique officielle figure dans `results/comparaison_globale.csv`."
)
st.dataframe(
    pd.DataFrame(rows).set_index("Méthode").round(3),
    use_container_width=True,
)
st.download_button(
    "Télécharger toutes les propositions (ZIP)",
    data=archive.getvalue(),
    file_name="propositions_inpainting.zip",
    mime="application/zip",
)
