from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import cv2
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inpainting import create_mask, evaluate_candidate, inpaint_candidates
from src.learned_models import inpaint_gan, inpaint_vq


st.set_page_config(page_title="Restauration du zellige", page_icon="🧩", layout="wide")
st.title("Restauration du patrimoine — inpainting de zellige")
st.write(
    "Chargez une image, définissez la zone manquante et comparez les "
    "baselines classiques aux modèles GAN et VQ-VAE + PixelCNN entraînés."
)
st.info("Les propositions utilisent les poids locaux entraînés sur le jeu dédupliqué.")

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

max_edge = 1024
if max(image.size) > max_edge:
    scale = max_edge / max(image.size)
    image = image.resize(
        (round(image.width * scale), round(image.height * scale)),
        Image.Resampling.LANCZOS,
    )
    st.caption("Image réduite à 1024 pixels sur son plus grand côté.")
image_array = np.asarray(image, dtype=np.uint8)
height, width = image_array.shape[:2]

left, right = st.columns(2)
with left:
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
        seed = st.number_input("Graine du masque irrégulier", 0, 999999, 42)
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

masked_image = image_array.copy()
masked_image[mask] = 0
with right:
    st.image(masked_image, caption="Image avec zone manquante en noir", use_container_width=True)
    st.caption(f"Masque : {mask.mean():.1%} de l'image.")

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
    candidates["VQ-VAE + PixelCNN"] = inpaint_vq(image_array, mask, n_proposals=1)
except (FileNotFoundError, RuntimeError, OSError) as exc:
    st.caption(f"VQ-VAE + PixelCNN indisponible : {exc}")

st.subheader("Propositions")
columns = st.columns(len(candidates))
rows = []
archive = io.BytesIO()
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
    for column, (name, result) in zip(columns, candidates.items()):
        with column:
            st.image(result, caption=name, use_container_width=True)
            metrics = evaluate_candidate(image_array, result, mask)
            rows.append({"Méthode": name, **metrics})
            buffer = io.BytesIO()
            Image.fromarray(result).save(buffer, format="PNG")
            bundle.writestr(f"{name.lower().replace(' ', '_')}.png", buffer.getvalue())

st.subheader("Évaluation sur l'image chargée")
st.caption(
    "Comme l'image originale est disponible, les mesures comparent chaque "
    "proposition à cette référence et ne remplacent pas l'évaluation sur le jeu de test."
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
