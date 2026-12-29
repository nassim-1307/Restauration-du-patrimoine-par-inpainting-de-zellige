from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import lpips
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inpainting import inpaint_candidates
from src.learned_models import (
    Discriminateur,
    Generateur,
    PixelCNN,
    VQVAE,
    sample_logits,
)
from src.project_core import create_mask


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config() -> dict:
    with (PROJECT_ROOT / "configs" / "project1.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def psnr_zone(img: np.ndarray, res: np.ndarray, m: np.ndarray) -> float:
    zone = m > 0.5
    mse = float(np.mean((img[zone].astype(np.float64) - res[zone].astype(np.float64)) ** 2))
    if mse == 0.0:
        return 100.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def to_tensor(imgs: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).float().to(device) / 127.5 - 1.0


def to_uint8(t: torch.Tensor) -> np.ndarray:
    return ((t.clamp(-1, 1) + 1.0) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()


def load_split_images(split_dir: Path) -> np.ndarray:
    files = sorted(split_dir.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"Aucune image PNG dans {split_dir}")
    return np.stack([np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8) for f in files])


class PlainImagesDataset(Dataset):
    def __init__(self, folder: Path, augment: bool = False) -> None:
        self.files = sorted(folder.glob("*.png"))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = np.asarray(Image.open(self.files[idx]).convert("RGB"), dtype=np.uint8)
        if self.augment:
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[::-1, :])
        t = torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1.0
        return t


class MaskedInpaintingDataset(Dataset):
    def __init__(
        self,
        folder: Path,
        mask_types: list[str],
        mask_ratios: list[float],
        augment: bool = False,
        seed: int | None = None,
    ) -> None:
        self.files = sorted(folder.glob("*.png"))
        self.mask_types = mask_types
        self.mask_ratios = mask_ratios
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img = np.asarray(Image.open(self.files[idx]).convert("RGB"), dtype=np.uint8)
        if self.augment:
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[::-1, :])
        h, w = img.shape[:2]
        shape_map = {"carre": "square", "irregulier": "irregular", "central": "central"}
        if self.seed is None:
            mtype = random.choice(self.mask_types)
            ratio = random.choice(self.mask_ratios)
            pos_x, pos_y = random.random(), random.random()
            mseed = random.randint(0, 10_000_000)
        else:
            rng = random.Random(self.seed + idx)
            mtype = rng.choice(self.mask_types)
            ratio = rng.choice(self.mask_ratios)
            pos_x, pos_y = rng.random(), rng.random()
            mseed = rng.randint(0, 10_000_000)
        mask_bool = create_mask(
            shape_map[mtype], ratio, h, w, seed=mseed, position_x=pos_x, position_y=pos_y
        )
        m = torch.from_numpy(mask_bool.astype(np.float32)).unsqueeze(0)
        real = torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1.0
        damaged = real * (1.0 - m)
        return damaged, m, real


def compute_lpips_batch(
    loss_fn: lpips.LPIPS, refs: np.ndarray, cands: np.ndarray, device: torch.device, batch: int = 16
) -> list[float]:
    scores: list[float] = []
    with torch.no_grad():
        for i in range(0, len(refs), batch):
            r = to_tensor(refs[i : i + batch], device)
            c = to_tensor(cands[i : i + batch], device)
            d = loss_fn(r, c).view(-1).cpu().tolist()
            scores.extend(float(x) for x in d)
    return scores


def train_and_eval_gan(
    cfg: dict,
    device: torch.device,
    perceptual: lpips.LPIPS,
    images_test: np.ndarray,
    results_dir: Path,
    masks_dir: Path,
) -> dict:
    print("\n================ GAN : ENTRAÎNEMENT & ÉVALUATION ================", flush=True)
    processed = PROJECT_ROOT / cfg["dataset"]["processed_dir"]
    gcfg = cfg["gan"]
    epochs = int(gcfg["epochs"])
    bs = int(gcfg["batch_size"])
    base_c = int(gcfg["base_channels"])
    lr = float(gcfg.get("lr", 2e-4))
    lambda_l1 = float(gcfg["lambda_l1"])
    lambda_lpips = float(gcfg.get("lambda_lpips", 5.0))
    lambda_adv = float(gcfg.get("lambda_adv", 1.0))
    max_vram = float(cfg["resources"]["max_vram_gib"])

    train_ds = MaskedInpaintingDataset(
        processed / "train", cfg["masks"]["types"], cfg["masks"]["ratios"], augment=True
    )
    val_ds = MaskedInpaintingDataset(
        processed / "val", cfg["masks"]["types"], cfg["masks"]["ratios"], augment=False, seed=777
    )
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)

    G = Generateur(c=base_c).to(device)
    D = Discriminateur(c=base_c).to(device)
    opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()

    hist_rows = []
    best_val_lpips = float("inf")
    best_epoch = 1
    peak_vram_all = 0.0
    t_start = time.time()

    for ep in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        G.train()
        D.train()
        sG = sD = sL1 = sLP = 0.0
        t0 = time.time()
        for damaged, m, real in train_loader:
            damaged, m, real = damaged.to(device), m.to(device), real.to(device)
            pred = G(damaged, m)
            comp = pred * m + real * (1.0 - m)

            p_real = D(real, m)
            p_fake = D(comp.detach(), m)
            loss_D = 0.5 * (
                bce(p_real, torch.ones_like(p_real)) + bce(p_fake, torch.zeros_like(p_fake))
            )
            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            p_fake_g = D(comp, m)
            loss_l1 = (torch.abs(pred - real) * (1.0 + 5.0 * m)).mean()
            loss_lp = perceptual(comp, real).mean()
            loss_G = (
                lambda_adv * bce(p_fake_g, torch.ones_like(p_fake_g))
                + lambda_l1 * loss_l1
                + lambda_lpips * loss_lp
            )
            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

            sG += loss_G.item()
            sD += loss_D.item()
            sL1 += loss_l1.item()
            sLP += loss_lp.item()

        G.eval()
        val_lp = 0.0
        with torch.no_grad():
            for damaged, m, real in val_loader:
                damaged, m, real = damaged.to(device), m.to(device), real.to(device)
                comp = G(damaged, m) * m + real * (1.0 - m)
                val_lp += float(perceptual(comp, real).mean().item())
        val_lp /= len(val_loader)

        n = len(train_loader)
        vram = (
            torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda"
            else 0.0
        )
        peak_vram_all = max(peak_vram_all, vram)
        if device.type == "cuda" and vram > max_vram:
            raise RuntimeError(f"Limite VRAM dépassée : {vram:.2f} Gio > {max_vram:.2f} Gio")

        if val_lp < best_val_lpips:
            best_val_lpips = val_lp
            best_epoch = ep
            torch.save(G.state_dict(), results_dir / "gan_generateur_best.pt")

        row = {
            "epoch": ep,
            "loss_G": sG / n,
            "loss_D": sD / n,
            "loss_L1": sL1 / n,
            "loss_LPIPS": sLP / n,
            "val_LPIPS": val_lp,
            "vram_gib": vram,
            "seconds": time.time() - t0,
        }
        hist_rows.append(row)
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"GAN ep {ep:02d}/{epochs} | G {row['loss_G']:.3f} | D {row['loss_D']:.3f} "
                f"| L1 {row['loss_L1']:.4f} | val_LPIPS {val_lp:.4f} | VRAM {vram:.2f} Gio "
                f"| {row['seconds']:.1f}s",
                flush=True,
            )

    torch.save(G.state_dict(), results_dir / "gan_generateur.pt")
    torch.save(
        {
            "G": G.state_dict(),
            "D": D.state_dict(),
            "opt_G": opt_G.state_dict(),
            "opt_D": opt_D.state_dict(),
            "best_val_lpips": best_val_lpips,
            "best_epoch": best_epoch,
            "epoque": epochs,
        },
        results_dir / "gan_checkpoint.pt",
    )
    df_hist = pd.DataFrame(hist_rows)
    df_hist.to_csv(results_dir / "gan_training.csv", index=False)

    # Loss plots
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
    axes[0].plot(df_hist["epoch"], df_hist["loss_G"])
    axes[0].set(title="Perte G", xlabel="Époque")
    axes[1].plot(df_hist["epoch"], df_hist["loss_D"])
    axes[1].set(title="Perte D", xlabel="Époque")
    axes[2].plot(df_hist["epoch"], df_hist["loss_L1"])
    axes[2].set(title="Perte L1 (zone pondérée)", xlabel="Époque")
    axes[3].plot(df_hist["epoch"], df_hist["val_LPIPS"], color="tab:orange")
    axes[3].axvline(best_epoch, color="red", linestyle="--", label=f"Best ({best_epoch})")
    axes[3].set(title="LPIPS validation", xlabel="Époque")
    axes[3].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "gan_pertes.png", dpi=150)
    plt.close(fig)

    # Evaluate BEST GAN checkpoint on test set
    G.load_state_dict(torch.load(results_dir / "gan_generateur_best.pt", map_location=device, weights_only=True))
    G.eval()
    eval_bs = int(cfg["resources"]["evaluation_batch_size"])

    @torch.no_grad()
    def predict_gan(imgs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        outs = []
        for i in range(0, len(imgs), eval_bs):
            x = to_tensor(imgs[i : i + eval_bs], device)
            m = torch.from_numpy(masks[i : i + eval_bs])[:, None].float().to(device)
            c = G(x * (1.0 - m), m) * m + x * (1.0 - m)
            outs.append(to_uint8(c))
        return np.concatenate(outs)

    eval_rows = []
    for t in cfg["masks"]["types"]:
        for r in [10, 20, 40]:
            masks = np.load(masks_dir / f"{t}_{r}.npy")
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            res = predict_gan(images_test, masks)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.time() - t0) / len(images_test) * 1000.0
            lp = compute_lpips_batch(perceptual, images_test, res, device)
            eval_rows.append({
                "methode": "gan",
                "masque": t,
                "taille_%": r,
                "PSNR": float(np.mean([sk_psnr(a, b, data_range=255) for a, b in zip(images_test, res)])),
                "PSNR_zone": float(np.mean([psnr_zone(a, b, mm) for a, b, mm in zip(images_test, res, masks)])),
                "SSIM": float(np.mean([sk_ssim(a, b, channel_axis=2, data_range=255) for a, b in zip(images_test, res)])),
                "LPIPS": float(np.mean(lp)),
                "diversite_LPIPS": 0.0,
                "ms_par_image": ms,
            })
            print(f"  GAN eval {t} {r}% : PSNR_zone={eval_rows[-1]['PSNR_zone']:.3f} LPIPS={eval_rows[-1]['LPIPS']:.3f}", flush=True)

    df_gan = pd.DataFrame(eval_rows)
    df_gan.to_csv(results_dir / "gan.csv", index=False)

    # Visual examples (3 images x 3 masks at 40%)
    sample_indices = [0, 10, 25]
    fig, axes = plt.subplots(9, 4, figsize=(10, 22))
    row_idx = 0
    for img_i in sample_indices:
        img = images_test[img_i]
        for t in cfg["masks"]["types"]:
            m = np.load(masks_dir / f"{t}_40.npy")[img_i]
            abimee = img.copy()
            abimee[m > 0.5] = 0
            telea = cv2.inpaint(abimee, (m * 255).astype(np.uint8), 7, cv2.INPAINT_TELEA)
            telea[m <= 0.5] = img[m <= 0.5]
            gan_img = predict_gan(img[None], m[None])[0]
            for col_idx, (title, arr) in enumerate([
                ("Original", img), (f"{t} 40%", abimee), ("Téléa (r=7)", telea), ("GAN (best)", gan_img)
            ]):
                ax = axes[row_idx, col_idx]
                ax.imshow(arr)
                ax.axis("off")
                if row_idx == 0:
                    ax.set_title(title)
            row_idx += 1
    plt.tight_layout()
    plt.savefig(results_dir / "gan_exemples.png", dpi=130)
    plt.close(fig)

    return {
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_lpips": round(best_val_lpips, 4),
        "peak_vram_gib": round(peak_vram_all, 3),
        "train_seconds": round(time.time() - t_start, 1),
        "base_channels": base_c,
        "lambda_l1": lambda_l1,
        "lambda_lpips": lambda_lpips,
    }


def train_and_eval_vqvae_pixelcnn(
    cfg: dict,
    device: torch.device,
    perceptual: lpips.LPIPS,
    images_test: np.ndarray,
    results_dir: Path,
    masks_dir: Path,
) -> dict:
    print("\n================ VQ-VAE + PIXELCNN : ENTRAÎNEMENT & ÉVALUATION ================", flush=True)
    processed = PROJECT_ROOT / cfg["dataset"]["processed_dir"]
    vcfg = cfg["vqvae"]
    pcfg = cfg["pixelcnn"]
    max_vram = float(cfg["resources"]["max_vram_gib"])

    K = int(vcfg["codebook_size"])
    D = int(vcfg["embedding_dim"])
    v_ch = int(vcfg["channels"])
    v_epochs = int(vcfg["epochs"])
    v_bs = int(vcfg["batch_size"])
    v_lr = float(vcfg.get("lr", 2e-4))
    lambda_l1 = float(vcfg.get("lambda_l1", 2.0))
    lambda_lpips = float(vcfg.get("lambda_lpips", 1.0))

    train_loader = DataLoader(
        PlainImagesDataset(processed / "train", augment=True),
        batch_size=v_bs, shuffle=True, drop_last=True, num_workers=0
    )

    vqvae = VQVAE(K=K, D=D, channels=v_ch).to(device)
    opt_vq = torch.optim.Adam(vqvae.parameters(), lr=v_lr)

    def perplexity(idx: torch.Tensor) -> float:
        p = torch.bincount(idx.flatten(), minlength=K).float()
        p = p / p.sum().clamp_min(1.0)
        return float(torch.exp(-(p * torch.log(p + 1e-10)).sum()).item())

    t_vq_start = time.time()
    vq_rows = []
    vq_peak_vram = 0.0
    for ep in range(1, v_epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        vqvae.train()
        s_l1 = s_lp = s_vq = 0.0
        t0 = time.time()
        last_idx = None
        for x in train_loader:
            x = x.to(device)
            rec, loss_vq, idx = vqvae(x)
            last_idx = idx
            loss_l1 = F.l1_loss(rec, x)
            loss_lp = perceptual(rec, x).mean()
            loss = lambda_l1 * loss_l1 + lambda_lpips * loss_lp + loss_vq
            opt_vq.zero_grad()
            loss.backward()
            opt_vq.step()
            s_l1 += loss_l1.item()
            s_lp += loss_lp.item()
            s_vq += loss_vq.item()

        n = len(train_loader)
        vram = (
            torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda"
            else 0.0
        )
        vq_peak_vram = max(vq_peak_vram, vram)
        if device.type == "cuda" and vram > max_vram:
            raise RuntimeError(f"Limite VRAM dépassée : {vram:.2f} Gio")
        perp = perplexity(last_idx) if last_idx is not None else 0.0
        row = {
            "epoch": ep,
            "l1": s_l1 / n,
            "lpips": s_lp / n,
            "vq_loss": s_vq / n,
            "perplexity": perp,
            "vram_gib": vram,
            "seconds": time.time() - t0,
        }
        vq_rows.append(row)
        if ep == 1 or ep % 5 == 0 or ep == v_epochs:
            print(
                f"VQ-VAE ep {ep:02d}/{v_epochs} | L1 {row['l1']:.4f} | LPIPS {row['lpips']:.4f} "
                f"| perp {perp:.0f} | VRAM {vram:.2f} Gio | {row['seconds']:.1f}s",
                flush=True,
            )

    torch.save(vqvae.state_dict(), results_dir / "vqvae.pt")
    pd.DataFrame(vq_rows).to_csv(results_dir / "vqvae_training.csv", index=False)
    vq_train_seconds = time.time() - t_vq_start

    # Reconstruction quality (upper bound)
    vqvae.eval()
    recs = []
    with torch.no_grad():
        for i in range(0, len(images_test), 16):
            x = to_tensor(images_test[i : i + 16], device)
            recs.append(to_uint8(vqvae.decoder_codes(vqvae.encoder_codes(x))))
    recs_np = np.concatenate(recs)
    rec_psnr = float(np.mean([sk_psnr(a, b, data_range=255) for a, b in zip(images_test, recs_np)]))
    rec_ssim = float(np.mean([sk_ssim(a, b, channel_axis=2, data_range=255) for a, b in zip(images_test, recs_np)]))
    print(f"VQ-VAE reconstruction (sans masque) : PSNR={rec_psnr:.2f} dB | SSIM={rec_ssim:.3f}", flush=True)

    fig, axes = plt.subplots(2, 6, figsize=(12, 4.4))
    for k in range(6):
        axes[0, k].imshow(images_test[k])
        axes[0, k].axis("off")
        axes[1, k].imshow(recs_np[k])
        axes[1, k].axis("off")
    axes[0, 0].set_ylabel("Original", fontsize=10)
    axes[1, 0].set_ylabel("VQ-VAE", fontsize=10)
    plt.suptitle(f"Reconstruction VQ-VAE (sans masque) — PSNR moyen : {rec_psnr:.2f} dB | SSIM : {rec_ssim:.3f}")
    plt.tight_layout()
    plt.savefig(results_dir / "vqvae_reconstruction.png", dpi=140)
    plt.close(fig)

    # Encode train/val with 4 flips
    @torch.no_grad()
    def encode_folder(folder: Path) -> torch.Tensor:
        vqvae.eval()
        codes = []
        bs_enc = int(vcfg["encoding_batch_size"])
        for x in DataLoader(PlainImagesDataset(folder), batch_size=bs_enc, shuffle=False):
            x = x.to(device)
            for v in (x, x.flip(3), x.flip(2), x.flip(2).flip(3)):
                codes.append(vqvae.encoder_codes(v).cpu())
        return torch.cat(codes)

    codes_train = encode_folder(processed / "train")
    codes_val = encode_folder(processed / "val")
    print(f"Codes encodés : train={tuple(codes_train.shape)} | val={tuple(codes_val.shape)}", flush=True)

    # Train PixelCNN with REAL early stopping
    p_epochs = int(pcfg["epochs"])
    p_bs = int(pcfg["batch_size"])
    p_vbs = int(pcfg["validation_batch_size"])
    p_ch = int(pcfg["channels"])
    p_layers = int(pcfg["layers"])
    p_drop = float(pcfg.get("dropout", 0.1))
    p_lr = float(pcfg.get("lr", 3e-4))
    patience = int(pcfg.get("patience", 5))
    temperature = float(pcfg.get("temperature", 0.75))
    top_k = int(pcfg.get("top_k", 50))

    pcnn = PixelCNN(K=K, channels=p_ch, n_layers=p_layers, dropout=p_drop).to(device)
    opt_pc = torch.optim.Adam(pcnn.parameters(), lr=p_lr)
    loader_pc = DataLoader(codes_train, batch_size=p_bs, shuffle=True, drop_last=True)
    loader_pc_val = DataLoader(codes_val, batch_size=p_vbs, shuffle=False)

    t_pc_start = time.time()
    pc_rows = []
    best_val = float("inf")
    best_pc_epoch = 1
    bad_epochs = 0
    pc_peak_vram = 0.0

    for ep in range(1, p_epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        pcnn.train()
        s = 0.0
        t0 = time.time()
        for idx in loader_pc:
            idx = idx.to(device)
            loss = F.cross_entropy(pcnn(idx), idx)
            opt_pc.zero_grad()
            loss.backward()
            opt_pc.step()
            s += loss.item()
        pcnn.eval()
        with torch.no_grad():
            lv = float(np.mean([
                F.cross_entropy(pcnn(v.to(device)), v.to(device)).item()
                for v in loader_pc_val
            ]))
        tr_loss = s / len(loader_pc)
        vram = (
            torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda"
            else 0.0
        )
        pc_peak_vram = max(pc_peak_vram, vram)
        if device.type == "cuda" and vram > max_vram:
            raise RuntimeError(f"Limite VRAM dépassée : {vram:.2f} Gio")

        pc_rows.append({
            "epoch": ep,
            "train_loss": tr_loss,
            "val_loss": lv,
            "vram_gib": vram,
            "seconds": time.time() - t0,
        })
        improved = lv < best_val
        if improved:
            best_val = lv
            best_pc_epoch = ep
            bad_epochs = 0
            torch.save(pcnn.state_dict(), results_dir / "pixelcnn.pt")
        else:
            bad_epochs += 1

        print(
            f"PixelCNN ep {ep:02d}/{p_epochs} | train {tr_loss:.3f} | val {lv:.3f} "
            f"| best {best_val:.3f} (ep {best_pc_epoch}) | bad {bad_epochs}/{patience} "
            f"| VRAM {vram:.2f} Gio | {pc_rows[-1]['seconds']:.1f}s",
            flush=True,
        )
        if bad_epochs >= patience:
            print(f"Early stopping PixelCNN déclenché à l'époque {ep} (meilleur: {best_pc_epoch})", flush=True)
            break

    df_pc = pd.DataFrame(pc_rows)
    df_pc.to_csv(results_dir / "pixelcnn_training.csv", index=False)
    pc_train_seconds = time.time() - t_pc_start

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(df_pc["epoch"], df_pc["train_loss"], label="train")
    ax.plot(df_pc["epoch"], df_pc["val_loss"], label="validation")
    ax.axvline(best_pc_epoch, color="red", linestyle="--", label=f"Meilleur ({best_pc_epoch})")
    ax.set(xlabel="Époque", ylabel="Entropie croisée", title="PixelCNN (early stopping)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "pixelcnn_pertes.png", dpi=150)
    plt.close(fig)

    # Load BEST PixelCNN checkpoint for evaluation
    pcnn.load_state_dict(torch.load(results_dir / "pixelcnn.pt", map_location=device, weights_only=True))
    pcnn.eval()
    vqvae.eval()

    eval_bs = int(cfg["resources"]["evaluation_batch_size"])

    @torch.no_grad()
    def predict_vq(imgs: np.ndarray, masks: np.ndarray, n_prop: int = 1) -> np.ndarray:
        outs = []
        for i in range(0, len(imgs), eval_bs):
            x = to_tensor(imgs[i : i + eval_bs], device).repeat_interleave(n_prop, 0)
            m = torch.from_numpy(masks[i : i + eval_bs])[:, None].float().to(device).repeat_interleave(n_prop, 0)
            idx = vqvae.encoder_codes(x * (1.0 - m))
            lm = F.max_pool2d(F.max_pool2d(m, 4), 3, 1, 1)[:, 0].bool()
            for r_i in range(idx.shape[1]):
                for c_i in range(idx.shape[2]):
                    to_fill = lm[:, r_i, c_i]
                    if not to_fill.any():
                        continue
                    logits = pcnn(idx)[:, :, r_i, c_i]
                    drawn = sample_logits(logits, temperature=temperature, top_k=top_k)
                    idx[to_fill, r_i, c_i] = drawn[to_fill]
            rec = vqvae.decoder_codes(idx)
            comp = rec * m + x * (1.0 - m)
            out = to_uint8(comp)
            outs.append(out.reshape(-1, n_prop, *out.shape[1:]))
        return np.concatenate(outs)

    eval_rows = []
    for t in cfg["masks"]["types"]:
        for r in [10, 20, 40]:
            masks = np.load(masks_dir / f"{t}_{r}.npy")
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            res = predict_vq(images_test, masks, n_prop=1)[:, 0]
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.time() - t0) / len(images_test) * 1000.0
            lp = compute_lpips_batch(perceptual, images_test, res, device)
            eval_rows.append({
                "methode": "vqvae_pixelcnn",
                "masque": t,
                "taille_%": r,
                "PSNR": float(np.mean([sk_psnr(a, b, data_range=255) for a, b in zip(images_test, res)])),
                "PSNR_zone": float(np.mean([psnr_zone(a, b, mm) for a, b, mm in zip(images_test, res, masks)])),
                "SSIM": float(np.mean([sk_ssim(a, b, channel_axis=2, data_range=255) for a, b in zip(images_test, res)])),
                "LPIPS": float(np.mean(lp)),
                "diversite_LPIPS": 0.0,
                "ms_par_image": ms,
            })
            print(
                f"  VQ-VAE+PixelCNN eval {t} {r}% : PSNR_zone={eval_rows[-1]['PSNR_zone']:.3f} "
                f"LPIPS={eval_rows[-1]['LPIPS']:.3f} ({ms:.0f} ms/img)",
                flush=True,
            )

    df_vq = pd.DataFrame(eval_rows)

    # Diversity at 40% mask (50 test images, 4 proposals)
    div_rows = []
    for t in cfg["masks"]["types"]:
        m40 = np.load(masks_dir / f"{t}_40.npy")[:50]
        props = predict_vq(images_test[:50], m40, n_prop=4)
        pair_scores = []
        with torch.no_grad():
            for a in range(4):
                for b in range(a + 1, 4):
                    pair_scores.extend(compute_lpips_batch(perceptual, props[:, a], props[:, b], device))
        div_val = float(np.mean(pair_scores))
        div_rows.append({"masque": t, "taille_%": 40, "diversite_LPIPS": div_val})
        df_vq.loc[(df_vq["masque"] == t) & (df_vq["taille_%"] == 40), "diversite_LPIPS"] = div_val
        print(f"  Diversité LPIPS {t} 40% : {div_val:.4f}", flush=True)

    df_vq.to_csv(results_dir / "vqvae_pixelcnn.csv", index=False)
    pd.DataFrame(div_rows).to_csv(results_dir / "vqvae_diversite.csv", index=False)

    # Visual 4 proposals
    fig, axes = plt.subplots(6, 6, figsize=(13, 13))
    row_idx = 0
    for img_i in [0, 10]:
        img = images_test[img_i]
        for t in cfg["masks"]["types"]:
            m = np.load(masks_dir / f"{t}_40.npy")[img_i]
            abimee = img.copy()
            abimee[m > 0.5] = 0
            props = predict_vq(img[None], m[None], n_prop=4)[0]
            axes[row_idx, 0].imshow(img)
            axes[row_idx, 0].axis("off")
            axes[row_idx, 1].imshow(abimee)
            axes[row_idx, 1].axis("off")
            axes[row_idx, 1].set_title(f"{t} 40%" if row_idx < 3 else "")
            for k in range(4):
                axes[row_idx, k + 2].imshow(props[k])
                axes[row_idx, k + 2].axis("off")
                if row_idx == 0:
                    axes[row_idx, k + 2].set_title(f"Prop. {k + 1}")
            if row_idx == 0:
                axes[row_idx, 0].set_title("Original")
            row_idx += 1
    plt.tight_layout()
    plt.savefig(results_dir / "vqvae_4_propositions.png", dpi=130)
    plt.close(fig)

    return {
        "vqvae_epochs": v_epochs,
        "vqvae_channels": v_ch,
        "vqvae_peak_vram_gib": round(vq_peak_vram, 3),
        "vqvae_train_seconds": round(vq_train_seconds, 1),
        "vqvae_recon_psnr_db": round(rec_psnr, 2),
        "vqvae_recon_ssim": round(rec_ssim, 3),
        "pixelcnn_max_epochs": p_epochs,
        "pixelcnn_epochs_run": len(pc_rows),
        "pixelcnn_best_epoch": best_pc_epoch,
        "pixelcnn_best_val_loss": round(best_val, 4),
        "pixelcnn_peak_vram_gib": round(pc_peak_vram, 3),
        "pixelcnn_train_seconds": round(pc_train_seconds, 1),
        "temperature": temperature,
        "top_k": top_k,
        "diversity_lpips_mean_40": round(float(np.mean([r["diversite_LPIPS"] for r in div_rows])), 4),
    }


def generate_unified_comparisons(
    cfg: dict, device: torch.device, images_test: np.ndarray, results_dir: Path, masks_dir: Path
) -> None:
    print("\n================ GÉNÉRATION DES COMPARAISONS GLOBALES ================", flush=True)
    df_base = pd.read_csv(results_dir / "baseline.csv")
    df_gan = pd.read_csv(results_dir / "gan.csv")
    df_vq = pd.read_csv(results_dir / "vqvae_pixelcnn.csv")

    # Keep representative classical baselines (moyenne, telea_r7, ns_r7) alongside learned models for clear plots
    df_all = pd.concat([df_base, df_gan, df_vq], ignore_index=True)
    summary = (
        df_all.groupby("methode")[["PSNR", "PSNR_zone", "SSIM", "LPIPS", "diversite_LPIPS", "ms_par_image"]]
        .mean()
        .reset_index()
        .sort_values("PSNR_zone", ascending=False)
    )
    summary.to_csv(results_dir / "comparaison_globale.csv", index=False)
    print(summary.round(3).to_string(index=False), flush=True)

    # 1. Baseline vs GAN
    sub_bg = pd.concat([
        df_base[df_base["methode"].isin(["moyenne", "telea_r5", "telea_r7", "ns_r5", "ns_r7"])],
        df_gan,
    ], ignore_index=True)
    moy_bg = sub_bg.groupby(["methode", "taille_%"])[["PSNR_zone", "SSIM"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for nom in moy_bg["methode"].unique():
        d = moy_bg[moy_bg["methode"] == nom]
        axes[0].plot(d["taille_%"], d["PSNR_zone"], marker="o", label=nom)
        axes[1].plot(d["taille_%"], d["SSIM"], marker="o", label=nom)
    axes[0].set(title="PSNR zone manquante — Baselines vs GAN", xlabel="Zone manquante (%)", ylabel="dB")
    axes[1].set(title="SSIM global — Baselines vs GAN", xlabel="Zone manquante (%)")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "comparaison_baseline_gan.png", dpi=150)
    plt.close(fig)

    # 2. All main methods vs mask size (PSNR_zone, SSIM, LPIPS)
    keep = ["moyenne", "telea_r7", "ns_r7", "gan", "vqvae_pixelcnn"]
    labels = {
        "moyenne": "Moyenne",
        "telea_r7": "Téléa (r=7)",
        "ns_r7": "Navier–Stokes (r=7)",
        "gan": "GAN (U-Net/PatchGAN)",
        "vqvae_pixelcnn": "VQ-VAE + PixelCNN",
    }
    sub_all = df_all[df_all["methode"].isin(keep)]
    moy_all = sub_all.groupby(["methode", "taille_%"])[["PSNR_zone", "SSIM", "LPIPS"]].mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for nom in keep:
        d = moy_all[moy_all["methode"] == nom]
        if d.empty:
            continue
        lbl = labels[nom]
        axes[0].plot(d["taille_%"], d["PSNR_zone"], marker="o", label=lbl)
        axes[1].plot(d["taille_%"], d["SSIM"], marker="o", label=lbl)
        axes[2].plot(d["taille_%"], d["LPIPS"], marker="o", label=lbl)
    axes[0].set(title="PSNR zone manquante (↑)", xlabel="Zone manquante (%)", ylabel="dB")
    axes[1].set(title="SSIM global (↑)", xlabel="Zone manquante (%)")
    axes[2].set(title="LPIPS perceptuel (↓)", xlabel="Zone manquante (%)")
    for ax in axes:
        ax.set_xticks([10, 20, 40])
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "comparaison_toutes_methodes.png", dpi=150)
    plt.close(fig)

    # 3. Effect of mask shape at 20% and average across sizes
    piv = sub_all.pivot_table(index="masque", columns="methode", values="PSNR_zone", aggfunc="mean")
    piv = piv[[c for c in keep if c in piv.columns]].rename(columns=labels)
    ax = piv.plot(kind="bar", figsize=(9.5, 4.2))
    ax.set(title="Effet de la forme du masque (PSNR zone moyen, dB ↑)", xlabel="Forme du masque", ylabel="PSNR zone (dB)")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3)
    plt.tight_layout()
    plt.savefig(results_dir / "comparaison_formes.png", dpi=150)
    plt.close(ax.figure)

    # 4. Unified visual comparison across all methods
    from src.learned_models import inpaint_gan as infer_gan, inpaint_vq as infer_vq, clear_model_cache
    clear_model_cache()
    samples = [(0, "carre", 20), (10, "irregulier", 40), (25, "central", 20)]
    fig, axes = plt.subplots(len(samples), 7, figsize=(16, 7.2))
    col_titles = ["Original", "Masqué", "Moyenne", "Téléa (r=7)", "NS (r=7)", "GAN", "VQ-VAE+PixelCNN"]
    for row_i, (img_i, mtype, ratio) in enumerate(samples):
        img = images_test[img_i]
        m = np.load(masks_dir / f"{mtype}_{ratio}.npy")[img_i] > 0.5
        abimee = img.copy()
        abimee[m] = 0
        cands = inpaint_candidates(img, m)
        gan_im = infer_gan(img, m)
        vq_im = infer_vq(img, m, n_proposals=1, seed=42)
        imgs_row = [
            img,
            abimee,
            cands["Couleur moyenne"],
            cands["Téléa (rayon 7)"],
            cands["Navier–Stokes (rayon 5)"],
            gan_im,
            vq_im,
        ]
        # Replace column 5 label accurately
        for col_i, arr in enumerate(imgs_row):
            ax = axes[row_i, col_i]
            ax.imshow(arr)
            ax.axis("off")
            if row_i == 0:
                title = "NS (r=5)" if col_i == 4 else col_titles[col_i]
                ax.set_title(title, fontsize=10)
            if col_i == 0:
                ax.set_title(f"{mtype} {ratio}%" if row_i > 0 else "Original", fontsize=10)
    plt.tight_layout()
    plt.savefig(results_dir / "comparaison_visuelle_finale.png", dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-gan", action="store_true")
    parser.add_argument("--skip-vq", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(int(cfg["dataset"]["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    processed = PROJECT_ROOT / cfg["dataset"]["processed_dir"]
    results_dir = PROJECT_ROOT / "results"
    masks_dir = PROJECT_ROOT / cfg["masks"]["test_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    images_test = load_split_images(processed / "test")
    n_train = len(list((processed / "train").glob("*.png")))
    n_val = len(list((processed / "val").glob("*.png")))
    n_test = len(images_test)
    print(f"Split actif : train={n_train}, val={n_val}, test={n_test} (total={n_train + n_val + n_test})", flush=True)

    perceptual = lpips.LPIPS(net="alex").to(device).eval()
    for p in perceptual.parameters():
        p.requires_grad_(False)

    metadata: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "total_vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2) if device.type == "cuda" else 0.0,
        "max_vram_limit_gib": cfg["resources"]["max_vram_gib"],
        "split": {"train": n_train, "val": n_val, "test": n_test, "total": n_train + n_val + n_test},
    }

    if not args.skip_gan:
        metadata["gan"] = train_and_eval_gan(cfg, device, perceptual, images_test, results_dir, masks_dir)
    if not args.skip_vq:
        metadata["vqvae_pixelcnn"] = train_and_eval_vqvae_pixelcnn(cfg, device, perceptual, images_test, results_dir, masks_dir)

    generate_unified_comparisons(cfg, device, images_test, results_dir, masks_dir)
    with (results_dir / "run_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print("\nPipeline complet terminé ! Métadonnées sauvegardées dans results/run_metadata.json", flush=True)


if __name__ == "__main__":
    main()
