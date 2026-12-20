from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def _resize_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    height, width = size
    resized = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    return resized.astype(bool)


def bloc_down(in_channels: int, out_channels: int, norm: bool = True) -> nn.Sequential:
    layers = [nn.Conv2d(in_channels, out_channels, 4, 2, 1, bias=not norm)]
    if norm:
        layers.append(nn.BatchNorm2d(out_channels))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


def bloc_up(in_channels: int, out_channels: int, dropout: bool = False) -> nn.Sequential:
    layers = [
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if dropout:
        layers.append(nn.Dropout(0.3))
    return nn.Sequential(*layers)


class Generateur(nn.Module):
    def __init__(self, c: int = 64) -> None:
        super().__init__()
        self.d1 = bloc_down(4, c, norm=False)
        self.d2 = bloc_down(c, 2 * c)
        self.d3 = bloc_down(2 * c, 4 * c)
        self.d4 = bloc_down(4 * c, 8 * c)
        self.d5 = bloc_down(8 * c, 8 * c)
        self.u1 = bloc_up(8 * c, 8 * c, True)
        self.u2 = bloc_up(16 * c, 4 * c, True)
        self.u3 = bloc_up(8 * c, 2 * c)
        self.u4 = bloc_up(4 * c, c)
        self.sortie = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(2 * c, 3, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, abimee: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        d1 = self.d1(torch.cat([abimee, mask], 1))
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        d5 = self.d5(d4)
        u1 = self.u1(d5)
        u2 = self.u2(torch.cat([u1, d4], 1))
        u3 = self.u3(torch.cat([u2, d3], 1))
        u4 = self.u4(torch.cat([u3, d2], 1))
        return self.sortie(torch.cat([u4, d1], 1))


class QuantifieurEMA(nn.Module):
    def __init__(self, K: int, D: int) -> None:
        super().__init__()
        embedded = torch.randn(K, D)
        self.K = K
        self.D = D
        self.beta = 0.25
        self.decay = 0.99
        self.eps = 1e-5
        self.register_buffer("embed", embedded)
        self.register_buffer("embed_avg", embedded.clone())
        self.register_buffer("cluster_size", torch.ones(K))
        self.register_buffer("initialise", torch.tensor(False))

    def forward(self, z: torch.Tensor):
        B, _, H, W = z.shape
        flat = z.permute(0, 2, 3, 1).reshape(-1, self.D)
        distance = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.embed.t() + self.embed.pow(2).sum(1)
        indices = distance.argmin(1)
        quantized = self.embed[indices].view(B, H, W, self.D).permute(0, 3, 1, 2)
        quantized = z + (quantized - z).detach()
        return quantized, torch.tensor(0.0, device=z.device), indices.view(B, H, W)

    def codes_vers_vecteurs(self, indices: torch.Tensor) -> torch.Tensor:
        return self.embed[indices].permute(0, 3, 1, 2)


class BlocRes(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, channels // 2, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(channels // 2, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class VQVAE(nn.Module):
    def __init__(self, K: int = 512, D: int = 64, channels: int = 128) -> None:
        super().__init__()
        self.encodeur = nn.Sequential(
            nn.Conv2d(3, channels // 2, 4, 2, 1),
            nn.ReLU(True),
            nn.Conv2d(channels // 2, channels, 4, 2, 1),
            nn.ReLU(True),
            nn.Conv2d(channels, channels, 3, 1, 1),
            BlocRes(channels),
            BlocRes(channels),
            nn.ReLU(True),
            nn.Conv2d(channels, D, 1),
        )
        self.quant = QuantifieurEMA(K, D)
        self.decodeur = nn.Sequential(
            nn.Conv2d(D, channels, 3, 1, 1),
            BlocRes(channels),
            BlocRes(channels),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(channels, channels // 2, 3, 1, 1),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(channels // 2, 3, 3, 1, 1),
            nn.Tanh(),
        )

    def encoder_codes(self, x: torch.Tensor) -> torch.Tensor:
        _, _, indices = self.quant(self.encodeur(x))
        return indices

    def decoder_codes(self, indices: torch.Tensor) -> torch.Tensor:
        return self.decodeur(self.quant.codes_vers_vecteurs(indices))


class MaskedConv2d(nn.Conv2d):
    def __init__(self, mask_type: str, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        _, _, height, width = self.weight.shape
        mask = torch.ones_like(self.weight)
        mask[:, :, height // 2, width // 2 + (mask_type == "B"):] = 0
        mask[:, :, height // 2 + 1:, :] = 0
        self.register_buffer("masque", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight * self.masque, self.bias, self.stride, self.padding)


class PixelCNN(nn.Module):
    def __init__(self, K: int = 512, channels: int = 128, n_layers: int = 12) -> None:
        super().__init__()
        self.embed = nn.Embedding(K, channels)
        self.entree = MaskedConv2d("A", channels, channels, 7, padding=3)
        self.couches = nn.ModuleList([
            nn.Sequential(
                nn.ReLU(),
                MaskedConv2d("B", channels, channels, 5, padding=2),
                nn.ReLU(),
                nn.Conv2d(channels, channels, 1),
            )
            for _ in range(n_layers)
        ])
        self.sortie = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, 256, 1),
            nn.ReLU(),
            nn.Conv2d(256, K, 1),
        )

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        x = self.entree(self.embed(indices).permute(0, 3, 1, 2))
        for layer in self.couches:
            x = x + layer(x)
        return self.sortie(x)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def inpaint_gan(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    checkpoint = RESULTS_DIR / "gan_generateur.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    device = _device()
    model = Generateur().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    original = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
    mask128 = _resize_mask(mask, (128, 128))
    image_tensor = torch.from_numpy(original).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0).to(device)
    mask_tensor = torch.from_numpy(mask128).float().unsqueeze(0).unsqueeze(0).to(device)
    damaged = image_tensor * (1 - mask_tensor)
    result = model(damaged, mask_tensor)
    result = result * mask_tensor + image_tensor * (1 - mask_tensor)
    result = ((result.squeeze(0).permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    result = cv2.resize(result, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_CUBIC)
    result[~mask] = image[~mask]
    return result


@torch.no_grad()
def inpaint_vq(image: np.ndarray, mask: np.ndarray, n_proposals: int = 1, temperature: float = 1.0) -> np.ndarray:
    vq_path = RESULTS_DIR / "vqvae.pt"
    pcnn_path = RESULTS_DIR / "pixelcnn.pt"
    if not vq_path.exists() or not pcnn_path.exists():
        raise FileNotFoundError("Poids VQ-VAE ou PixelCNN absents")

    device = _device()
    vqvae = VQVAE().to(device)
    vqvae.load_state_dict(torch.load(vq_path, map_location=device, weights_only=True))
    vqvae.eval()
    pcnn = PixelCNN().to(device)
    pcnn.load_state_dict(torch.load(pcnn_path, map_location=device, weights_only=True))
    pcnn.eval()

    original = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
    mask128 = _resize_mask(mask, (128, 128))
    image_tensor = torch.from_numpy(original).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0).to(device)
    mask_tensor = torch.from_numpy(mask128).float().unsqueeze(0).unsqueeze(0).to(device)
    damaged = image_tensor * (1 - mask_tensor)

    proposals = []
    for _ in range(n_proposals):
        indices = vqvae.encoder_codes(damaged)
        low_mask = F.max_pool2d(F.max_pool2d(mask_tensor, 4), 3, 1, 1)[:, 0].bool()
        for row in range(indices.shape[1]):
            for column in range(indices.shape[2]):
                to_fill = low_mask[:, row, column]
                if not to_fill.any():
                    continue
                probabilities = F.softmax(pcnn(indices)[:, :, row, column] / temperature, dim=-1)
                drawn = torch.multinomial(probabilities, 1)[:, 0]
                indices[to_fill, row, column] = drawn[to_fill]
        reconstructed = vqvae.decoder_codes(indices)
        completed = reconstructed * mask_tensor + image_tensor * (1 - mask_tensor)
        candidate = ((completed.squeeze(0).permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
        candidate = cv2.resize(candidate, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_CUBIC)
        candidate[~mask] = image[~mask]
        proposals.append(candidate)
    return proposals[0] if n_proposals == 1 else np.stack(proposals)
