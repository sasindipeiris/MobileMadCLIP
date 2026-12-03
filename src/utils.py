"""Shared helpers. The augmentation functions (get_rot_mat ... augment) are from MadCLIP's utils.py
(MIT, Copyright (c) 2024 MediaBrain-SJTU)."""

import os
import random
import warnings

import numpy as np
import torch
import yaml
import kornia as K
from torch.nn import functional as F

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(ROOT, "config.yaml")
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
autocast = torch.cuda.amp.autocast


def load_config(path=DEFAULT_CONFIG):
    with open(path) as fh:
        return yaml.safe_load(fh)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def has_masks(cfg, obj):
    return cfg["datasets"][obj]["masks"]


def prompt_sets(cfg, obj):
    name, p = cfg["datasets"][obj]["real_name"], cfg["prompts"]
    return [s.format(name) for s in p["normal"]], [
        s.format(name) for s in p["abnormal"]
    ]


def run_dir(args, obj, shot, iterate, seed):
    it = f"it{iterate}"
    if seed != args.cfg["train"]["seed"]:
        it += f"_seed{seed}"
    return os.path.join(args.out, obj, f"{shot}shot", args.tag, it)


def auc_gpu(scores, labels):
    s, idx = torch.sort(scores)
    lab = labels[idx]
    del idx
    _, counts = torch.unique_consecutive(s, return_counts=True)
    del s
    ends = torch.cumsum(counts, 0) - 1
    pos_cum = torch.cumsum(lab, 0, dtype=torch.int64)[ends]
    pos_g = torch.diff(pos_cum, prepend=pos_cum.new_zeros(1)).double()
    neg_g = counts.double() - pos_g
    neg_below = torch.cumsum(neg_g, 0) - neg_g
    return (
        (pos_g * (neg_below + 0.5 * neg_g)).sum() / (pos_g.sum() * neg_g.sum())
    ).item()


def get_rot_mat(theta):
    theta = torch.tensor(theta)
    return torch.tensor(
        [
            [torch.cos(theta), -torch.sin(theta), 0],
            [torch.sin(theta), torch.cos(theta), 0],
        ]
    )


def get_translation_mat(a, b):
    return torch.tensor([[1, 0, a], [0, 1, b]])


def rot_img(x, theta):
    dtype = torch.FloatTensor
    rot_mat = get_rot_mat(theta)[None, ...].type(dtype).repeat(x.shape[0], 1, 1)
    grid = F.affine_grid(rot_mat, x.size()).type(dtype)
    x = F.grid_sample(x, grid, padding_mode="reflection")
    return x


def translation_img(x, a, b):
    dtype = torch.FloatTensor
    rot_mat = get_translation_mat(a, b)[None, ...].type(dtype).repeat(x.shape[0], 1, 1)
    grid = F.affine_grid(rot_mat, x.size()).type(dtype)
    x = F.grid_sample(x, grid, padding_mode="reflection")
    return x


def hflip_img(x):
    x = K.geometry.transform.hflip(x)
    return x


def vflip_img(x):
    x = K.geometry.transform.vflip(x)
    return x


def zoom_img(x, scale_factor):
    _, _, h, w = x.shape
    new_h, new_w = int(h / scale_factor), int(w / scale_factor)
    cropped = torch.nn.functional.interpolate(
        x[
            :,
            :,
            (h - new_h) // 2 : (h + new_h) // 2,
            (w - new_w) // 2 : (w + new_w) // 2,
        ],
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )
    return cropped


def color_jittering(x, brightness=0.2, contrast=0.2):
    brightness_factor = 1.0 + torch.rand(1).item() * brightness * 2 - brightness
    x = x * brightness_factor

    contrast_factor = 1.0 + torch.rand(1).item() * contrast * 2 - contrast
    mean = x.mean(dim=[1, 2], keepdim=True)
    x = (x - mean) * contrast_factor + mean

    x = torch.clamp(x, 0, 1)

    return x


def augment(fewshot_img, fewshot_mask=None):

    augment_fewshot_img = fewshot_img

    if fewshot_mask is not None:
        augment_fewshot_mask = fewshot_mask

        for angle in [-np.pi / 8, -np.pi / 16, np.pi / 16, np.pi / 8]:
            rotate_img = rot_img(fewshot_img, angle)
            augment_fewshot_img = torch.cat([augment_fewshot_img, rotate_img], dim=0)

            rotate_mask = rot_img(fewshot_mask, angle)
            augment_fewshot_mask = torch.cat([augment_fewshot_mask, rotate_mask], dim=0)

        for a, b in [(0.1, 0.1), (-0.1, 0.1), (-0.1, -0.1), (0.1, -0.1)]:
            trans_img = translation_img(fewshot_img, a, b)
            augment_fewshot_img = torch.cat([augment_fewshot_img, trans_img], dim=0)

            trans_mask = translation_img(fewshot_mask, a, b)
            augment_fewshot_mask = torch.cat([augment_fewshot_mask, trans_mask], dim=0)

        for scale_factor in [1.1, 1.15, 1.2, 1.3]:
            zoomed_img = zoom_img(fewshot_img, scale_factor)
            augment_fewshot_img = torch.cat([augment_fewshot_img, zoomed_img], dim=0)

            zoomed_mask = zoom_img(fewshot_mask, scale_factor)
            augment_fewshot_mask = torch.cat([augment_fewshot_mask, zoomed_mask], dim=0)

        jittered_img = color_jittering(fewshot_img)
        augment_fewshot_img = torch.cat([augment_fewshot_img, jittered_img], dim=0)
        augment_fewshot_mask = torch.cat([augment_fewshot_mask, fewshot_mask], dim=0)

        flipped_img = hflip_img(fewshot_img)
        augment_fewshot_img = torch.cat([augment_fewshot_img, flipped_img], dim=0)
        flipped_mask = hflip_img(fewshot_mask)
        augment_fewshot_mask = torch.cat([augment_fewshot_mask, flipped_mask], dim=0)

        flipped_img = vflip_img(fewshot_img)
        augment_fewshot_img = torch.cat([augment_fewshot_img, flipped_img], dim=0)

        flipped_mask = vflip_img(fewshot_mask)
        augment_fewshot_mask = torch.cat([augment_fewshot_mask, flipped_mask], dim=0)

    else:
        for angle in [-np.pi / 8, -np.pi / 16, np.pi / 16, np.pi / 8]:
            rotate_img = rot_img(fewshot_img, angle)
            augment_fewshot_img = torch.cat([augment_fewshot_img, rotate_img], dim=0)

        for a, b in [(0.1, 0.1), (-0.1, 0.1), (-0.1, -0.1), (0.1, -0.1)]:
            trans_img = translation_img(fewshot_img, a, b)
            augment_fewshot_img = torch.cat([augment_fewshot_img, trans_img], dim=0)

        for scale_factor in [1.1, 1.15, 1.2, 1.3]:
            zoomed_img = zoom_img(fewshot_img, scale_factor)
            augment_fewshot_img = torch.cat([augment_fewshot_img, zoomed_img], dim=0)

        jittered_img = color_jittering(fewshot_img)
        augment_fewshot_img = torch.cat([augment_fewshot_img, jittered_img], dim=0)

        flipped_img = hflip_img(fewshot_img)
        augment_fewshot_img = torch.cat([augment_fewshot_img, flipped_img], dim=0)

        flipped_img = vflip_img(fewshot_img)
        augment_fewshot_img = torch.cat([augment_fewshot_img, flipped_img], dim=0)

        B, _, H, W = augment_fewshot_img.shape
        augment_fewshot_mask = torch.zeros([B, 1, H, W])

    return augment_fewshot_img, augment_fewshot_mask


_TEST_CACHE = {}


@torch.no_grad()
def extract(extractor, batches, store=device, n=None):
    if n is None:
        banks = []
        for x in batches:
            with autocast():
                banks.append(
                    [
                        f.half().to(store)
                        for f in extractor(x.to(device, non_blocking=True))
                    ]
                )
        return [torch.cat(b) for b in zip(*banks)]
    out, i = None, 0
    for x in batches:
        with autocast():
            fs = extractor(x.to(device, non_blocking=True))
        if out is None:
            out = [
                torch.empty((n, *f.shape[1:]), dtype=torch.half, device=store)
                for f in fs
            ]
        for o, f in zip(out, fs):
            o[i : i + len(f)].copy_(f.half())
        i += len(fs[0])
    assert i == n, (i, n)
    return out


def test_bank(args, extractor, test_dataset, probe, seg_on):
    bs = args.batch_size * args.cfg["eval"]["batch_mult"]
    loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_y, test_mask = [], []

    def test_batches():
        for image, y, mask in loader:
            test_y.append(y)
            if seg_on:
                test_mask.append((mask[:, 0] > 0.5).to(device))
            yield image

    key = (
        args.model_name,
        args.data_path,
        args.obj,
        args.img_size,
        tuple(args.stages),
        tuple(test_dataset.x),
    )
    if key in _TEST_CACHE:
        torch.empty((), dtype=torch.int64).random_()
        return _TEST_CACHE[key]
    _TEST_CACHE.clear()
    with torch.no_grad(), autocast():
        per_img = sum(f[0].numel() * 2 for f in extractor(probe))
    need, free = per_img * len(test_dataset), torch.cuda.mem_get_info()[0]
    store = device if need < args.cfg["eval"]["gpu_bank_fraction"] * free else "cpu"
    test_feats = extract(extractor, test_batches(), store=store, n=len(test_dataset))
    out = (
        test_feats,
        torch.cat(test_y).numpy(),
        torch.cat(test_mask) if seg_on else None,
    )
    _TEST_CACHE[key] = out
    return out
