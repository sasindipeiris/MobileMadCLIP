"""BMAD data: the few-shot / test dataset and the few-shot draws.

MedDataset is MadCLIP's dataset/medical_few.py (MIT, Copyright (c) 2024 MediaBrain-SJTU), trimmed: it always
reads its few-shot picks from the seed files and takes the dataset settings from config.yaml.

Seed files: src/dataset/fewshot_seed/<obj>/my<k>-shot.txt, one line per draw and class:
    a-<i>: <k anomalous image names from valid/Ungood/img>
    n-<i>: <k normal image names from valid/good/img>
Draw 0 holds the MadCLIP paper's picks. More draws are appended with

    python -m src.dataset.dataset --draws 1 2                      # every dataset and shot count with a seed file
    python -m src.dataset.dataset --draws 3 --obj Brain --shot 4   # one file

Draw i samples k images per class uniformly with random.Random(f"{rng_seed}-{obj}-{k}-{i}"); for datasets with
masks only anomalies that have a mask are eligible. Existing draws (and draw 0) are never changed.
"""

import os
import re
import random
import argparse

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.utils import ROOT, load_config

IMG = (".png", ".jpg", ".jpeg")


def config_path(cfg, key):
    """paths.<key> from config.yaml, relative to the repository root."""
    p = cfg["paths"][key]
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def image_names(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG))


def seed_file(cfg, obj, shot):
    return os.path.join(config_path(cfg, "fewshot_seed"), obj, f"my{shot}-shot.txt")


def read_draw(path, label):
    """Image names on the '<label>:' line (e.g. 'a-1') of a seed file."""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if parts and parts[0] == f"{label}:":
                return parts[1:]
    raise KeyError(
        f"draw '{label}' not in {path}; add it with: python -m src.dataset.dataset --draws <i>"
    )


class MedDataset(Dataset):
    """Test set of <data_path>/<obj>_AD (all of test/good and test/Ungood) plus the few-shot images of one draw.

    Items: (image [3, S, S] in [0, 1], label 0/1, mask [1, S, S]). Masks exist for datasets with
    masks: true in config.yaml; normal images and mask-less datasets get all-zero masks.
    Few-shot tensors: fewshot_norm_img [k, 3, S, S], fewshot_abnorm_img [k, 3, S, S],
    fewshot_abnorm_mask [k, 1, S, S] or None."""

    def __init__(
        self, dataset_path, class_name, resize=224, shot=4, iterate=0, cfg=None
    ):
        cfg = cfg or load_config()
        assert (
            class_name in cfg["datasets"]
        ), f"{class_name}: choose from {list(cfg['datasets'])}"
        self.dataset_path = os.path.join(dataset_path, f"{class_name}_AD")
        self.resize, self.shot, self.iterate, self.class_name = (
            resize,
            shot,
            iterate,
            class_name,
        )
        self.masks = cfg["datasets"][class_name]["masks"]
        self.x, self.y, self.mask = self.load_dataset_folder()

        self.transform_x = transforms.Compose(
            [
                transforms.Resize((resize, resize), Image.BICUBIC),
                transforms.ToTensor(),
            ]
        )
        self.transform_mask = transforms.Compose(
            [transforms.Resize((resize, resize), Image.NEAREST), transforms.ToTensor()]
        )

        picks = seed_file(cfg, class_name, shot)
        self.fewshot_norm_img, _ = self.load_few(
            "good", read_draw(picks, f"n-{iterate}"), masks=False
        )
        self.fewshot_abnorm_img, self.fewshot_abnorm_mask = self.load_few(
            "Ungood", read_draw(picks, f"a-{iterate}"), masks=self.masks
        )

    def __getitem__(self, idx):
        x, y, mask = self.x[idx], self.y[idx], self.mask[idx]
        x = Image.open(x).convert("RGB")
        x_img = self.transform_x(x)

        if not self.masks:
            return x_img, y, torch.zeros([1, self.resize, self.resize])

        if mask is None:
            mask = torch.zeros([1, self.resize, self.resize])
            y = 0
        else:
            mask = Image.open(mask).convert("L")
            mask = self.transform_mask(mask)
            y = 1
        return x_img, y, mask

    def __len__(self):
        return len(self.x)

    def load_dataset_folder(self):
        """Sorted test images: normal first (label 0), then anomalous (label 1) with their mask paths."""
        x, y, mask = [], [], []
        normal_dir = os.path.join(self.dataset_path, "test", "good", "img")
        files = sorted(os.listdir(normal_dir))
        x += [os.path.join(normal_dir, f) for f in files]
        y += [0] * len(files)
        mask += [None] * len(files)

        abnormal_dir = os.path.join(self.dataset_path, "test", "Ungood", "img")
        mask_dir = os.path.join(self.dataset_path, "test", "Ungood", "anomaly_mask")
        files = sorted(os.listdir(abnormal_dir))
        x += [os.path.join(abnormal_dir, f) for f in files]
        y += [1] * len(files)
        mask += (
            [os.path.join(mask_dir, f) for f in files]
            if self.masks
            else [None] * len(files)
        )
        return x, y, mask

    def load_few(self, cls, names, masks):
        """The draw's first `shot` images of valid/<cls>, in seed-file order -> (images, masks or None)."""
        img_dir = os.path.join(self.dataset_path, "valid", cls, "img")
        mask_dir = os.path.join(self.dataset_path, "valid", cls, "anomaly_mask")
        names = [f for f in names if f.endswith(IMG)][: self.shot]
        assert (
            len(names) == self.shot
        ), f"{self.class_name} {cls}: draw {self.iterate} lists {len(names)} images"
        imgs = [
            self.transform_x(
                Image.open(os.path.join(img_dir, f)).convert("RGB")
            ).unsqueeze(0)
            for f in names
        ]
        if not masks:
            return torch.cat(imgs), None
        ms = [
            self.transform_mask(
                Image.open(os.path.join(mask_dir, f)).convert("L")
            ).unsqueeze(0)
            for f in names
        ]
        return torch.cat(imgs), torch.cat(ms)


# --------------------------------------------------------------------------- few-shot draws
def make_draws(cfg, draws, objs, shots=None, rng_seed=0, data_path=None):
    """Append draws (i >= 1) to the seed files; files that already have a draw keep it."""
    assert 0 not in draws, "draw 0 is the paper's picks and is never changed"
    data_path = data_path or config_path(cfg, "data")
    for obj in objs:
        root = os.path.join(data_path, f"{obj}_AD", "valid")
        normal = image_names(os.path.join(root, "good", "img"))
        anomaly = image_names(os.path.join(root, "Ungood", "img"))
        mask_dir = os.path.join(root, "Ungood", "anomaly_mask")
        if os.path.isdir(mask_dir):
            have_mask = set(os.listdir(mask_dir))
            anomaly = [f for f in anomaly if f in have_mask]
        seed_dir = os.path.join(config_path(cfg, "fewshot_seed"), obj)
        obj_shots = shots or sorted(
            int(m.group(1))
            for f in os.listdir(seed_dir)
            if (m := re.fullmatch(r"my(\d+)-shot\.txt", f))
        )
        for k in obj_shots:
            path = seed_file(cfg, obj, k)
            lines = [l.rstrip("\n") for l in open(path) if l.strip()]
            have = {l.split(":")[0] for l in lines}
            added = []
            for i in draws:
                if f"a-{i}" in have and f"n-{i}" in have:
                    continue
                assert k <= len(normal) and k <= len(anomaly), (
                    obj,
                    k,
                    len(normal),
                    len(anomaly),
                )
                rng = random.Random(f"{rng_seed}-{obj}-{k}-{i}")
                lines.append(f"a-{i}: " + " ".join(rng.sample(anomaly, k)))
                lines.append(f"n-{i}: " + " ".join(rng.sample(normal, k)))
                added.append(i)
            if added:
                with open(path, "w") as f:
                    f.write("\n".join(lines) + "\n")
            note = (
                " (normal pool == k: same normals every draw)"
                if k == len(normal)
                else ""
            )
            print(
                f"{obj:15} {k:2}-shot: pool n={len(normal)} a={len(anomaly)}, added draws {added}{note}"
            )


def main(argv=None):
    p = argparse.ArgumentParser(
        description="append few-shot draws to src/dataset/fewshot_seed"
    )
    p.add_argument(
        "--draws", type=int, nargs="+", required=True, help="draw numbers to add (>= 1)"
    )
    p.add_argument("--obj", nargs="+", help="datasets (default: all in config.yaml)")
    p.add_argument(
        "--shot",
        type=int,
        nargs="+",
        help="shot counts (default: every existing seed file)",
    )
    p.add_argument(
        "--seed", type=int, help="sampling seed (default: config draws.rng_seed)"
    )
    p.add_argument("--data_path", help="default: config paths.data")
    p.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    seed = cfg["draws"]["rng_seed"] if args.seed is None else args.seed
    make_draws(
        cfg,
        args.draws,
        args.obj or list(cfg["datasets"]),
        args.shot,
        seed,
        args.data_path,
    )


if __name__ == "__main__":
    main()
