import os
import csv
import copy
import time
import argparse
import itertools
import traceback
from contextlib import redirect_stdout

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.dataset.dataset import MedDataset
from src.loss import FocalLoss, BinaryDiceLoss, Loss_detection
from src.model.encoders import build
from src.utils import (
    DEFAULT_CONFIG,
    ROOT,
    augment,
    autocast,
    auc_gpu,
    device,
    extract,
    has_masks,
    load_config,
    run_dir,
    setup_seed,
    test_bank,
)


@torch.no_grad()
def evaluate(args, adapters, chooser, loss_det, feats, y, gt_mask):
    seg_on, tf, n, H = has_masks(args.cfg, args.obj), chooser(), len(y), args.img_size
    bs = args.batch_size * args.cfg["eval"]["batch_mult"]
    seg = torch.empty(n, H, H, device=device) if seg_on else None
    det = torch.empty(n, device=device)
    for i in range(0, n, bs):
        with autocast():
            d, s = adapters(
                [f[i : i + bs].to(device, non_blocking=True) for f in feats], tf
            )
            det[i : i + bs] = sum(loss_det.validation(x) for x in d).float()
            if seg_on:
                seg[i : i + bs] = sum(loss_det.sync_AS(x)[:, 1].float() for x in s)
    det_auc = roc_auc_score(y, det.cpu().numpy())
    if not seg_on:
        return float("nan"), det_auc, det_auc
    seg = (seg - seg.min()) / (1e-4 + seg.max() - seg.min())
    pauc = auc_gpu(seg.view(-1), gt_mask.view(-1))
    auc = roc_auc_score(y, seg.view(n, -1).max(1).values.cpu().numpy())
    return pauc, auc, det_auc


def train(args):
    seg_on = has_masks(args.cfg, args.obj)
    setup_seed(args.seed)
    extractor, adapters, chooser = build(args)

    t0 = time.time()
    test_dataset = MedDataset(
        args.data_path, args.obj, args.img_size, args.shot, args.iterate, args.cfg
    )
    a_img, a_mask = augment(
        test_dataset.fewshot_abnorm_img, test_dataset.fewshot_abnorm_mask
    )
    n_img, n_mask = augment(test_dataset.fewshot_norm_img)
    train_img = torch.cat([a_img, n_img])
    train_mask = (torch.cat([a_mask, n_mask]) > 0.5).to(device)
    train_y = torch.cat([torch.ones(len(a_img)), torch.zeros(len(n_img))]).to(device)
    train_feats = extract(
        extractor, train_img.split(args.batch_size * args.cfg["eval"]["batch_mult"])
    )
    probe = train_img[:1].to(device)
    del train_img
    test_feats, test_y, test_mask = test_bank(
        args, extractor, test_dataset, probe, seg_on
    )

    mb = sum(f.numel() * 2 for f in train_feats + test_feats) / 2**20
    print(
        f"cached {len(train_y)} train + {len(test_y)} test"
        + f" images ({mb:.0f} MB fp16, test bank on {test_feats[0].device}) in {time.time() - t0:.1f} s"
    )

    loss_focal, loss_dice = FocalLoss(), BinaryDiceLoss()
    loss_det = Loss_detection(args.img_size)
    opts = [adapters.optimizer, chooser.text_optimizer]
    gen = torch.Generator().manual_seed(args.seed)

    log_rows, best, t1 = [], -1.0, time.time()
    print(f"save path: {args.save_path}")
    for epoch in range(args.epoch):
        print("epoch ", epoch, ":")
        losses = []
        for idx in (
            torch.randperm(len(train_y), generator=gen)
            .to(device)
            .split(args.batch_size)
        ):
            label = train_y[idx]
            with autocast():
                tf = chooser()
                det_model, seg_model = adapters([f[idx] for f in train_feats], tf)
                loss = sum(loss_det(d, label) for d in det_model)
                if seg_on:
                    mask = train_mask[idx].float()
                    for s in seg_model:
                        s = loss_det.sync_AS(s)
                        loss = loss + loss_focal(s, mask) + loss_dice(s[:, 1:2], mask)
            for o in opts:
                o.zero_grad()
            loss.backward()
            for o in opts:
                o.step()
            losses.append(loss.item())
        print("Loss: ", np.mean(losses))

        pauc, auc, det_auc = evaluate(
            args, adapters, chooser, loss_det, test_feats, test_y, test_mask
        )
        if seg_on:
            print(f"{args.obj} pAUC : {round(pauc, 4)}")
        print(f"{args.obj} AUC : {round(auc, 4)}" + ("" if seg_on else " from det"))
        print(f"{args.obj} det AUC : {round(det_auc, 4)}")
        log_rows.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(losses)),
                "pAUC": pauc if seg_on else "",
                "AUC": auc,
                "det_AUC": det_auc,
            }
        )
        with open(os.path.join(args.save_path, "metrics.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(log_rows[0]))
            w.writeheader()
            w.writerows(log_rows)

        result = auc + pauc if seg_on else auc
        if result > best:
            best = result
            print(
                f"Best result (epoch {epoch}): AUC={auc:.4f}"
                + (f" pAUC={pauc:.4f}" if seg_on else "")
                + "\n"
            )
            if args.save_model:
                torch.save(
                    {
                        "normal_det_adapters": adapters.normal_det_adapters.state_dict(),
                        "abnormal_det_adapters": adapters.abnormal_det_adapters.state_dict(),
                        "prompt_ctx": chooser.state_dict(),
                        "epoch": epoch,
                        "metrics": log_rows[-1],
                        "args": {k: v for k, v in vars(args).items() if k != "cfg"},
                    },
                    os.path.join(args.save_path, f"{args.obj}_{args.tag}.pth"),
                )
    print(f"time: cache {t1 - t0:.1f} s, train+eval {time.time() - t1:.1f} s")


def set_model(args, key):
    a = copy.copy(args)
    enc = args.cfg["encoders"][key]
    a.model_name, a.pretrained, a.tag = enc["name"], enc["pretrained"], enc["tag"]
    a.stages = args.stages or list(enc["taps"])
    return a


def run(args):
    stamp = lambda: time.strftime("%F %T")
    failed = []
    for key, obj in itertools.product(args.model, args.obj):
        base = set_model(args, key)
        base.obj = obj
        for seed, shot, it in itertools.product(args.seed, args.shot, args.iterate):
            a = copy.copy(base)
            a.seed, a.shot, a.iterate = seed, shot, it
            a.save_path = run_dir(a, obj, shot, it, seed) + "/"
            name = f"{a.tag} {obj} {shot}-shot draw {it} seed {seed}"
            os.makedirs(a.save_path, exist_ok=True)
            print(f"{stamp()} start {name} -> {a.save_path}", flush=True)
            try:
                with open(a.save_path + "train.log", "w") as fh, redirect_stdout(fh):
                    train(a)
                print(f"{stamp()} done  {name}", flush=True)
            except Exception:
                failed.append(name)
                traceback.print_exc()
                print(f"{stamp()} FAILED {name}", flush=True)
            torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"{len(failed)} run(s) failed: " + "; ".join(failed))


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="MadCLIP with a MobileCLIP2 image encoder (settings: config.yaml)"
    )
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument(
        "--model",
        nargs="+",
        required=True,
        help="encoders from config encoders (s0 s2 b) or all",
    )
    p.add_argument(
        "--obj", nargs="+", required=True, help="datasets from config datasets, or all"
    )
    p.add_argument(
        "--shot",
        type=int,
        nargs="+",
        required=True,
        help="few-shot counts (k normal + k anomalous images)",
    )
    p.add_argument(
        "--iterate",
        type=int,
        nargs="+",
        default=[0],
        help="few-shot draws (0 = the paper's picks)",
    )
    p.add_argument(
        "--seed",
        type=int,
        nargs="+",
        help="training seeds (default: config train.seed)",
    )
    p.add_argument(
        "--save_model",
        action="store_true",
        default=None,
        help="save the best epoch's .pth",
    )
    p.add_argument(
        "--stages", type=int, nargs="+", help="taps (0-based); default per encoder"
    )
    for k, t in [
        ("img_size", int),
        ("epoch", int),
        ("batch_size", int),
        ("learning_rate", float),
        ("n_ctx", int),
        ("num_workers", int),
    ]:
        p.add_argument(f"--{k}", type=t)
    p.add_argument("--data_path", help="default: config paths.data")
    p.add_argument("--out", help="default: config paths.out")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    rel = lambda path: path if os.path.isabs(path) else os.path.join(ROOT, path)
    tr = cfg["train"]
    for k in (
        "img_size",
        "epoch",
        "batch_size",
        "learning_rate",
        "num_workers",
        "save_model",
    ):
        if getattr(args, k) is None:
            setattr(args, k, tr[k])
    args.n_ctx = args.n_ctx or cfg["prompts"]["n_ctx"]
    args.data_path = args.data_path or rel(cfg["paths"]["data"])
    args.out = args.out or rel(cfg["paths"]["out"])
    args.seed = args.seed or [tr["seed"]]
    args.betas = list(tr["betas"])
    args.cfg = cfg

    encoders = list(cfg["encoders"])
    args.model = encoders if args.model == ["all"] else args.model
    for m in args.model:
        if m not in encoders:
            p.error(f"--model {m}: choose from {encoders} or all")
    args.obj = list(cfg["datasets"]) if args.obj == ["all"] else args.obj
    for o in args.obj:
        if o not in cfg["datasets"]:
            p.error(f"--obj {o}: choose from {list(cfg['datasets'])} or all")
        if not os.path.isdir(os.path.join(args.data_path, f"{o}_AD")):
            p.error(f"--obj {o}: {o}_AD not found in {args.data_path}")
    return args


if __name__ == "__main__":
    run(parse_args())
