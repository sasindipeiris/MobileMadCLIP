"""MobileCLIP2 image encoders (config `encoders`): frozen trunk taps + MadCLIP's dual-branch adapters.

Encoder-specific parts vs the paper's ViT-L/14-336:
  * FastViT (S0 / S2): taps = the 4 stage outputs (strides 4/8/16/32 -> 56/28/14/7 grid at 224 px);
    ViT-B/16 (B): blocks 3/6/9/12 (the paper's 6/12/18/24 on the 24-block ViT-L). One MFCFC (C_tap -> text dim)
    normal/abnormal pair per tap; loss.sync_AS upsamples any square grid.
  * Input normalisation = the model's own; learnable prompts use the model's own text tower (prompts.py).
The adapter head reproduces MadCLIP's CLIP_Inplanted using its MFCFC adapter (model/adapter.py).
"""

import torch
from torch import nn
from torch.nn import functional as F

from src.model.adapter import MFCFC
from src.model.prompts import PromptChooser
from src.utils import device, has_masks, prompt_sets


class TapExtractor(nn.Module):
    """Frozen timm trunk -> list of tap features [B, h*w, C] (one per tapped stage / block)."""

    def __init__(self, visual, stages, mean, std):
        super().__init__()
        self.trunk = visual.trunk
        assert hasattr(
            self.trunk, "forward_intermediates"
        ), f"{type(self.trunk).__name__}: no forward_intermediates"
        # map 0..3 to the 4 stages even if the trunk also returns its stem output
        size = getattr(
            visual, "image_size", 224
        )  # ViT trunks only accept their own input size
        size = size if isinstance(size, (tuple, list)) else (size, size)
        with torch.no_grad():
            n_out = len(
                self.trunk.forward_intermediates(
                    torch.zeros(
                        1, 3, *size, device=next(self.trunk.parameters()).device
                    ),
                    intermediates_only=True,
                )
            )
        self.indices = [s + n_out - len(self.trunk.feature_info) for s in stages]
        self.register_buffer(
            "mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(std).view(1, 3, 1, 1), persistent=False
        )

    @torch.no_grad()
    def forward(self, x):
        x = (x - self.mean) / self.std
        outs = self.trunk.forward_intermediates(
            x, indices=self.indices, intermediates_only=True
        )
        return [o.flatten(2).transpose(1, 2) for o in outs]


class StageAdapters(nn.Module):
    """MadCLIP dual-branch head (CLIP_Inplanted) on pre-extracted taps: per tap a normal and an abnormal
    MFCFC, L2-normed, dual contrast S_n = f_n.(t_n - t_ab), S_ab = f_ab.(t_ab - t_n) -> [B, L, 2].
    """

    def __init__(self, widths, text_dim, lr, betas=(0.5, 0.999)):
        super().__init__()
        self.normal_det_adapters = nn.ModuleList(
            [MFCFC(c, bottleneck=text_dim) for c in widths]
        )
        self.abnormal_det_adapters = nn.ModuleList(
            [MFCFC(c, bottleneck=text_dim) for c in widths]
        )
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr, betas=tuple(betas))

    def forward(self, feats, text_features):
        d = text_features[:, 0] - text_features[:, 1]  # t_n - t_ab
        det, seg = [], []
        for x, na, aa in zip(
            feats, self.normal_det_adapters, self.abnormal_det_adapters
        ):
            xl = x.transpose(0, 1)  # [L, B, C] as in MFCFC's origin
            (n_det, n_seg), (a_det, a_seg) = na(xl), aa(xl)
            n_det, n_seg, a_det, a_seg = [
                F.normalize(f.transpose(0, 1), dim=-1)
                for f in (n_det, n_seg, a_det, a_seg)
            ]
            det.append(torch.stack([n_det @ d, -(a_det @ d)], dim=-1))
            seg.append(torch.stack([n_seg @ d, -(a_seg @ d)], dim=-1))
        return det, seg


def build(args):
    """Frozen open_clip model -> (tap extractor, adapter head, learnable prompts)."""
    import open_clip

    cfg = args.cfg
    clip_model, _ = open_clip.create_model_from_pretrained(
        args.model_name, pretrained=args.pretrained, precision="fp32", device=device
    )
    tokenizer = open_clip.get_tokenizer(args.model_name)
    clip_model.eval().requires_grad_(False)
    text_tower = clip_model.text
    with torch.no_grad():
        text_dim = clip_model.encode_text(
            tokenizer([cfg["datasets"][args.obj]["real_name"]]).to(device)
        ).shape[-1]
    v = clip_model.visual
    extractor = TapExtractor(
        v,
        args.stages,
        v.image_mean,
        v.image_std,
    ).to(device)
    shapes = [
        tuple(f.shape[1:])
        for f in extractor(
            torch.zeros(1, 3, args.img_size, args.img_size, device=device)
        )
    ]
    adapters = StageAdapters(
        [c for _, c in shapes], text_dim, args.learning_rate, args.betas
    ).to(device)
    normal, abnormal = prompt_sets(cfg, args.obj)
    chooser = PromptChooser(
        text_tower,
        tokenizer,
        normal,
        abnormal,
        args.learning_rate,
        args.n_ctx,
        cfg["prompts"]["positions"],
        args.betas,
    )
    n_vis = sum(p.numel() for p in v.parameters()) / 1e6
    print(
        f"{args.model_name} ({args.pretrained}): {type(v.trunk).__name__} vision {n_vis:.1f} M params, "
        f"text dim {text_dim}, stages {args.stages} -> taps (L, C) {shapes}, img {args.img_size}, obj {args.obj} "
        f'({"seg + det" if has_masks(cfg, args.obj) else "det only"}), '
        f"adapters {sum(p.numel() for p in adapters.parameters()) / 1e6:.2f} M"
    )
    return extractor, adapters, chooser
