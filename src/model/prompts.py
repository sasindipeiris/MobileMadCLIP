"""Learnable text prompts on a MobileCLIP2 (CLIP-style) text tower.

Re-implements the "learnable_all" mode of MadCLIP's Prompt/CoOp.py and Prompt/promptChooser.py (MIT), which
build on CoOp (Zhou et al., MIT), for OpenCLIP text towers.
"""

import torch
from torch import nn

from src.utils import device


class ClipPromptMaker(nn.Module):
    """CoOp PromptMaker (MadCLIP Prompt/CoOp.py) on a CLIP text transformer: <sot> X*n_ctx <template> . <eot> pads,
    one learnable ctx per template (CSC) and per position (end / front / middle), causal mask, EOT pooling;
    output = mean over all prompts, L2-normed."""

    def __init__(
        self,
        clip_model,
        tokenizer,
        templates,
        n_ctx=8,
        positions=("end", "front", "middle"),
    ):
        super().__init__()
        self._m = [clip_model]  # kept out of the module tree -> not trained, not saved
        prompts = [p.strip().replace("_", " ") for p in templates]
        self.plens = [len(tokenizer.encode(p)) for p in prompts]
        tok = tokenizer([" ".join(["X"] * n_ctx) + " " + p + "." for p in prompts]).to(
            device
        )
        with torch.no_grad():
            e = clip_model.token_embedding(tok).float()
        self.n_ctx, self.positions = n_ctx, list(positions)
        self.register_buffer(
            "prefix", e[:, :1].clone(), persistent=False
        )  # start token
        self.register_buffer(
            "suffix", e[:, 1 + n_ctx :].clone(), persistent=False
        )  # template . end pads
        self.ctx = nn.ParameterDict(
            {
                pos: nn.Parameter(
                    torch.randn(len(templates), n_ctx, e.shape[-1], device=device)
                    * 0.02
                )
                for pos in self.positions
            }
        )
        self.register_buffer(
            "eot", tok.argmax(dim=-1), persistent=False
        )  # arrangements keep EOT in place

    def _build(self, pos):  # same arrangements as MadCLIP Prompt/CoOp.py
        ctx = self.ctx[pos]
        if pos == "end":
            return torch.cat([self.prefix, ctx, self.suffix], dim=1)
        h, out = self.n_ctx // 2, []
        for i, L in enumerate(self.plens):
            pre, name, rest, c = (
                self.prefix[i : i + 1],
                self.suffix[i : i + 1, :L],
                self.suffix[i : i + 1, L:],
                ctx[i : i + 1],
            )
            if pos == "middle":
                out.append(torch.cat([pre, c[:, :h], name, c[:, h:], rest], dim=1))
            else:  # front
                out.append(torch.cat([pre, name, c, rest], dim=1))
        return torch.cat(out, dim=0)

    def encode(self, embeds):
        m = self._m[0]
        x = embeds + m.positional_embedding.to(embeds.dtype)
        for blk in m.transformer.resblocks:
            x = blk(x, attn_mask=m.attn_mask)
        x = m.ln_final(x)
        x = x[
            torch.arange(x.shape[0], device=x.device),
            self.eot.repeat(len(self.positions)),
        ]
        return x @ m.text_projection

    def forward(self):
        embeds = torch.cat([self._build(p) for p in self.positions], dim=0)
        f = self.encode(embeds).float().mean(dim=0)
        return f / f.norm()


class PromptChooser(nn.Module):
    """learnable_all mode of MadCLIP Prompt/promptChooser.PromptChooser -> text features [text_dim, 2] = [t_n, t_ab]."""

    def __init__(
        self,
        clip_model,
        tokenizer,
        normal,
        abnormal,
        lr,
        n_ctx=8,
        positions=("end", "front", "middle"),
        betas=(0.5, 0.999),
    ):
        super().__init__()
        self.prompt_maker_normal = ClipPromptMaker(
            clip_model, tokenizer, normal, n_ctx, positions
        )
        self.prompt_maker_abnormal = ClipPromptMaker(
            clip_model, tokenizer, abnormal, n_ctx, positions
        )
        self.text_optimizer = torch.optim.Adam(
            self.parameters(), lr=lr, betas=tuple(betas)
        )

    def forward(self):
        return torch.stack(
            [self.prompt_maker_normal(), self.prompt_maker_abnormal()], dim=1
        )
