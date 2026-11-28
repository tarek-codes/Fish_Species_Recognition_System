"""Backbone wrappers, pooling layers, FishLensHead, and FishLensFusion architectures."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class GeMPool2d(nn.Module):
    """Generalized Mean Pooling over spatial feature maps (B, C, H, W) -> (B, C)."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(min=1.0, max=6.0)
        return x.clamp(min=self.eps).pow(p).mean(dim=(-2, -1)).pow(1.0 / p)


class AttentionPool(nn.Module):
    """Learned gated attention pooling over token sequences (B, N, C) -> (B, C)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.attn(tokens), dim=1)  # (B, N, 1)
        return (tokens * weights).sum(dim=1)


class FishLensHead(nn.Module):
    """Custom classification head: Linear -> BatchNorm1d -> GELU -> Dropout -> Linear."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int = 28,
        hidden_dim: int = 512,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _infer_feat_dim(backbone: nn.Module, image_size: int = 224) -> int:
    """Infer pooled embedding dimension via a dummy forward pass."""
    was_training = backbone.training
    backbone.eval()
    with torch.no_grad():
        out = backbone(torch.zeros(1, 3, image_size, image_size))
    if was_training:
        backbone.train()
    return int(out.shape[-1])


def _extract_tokens_and_pooled(
    backbone: nn.Module,
    x: torch.Tensor,
    pool: nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract both token sequence (B, N, C) and pooled vector (B, C) from any timm backbone."""
    feats = backbone.forward_features(x)
    if feats.ndim == 4:
        # Handle Swin (B, H, W, C) vs CNN (B, C, H, W)
        if hasattr(backbone, "layers") and not hasattr(backbone, "conv_stem"):
            # Swin outputs BHWC
            b, h, w, c = feats.shape
            tokens = feats.reshape(b, h * w, c)
            if isinstance(pool, AttentionPool):
                pooled = pool(tokens)
            elif isinstance(pool, GeMPool2d):
                pooled = pool(feats.permute(0, 3, 1, 2).contiguous())
            else:
                pooled = tokens.mean(dim=1)
            return tokens, pooled
        # Standard CNN (B, C, H, W)
        b, c, h, w = feats.shape
        tokens = feats.flatten(2).transpose(1, 2)  # (B, HW, C)
        if isinstance(pool, GeMPool2d):
            pooled = pool(feats)
        elif isinstance(pool, AttentionPool):
            pooled = pool(tokens)
        else:
            pooled = backbone.forward_head(feats, pre_logits=True)
        return tokens, pooled

    # Transformer (B, N, C) e.g. ViT-B/16
    tokens = feats
    if isinstance(pool, AttentionPool):
        pooled = pool(tokens)
    else:
        pooled = backbone.forward_head(feats, pre_logits=True)
    return tokens, pooled


def configure_backbone_grad(
    backbone: nn.Module,
    unfreeze_mode: str = "partial",
    unfrozen_blocks: int = 2,
) -> int:
    """Freeze/unfreeze backbone layers according to Stage B depth setting. Returns trainable count."""
    if unfreeze_mode == "full":
        for p in backbone.parameters():
            p.requires_grad = True
        return sum(p.numel() for p in backbone.parameters() if p.requires_grad)

    # Start frozen
    for p in backbone.parameters():
        p.requires_grad = False

    if unfreeze_mode == "frozen":
        return 0

    if unfreeze_mode != "partial":
        raise ValueError(f"Unknown unfreeze_mode: {unfreeze_mode}")

    # Unfreeze last stage / blocks depending on backbone family
    targets: list[nn.Module] = []
    if hasattr(backbone, "layer4"):  # ResNet
        targets.append(backbone.layer4)
        if unfrozen_blocks >= 2 and hasattr(backbone, "layer3"):
            targets.append(backbone.layer3)
    elif hasattr(backbone, "stages"):  # ConvNeXt
        stages = list(backbone.stages)
        targets.extend(stages[-min(unfrozen_blocks, len(stages)) :])
        if hasattr(backbone, "norm_pre"):
            targets.append(backbone.norm_pre)
    elif hasattr(backbone, "blocks"):  # EfficientNet / MobileNetV3 / ViT
        blocks = list(backbone.blocks)
        targets.extend(blocks[-min(unfrozen_blocks, len(blocks)) :])
        for attr in ("conv_head", "bn2", "norm"):
            if hasattr(backbone, attr):
                targets.append(getattr(backbone, attr))
    elif hasattr(backbone, "layers"):  # Swin
        layers = list(backbone.layers)
        targets.extend(layers[-min(unfrozen_blocks, len(layers)) :])
        if hasattr(backbone, "norm"):
            targets.append(backbone.norm)

    for mod in targets:
        for p in mod.parameters():
            p.requires_grad = True

    return sum(p.numel() for p in backbone.parameters() if p.requires_grad)


class FishLensSingleModel(nn.Module):
    """Single-backbone FishLens classifier with configurable pooling and head."""

    def __init__(
        self,
        backbone_name: str,
        num_classes: int = 28,
        pretrained: bool = True,
        unfreeze_mode: str = "partial",
        unfrozen_blocks: int = 2,
        pooling_type: str = "avg",
        head_type: str = "custom",
        dropout: float = 0.3,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        configure_backbone_grad(self.backbone, unfreeze_mode=unfreeze_mode, unfrozen_blocks=unfrozen_blocks)

        with torch.no_grad():
            dummy = torch.zeros(1, 3, image_size, image_size)
            feats = self.backbone.forward_features(dummy)
            if feats.ndim == 4 and hasattr(self.backbone, "layers") and not hasattr(self.backbone, "conv_stem"):
                feat_dim = int(feats.shape[-1])
            elif feats.ndim == 4:
                feat_dim = int(feats.shape[1]) if pooling_type != "avg" else _infer_feat_dim(self.backbone, image_size)
            else:
                feat_dim = int(feats.shape[-1])

        if pooling_type == "gem":
            self.pool: nn.Module | None = GeMPool2d()
        elif pooling_type == "attn":
            self.pool = AttentionPool(feat_dim)
        elif pooling_type == "avg":
            self.pool = None
        else:
            raise ValueError(f"Unknown pooling_type: {pooling_type}")

        if head_type == "linear":
            self.head: nn.Module = nn.Linear(feat_dim, num_classes)
        elif head_type == "custom":
            self.head = FishLensHead(feat_dim, num_classes=num_classes, hidden_dim=512, dropout=dropout)
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        _, pooled = _extract_tokens_and_pooled(self.backbone, x, pool=self.pool)
        return pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.extract_embedding(x)
        return self.head(emb)


class FishLensFusion(nn.Module):
    """Dual-backbone CNN + ViT fusion model for FishLens."""

    def __init__(
        self,
        cnn_name: str,
        vit_name: str,
        num_classes: int = 28,
        fusion_type: str = "gated",
        pretrained: bool = True,
        unfreeze_mode: str = "partial",
        unfrozen_blocks: int = 2,
        proj_dim: int = 512,
        dropout: float = 0.3,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        self.fusion_type = fusion_type
        self.cnn = timm.create_model(cnn_name, pretrained=pretrained, num_classes=0)
        self.vit = timm.create_model(vit_name, pretrained=pretrained, num_classes=0)
        configure_backbone_grad(self.cnn, unfreeze_mode=unfreeze_mode, unfrozen_blocks=unfrozen_blocks)
        configure_backbone_grad(self.vit, unfreeze_mode=unfreeze_mode, unfrozen_blocks=unfrozen_blocks)

        with torch.no_grad():
            dummy = torch.zeros(1, 3, image_size, image_size)
            cnn_tok, cnn_p = _extract_tokens_and_pooled(self.cnn, dummy, pool=None)
            vit_tok, vit_p = _extract_tokens_and_pooled(self.vit, dummy, pool=None)
            cnn_dim = int(cnn_p.shape[-1])
            vit_dim = int(vit_p.shape[-1])
            cnn_tok_dim = int(cnn_tok.shape[-1])
            vit_tok_dim = int(vit_tok.shape[-1])

        self.cnn_pool = GeMPool2d()
        self.vit_pool = AttentionPool(vit_tok_dim)

        if fusion_type == "concat":
            fused_dim = cnn_tok_dim + vit_tok_dim
        elif fusion_type == "gated":
            self.cnn_proj = nn.Sequential(nn.Linear(cnn_tok_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
            self.vit_proj = nn.Sequential(nn.Linear(vit_tok_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
            self.gate = nn.Sequential(nn.Linear(proj_dim * 2, proj_dim), nn.Sigmoid())
            fused_dim = proj_dim * 2
        elif fusion_type == "cross_attn":
            self.cnn_proj = nn.Sequential(nn.Linear(cnn_tok_dim, proj_dim), nn.LayerNorm(proj_dim))
            self.vit_proj = nn.Sequential(nn.Linear(vit_tok_dim, proj_dim), nn.LayerNorm(proj_dim))
            self.cnn_to_vit = nn.MultiheadAttention(proj_dim, num_heads=8, dropout=dropout, batch_first=True)
            self.vit_to_cnn = nn.MultiheadAttention(proj_dim, num_heads=8, dropout=dropout, batch_first=True)
            self.norm_c = nn.LayerNorm(proj_dim)
            self.norm_v = nn.LayerNorm(proj_dim)
            fused_dim = proj_dim * 2
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")

        self.head = FishLensHead(fused_dim, num_classes=num_classes, hidden_dim=512, dropout=dropout)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        cnn_tokens, cnn_pooled = _extract_tokens_and_pooled(self.cnn, x, pool=self.cnn_pool)
        vit_tokens, vit_pooled = _extract_tokens_and_pooled(self.vit, x, pool=self.vit_pool)

        if self.fusion_type == "concat":
            return torch.cat([cnn_pooled, vit_pooled], dim=-1)

        if self.fusion_type == "gated":
            fc = self.cnn_proj(cnn_pooled)
            fv = self.vit_proj(vit_pooled)
            g = self.gate(torch.cat([fc, fv], dim=-1))
            return torch.cat([g * fc, (1.0 - g) * fv], dim=-1)

        # cross_attn
        tc = self.cnn_proj(cnn_tokens)
        tv = self.vit_proj(vit_tokens)
        c_att, _ = self.cnn_to_vit(query=tc, key=tv, value=tv)
        v_att, _ = self.vit_to_cnn(query=tv, key=tc, value=tc)
        fc = self.norm_c(tc + c_att).mean(dim=1)
        fv = self.norm_v(tv + v_att).mean(dim=1)
        return torch.cat([fc, fv], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.extract_embedding(x)
        return self.head(emb)


def build_model_from_config(cfg: dict, pretrained: bool = True) -> nn.Module:
    """Instantiate either a single-backbone model or FishLensFusion from config."""
    tcfg = cfg["training"]
    num_classes = int(cfg["project"]["num_classes"])
    image_size = int(cfg["data"]["image_size"])
    fusion_type = tcfg.get("fusion_type", "none")

    if fusion_type and fusion_type != "none":
        return FishLensFusion(
            cnn_name=tcfg["cnn_backbone"],
            vit_name=tcfg["vit_backbone"],
            num_classes=num_classes,
            fusion_type=fusion_type,
            pretrained=pretrained,
            unfreeze_mode=tcfg["unfreeze_mode"],
            unfrozen_blocks=int(tcfg.get("unfrozen_blocks", 2)),
            dropout=float(tcfg.get("dropout", 0.3)),
            image_size=image_size,
        )

    return FishLensSingleModel(
        backbone_name=tcfg["backbone"],
        num_classes=num_classes,
        pretrained=pretrained,
        unfreeze_mode=tcfg["unfreeze_mode"],
        unfrozen_blocks=int(tcfg.get("unfrozen_blocks", 2)),
        pooling_type=tcfg.get("pooling_type", "avg"),
        head_type=tcfg.get("head_type", "custom"),
        dropout=float(tcfg.get("dropout", 0.3)),
        image_size=image_size,
    )
