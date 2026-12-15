import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score


def _adapt_first_conv(conv, in_channels):
    if conv.in_channels == in_channels:
        return conv
    new_conv = nn.Conv3d(
        in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        mean_w = conv.weight.mean(dim=1, keepdim=True)
        new_conv.weight[:, : min(3, in_channels)] = conv.weight[:, : min(3, in_channels)]
        if in_channels > 3:
            new_conv.weight[:, 3:] = mean_w.repeat(1, in_channels - 3, 1, 1, 1)
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv


class _X3DClassifier(nn.Module):
    def __init__(self, in_channels, num_classes=2):
        super().__init__()
        self.x3d = torch.hub.load("facebookresearch/pytorchvideo", "x3d_m", pretrained=True)
        self.x3d.blocks[0].conv.conv_t = _adapt_first_conv(self.x3d.blocks[0].conv.conv_t, in_channels)
        self.x3d.blocks[5].pool = nn.AdaptiveAvgPool3d(1)
        self.x3d.blocks[5].proj = nn.Linear(192, num_classes)

    def forward(self, x):
        return torch.flatten(self.x3d(x), 1)


class _ViTUNETRClassifier(nn.Module):
    def __init__(self, in_channels, img_size=(64, 64, 64), num_classes=2):
        super().__init__()
        from monai.networks.nets import UNETR

        self.unetr = UNETR(
            in_channels=in_channels,
            out_channels=num_classes,
            img_size=tuple(img_size),
            feature_size=16,
            hidden_size=768,
            mlp_dim=3072,
            num_heads=12,
            proj_type="conv",
            norm_name="instance",
            res_block=True,
            dropout_rate=0.1,
            spatial_dims=3,
        )
        self.norm = nn.LayerNorm(768)
        self.head = nn.Linear(768, num_classes)

    def forward(self, x):
        tokens, _ = self.unetr.vit(x)
        return self.head(self.norm(tokens.mean(dim=1)))


def build_backbone(name, in_channels=3, img_size=(64, 64, 64), num_classes=2):
    name = name.lower()
    if name == "r3d18":
        from torchvision.models.video import R3D_18_Weights, r3d_18

        model = r3d_18(weights=R3D_18_Weights.DEFAULT)
        model.stem[0] = _adapt_first_conv(model.stem[0], in_channels)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "swin3d_t":
        from torchvision.models.video import Swin3D_T_Weights, swin3d_t

        model = swin3d_t(weights=Swin3D_T_Weights.DEFAULT)
        model.patch_embed.proj = _adapt_first_conv(model.patch_embed.proj, in_channels)
        model.head = nn.Linear(model.head.in_features, num_classes)
        return model

    if name == "x3d_m":
        return _X3DClassifier(in_channels, num_classes)

    if name == "vit_unetr":
        return _ViTUNETRClassifier(in_channels, img_size=img_size, num_classes=num_classes)

    raise ValueError(f"Unknown backbone: {name}")


@torch.no_grad()
def evaluate_dl(model, loader, device, criterion=None):
    model.eval()
    ys, probs, ids = [], [], []
    total_loss, n = 0.0, 0
    for x, y, pid in loader:
        x = x.to(device, non_blocking=True)
        y_dev = y.to(device, non_blocking=True)
        logits = model(x)
        if criterion is not None:
            total_loss += criterion(logits, y_dev).item() * x.size(0)
            n += x.size(0)
        ys.extend(y.numpy())
        probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        ids.extend(pid)
    loss = total_loss / max(n, 1) if criterion is not None else np.nan
    return np.asarray(ys), np.asarray(probs), np.asarray(ids), float(loss)


def train_dl_model(model, train_loader, val_loader, train_labels, dl_cfg, device, ckpt_path):
    neg = int((train_labels == 0).sum())
    pos = int((train_labels == 1).sum())
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, neg / max(pos, 1)], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=dl_cfg["lr"], weight_decay=dl_cfg["weight_decay"]
    )
    sched_auc = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=dl_cfg["lr_patience"]
    )
    sched_loss = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=dl_cfg["lr_patience"]
    )

    best_auc, best_loss = -np.inf, np.inf
    monitor_loss, bad_epochs = False, 0

    for epoch in range(1, dl_cfg["epochs"] + 1):
        model.train()
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        yv, pv, _, val_loss = evaluate_dl(model, val_loader, device, criterion)
        val_auc = float(roc_auc_score(yv, pv))

        if (not monitor_loss) and val_auc >= 1.0 - 1e-8:
            monitor_loss, best_loss, bad_epochs = True, val_loss, 0
            torch.save(model.state_dict(), ckpt_path)
            continue

        if monitor_loss:
            sched_loss.step(val_loss)
            if val_loss < best_loss - 1e-4:
                best_loss, bad_epochs = val_loss, 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                bad_epochs += 1
        else:
            sched_auc.step(val_auc)
            if val_auc > best_auc + 1e-4:
                best_auc, bad_epochs = val_auc, 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                bad_epochs += 1

        if bad_epochs >= dl_cfg["early_stop_patience"]:
            break

    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    return model, criterion
