"""
mini_fear.py - a small, readable re-implementation of the FEAR tracker idea in plain PyTorch.

It follows the structure of the official code (PinataFarms/FEARTracker), simplified for learning:
  backbone (stride 16) -> neck (1x1 conv) -> pixel-wise fusion (matmul correlation) -> cls/reg heads
The dynamic template is not included (the official public code leaves it out too).

Run:
  python mini_fear.py selftest           # check every tensor shape
  python mini_fear.py train --steps 300  # train on a synthetic "moving square" dataset (CPU is fine)
"""
import argparse
import math
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

TEMPLATE_SIZE = 128   # template crop, pixels
SEARCH_SIZE = 256     # search crop, pixels
STRIDE = 16           # backbone output stride
SCORE_SIZE = SEARCH_SIZE // STRIDE   # 16 x 16 score map
TEMPLATE_CONTEXT = 0.2   # template crop = box enlarged by 20% on each side
SEARCH_CONTEXT = 2.0     # search crop = box enlarged by 200% on each side


# ---------------------------------------------------------------------------
# 1. Building blocks
# ---------------------------------------------------------------------------
class SepConv(nn.Module):
    """Depthwise 3x3 conv followed by a pointwise 1x1 conv (MobileNet style). Same as blocks.SepConv."""

    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1, bias=True):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size, padding=padding, groups=in_ch, bias=bias)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=bias)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


def norm(channels):
    """
    GroupNorm instead of the official BatchNorm. Template (128 px) and search (256 px) crops go through the
    SAME backbone and neck in separate batches, so BatchNorm normalises each with its own batch statistics in
    training, but with one blended set of running statistics at test time. With a pretrained backbone (as in
    the paper) this barely matters; training from scratch it makes eval-mode IoU collapse. GroupNorm has no
    running statistics, so training and testing behave the same.
    """
    return nn.GroupNorm(8, channels)


def conv_bn_relu(in_ch, out_ch):
    return nn.Sequential(SepConv(in_ch, out_ch, bias=False), norm(out_ch), nn.ReLU(inplace=True))


class Backbone(nn.Module):
    """
    MobileNetV2 cut after the stride-16 stage (96 channels). FEAR-XS uses FBNet-C the same way.
    pretrained=True : ImageNet weights, BatchNorm layers frozen (always in eval mode), as is usual for trackers.
    pretrained=False: random weights, GroupNorm instead of BatchNorm (see norm()).
    """

    def __init__(self, pretrained=False):
        super().__init__()
        self.pretrained = pretrained
        if pretrained:
            net = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
        else:
            net = torchvision.models.mobilenet_v2(norm_layer=norm)
        self.body = net.features[:14]   # stride 16
        self.out_channels = 96

    def train(self, mode=True):
        super().train(mode)
        if self.pretrained:             # keep the ImageNet BatchNorm statistics fixed
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x):
        return self.body(x)


class Neck(nn.Module):
    """AdjustLayer: 1x1 conv + norm to a fixed channel count."""

    def __init__(self, in_ch, out_ch=128):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), norm(out_ch))

    def forward(self, x):
        return self.proj(x)


class PixelWiseFusion(nn.Module):
    """
    Paper Sec. 3.1 + Appendix B.1 (MatrixMobile + MobileCorrelation in the official code).
      template feats z: [B, C, Hz, Wz]   (8 x 8 for a 128 crop)
      search feats   x: [B, C, Hx, Wx]   (16 x 16 for a 256 crop)
    Every template cell acts as a 1x1 kernel -> Hz*Wz similarity channels, computed with ONE matmul.
    """

    def __init__(self, channels, template_cells=(TEMPLATE_SIZE // STRIDE) ** 2):
        super().__init__()
        self.search_enc = conv_bn_relu(channels, channels)               # step 1
        self.mix = conv_bn_relu(channels + template_cells, channels)     # step 4

    def forward(self, z, x):
        x = self.search_enc(x)                                   # [B, C, Hx, Wx]
        b, c, hx, wx = x.shape
        z_flat = z.flatten(2)                                    # [B, C, Hz*Wz]
        x_flat = x.flatten(2)                                    # [B, C, Hx*Wx]
        corr = torch.bmm(z_flat.transpose(1, 2), x_flat)         # step 2: [B, Hz*Wz, Hx*Wx]
        corr = corr.view(b, -1, hx, wx)                          # [B, 64, Hx, Wx]
        return self.mix(torch.cat([x, corr], dim=1))             # step 3 + 4: [B, C, Hx, Wx]


class Head(nn.Module):
    """A tower of conv blocks, then a final conv to `out_ch` maps."""

    def __init__(self, channels, out_ch, num_blocks=2):
        super().__init__()
        self.tower = nn.Sequential(*[conv_bn_relu(channels, channels) for _ in range(num_blocks)])
        self.pred = SepConv(channels, out_ch)

    def forward(self, x):
        return self.pred(self.tower(x))


class MiniFEAR(nn.Module):
    def __init__(self, channels=128, pretrained=False):
        super().__init__()
        self.backbone = Backbone(pretrained)
        self.neck = Neck(self.backbone.out_channels, channels)
        # Separate fusion blocks for the two branches, as in BoxTower (cls_dw / reg_dw).
        self.cls_fusion = PixelWiseFusion(channels)
        self.reg_fusion = PixelWiseFusion(channels)
        self.cls_head = Head(channels, 1)
        self.reg_head = Head(channels, 4)
        self.reg_scale = nn.Parameter(torch.tensor(0.1))
        self.reg_bias = nn.Parameter(torch.ones(1, 4, 1, 1))

    def features(self, img):                       # [B, 3, H, W] -> [B, C, H/16, W/16]
        return self.neck(self.backbone(img))

    def head(self, z, x):
        cls = self.cls_head(self.cls_fusion(z, x))                       # [B, 1, 16, 16] logits
        reg = self.reg_head(self.reg_fusion(z, x))                       # [B, 4, 16, 16]
        reg = torch.exp(self.reg_scale * reg + self.reg_bias)            # distances in pixels, always > 0
        return cls, reg

    def forward(self, template, search):            # training: both crops at once
        return self.head(self.features(template), self.features(search))

    @torch.no_grad()
    def track(self, template_feats, search):        # inference: template features are cached
        return self.head(template_feats, self.features(search))


# ---------------------------------------------------------------------------
# 2. Grid, targets and decoding (box_coder.py in the official code)
# ---------------------------------------------------------------------------
def make_grid(score_size=SCORE_SIZE, stride=STRIDE, image_size=SEARCH_SIZE):
    """Pixel coordinates (in the search crop) that each score-map cell stands for."""
    idx = torch.arange(score_size, dtype=torch.float32) - score_size // 2
    gy, gx = torch.meshgrid(idx, idx, indexing="ij")
    return gx * stride + image_size // 2, gy * stride + image_size // 2   # each [16, 16]


GRID_X, GRID_Y = make_grid()


def encode_targets(boxes):
    """
    boxes: [B, 4] as (x, y, w, h) in search-crop pixels.
    Returns
      reg_target [B, 4, S, S] : distances from each cell to the left, top, right, bottom edges
      cls_label  [B, 1, S, S] : 1 where the cell lies inside the box, else 0
      reg_weight [B, S, S]    : 1 for cells within Manhattan distance 2 of the box-centre cell
    """
    x, y, w, h = [boxes[:, i, None, None] for i in range(4)]
    left, top = GRID_X - x, GRID_Y - y
    right, bottom = x + w - GRID_X, y + h - GRID_Y
    reg_target = torch.stack([left, top, right, bottom], dim=1)
    cls_label = (reg_target.min(dim=1, keepdim=True).values > 0).float()

    cx = ((x + w / 2) / SEARCH_SIZE * SCORE_SIZE).floor()
    cy = ((y + h / 2) / SEARCH_SIZE * SCORE_SIZE).floor()
    cols = torch.arange(SCORE_SIZE).view(1, 1, -1)
    rows = torch.arange(SCORE_SIZE).view(1, -1, 1)
    reg_weight = ((cols - cx).abs() + (rows - cy).abs() <= 2).float()
    return reg_target, cls_label, reg_weight


def decode(cls_logits, reg, window=None, window_influence=0.0):
    """Pick the best cell, turn its 4 distances into an (x, y, w, h) box in search-crop pixels."""
    score = cls_logits.sigmoid()[:, 0]                       # [B, S, S]
    if window is not None:
        score = score * (1 - window_influence) + window * window_influence
    best = score.flatten(1).argmax(dim=1)                    # [B]
    r, c = best // SCORE_SIZE, best % SCORE_SIZE
    b = torch.arange(reg.shape[0])
    l, t, rt, bt = [reg[b, i, r, c] for i in range(4)]
    gx, gy = GRID_X[r, c], GRID_Y[r, c]
    x1, y1, x2, y2 = gx - l, gy - t, gx + rt, gy + bt
    return torch.stack([x1, y1, x2 - x1, y2 - y1], dim=1), score.flatten(1).max(dim=1).values


# ---------------------------------------------------------------------------
# 3. Losses (loss.py in the official code)
# ---------------------------------------------------------------------------
def iou_ltrb(pred, target, eps=1.0):
    """IoU of two boxes given as distances (l, t, r, b) from the SAME point. Shapes [N, 4]."""
    pred_area = (pred[:, 0] + pred[:, 2]) * (pred[:, 1] + pred[:, 3])
    tgt_area = (target[:, 0] + target[:, 2]) * (target[:, 1] + target[:, 3])
    w_int = torch.min(pred[:, 0], target[:, 0]) + torch.min(pred[:, 2], target[:, 2])
    h_int = torch.min(pred[:, 1], target[:, 1]) + torch.min(pred[:, 3], target[:, 3])
    inter = w_int.clamp(min=0) * h_int.clamp(min=0)
    return (inter + eps) / (pred_area + tgt_area - inter + eps)


def fear_loss(cls_logits, reg, reg_target, cls_label, reg_weight):
    # Classification: BCE averaged separately over positive and negative cells, 0.5 / 0.5
    logits, labels = cls_logits.flatten(), cls_label.flatten()
    pos, neg = labels == 1, labels == 0
    loss_pos = F.binary_cross_entropy_with_logits(logits[pos], labels[pos]) if pos.any() else logits.sum() * 0
    loss_neg = F.binary_cross_entropy_with_logits(logits[neg], labels[neg])
    loss_cls = 0.5 * loss_pos + 0.5 * loss_neg

    # Regression: 1 - IoU on the cells near the box centre
    mask = reg_weight.flatten() > 0
    pred = reg.permute(0, 2, 3, 1).reshape(-1, 4)[mask]
    tgt = reg_target.permute(0, 2, 3, 1).reshape(-1, 4)[mask]
    loss_reg = (1 - iou_ltrb(pred, tgt)).mean() if mask.any() else reg.sum() * 0
    return loss_cls + loss_reg, loss_cls.detach(), loss_reg.detach()


# ---------------------------------------------------------------------------
# 4. Cropping (utils.get_extended_crop in the official code)
# ---------------------------------------------------------------------------
def extended_crop(image, box, out_size, context):
    """
    Enlarge box (x, y, w, h) by `context` x its size on each side, pad with the mean colour,
    resize to out_size x out_size. Returns the crop and the context box (x, y, w, h) in image pixels,
    which maps crop coordinates back to the image.
    """
    x, y, w, h = box
    cx0, cy0 = x - context * w, y - context * h
    cw, ch = w * (1 + 2 * context), h * (1 + 2 * context)
    sx, sy = out_size / cw, out_size / ch
    # Affine map: image -> crop. Pixels outside the image get the mean colour.
    m = np.array([[sx, 0, -cx0 * sx], [0, sy, -cy0 * sy]], dtype=np.float32)
    mean = tuple(float(v) for v in image.reshape(-1, image.shape[2]).mean(0))
    crop = cv2.warpAffine(image, m, (out_size, out_size), borderMode=cv2.BORDER_CONSTANT, borderValue=mean)
    return crop, np.array([cx0, cy0, cw, ch], dtype=np.float32)


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_tensor(crop):
    """uint8 RGB HxWx3 -> normalised float tensor [1, 3, H, W]."""
    x = (crop.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


# ---------------------------------------------------------------------------
# 5. The tracker loop (fear_tracker.py in the official code)
# ---------------------------------------------------------------------------
class MiniFEARTracker:
    def __init__(self, model, window_influence=0.38, size_lr=0.765):
        self.model = model.eval()
        self.window = torch.outer(torch.hann_window(SCORE_SIZE + 2, periodic=False)[1:-1],
                                  torch.hann_window(SCORE_SIZE + 2, periodic=False)[1:-1])
        self.window_influence = window_influence
        self.size_lr = size_lr

    @torch.no_grad()
    def initialize(self, frame, box):
        crop, _ = extended_crop(frame, box, TEMPLATE_SIZE, TEMPLATE_CONTEXT)
        self.template_feats = self.model.features(to_tensor(crop))      # cached once: [1, C, 8, 8]
        self.box = np.array(box, dtype=np.float32)

    @torch.no_grad()
    def update(self, frame):
        crop, ctx = extended_crop(frame, self.box, SEARCH_SIZE, SEARCH_CONTEXT)
        cls, reg = self.model.track(self.template_feats, to_tensor(crop))
        box, score = decode(cls, reg, self.window, self.window_influence)
        bx, by, bw, bh = box[0].numpy()
        # crop pixels -> image pixels
        sx, sy = ctx[2] / SEARCH_SIZE, ctx[3] / SEARCH_SIZE
        cx, cy = ctx[0] + (bx + bw / 2) * sx, ctx[1] + (by + bh / 2) * sy
        # smooth the size a little, like the official tracker's size learning rate
        lr = self.size_lr * float(score)
        w = (1 - lr) * self.box[2] + lr * bw * sx
        h = (1 - lr) * self.box[3] + lr * bh * sy
        hgt, wid = frame.shape[:2]
        w, h = float(np.clip(w, 4, wid)), float(np.clip(h, 4, hgt))
        cx, cy = float(np.clip(cx, 0, wid)), float(np.clip(cy, 0, hgt))
        self.box = np.array([cx - w / 2, cy - h / 2, w, h], dtype=np.float32)
        return self.box.copy(), float(score)


# ---------------------------------------------------------------------------
# 6. A synthetic dataset, so training runs without downloading anything
# ---------------------------------------------------------------------------
def synthetic_frame(rng, size=320):
    """A noisy background with one coloured rectangle (the 'object') and a few distractor blobs."""
    img = rng.integers(0, 255, (size // 8, size // 8, 3), dtype=np.uint8)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    for _ in range(3):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.circle(img, tuple(int(v) for v in rng.integers(0, size, 2)), int(rng.integers(8, 25)), c, -1)
    w, h = rng.integers(30, 80, 2)
    x, y = rng.integers(0, size - w), rng.integers(0, size - h)
    return img, np.array([x, y, w, h], dtype=np.float32)


def draw_object(img, box, color):
    x, y, w, h = box.astype(int)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    cv2.rectangle(img, (x + w // 4, y + h // 4), (x + 3 * w // 4, y + 3 * h // 4), (255, 255, 255), -1)


def make_pair(rng):
    """Template frame + search frame of the same object, moved and resized a little."""
    bg1, box1 = synthetic_frame(rng)
    color = tuple(int(v) for v in rng.integers(0, 255, 3))
    draw_object(bg1, box1, color)
    bg2, _ = synthetic_frame(rng)
    scale = rng.uniform(0.8, 1.25)
    w, h = np.clip(box1[2] * scale, 20, 100), np.clip(box1[3] * scale, 20, 100)
    x = np.clip(box1[0] + rng.uniform(-25, 25), 0, 320 - w)
    y = np.clip(box1[1] + rng.uniform(-25, 25), 0, 320 - h)
    box2 = np.array([x, y, w, h], dtype=np.float32)
    draw_object(bg2, box2, color)

    t_crop, _ = extended_crop(bg1, box1, TEMPLATE_SIZE, TEMPLATE_CONTEXT)
    # The search crop is centred on the OLD box (where the tracker would look), not the new one.
    jitter = box1 + np.array([rng.uniform(-10, 10), rng.uniform(-10, 10), 0, 0], dtype=np.float32)
    s_crop, ctx = extended_crop(bg2, jitter, SEARCH_SIZE, SEARCH_CONTEXT)
    sx, sy = SEARCH_SIZE / ctx[2], SEARCH_SIZE / ctx[3]
    s_box = np.array([(box2[0] - ctx[0]) * sx, (box2[1] - ctx[1]) * sy, box2[2] * sx, box2[3] * sy],
                     dtype=np.float32)
    return to_tensor(t_crop)[0], to_tensor(s_crop)[0], torch.from_numpy(s_box)


def make_batch(rng, batch_size):
    t, s, b = zip(*[make_pair(rng) for _ in range(batch_size)])
    return torch.stack(t), torch.stack(s), torch.stack(b)


def box_iou_xywh(a, b):
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = (torch.min(ax2, bx2) - torch.max(a[:, 0], b[:, 0])).clamp(min=0)
    ih = (torch.min(ay2, by2) - torch.max(a[:, 1], b[:, 1])).clamp(min=0)
    inter = iw * ih
    return inter / (a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter)


# ---------------------------------------------------------------------------
# 7. Commands
# ---------------------------------------------------------------------------
def selftest():
    model = MiniFEAR()
    t = torch.randn(2, 3, TEMPLATE_SIZE, TEMPLATE_SIZE)
    s = torch.randn(2, 3, SEARCH_SIZE, SEARCH_SIZE)
    zt, xs = model.features(t), model.features(s)
    print("template features", tuple(zt.shape))     # (2, 128, 8, 8)
    print("search features  ", tuple(xs.shape))     # (2, 128, 16, 16)
    fused = model.cls_fusion(zt, xs)
    print("fused            ", tuple(fused.shape))  # (2, 128, 16, 16)
    cls, reg = model(t, s)
    print("cls logits       ", tuple(cls.shape))    # (2, 1, 16, 16)
    print("reg distances    ", tuple(reg.shape))    # (2, 4, 16, 16)
    boxes = torch.tensor([[100.0, 90.0, 60.0, 80.0], [20.0, 30.0, 40.0, 40.0]])
    reg_t, cls_l, reg_w = encode_targets(boxes)
    print("positives per sample", cls_l.sum((1, 2, 3)).tolist(), "| reg cells", reg_w.sum((1, 2)).tolist())
    loss, lc, lr = fear_loss(cls, reg, reg_t, cls_l, reg_w)
    print(f"loss {loss.item():.3f} (cls {lc.item():.3f}, reg {lr.item():.3f})")
    # Decoding the perfect targets must give back the original boxes
    perfect_logits = cls_l * 20 - 10
    dec, _ = decode(perfect_logits, reg_t)
    print("decoded GT boxes ", dec.round().tolist())
    print("params           ", sum(p.numel() for p in model.parameters()))


def train(steps, batch_size, lr, out):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = MiniFEAR()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    val = make_batch(np.random.default_rng(123), 32)
    for step in range(1, steps + 1):
        model.train()
        t, s, b = make_batch(rng, batch_size)
        cls, reg = model(t, s)
        loss, lc, lreg = fear_loss(cls, reg, *encode_targets(b))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                vc, vr = model(val[0], val[1])
                pred, _ = decode(vc, vr)
                miou = box_iou_xywh(pred, val[2]).mean().item()
            print(f"step {step:4d}  loss {loss.item():.3f}  cls {lc.item():.3f}  reg {lreg.item():.3f}  val IoU {miou:.3f}")
    torch.save(model.state_dict(), out)
    print("saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["selftest", "train"])
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="mini_fear.pt")
    a = p.parse_args()
    selftest() if a.cmd == "selftest" else train(a.steps, a.batch_size, a.lr, a.out)
