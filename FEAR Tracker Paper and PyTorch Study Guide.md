# FEAR Tracker: Paper and PyTorch Study Guide

Dec 9, 2026 · @Someone

## How to read the paper

FEAR is a Siamese single-object tracker. You give it a box around an object in the first frame, and it predicts that object's box in every later frame. It is built to be fast and energy-efficient on phones. The lightest version, FEAR-XS, runs at about 205 FPS on an iPhone 11.

- Paper: <a href="https://arxiv.org/abs/2112.07957" target="_blank" rel="noopener">FEAR: Fast, Efficient, Accurate and Robust Visual Tracker</a>, Borsuk et al., ECCV 2022 (<a href="https://arxiv.org/pdf/2112.07957v2" target="_blank" rel="noopener">PDF</a>)
- Code: [PinataFarms/FEARTracker](https://github.com/PinataFarms/FEARTracker)

The paper makes three contributions:

1. **A dual-template module.** The tracker blends the first-frame template with a recent "dynamic" template. This adds only one learnable number.
2. **A light architecture.** The backbone keeps its native resolution, and a cheap "pixel-wise fusion" block compares the template and the search region.
3. **The FEAR benchmark.** It measures speed, energy use and heat on real phones, not only accuracy.

Read a research paper in three passes, not front to back in one go:

1. **Pass 1, about 15 minutes:** abstract, introduction, Figure 1 (the architecture), Section 5 (conclusions) and the results tables. Goal: say in two sentences what FEAR does and why it is fast.
2. **Pass 2, 1 to 2 hours:** Section 3 (the method) with a pencil. Redraw the architecture. Write the tensor shape at every arrow (the shapes are in the PyTorch section below). Mark every term you don't know, then look it up in the background section.
3. **Pass 3, a few sessions:** read the method again with the code open next to it, using the paper-to-code map below. Here you check each claim against a line of code. This is also where you find what the code does differently from the paper.

For each section, write one sentence that says what it adds. If you can't write that sentence, read the section again before moving on.

## Background to know before reading

FEAR assumes you already know how Siamese trackers work. Learn these ideas first, roughly in this order.

**The core idea.** A Siamese tracker runs one network twice:

- once on the **template**: a small crop around the object from the first frame (128×128 in FEAR)
- once on the **search region**: a larger crop of the current frame, centred where the object was last seen (256×256 in FEAR)

The two feature maps are compared, and the place where they match best is where the object is. The network is never retrained while tracking. It only compares features.

**Read these papers first, in this order**


| Paper | What it adds | Why it matters for FEAR |
| --- | --- | --- |
| SiamFC (Bertinetto et al., 2016) | Cross-correlation of template and search features gives a heat map | The basic "compare two crops" idea |
| SiamRPN / SiamRPN++ (Li et al., 2018–2019) | A box-regression head on top of the heat map, with anchors | Trackers start predicting box size, not only position |
| Ocean (Zhang et al., 2020) | Anchor-free head: at every grid cell, predict a score and the distances to the 4 box sides | FEAR's heads follow Ocean's design, with fewer layers |
| FCOS (Tian et al., 2019) | Anchor-free object detection with (left, top, right, bottom) distances | Where Ocean's box encoding comes from; the code calls its head "Box Tower for FCOS regression" |
| MobileNet / FBNet | Depthwise-separable convolutions; architecture search for phones | FEAR-XS uses an FBNet backbone and separable convolutions everywhere |

**Terms you will meet**

- **Stride:** how many input pixels one feature-map cell covers. With stride 16, a 256×256 crop gives a 16×16 map.
- **Score map (classification map):** one number per grid cell: "is the object centre here?"
- **Regression map:** four numbers per grid cell: distances from that cell to the left, top, right and bottom box edges.
- **Cross-correlation:** sliding the template features over the search features and taking dot products.
- **Pixel-wise (point-wise) correlation:** treating each template cell as its own 1×1 kernel. With an 8×8 template map you get 64 similarity channels.
- **IoU loss:** a box loss based on intersection-over-union, instead of an L1 loss on coordinates.
- **Focal loss / BCE:** classification losses that handle many more negative cells than positive ones.
- **EAO, success score, average overlap:** benchmark metrics from VOT, LaSOT/NFS and GOT-10k. Higher is better.

## The paper, section by section

The method fits on two pages (Section 3). Everything else motivates it, measures it, or tests which parts matter.

### 1 Introduction and 2 Related work

The argument: state-of-the-art trackers such as STARK and Ocean are accurate but too heavy for phones. They drain the battery, heat the device and slow down. FEAR aims for close to state-of-the-art accuracy at a small fraction of the cost. Related work places FEAR among Siamese trackers (SiamFC, SiamRPN++, Ocean), transformer trackers (STARK) and LightTrack, which is the closest lightweight competitor.

### 3.1 Architecture: four parts

1. **Backbone.** The first four stages of an ImageNet-pretrained network, with output stride 16. Ocean and SiamRPN++ upsample the last stage to stride 8. FEAR keeps the native resolution, which nearly doubles the speed at almost no accuracy cost (see the ablation below). Backbones: FBNet for FEAR-XS, ResNet-50 for FEAR-M, RegNet for FEAR-L.
2. **Neck (AdjustLayer).** A 1×1 convolution plus batch norm that brings the backbone features to a fixed channel count. The paper doesn't give the number; the code uses 256.
3. **Pixel-wise fusion block.** This is the key new block:
   1. Search features go through a 3×3 Conv-BN-ReLU.
   2. Every template cell is compared with every search cell (point-wise correlation). An 8×8 template gives 64 similarity channels.
   3. These similarity channels are concatenated with the search features.
   4. A Conv-BN-ReLU mixes them back to the working channel count.

   Appendix B.1 shows how the correlation is written as one matrix multiplication. Phone runtimes run that much faster than a convolution whose weights change on every frame.
4. **Heads.** Two branches, each with two 3×3 Conv-BN-ReLU blocks (Ocean uses four). The **classification head** outputs a 16×16 score map. The **regression head** outputs a 4×16×16 map of distances to the left, top, right and bottom edges.

&#91;embedded content: FEAR network · shared backbone, two fusion branches, two output maps\]

Read it top to bottom: both crops pass through the same backbone, and each branch fuses the two feature maps before its head. Only the template path is cached; everything below the search features runs on every frame.

### 3.1 Dual-template representation

The first-frame template can go stale when the object turns, changes lighting or is partly hidden. FEAR keeps a second, dynamic template and blends their features:

```latex
F_T' = (1 - w)\,F_T + w\,F_d
```

Here F\_T is the static template, F\_d is the dynamic template, and w is the **only** new learnable parameter. To pick a new dynamic template, the tracker compares embeddings with cosine similarity. The search embedding e\_S is the search features averaged with the classification scores as weights. The template embedding e\_T is the blended template features averaged. Every N frames (70 in the testing protocol), the frame most similar to the blended template becomes the new dynamic template.

### 3.2 Loss function

```latex
L = \lambda_1 L_t + \lambda_2 L_{reg} + \lambda_3 L_c, \quad \lambda_1 = 0.5,\ \lambda_2 = 1,\ \lambda_3 = 1
```

- **L\_t, triplet loss:** pulls e\_T towards e\_S of the true object and pushes it away from e\_N, a negative crop without the target. This trains the template-selection step.
- **L\_reg, IoU loss:** 1 minus IoU between the predicted and true boxes, on positive cells.
- **L\_c, focal loss:** for the score map.

Not stated in the paper: the triplet margin and the focal-loss gamma.

### 4.1 Implementation details

- 4 × RTX A6000 GPUs, total batch 512, Adam at learning rate 4×10⁻⁴, halved on a plateau of mean IoU. About 5 days to converge.
- Data per epoch: LaSOT 20k, COCO 120k, YouTube-BoundingBoxes 400k, GOT-10k 320k, ImageNet VID 310k pairs.
- Template and search frames start 70 frames apart. From epoch 15 the gap grows by 2 each epoch.
- Template: 128×128 with 20% context, shifted up to 8 px, scaled up to 5%. Search: 256×256, shifted up to 48 px, scaled 65–135%. Colour augmentation on both.

### 4.2 The FEAR benchmark

- **Online:** simulates a 30 FPS camera for 30 minutes and skips frames the tracker can't keep up with. It records battery drain, heat (Apple's thermal-state API) and speed.
- **Offline:** 20 warm-up runs, then the mean FPS over 100 runs.
- Devices: iPhone 7, iPhone 8 (Plus), iPhone 11 and Pixel 4.
- Finding: FEAR-XS stays cool and keeps its speed. STARK-S50 and Ocean reach a high thermal state after about 10 minutes, and STARK-S50 is about 20% slower after 30 minutes.

### 4.3 Results

| Model | Backbone | Params | iPhone 11 FPS | VOT-ST2021 EAO | GOT-10k AO | LaSOT success |
| --- | --- | --- | --- | --- | --- | --- |
| FEAR-XS | FBNet | 1.37M | 205.1 | 0.270 | 0.619 | 0.535 |
| FEAR-M | ResNet-50 | 9.67M | 56.2 | 0.278 | 0.623 | 0.546 |
| FEAR-L | RegNet | 33.65M | 38.3 | 0.303 | 0.645 | 0.579 |
| LightTrack | NAS | 1.97M | 49.1 | 0.240 | 0.611 | 0.523 |
| Ocean | ResNet-50 | not listed here | 7.7 | 0.290 | 0.592 | not listed here |
| STARK-S50 | ResNet-50 | not listed here | 11.2 | 0.270 | 0.672 | 0.668 |

STARK is still the most accurate, but it is about 18 times slower than FEAR-XS on the phone. FEAR's claim is the accuracy-per-cost trade-off, not top accuracy.

### 4.4 Ablation (VOT-ST2021)

| Change, added in order | EAO | Robustness | iPhone 11 FPS |
| --- | --- | --- | --- |
| Baseline (last stage upsampled) | 0.236 | 0.672 | 122.2 |
| Keep native resolution | 0.234 | 0.668 | 208.4 |
| Add pixel-wise fusion | 0.264 | 0.683 | 207.7 |
| Add dynamic template | 0.270 | 0.708 | 205.1 |

Read it as three lessons. Resolution is a speed lever, not an accuracy lever. Pixel-wise fusion gives most of the accuracy gain, about 3 EAO points. The dynamic template mainly improves robustness.

### Questions to answer while reading

- [ ] Why does the correlation output have exactly 64 channels for FEAR-XS?
- [ ] What is the score map's size for a 256 search crop at stride 16, and what is the template map's size for a 128 crop?
- [ ] Why is a matrix multiplication cheaper on a phone than a convolution with per-frame weights?
- [ ] What would break if w in the dual-template formula were fixed at 1?
- [ ] Which ablation row would you drop first if you needed 2× more speed?

## Where each idea lives in the code

The public repository implements FEAR-XS **without** the dynamic template. The README says so, and the checkpoint is named `FEAR-XS-NoEmbs`. Everything else in Section 3 maps to a few hundred lines of PyTorch.

| Paper idea | File | Class or function |
| --- | --- | --- |
| Backbone (FBNet, first 4 stages, stride 16) | `model_training/model/blocks.py` | `Encoder` (loads `fbnet_c` from mobile-vision); `FEARNet.feature_extractor` runs `stages[:max_layer]` |
| Neck | `blocks.py` | `AdjustLayer`: 1×1 conv + BN, 112 → 256 channels |
| Pixel-wise fusion, step 1 (3×3 on search) | `blocks.py` | `MatrixMobile` (it also flattens the template to `[B, C, 64]`) |
| Pixel-wise fusion, steps 2–4 (correlate, concatenate, mix) | `blocks.py` | `MobileCorrelation`: `torch.matmul`, then `torch.cat`, then `SepConv` + BN + ReLU |
| Classification and regression heads | `blocks.py` | `BoxTower`: `cls_tower`, `bbox_tower`, `cls_pred`, `bbox_pred` |
| Whole network | `model_training/model/fear_net.py` | `FEARNet.forward` (training) and `FEARNet.track` (inference with cached template features) |
| Grid of cell centres | `model_training/utils/utils.py` | `make_grid` |
| Box ↔ target encoding | `model_training/dataset/box_coder.py` | `FEARBoxCoder.encode` (training labels), `decode` (best box) |
| Losses | `model_training/train/loss.py` | `FEARLoss`, `BoxLoss`, `calc_iou` |
| Training pairs and augmentation | `model_training/dataset/siam_dataset.py`, `tracking_dataset.py`, `track_sampling.py` | `SiameseTrackingDataset._transform`, `TrackSampler` |
| Training loop | `model_training/train/fear_lightning_model.py`, `train.py` | PyTorch Lightning module, started by Hydra |
| Inference loop | `model_training/tracker/fear_tracker.py`, `base_tracker.py` | `FEARTracker.initialize`, `update`, `_confidence_postprocess` |
| Hyperparameters | `model_training/config/` | `model/fear.yaml`, `tracker/siam_tracker.yaml`, `dataset/got10k_train.yaml` |
| Phone export and benchmark | `evaluate/` | `coreml_convert.py`, Xcode projects `MeasurePerformance` and `FEARDemo` |

**Where the code differs from the paper.** Notice these on pass 3, so they don't confuse you:

- **No dynamic template and no triplet loss.** `BoxTower.forward` accepts an `update` argument for a second template, but nothing passes one.
- **BCE instead of focal loss.** `FEARLoss` uses `BCEWithLogitsLoss`, averaged separately over positive and negative cells and weighted 0.5 / 0.5.
- **Separable convolutions everywhere.** `fear.yaml` sets `conv_block: sep_conv`. Every 3×3 convolution in the fusion block and heads is a depthwise 3×3 followed by a pointwise 1×1. The final mixing step after concatenation is also a 3×3 separable conv, not the 1×1 in the paper.
- **Two blocks per head**, as in the paper: `towernum: 2`.
- **The quick GOT-10k configuration** uses Adam at 1×10⁻⁴, 128 per batch, 100k pairs per epoch and up to 150 epochs. The frame gap starts at 70 and grows by 5 every 5 epochs from epoch 20, up to 150. These are not the paper's full-training settings.
- **Output scaling in the regression head:** distances = exp(0.1-initialised scale × conv output + bias). The exponential keeps distances positive. The paper doesn't describe this.

## Building the network in PyTorch

The network is five small modules. The companion file `mini_fear.py` has all of them, plus targets, losses, the tracker loop and a synthetic dataset, in about 430 lines. It swaps FBNet for torchvision's MobileNetV2 so you don't need the old mobile-vision package. Check each step with `python mini_fear.py selftest`, which prints the shapes below.

Shapes used throughout (batch B, working channels C = 128 here, 256 in the official code):

| Tensor | Shape | Why |
| --- | --- | --- |
| Template crop | \[B, 3, 128, 128\] | Object plus 20% context |
| Search crop | \[B, 3, 256, 256\] | Area around the last position |
| Template features | \[B, C, 8, 8\] | 128 / stride 16 |
| Search features | \[B, C, 16, 16\] | 256 / stride 16 |
| Correlation | \[B, 64, 16, 16\] | 8 × 8 = 64 template cells |
| Classification logits | \[B, 1, 16, 16\] | One score per cell |
| Regression distances | \[B, 4, 16, 16\] | Left, top, right, bottom, in pixels |

### Step 1: separable convolution

A depthwise 3×3 filters each channel on its own; a pointwise 1×1 mixes channels. That costs about 8–9 times fewer operations than a normal 3×3 convolution.

```python
class SepConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1, bias=True):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size, padding=padding, groups=in_ch, bias=bias)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=bias)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

def norm(channels):
    return nn.GroupNorm(8, channels)      # official code: nn.BatchNorm2d (see the warning in step 2)

def conv_bn_relu(in_ch, out_ch):
    return nn.Sequential(SepConv(in_ch, out_ch, bias=False), norm(out_ch), nn.ReLU(inplace=True))
```

### Step 2: backbone and neck

Cut a pretrained network where its stride reaches 16, then project to C channels with a 1×1 conv. In MobileNetV2 that is `features[:14]` (96 channels). In the official code it is the first four FBNet-C stages (112 channels).

```python
class Backbone(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.pretrained = pretrained
        if pretrained:   # ImageNet weights; their BatchNorm statistics stay frozen
            net = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
        else:            # from scratch: GroupNorm instead of BatchNorm
            net = torchvision.models.mobilenet_v2(norm_layer=norm)
        self.body = net.features[:14]   # stride 16
        self.out_channels = 96

    def train(self, mode=True):
        super().train(mode)
        if self.pretrained:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x):
        return self.body(x)

class Neck(nn.Module):            # AdjustLayer
    def __init__(self, in_ch, out_ch=128):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), norm(out_ch))

    def forward(self, x):
        return self.proj(x)
```

**A BatchNorm trap.** The template batch (128 px crops) and the search batch (256 px crops) pass through the same backbone and neck one after the other. In training, BatchNorm normalises each with its own batch statistics. At test time, both use one blended set of running statistics, which matches neither. The official code uses BatchNorm and gets away with it because its backbone starts pretrained. A from-scratch test of the companion file with BatchNorm reached 0.92 validation IoU in training mode but only 0.30 in eval mode. Switching to GroupNorm, which has no running statistics, fixed it.

### Step 3: pixel-wise fusion

This is the paper's main block. Flatten both feature maps and multiply them. Each output channel is then the similarity between one template cell and every search cell.

```python
class PixelWiseFusion(nn.Module):
    def __init__(self, channels, template_cells=64):
        super().__init__()
        self.search_enc = conv_bn_relu(channels, channels)               # step 1
        self.mix = conv_bn_relu(channels + template_cells, channels)     # step 4

    def forward(self, z, x):                     # z [B,C,8,8], x [B,C,16,16]
        x = self.search_enc(x)
        b, c, hx, wx = x.shape
        corr = torch.bmm(z.flatten(2).transpose(1, 2), x.flatten(2))    # [B, 64, 256]
        corr = corr.view(b, -1, hx, wx)                                  # [B, 64, 16, 16]
        return self.mix(torch.cat([x, corr], dim=1))                     # [B, C, 16, 16]
```

`[B, 64, C] × [B, C, 256]` gives `[B, 64, 256]`: one dot product for every (template cell, search cell) pair. Compare it with `MobileCorrelation.forward` in the repo; the two are the same.

### Step 4: heads

Each head is two conv blocks and a final conv. The regression output goes through `exp`, so distances are always positive. The classification output stays as logits for the loss.

```python
class Head(nn.Module):
    def __init__(self, channels, out_ch, num_blocks=2):
        super().__init__()
        self.tower = nn.Sequential(*[conv_bn_relu(channels, channels) for _ in range(num_blocks)])
        self.pred = SepConv(channels, out_ch)

    def forward(self, x):
        return self.pred(self.tower(x))
```

### Step 5: the whole model

The classification and regression branches each get their own fusion block, as in `BoxTower`. `track()` reuses template features computed once, at the first frame.

```python
class MiniFEAR(nn.Module):
    def __init__(self, channels=128, pretrained=False):
        super().__init__()
        self.backbone = Backbone(pretrained)
        self.neck = Neck(self.backbone.out_channels, channels)
        self.cls_fusion = PixelWiseFusion(channels)
        self.reg_fusion = PixelWiseFusion(channels)
        self.cls_head = Head(channels, 1)
        self.reg_head = Head(channels, 4)
        self.reg_scale = nn.Parameter(torch.tensor(0.1))
        self.reg_bias = nn.Parameter(torch.ones(1, 4, 1, 1))

    def features(self, img):
        return self.neck(self.backbone(img))

    def head(self, z, x):
        cls = self.cls_head(self.cls_fusion(z, x))                    # [B, 1, 16, 16]
        reg = self.reg_head(self.reg_fusion(z, x))
        reg = torch.exp(self.reg_scale * reg + self.reg_bias)         # [B, 4, 16, 16]
        return cls, reg

    def forward(self, template, search):          # training
        return self.head(self.features(template), self.features(search))

    @torch.no_grad()
    def track(self, template_feats, search):      # inference
        return self.head(template_feats, self.features(search))
```

### Step 6: from grid cells to pixels

Each of the 16×16 cells stands for one point in the search crop. The centre cell maps to pixel (128, 128), and neighbours are 16 pixels apart. A box is that point minus the left and top distances, plus the right and bottom distances.

```python
def make_grid(score_size=16, stride=16, image_size=256):
    idx = torch.arange(score_size, dtype=torch.float32) - score_size // 2
    gy, gx = torch.meshgrid(idx, idx, indexing="ij")
    return gx * stride + image_size // 2, gy * stride + image_size // 2
```

`decode()` in the companion file takes the highest-scoring cell, reads its four distances and returns (x, y, w, h). The self-test checks that decoding perfect targets gives back the exact input boxes.

## Training: pairs, labels and losses

Training never sees whole videos. Each sample is one pair: a template crop from one frame and a search crop from a later frame of the same object. The network learns to find the template inside the search crop.

### 1. Sample a pair

1. Pick a video and a track, then two frames up to N frames apart. N starts at 70 and grows during training, so pairs get harder.
2. **Template crop:** enlarge the box by 20% on each side, pad with the image's mean colour, resize to 128×128.
3. **Search crop:** enlarge the box by about 200% on each side (the context is randomised in training), resize to 256×256. Then shift and scale the crop at random (up to 48 px and 35%) so the object isn't always in the centre. Without this, the network learns "always answer the centre".
4. Apply the same colour augmentation to both crops, then normalise with ImageNet mean and standard deviation.
5. Keep the object's box in search-crop pixels. That is the label.

To use real data, build one CSV per dataset with the columns the README lists: `sequence_id`, `track_id`, `frame_index`, `img_path`, `bbox` (x, y, w, h), `frame_shape`, `dataset`, `presence` and `near_corner`. Start with GOT-10k only, as in `got10k_train.yaml`.

### 2. Turn the box into targets

This is `FEARBoxCoder.encode` plus `get_regression_weight_label`. Every one of the 16×16 cells gets three things:

- **Regression target:** its distances to the 4 box edges, as `[B, 4, 16, 16]`.
- **Classification label:** 1 if the cell's point lies inside the box, else 0.
- **Regression weight:** 1 only for cells within Manhattan distance 2 of the box's centre cell (a small diamond of up to 13 cells). The box loss uses only these cells.

```python
def encode_targets(boxes):                       # boxes [B, 4] = x, y, w, h in search-crop pixels
    x, y, w, h = [boxes[:, i, None, None] for i in range(4)]
    reg_target = torch.stack([GRID_X - x, GRID_Y - y, x + w - GRID_X, y + h - GRID_Y], dim=1)
    cls_label = (reg_target.min(dim=1, keepdim=True).values > 0).float()
    cx = ((x + w / 2) / 256 * 16).floor()
    cy = ((y + h / 2) / 256 * 16).floor()
    cols, rows = torch.arange(16).view(1, 1, -1), torch.arange(16).view(1, -1, 1)
    reg_weight = ((cols - cx).abs() + (rows - cy).abs() <= 2).float()
    return reg_target, cls_label, reg_weight
```

If the object is absent from the search frame (`presence = 0`), all three are zeros. The network then learns to output a low score everywhere.

### 3. Losses

- **Classification:** BCE on the logits, averaged separately over positive and negative cells and combined 0.5 / 0.5. Most cells are negative, so a plain average would let the network ignore the few positives. The paper uses focal loss for the same reason.
- **Regression:** 1 − IoU between predicted and target distances, on the weighted cells only. Both boxes share the same anchor point, so IoU can be computed straight from (l, t, r, b).

```python
def iou_ltrb(pred, target, eps=1.0):
    pred_area = (pred[:, 0] + pred[:, 2]) * (pred[:, 1] + pred[:, 3])
    tgt_area = (target[:, 0] + target[:, 2]) * (target[:, 1] + target[:, 3])
    w_int = torch.min(pred[:, 0], target[:, 0]) + torch.min(pred[:, 2], target[:, 2])
    h_int = torch.min(pred[:, 1], target[:, 1]) + torch.min(pred[:, 3], target[:, 3])
    inter = w_int.clamp(min=0) * h_int.clamp(min=0)
    return (inter + eps) / (pred_area + tgt_area - inter + eps)
```

Total loss = classification loss + regression loss (both weights 1 in `fear_loss.yaml`). To add the paper's triplet loss later, see the dual-template exercise below.

### 4. The loop

The official code wraps this in PyTorch Lightning and Hydra. Underneath it is an ordinary loop:

```python
model = MiniFEAR(pretrained=True)
opt = torch.optim.Adam(model.parameters(), lr=1e-4)
for epoch in range(num_epochs):
    for template, search, boxes in loader:          # [B,3,128,128], [B,3,256,256], [B,4]
        cls, reg = model(template, search)
        loss, _, _ = fear_loss(cls, reg, *encode_targets(boxes))
        opt.zero_grad()
        loss.backward()
        opt.step()
    # validate: decode the best box and report mean IoU; lower the LR when it plateaus
```

The official settings: Adam, learning rate 1×10⁻⁴ (4×10⁻⁴ at batch 512 in the paper), learning rate halved after 10 epochs with no IoU gain, 100–150 epochs. Track validation mean IoU, not only the loss: a falling loss with flat IoU usually means the labels or crop coordinates are wrong.

**What to expect from the companion file.** With synthetic "moving square" pairs, `python mini_fear.py train --steps 300` took about 6 minutes on a 2-core CPU. Validation IoU rose from 0 to about 0.6 by step 25 and to 0.88–0.90 by step 250. The trained model then tracked a 60-frame synthetic video with mean IoU 0.86 and never lost the object (lowest IoU 0.81). Real video is much harder. Expect to need a pretrained backbone, GOT-10k and a GPU.

## Inference: the tracking loop

At run time the network is only half the work. The other half is cropping, mapping coordinates back to the frame, and a few penalties that stop the box from jumping. This is `FEARTracker` and `base_tracker.Tracker` in the repo.

**`initialize(frame, box)`, run once**

1. Crop the template (box + 20% per side → 128×128).
2. Run backbone + neck **once** and cache the template features `[1, C, 8, 8]`. They are reused on every later frame, which is a large part of why Siamese trackers are fast.

**`update(frame)`, run on every frame**

1. Crop the search region around the **previous** box (box + 200% per side → 256×256). Remember the crop's position and size in the frame.
2. `model.track(template_feats, search)` returns the score map and distance map.
3. Re-score the map (official code, `_confidence_postprocess`):
   - **Scale and ratio penalty:** lower the score of cells whose box size or aspect ratio differs a lot from the previous box (`penalty_k: 0.062`).
   - **Cosine window:** blend the scores with a Hanning window that peaks at the centre (`window_influence: 0.38`). Objects rarely jump far between frames.
4. Take the best cell and decode its box in crop pixels.
5. Map it back to frame pixels: scale by crop size / 256 and add the crop's top-left corner (`_rescale_bbox`).
6. Smooth the size: mix the new width and height with the previous ones, weighted by penalty × score × `lr: 0.765` (`_smooth_size`).
7. Clamp the box to the image and store it for the next frame.

```python
@torch.no_grad()
def update(self, frame):
    crop, ctx = extended_crop(frame, self.box, 256, 2.0)        # ctx = crop's x, y, w, h in the frame
    cls, reg = self.model.track(self.template_feats, to_tensor(crop))
    box, score = decode(cls, reg, self.window, self.window_influence)
    bx, by, bw, bh = box[0].numpy()
    sx, sy = ctx[2] / 256, ctx[3] / 256
    cx, cy = ctx[0] + (bx + bw / 2) * sx, ctx[1] + (by + bh / 2) * sy
    lr = self.size_lr * float(score)
    w = (1 - lr) * self.box[2] + lr * bw * sx
    h = (1 - lr) * self.box[3] + lr * bh * sy
    self.box = np.array([cx - w / 2, cy - h / 2, w, h])
    return self.box, float(score)
```

The companion file's tracker keeps the cosine window and size smoothing. It leaves out the scale and ratio penalty, so add that as an exercise. Note that the official crop is **not** square-preserving. It resizes the enlarged box straight to 256×256, which stretches the image, and it maps back with separate x and y scales. The companion file does the same, so the two are comparable.

With the dual template from the paper, the loop gains one step. Every 70 frames, compare candidate frames with the blended template using cosine similarity, and replace the dynamic template features with the best one. The template features then become (1 − w) × static + w × dynamic.

## Practice plan

Work through these in order. Each step ends with something you can run or check.

**Week 1: the paper**

- [ ] Pass 1 of the paper. Write FEAR's idea in two sentences.
- [ ] Read SiamFC, then skim Ocean's method section.
- [ ] Pass 2: redraw Figure 1 with every tensor shape from the shapes table.
- [ ] Answer the five questions at the end of the paper section.

**Week 2: the companion file**

- [ ] `pip install torch torchvision opencv-python-headless`, then `python mini_fear.py selftest`. Check the printed shapes against the shapes table.
- [ ] `python mini_fear.py train --steps 300` on the synthetic moving-square data. Watch the validation IoU rise.
- [ ] Break things on purpose: drop the regression weights, swap left and right in `encode_targets`, or remove the random search shift. Predict what happens, then run it.

**Week 3: the official repository**

- [ ] Pass 3: read the code in the map's order, next to the paper.
- [ ] Run `demo_video.py` on `assets/test.mp4` with the released checkpoint (Python 3.7 environment from the README; change `.cuda()` to `.cpu()` if you have no GPU).
- [ ] Put a breakpoint in `MobileCorrelation.forward` and check that `s` has 64 channels.

**Week 4 and later: extend it**

- [ ] Add the scale and ratio penalty to `MiniFEARTracker` (copy `_confidence_postprocess`).
- [ ] Write a `torch.utils.data.Dataset` that reads GOT-10k into template/search pairs, then train with `pretrained=True`.
- [ ] Add the dual template: a learnable `w` in `nn.Parameter`, a sampled third frame during training, and a triplet loss on average-pooled embeddings with weight 0.5.
- [ ] Export with `torch.onnx.export` or CoreML and time it on your own device.

**Signs you understand it**

- You can explain why the correlation has exactly 64 channels and the score map is 16×16.
- You can trace one pixel of the output score map back to a 16×16-pixel area of the search crop and then to the frame.
- You can say which three things in the public code differ from the paper.

## Sources

- <a href="https://arxiv.org/abs/2112.07957" target="_blank" rel="noopener">FEAR paper, arXiv 2112.07957</a> (<a href="https://arxiv.org/pdf/2112.07957v2" target="_blank" rel="noopener">PDF v2</a>)
- [PinataFarms/FEARTracker](https://github.com/PinataFarms/FEARTracker), read in full for this guide
