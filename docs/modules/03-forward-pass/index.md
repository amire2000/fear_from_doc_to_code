# Module 3: Build the forward pass

## By the end, you will be able to

- Implement **[separable convolution](#building-blocks)**.
- Build the **[shared backbone and neck](#backbone-and-neck)**.
- Compute **[pixel-wise fusion](#pixel-wise-fusion)** with `torch.bmm`.
- Assemble the **[prediction heads](#prediction-heads)** and verify the model on two crops.

Read <a href="https://arxiv.org/pdf/2112.07957v2#page=5" target="_blank" rel="noopener">FEAR §3.1, Figures 2–4, and Appendix B.1</a>.
Figure 2 shows the full model. Figure 4 zooms in on the operation that compares
template and search features. Build the code blocks in order in
`fear_forward.py` at the repository root. Each block adds one piece.

---

## Building blocks

!!! quote "FEAR paper · §2"
    “depth-wise separable convolutions instead of regular ones”

A regular 3×3 convolution learns a spatial filter for each input–output channel
pair. A **depthwise** convolution learns one spatial filter per input channel.
A **pointwise** 1×1 convolution then combines those channels at each location.
With stride 1 and padding 1 on the 3×3 layer, both operations preserve height
and width. For 128 input and output channels, the two layers use 17,536
convolution weights in total, compared with 147,456 for a regular 3×3 layer
(excluding biases).

```python
import torch
from torch import nn
from torchvision.models import mobilenet_v2


def separable_conv(in_channels, out_channels):
    """Filter each channel spatially, then mix channels."""
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, 3, padding=1,
                  groups=in_channels, bias=False),
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
    )


def conv_block(in_channels, out_channels):
    """Apply a separable convolution, normalization, and ReLU."""
    return nn.Sequential(
        separable_conv(in_channels, out_channels),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(),
    )
```

---

## Backbone and neck

!!! quote "FEAR paper · §3.1"
    “a feature map of stride 16 for the template and search images”

**Stride 16** gives a feature-grid spacing of 16 crop pixels. The template crop
is 128×128, so its features land on an 8×8 grid. The 256×256 search crop yields a
16×16 grid. The paper keeps this native resolution to limit the work of the
layers that follow. Doubling both spatial dimensions would quadruple the number
of locations in each map.

FEAR-XS uses FBNet. Here, keep the first 14 feature blocks of MobileNetV2 to get
the same stride and 96 channels. The neck implements the paper’s AdjustLayer
idea by projecting 96 channels to 128 at every grid cell. This exercise
initializes weights locally and uses GroupNorm in the neck and prediction blocks.

```python
def make_encoder():
    """Build the shared stride-16 backbone and channel projection."""
    backbone = mobilenet_v2(weights=None).features[:14]
    neck = nn.Sequential(nn.Conv2d(96, 128, 1, bias=False), nn.GroupNorm(8, 128))
    return nn.Sequential(backbone, neck)
```

The course model sends both crops through the same backbone and neck. Each
prediction branch has its own fusion block and head.

<iframe src="images/shared-encoder.html" title="One encoder, two prediction branches" height="504" style="width: 100%; border: 0;"></iframe>

[Open the one encoder, two prediction branches diagram](images/shared-encoder.html).

---

## Pixel-wise fusion

!!! quote "FEAR paper · Figure 4"
    “enriched with search features via concatenation”

Start by encoding the search map with a 3×3 block. At each location in either
map, the `C` channels form a feature vector. The correlation between template
location `i` and search location `j` is the dot product of those two vectors.
This sums over channels and keeps both location axes.

| Operation | Shape with batch size `B` and `C = 128` |
| --- | --- |
| Flatten and transpose the template | `[B, 64, 128]` |
| Flatten the encoded search map | `[B, 128, 256]` |
| Multiply with `torch.bmm` | `[B, 64, 256]` |
| Restore the search grid | `[B, 64, 16, 16]` |
| Concatenate with the encoded search map | `[B, 192, 16, 16]` |
| Mix back to the working channel count | `[B, 128, 16, 16]` |

<iframe src="images/pixel-wise-fusion.html" title="Pixel-wise fusion" height="528" style="width: 100%; border: 0;"></iframe>

[Open the pixel-wise fusion diagram](images/pixel-wise-fusion.html).

For a two-channel example, a template row `[2, 1]` and a search column
`[3, 4]` produce `2 × 3 + 1 × 4 = 10`. Repeating that comparison across the
search grid fills one correlation channel.

```python
def correlate(template, search):
    """Return one search map per template location."""
    rows = template.flatten(2).transpose(1, 2)
    columns = search.flatten(2)
    return torch.bmm(rows, columns).unflatten(2, search.shape[-2:])


class PixelWiseFusion(nn.Module):
    """Combine location-wise similarity with search features."""

    def __init__(self, channels=128, template_cells=64):
        """Set up the search encoder and the post-concatenation mixer."""
        super().__init__()
        self.search_encoder = conv_block(channels, channels)
        self.mix = conv_block(channels + template_cells, channels)

    def forward(self, template, search):
        """Keep the search grid and return a fused feature map."""
        search = self.search_encoder(search)
        similarity = correlate(template, search)
        return self.mix(torch.cat((search, similarity), dim=1))
```

The paper's post-concatenation mixer is 1×1. This build follows the companion's
3×3 separable mixer. Both reduce the combined channels back to the working
width. The 3×3 variant also combines information across neighboring grid cells.

---

## Prediction heads

Section 3.1 gives both heads the same depth: two 3×3 feature blocks followed by
a prediction layer. Each grid point produces one classification logit and four
box distances. If the point is at `(100, 80)` and its distances
`(left, top, right, bottom)` are `(12, 8, 20, 16)`, the predicted corners in
search-crop pixels are `(88, 72)` and `(120, 96)`.

Use separate head and fusion instances for the two tasks. Keep the score as a
raw logit. The companion applies a learnable scale and per-side bias before
exponentiating the regression outputs to get positive distances.

```python
def make_head(out_channels, channels=128):
    """Build two feature blocks and a dense prediction layer."""
    return nn.Sequential(
        conv_block(channels, channels),
        conv_block(channels, channels),
        separable_conv(channels, out_channels),
    )


class FEARForward(nn.Module):
    """Predict scores and distances on the search grid."""

    def __init__(self):
        """Create shared features and independent prediction branches."""
        super().__init__()
        self.encoder = make_encoder()
        self.cls_fusion = PixelWiseFusion()
        self.box_fusion = PixelWiseFusion()
        self.cls_head = make_head(1)
        self.box_head = make_head(4)
        self.scale = nn.Parameter(torch.tensor(0.1))
        self.bias = nn.Parameter(torch.ones(1, 4, 1, 1))

    def forward(self, template, search):
        """Encode both crops and return raw logits and box distances."""
        template_features = self.encoder(template)
        search_features = self.encoder(search)
        logits = self.cls_head(self.cls_fusion(template_features, search_features))
        raw_box = self.box_head(self.box_fusion(template_features, search_features))
        return logits, torch.exp(self.scale * raw_box + self.bias)
```

---

## Where the dual template fits

In Figure 3 and Equation 1, the paper blends a static template feature map and a
dynamic template feature map before either fusion branch sees them. With two
encoded templates of the same shape, the forward-pass operation is
`torch.lerp(static_features, dynamic_features, weight)`, where `weight` is a
learnable scalar. A weight of 0 selects the static map and 1 selects the dynamic
map. The result still has shape `[B, 128, 8, 8]`, so neither prediction branch
needs to change. The build above uses the static-template path, as does the
released checkpoint. [Official FEAR implementation](https://github.com/PinataFarms/FEARTracker)

---

## Try it

Add this block at the bottom of your file to check the dot-product values and
the full model's output contract.

```python
if __name__ == "__main__":
    template_vector = torch.tensor([2., 1.]).reshape(1, 2, 1, 1)
    search_vectors = torch.tensor([3., 1., 4., 5.]).reshape(1, 2, 1, 2)
    torch.testing.assert_close(
        correlate(template_vector, search_vectors),
        torch.tensor([[[[10., 7.]]]]),
    )

    model = FEARForward().eval()
    with torch.no_grad():
        template = torch.rand(2, 3, 128, 128)
        search = torch.rand(2, 3, 256, 256)
        assert model.encoder(template).shape == (2, 128, 8, 8)
        assert model.encoder(search).shape == (2, 128, 16, 16)
        logits, distances = model(template, search)
        assert logits.shape == (2, 1, 16, 16)
        assert distances.shape == (2, 4, 16, 16)
        assert torch.isfinite(distances).all() and (distances > 0).all()
    print("Forward pass checks passed.")
```

```bash
uv run python fear_forward.py
```

## Exercise

Add a second template vector `[1, 0]` in a neighboring template cell. Predict
its similarity map for the two search locations before running the code. Update
the tiny correlation check and explain which axis grows. Then compare the build
with `Backbone`, `PixelWiseFusion`, `Head`, and `MiniFEAR` in `mini_fear.py`.

## Checkpoint

<div class="quiz"><p>What does the regression head represent?</p><label><input type="radio" name="m3q1" data-correct>Four distances from a grid point to the box sides</label><label><input type="radio" name="m3q1">Four class names</label><label><input type="radio" name="m3q1">One scalar for the whole image</label><button type="button" class="quiz-check" data-explanation="The four values are left, top, right, and bottom distances.">Check answer</button><p class="quiz-result" role="status"></p></div>

<div class="quiz"><p>What changes when the template feature grid grows from 8 × 8 to 10 × 10 and the search grid stays fixed?</p><label><input type="radio" name="m3q2">The search grid grows to 20 × 20</label><label><input type="radio" name="m3q2" data-correct>The correlation map grows from 64 to 100 channels</label><label><input type="radio" name="m3q2">The box head predicts 100 distances per cell</label><button type="button" class="quiz-check" data-explanation="Every template location contributes one correlation channel. The fusion mixer must accept the new channel count.">Check answer</button><p class="quiz-result" role="status"></p></div>

<div class="quiz"><p>Which operation changes the neck output from 96 to 128 channels while keeping the feature grid?</p><label><input type="radio" name="m3q3">Flattening the spatial axes</label><label><input type="radio" name="m3q3">Doubling the stride</label><label><input type="radio" name="m3q3" data-correct>A 1 × 1 convolution with 128 output channels</label><button type="button" class="quiz-check" data-explanation="A stride-1 pointwise convolution projects the channel vector at each grid location.">Check answer</button><p class="quiz-result" role="status"></p></div>

[Module 2](../02-spec/index.md) · [Module 4](../04-training/index.md)
