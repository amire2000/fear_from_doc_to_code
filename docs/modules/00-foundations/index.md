# Module 0: PyTorch foundations

## By the end, you will be able to

- Read **[tensor shapes](#tensor-shapes)** such as `[B, C, H, W]`.
- Build a **[convolutional module](#a-first-module)** for both tracker crops.
- Prepare features for **[correlation](#correlation-and-scores)**.
- Explain the **[training and tracking modes](#training-and-tracking-modes)**.
- Find a runnable example for each operation in the **[PyTorch API map](#pytorch-api-map)**.
- Run the [foundation example](#try-it) before implementing FEAR.

---

## PyTorch API map

| Stage | PyTorch APIs | What you use them for |
| --- | --- | --- |
| [Prepare images and batches](#tensor-shapes) | `torch.from_numpy`, `torch.tensor`, `unsqueeze`, `torch.stack` | Convert crops to tensors, add a batch axis, and assemble crop pairs. |
| [Build the shared encoder](#a-first-module) | `nn.Module`, `forward`, `nn.Sequential`, `nn.Conv2d`, `nn.GroupNorm`, `nn.ReLU` | Apply the same learned encoder to both crops. |
| [Load the backbone](#load-the-backbone) | `torchvision.models.mobilenet_v2`, `MobileNet_V2_Weights`, `nn.BatchNorm2d` | Use the course backbone and understand normalization in its pretrained layers. |
| [Compare template and search features](#correlation-and-scores) | `flatten`, `transpose`, `torch.bmm`, `unflatten`, `view`, `torch.cat` | Compare locations, restore the search grid, and join features. |
| [Predict scores and boxes](#predict-scores-and-boxes) | `nn.Conv2d`, `nn.Parameter`, `torch.exp`, `sigmoid` | Produce one logit and four positive box distances per search cell. |
| [Build training targets](#build-training-targets) | `torch.arange`, `torch.meshgrid`, `torch.stack`, `min`, `floor`, `abs`, `float`, broadcasting, boolean masks | Construct the coordinate grid and identify training cells. |
| [Compute losses](#compute-losses) | `nn.functional.binary_cross_entropy_with_logits`, `permute`, `reshape`, `torch.min`, `clamp`, `mean`, `sum` | Compute classification and box losses. |
| [Train and validate](#training-and-tracking-modes) | `model.parameters()`, `torch.optim.Adam`, `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`, `model.train()`, `model.eval()`, `torch.no_grad()` | Update weights and run validation. |
| [Track across frames](#track-across-frames) | `torch.hann_window`, `torch.outer`, `flatten`, `argmax`, `max`, tensor indexing, `torch.stack` | Apply a spatial window, find the best search cell, and decode its box. |
| [Test and save](#test-and-save) | `torch.rand`, `torch.randn`, `torch.manual_seed`, `torch.testing.assert_close`, `torch.isfinite`, `model.state_dict()`, `torch.save` | Check values and save trained weights. |
| [Blend and compare templates](#blend-and-compare-templates) | `torch.lerp`, `nn.functional.cosine_similarity` | Explore the operations used in FEAR's dynamic-template path. |

Run the examples within each stage in order in a Python session. Start each
stage with its setup block. The small inputs make it possible to predict the
result before running the example.

---

## Tensor shapes

Images in this course use `[batch, channels, height, width]`. A batch of two
128 × 128 RGB images has shape `[2, 3, 128, 128]`. A raw RGB crop normally
arrives with channels last, as `[H, W, 3]`. The companion also scales and
normalizes the pixel values before passing the crop to its encoder.

```python
import numpy as np
import torch

crop = np.zeros((4, 6, 3), dtype=np.uint8)
```

### `torch.from_numpy`

Create a tensor from the crop array. The tensor and array share memory.

```python
pixels = torch.from_numpy(crop)
assert pixels.shape == (4, 6, 3)
```

### `torch.tensor`

Create a tensor from values you know, such as one box in `(x, y, width, height)`
format.

```python
box = torch.tensor([1., 1., 3., 2.])
assert box.shape == (4,)
```

### `unsqueeze`

Insert an axis of length one. Move RGB channels to the front with
[`permute`](#permute), then add the batch axis.

```python
image = pixels.permute(2, 0, 1)
batch = image.unsqueeze(0)
assert batch.shape == (1, 3, 4, 6)
```

### `torch.stack`

Create a **new** axis from tensors of the same shape. Stack template crops
together and search crops together because the two crop types have different
spatial sizes.

```python
images = torch.stack((image, image), dim=0)
assert images.shape == (2, 3, 4, 6)
```

---

## A first module

Use the same encoder instance for the template and search crops so that both
passes use the same weights.

```python
import torch
from torch import nn

template_crop = torch.zeros(1, 3, 128, 128)
search_crop = torch.zeros(1, 3, 256, 256)
```

### `nn.Module`

Subclass `nn.Module` to register layers and their parameters.

```python
class Encoder(nn.Module):
    """Encode an RGB crop with one downsampling layer."""

    def __init__(self):
        """Register the convolution so the optimizer can find it."""
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1)

    def forward(self, crop):
        """Return the feature grid for one crop batch."""
        return self.conv(crop)


encoder = Encoder()
assert dict(encoder.named_parameters())["conv.weight"] is encoder.conv.weight
```

### `forward`

Define the computation in `forward`. Call the module as `encoder(crop)` to run
that computation through PyTorch's module interface.

```python
template = encoder(template_crop)
search = encoder(search_crop)
assert template.shape == (1, 8, 64, 64)
assert search.shape == (1, 8, 128, 128)
```

### `nn.Conv2d`

A `3 × 3` convolution reads a local neighborhood. Here, setting `groups=3`
filters the three input channels independently. A following `1 × 1` convolution
mixes them into eight output channels.

```python
depthwise = nn.Conv2d(3, 3, kernel_size=3, padding=1, groups=3)
pointwise = nn.Conv2d(3, 8, kernel_size=1)
assert pointwise(depthwise(template_crop)).shape == (1, 8, 128, 128)
```

### `nn.GroupNorm`

Normalize channels in groups for each input example. With two groups and eight
channels, each group contains four channels.

```python
norm = nn.GroupNorm(num_groups=2, num_channels=8)
assert norm(template).shape == template.shape
```

### `nn.ReLU`

Replace negative activations with zero and keep positive activations.

```python
activation = nn.ReLU()
assert activation(torch.tensor([-2., 0., 3.])).tolist() == [0., 0., 3.]
```

### `nn.Sequential`

Pass the output of each layer into the next. This toy block keeps the spatial
size because both convolutions use stride 1.

```python
block = nn.Sequential(depthwise, pointwise, norm, activation)
assert block(template_crop).shape == (1, 8, 128, 128)
```

---

## Load the backbone

```python
import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
```

### `torchvision.models.mobilenet_v2`

Keep the first 14 feature blocks for the course's stride-16 backbone.
`weights=None` runs with initialized weights and requires no download.

```python
backbone = mobilenet_v2(weights=None).features[:14].eval()
with torch.no_grad():
    assert backbone(torch.zeros(1, 3, 128, 128)).shape == (1, 96, 8, 8)
```

### `MobileNet_V2_Weights`

Select a particular pretrained checkpoint with the weights enum. Naming the
checkpoint locally requires no download. Passing it as `weights=weights` to the
model builder loads the checkpoint and may download it.

```python
weights = MobileNet_V2_Weights.IMAGENET1K_V1
assert weights.name == "IMAGENET1K_V1"
```

### `nn.BatchNorm2d`

Normalize each channel using batch statistics during training and, by default,
stored running statistics during evaluation.

```python
batch_norm = nn.BatchNorm2d(3)
feature_batch = torch.full((2, 3, 4, 4), 5.)
batch_norm.train()
training_output = batch_norm(feature_batch)
batch_norm.eval()
evaluation_output = batch_norm(feature_batch)
assert not torch.allclose(training_output, evaluation_output)
```

---

## Correlation and scores

Follow the axes before looking at matrix multiplication. `C` is the feature
channel count, `T` is the number of template locations, and `S` is the number of
search locations.

```mermaid
---
config:
  flowchart:
    useMaxWidth: false
    nodeSpacing: 24
    rankSpacing: 24
---
flowchart LR
    accTitle: Tensor shapes through pixel-wise fusion
    accDescr: The template becomes rows and the search grid becomes columns for batched dot products. Restoring the search grid lets the similarity maps join the original search features along the channel axis.
    T["Template grid<br/>B × C × Ht × Wt"] --> TR["Template rows<br/>B × T × C"]
    S["Search grid<br/>B × C × Hs × Ws"] --> SC["Search columns<br/>B × C × S"]
    TR --> M["Batched dot products<br/>B × T × S"]
    SC --> M
    M --> G["Restore search grid<br/>B × T × Hs × Ws"]
    G --> J["Join channels<br/>B × (C + T) × Hs × Ws"]
    S --> J
```

Use one template location with feature vector `[2, 1]` and two search
locations with feature vectors `[3, 4]` and `[1, 5]`.

```python
import torch

template = torch.tensor([[[[2.]], [[1.]]]])
search = torch.tensor([[[[3., 1.]], [[4., 5.]]]])
```

### `flatten`

Combine height and width into one location axis.

```python
template_flat = template.flatten(2)
search_columns = search.flatten(2)
assert search_columns.shape == (1, 2, 2)
```

### `transpose`

Swap the channel and location axes so each template location becomes a row.

```python
template_rows = template_flat.transpose(1, 2)
assert template_rows.tolist() == [[[2., 1.]]]
```

### `torch.bmm`

Multiply the template rows by the search columns for each item in the batch.
The first dot product is `2 × 3 + 1 × 4 = 10`, and the second is `7`.

```python
similarity = torch.bmm(template_rows, search_columns)
assert similarity.tolist() == [[[10., 7.]]]
```

### `unflatten`

Split the search-location axis back into search height and width.

```python
similarity_grid = similarity.unflatten(2, search.shape[-2:])
assert similarity_grid.shape == (1, 1, 1, 2)
```

### `view`

Specify the entire new shape for a tensor with a compatible memory layout.
`-1` lets PyTorch infer the number of correlation channels.

```python
grid_view = similarity.view(search.shape[0], -1, *search.shape[-2:])
torch.testing.assert_close(grid_view, similarity_grid)
```

### `torch.cat`

Join on an **existing** axis. Here the two search-feature channels and the one
similarity channel become three channels on the same spatial grid.

```python
fused = torch.cat((search, similarity_grid), dim=1)
assert fused.shape == (1, 3, 1, 2)
```

---

## Predict scores and boxes

Use separate heads on the search grid. Each cell gets one classification
logit and four distances, ordered left, top, right, bottom.

```python
import torch
from torch import nn

features = torch.ones(1, 8, 2, 2)
```

### `nn.Conv2d` for prediction heads

Use the output channel count to choose the number of predictions per cell.

```python
logits = nn.Conv2d(8, 1, kernel_size=1)(features)
raw_box = nn.Conv2d(8, 4, kernel_size=1)(features)
assert logits.shape == (1, 1, 2, 2)
assert raw_box.shape == (1, 4, 2, 2)
```

### `nn.Parameter`

Make the scale and per-side bias learnable. Attaching a parameter to an
`nn.Module` registers it with the model.

```python
calibration = nn.Module()
calibration.scale = nn.Parameter(torch.tensor(0.1))
calibration.bias = nn.Parameter(torch.ones(1, 4, 1, 1))
assert set(dict(calibration.named_parameters())) == {"scale", "bias"}
```

### `torch.exp`

Turn the calibrated box outputs into positive distances.

```python
distances = torch.exp(calibration.scale * raw_box + calibration.bias)
assert (distances > 0).all()
```

### `sigmoid`

Convert logits into scores between 0 and 1 for decoding. Feed raw logits into
the classification loss.

```python
scores = torch.tensor([-1., 0., 1.]).sigmoid()
assert scores[0] < scores[1] < scores[2]
assert scores[1].item() == 0.5
```

---

## Build training targets

Use a two-by-two search grid with cell coordinates `4` and `12` on each axis.
The known box has left and top edges at `2` and right and bottom edges at `10`.

```python
import torch

left, top, right, bottom = 2., 2., 10., 10.
```

### `torch.arange`

Generate the cell-centre coordinates, eight pixels apart.

```python
axis = 4 + 8 * torch.arange(2)
assert axis.tolist() == [4, 12]
```

### `torch.meshgrid`

Build one grid for rows and one for columns. With `indexing="ij"`, the first
input varies along the row axis.

```python
gy, gx = torch.meshgrid(axis, axis, indexing="ij")
assert gy.tolist() == [[4, 4], [12, 12]]
assert gx.tolist() == [[4, 12], [4, 12]]
```

### Broadcasting

Subtract each scalar edge from the entire coordinate grid. PyTorch applies the
scalar to every cell.

```python
left_distance = gx - left
assert left_distance.tolist() == [[2., 10.], [2., 10.]]
```

### `torch.stack` for box targets

Put the four distance maps on a new side axis in left, top, right, bottom order.

```python
targets = torch.stack((left_distance, gy - top, right - gx, bottom - gy))
assert targets[:, 0, 0].tolist() == [2., 2., 6., 6.]
```

### `min`

Reduce over the four box sides. The smallest distance is positive only for cells
strictly inside the box.

```python
closest_edge = targets.min(dim=0).values
assert closest_edge.tolist() == [[2., -2.], [-2., -2.]]
```

### `floor`

Round down when mapping a box centre to a grid index.

```python
centre_in_grid = torch.tensor((left + right) / 2 / 8)
assert centre_in_grid.floor().item() == 0
```

### `abs`

Take the absolute difference along each axis. Add the two differences to get the
Manhattan distance to the box-centre cell.

```python
rows, cols = torch.meshgrid(torch.arange(2), torch.arange(2), indexing="ij")
cell = centre_in_grid.floor()
distance = (rows - cell).abs() + (cols - cell).abs()
assert distance.tolist() == [[0., 1.], [1., 2.]]
```

### Boolean masks

Mark positive cells with a comparison. A mask can select values with tensor
indexing. The companion also uses a separate near-centre mask for regression.

```python
inside = closest_edge > 0
assert targets[:, inside].shape == (4, 1)
```

### `float`

Convert the boolean mask to numeric labels that the classification loss
can consume.

```python
labels = inside.float()
assert labels.tolist() == [[1., 0.], [0., 0.]]
```

---

## Compute losses

The course averages classification loss separately over foreground and
background cells. It uses `1 − IoU` for the box loss. The following examples
isolate the operations used in those calculations.

```python
import torch
from torch.nn import functional as F

logits = torch.tensor([2., -2., -1.])
labels = torch.tensor([1., 0., 0.])
box_map = torch.zeros(1, 4, 2, 2)
```

### `nn.functional.binary_cross_entropy_with_logits`

Compute binary cross-entropy directly from raw logits. Use the two masks to
give the foreground and background averages equal weight.

```python
positive = labels == 1
negative = labels == 0
foreground = F.binary_cross_entropy_with_logits(logits[positive], labels[positive])
background = F.binary_cross_entropy_with_logits(logits[negative], labels[negative])
classification_loss = 0.5 * (foreground + background)
assert 0 < classification_loss.item() < 1
```

### `permute`

Reorder the dimensions to put the four box distances last. The result has
shape `[B, H, W, 4]`.

```python
box_vectors = box_map.permute(0, 2, 3, 1)
assert box_vectors.shape == (1, 2, 2, 4)
```

### `reshape`

Make one row per cell. Unlike `view`, `reshape` can copy data when the
requested layout needs it.

```python
boxes = box_vectors.reshape(-1, 4)
assert boxes.shape == (4, 4)
```

### `torch.min`

With two input tensors, take the elementwise smaller value. To measure
intersection from a shared point, use the shorter reach on each side.

```python
overlap_sides = torch.min(torch.tensor([2., 5.]), torch.tensor([3., 4.]))
assert overlap_sides.tolist() == [2., 4.]
```

### `clamp`

Cap a negative overlap width at zero so separated boxes have no intersection.

```python
overlap_width = torch.tensor([-2., 5.]).clamp(min=0)
assert overlap_width.tolist() == [0., 5.]
```

### `mean`

Average the regression loss across selected cells.

```python
iou = torch.tensor([0.5, 1.])
regression_loss = (1 - iou).mean()
assert regression_loss.item() == 0.25
```

### `sum`

Reduce by addition. The companion uses `sum() * 0` to produce a zero loss
connected to the model output when a regression mask selects no cells.

```python
prediction = torch.tensor([1., 2.], requires_grad=True)
empty_loss = prediction.sum() * 0
assert empty_loss.item() == 0 and empty_loss.requires_grad
```

---

## Training and tracking modes

Training changes parameters in the optimizer step. Evaluation changes how
some layers behave. Gradient recording is a separate setting.

```python
import torch
from torch import nn

model = nn.Linear(1, 1, bias=False)
sample = torch.tensor([[2.]])
target = torch.tensor([[1.]])
```

### `model.parameters()`

Iterate over the weights and biases registered by the module.

```python
parameters = list(model.parameters())
assert len(parameters) == 1 and parameters[0] is model.weight
```

### `torch.optim.Adam`

Create an optimizer that tracks updates for these parameters.

```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
```

### `model.train()`

Select training behavior before running the forward pass and computing loss.

```python
model.train()
loss = (model(sample) - target).square().mean()
assert model.training
```

### `optimizer.zero_grad()`

Clear gradients from the previous step so they do not accumulate into the
next update.

```python
optimizer.zero_grad(set_to_none=True)
assert model.weight.grad is None
```

### `loss.backward()`

Use autograd to compute the gradient of the scalar loss with respect to the
model's parameters.

```python
loss.backward()
assert model.weight.grad is not None
```

### `optimizer.step()`

Apply the update using the gradients. The next training iteration starts by
computing fresh predictions and clearing the previous gradients before
backpropagation.

```python
optimizer.step()
```

### `model.eval()`

Select evaluation behavior for layers such as BatchNorm. Evaluation mode
keeps autograd available.

```python
model.eval()
assert not model.training
assert model(sample).requires_grad
```

### `torch.no_grad()`

Disable gradient recording locally when validating or computing cached
template features for tracking.

```python
with torch.no_grad():
    prediction = model(sample)
assert not prediction.requires_grad
```

---

## Track across frames

Cache the template features once. At the next frame, encode the search crop,
combine the scores with a spatial window, and pick one cell. The tiny example
uses an existing score grid and fixed distances so you can check the decoding.

```python
import torch

scores = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.8, 0.6], [0.1, 0.2, 0.3]])
distances = torch.tensor([2., 1., 4., 3.]).view(4, 1, 1).expand(4, 3, 3)
```

### `torch.hann_window`

Create one-dimensional centre weights. The endpoints are removed here as in
the companion tracker.

```python
weights = torch.hann_window(5, periodic=False)[1:-1]
torch.testing.assert_close(weights, torch.tensor([0.5, 1., 0.5]))
```

### `torch.outer`

Multiply every row weight by every column weight to form a two-dimensional
window. Blend it with the classification scores.

```python
window = torch.outer(weights, weights)
blended = 0.8 * scores + 0.2 * window
assert window[1, 1].item() == 1.
```

### `flatten` for search scores

Put all cells in one axis so you can search the complete grid at once.

```python
flat_scores = blended.flatten()
assert flat_scores.shape == (9,)
```

### `argmax`

Get the winning cell's flat **index** and convert it back to a row and column.

```python
best = flat_scores.argmax()
row, col = divmod(best.item(), blended.shape[1])
assert (row, col) == (1, 1)
```

### `max`

Get the winning **value**. Calling `max(dim=0)` returns both the value and index.

```python
confidence = flat_scores.max()
torch.testing.assert_close(confidence, blended[row, col])
```

### Tensor indexing

Select the four box distances at the winning cell. For the toy grid with
stride 8 and origin `(0, 0)`, row 1 and column 1 correspond to `(8, 8)`.

```python
left, top, right, bottom = distances[:, row, col]
x, y = 8 * col, 8 * row
```

### `torch.stack` for decoding

Collect the decoded coordinates in `(x, y, width, height)` order.

```python
decoded = torch.stack((x - left, y - top, left + right, top + bottom))
assert decoded.tolist() == [6., 7., 6., 4.]
```

---

## Test and save

Use tiny inputs with known results before training with real crops.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

model = nn.Conv2d(3, 1, kernel_size=1)
```

### `torch.manual_seed`

Seed PyTorch's random number generator for repeatable example inputs.

```python
torch.manual_seed(0)
first = torch.rand(2)
torch.manual_seed(0)
assert torch.equal(first, torch.rand(2))
```

### `torch.rand`

Draw uniform values in `[0, 1)`, useful for a synthetic crop with scaled pixels.

```python
crop = torch.rand(1, 3, 4, 4)
assert crop.shape == (1, 3, 4, 4)
```

### `torch.randn`

Draw samples from a standard normal distribution for toy feature maps.

```python
features = torch.randn(1, 8, 2, 2)
assert features.shape == (1, 8, 2, 2)
```

### `torch.testing.assert_close`

Compare values and shapes with numerical tolerances appropriate for floats.

```python
torch.testing.assert_close(torch.tensor([0.1]) + 0.2, torch.tensor([0.3]))
```

### `torch.isfinite`

Check for NaN or infinity in a model output.

```python
assert torch.isfinite(model(crop)).all()
```

### `model.state_dict()`

Collect the model's named parameters and persistent buffers for a checkpoint.

```python
state = model.state_dict()
assert set(state) == {"weight", "bias"}
```

### `torch.save`

Write the state dictionary to disk. A temporary directory keeps this example
from overwriting a course checkpoint.

```python
with TemporaryDirectory() as directory:
    checkpoint = Path(directory) / "tracker.pt"
    torch.save(state, checkpoint)
    assert checkpoint.is_file()
```

---

## Blend and compare templates

These operations illustrate the dynamic-template path discussed in Module 3.

```python
import torch
from torch.nn import functional as F

static_features = torch.tensor([1., 0.])
dynamic_features = torch.tensor([0., 1.])
```

### `torch.lerp`

Blend the static and dynamic features. A weight of zero selects the static
features, and a weight of one selects the dynamic features.

```python
mixed = torch.lerp(static_features, dynamic_features, 0.25)
torch.testing.assert_close(mixed, torch.tensor([0.75, 0.25]))
```

### `nn.functional.cosine_similarity`

Compare feature directions. The two example vectors are perpendicular, so their
cosine similarity is zero.

```python
similarity = F.cosine_similarity(static_features, dynamic_features, dim=0)
assert similarity.item() == 0.
```

---

## Try it

```bash
uv run python examples/00-foundations/tensor_shapes.py
```

## Exercise

In the [encoder example](#forward), predict the output shapes with stride 1
and verify them by changing the stride in `Encoder`. Then restore stride 2
and test a second input with batch size 2. Which axis changes? In the
[correlation example](#correlation-and-scores), replace the template vector
with `[1, 0]` and predict the two dot products before checking with `torch.bmm`.

## Checkpoint

<div class="quiz"><p>Which dimension identifies the RGB channels in <code>[8, 3, 128, 128]</code>?</p><label><input type="radio" name="m0q1" data-correct>3</label><label><input type="radio" name="m0q1">8</label><label><input type="radio" name="m0q1">128</label><button type="button" class="quiz-check" data-explanation="The second dimension is the channel count.">Check answer</button><p class="quiz-result" role="status"></p></div>

<div class="quiz" role="group" aria-label="Shared weights"><p>How do you share backbone weights between the template and search crops?</p><label><input type="radio" name="m0q2">Create two separate encoders with the same layer sizes</label><label><input type="radio" name="m0q2" data-correct>Call the same encoder on both crops</label><label><input type="radio" name="m0q2">Use the same input size for both crops</label><button type="button" class="quiz-check" data-explanation="Both calls use the parameters of the same module instance.">Check answer</button><p class="quiz-result" role="status"></p></div>

<div class="quiz" role="group" aria-label="Inference gradients"><p>Which operation skips gradient recording during tracking?</p><label><input type="radio" name="m0q3">model.eval()</label><label><input type="radio" name="m0q3">optimizer.zero_grad()</label><label><input type="radio" name="m0q3" data-correct>torch.no_grad()</label><button type="button" class="quiz-check" data-explanation="No-grad mode controls autograd, while eval mode controls layer behavior.">Check answer</button><p class="quiz-result" role="status"></p></div>

[Course home](../../index.md) · [Module 1](../01-paper/index.md)
