# Module 2: Turn the architecture into a specification

## By the end, you will be able to

- Trace the **[network architecture](#network-architecture)** from the two input crops to the predictions.
- Explain how the **[static and dynamic templates](#static-and-dynamic-template-matching)** work together.
- Explain how the **[similarity module](#similarity-module)** scores a candidate frame.
- Explain how **[pixel-wise fusion](#how-pixel-wise-fusion-works)** turns matches into features for the prediction heads.
- Label **[template and search tensors](#the-shape-ledger)**.
- Derive **[correlation channels](#derive-the-shapes)** from spatial dimensions.
- Record which feature is **[cached](#cached-state)** during tracking.

---

## Network architecture

### The idea behind the network

Imagine tracking a cyclist. In the first frame, a bounding box tells the tracker
which cyclist to follow. FEAR saves a small crop around that cyclist as a
**template**. In the next frame, it takes a larger **search crop** around the last
known position. The extra space gives the cyclist room to move between frames.

FEAR is a **Siamese tracker** because it applies the same encoder weights to
both crops. The encoder describes the template and search locations using the
same learned features, so a dot product can measure how similar two locations
are. A template feature might respond to part of the wheel or the rider's
clothing. Comparing each template location with the whole search grid gives
the prediction heads several clues about where the cyclist has moved. Fusion
also preserves the search features so the heads can use the current frame's
appearance when estimating the box edges.

---

### How one tracking update works

This walkthrough follows the course model's static-template path.

1. **Get the two feature maps.** Encode the first-frame template once and keep
   its features. For each new frame, crop around the previous box and encode
   that search crop with the same backbone and neck.
2. **Find matching regions.** Compare every template feature location with
   every search feature location. At each search cell, collect the similarity
   scores and combine them with that cell's search features.
3. **Choose a location and decode its box.** The classification head scores
   the search cells. The tracker picks the highest-ranked cell and uses that
   cell's four regression distances to place the edges. For example, a cell
   at `(80, 96)` with left, top, right, and bottom distances `(12, 8, 20, 16)`
   gives corners `(68, 88)` and `(100, 112)` in search-crop pixels.
4. **Return to frame coordinates.** Scale and shift the box back into the
   original frame. The resulting position guides the search crop on the next
   frame. [Module 5 walks through the tracker loop](../05-tracker/index.md#the-tracker-loop).

---

### Layers in the architecture

1. **Shared backbone.** The course model uses MobileNetV2 to extract features at
   stride 16. FEAR-XS uses FBNet. A single set of weights encodes both crops,
   producing an `8 × 8` template grid and a `16 × 16` search grid.
2. **Shared neck.** A `1 × 1` convolution and normalization give each grid cell
   a 128-channel feature vector in the course model. The grid sizes stay the same.
3. **Pixel-wise fusion.** Each prediction branch has its own fusion block. It
   encodes the search features, compares each template location with every search
   location using dot products, then concatenates the resulting similarity maps
   with the encoded search features and mixes the channels.
4. **Prediction heads.** Each branch uses two `3 × 3` separable convolution
   blocks and a final prediction layer. At every search cell, the classification
   head produces one target logit and the regression head predicts four positive
   distances to the box edges in search-crop pixels.

<iframe src="images/fear-network.html" title="Zoomable FEAR network architecture" height="592" style="width: 100%; border: 0;"></iframe>

[Open the diagram on its own](images/fear-network.html) · <a href="https://arxiv.org/pdf/2112.07957v2#page=5" target="_blank" rel="noopener">Original figure in the FEAR paper</a>

The diagram uses `C` for the feature channel count. Figure 2 shows 256 channels,
and the course model uses 128.

---

### Static and dynamic template matching

Imagine the cyclist starts side-on and then turns toward the camera. The side
view is a useful reference because the box in the first frame was given to the
tracker. A clear front view is useful too because it looks more like what the
tracker will see next. The paper keeps the first view as the **static template**
and saves a good later view as the **dynamic template**.

**How the two views become one.** Both crops pass through the same encoder.
For each cell and channel, FEAR takes a weighted average of the two feature
values. It learns one number `w` during training and uses that number across
the whole feature map. Equation 1 gives the blend as
`(1 − w) × static + w × dynamic`. If one static feature is `8`, the matching
dynamic feature is `4`, and `w` is `0.25`, the mixed value is `0.75 × 8 + 0.25 × 4 = 7`.
The blend keeps the same `8 × 8` grid and becomes the template input to both
fusion blocks. <a href="https://arxiv.org/pdf/2112.07957v2#page=6" target="_blank" rel="noopener">Paper §3.1, Equation 1</a>

<iframe src="images/dynamic-template-update.html" title="Zoomable dynamic template update and similarity module diagram" height="624" style="width: 100%; border: 0;"></iframe>

[Open the redraw on its own](images/dynamic-template-update.html)

![Original FEAR Figure 3 showing the dynamic template update on the left and the similarity module on the right.](images/figure-3-original.png)

*Original Figure 3 from the FEAR paper.* [Open the full-size image](images/figure-3-original.png) · <a href="https://arxiv.org/pdf/2112.07957v2#page=7" target="_blank" rel="noopener">Paper §3.1, Figure 3</a>

---

#### Dynamic template update

Panel A answers **Which frame should become the next dynamic template?**

1. **Track a group of frames.** For each frame, FEAR predicts where the cyclist
   is and computes one similarity score with the module in Panel B.
2. **Pick the best frame.** In the paper's example, three candidate frames score
   `0.7`, `0.9`, and `0.5`. The middle one wins because `0.9` is the highest.
3. **Crop and save.** FEAR takes the winning frame and crops around the box it
   predicted in that frame. It encodes the crop and saves the result as the
   dynamic template for the next group. The first-frame template stays fixed.

FEAR repeats this selection every `N` frames, where `N` is the update interval.
It changes the saved reference while the encoder weights stay fixed during
tracking.

<div class="quiz"><p>The three candidate frames score 0.7, 0.9, and 0.5. Which crop refreshes the dynamic template?</p><label><input type="radio" name="m2q2">The first candidate because it anchors the tracker</label><label><input type="radio" name="m2q2" data-correct>The crop around the second candidate’s predicted box</label><label><input type="radio" name="m2q2">The crop around the most recent candidate’s predicted box</label><button type="button" class="quiz-check" data-explanation="The second candidate has the highest cosine similarity. The original first-frame template stays fixed.">Check answer</button><p class="quiz-result" role="status"></p></div>

---

#### Similarity module

Panel B answers **How does FEAR get one similarity score for a whole frame?**
The search crop contains both the cyclist and the area around them. The module
uses the classification scores to give likely cyclist cells more influence.

1. **Summarize the search crop.** The search feature grid and classification
   score grid line up cell by cell. For each feature channel, take a
   **weighted average** across the grid, using the classification scores as
   weights. In a tiny example, a likely cyclist cell with value `8` and weight
   `0.9` contributes more than a background cell with value `2` and weight
   `0.1`. Their weighted average is `0.9 × 8 + 0.1 × 2 = 7.4`.
2. **Summarize the blended template.** Average all its cells equally for each
   channel. After averaging, the search and template summaries each have one
   number per feature channel.
3. **Compare the summaries.** Treat these lists of numbers as vectors.
   **Cosine similarity** is higher when the two vectors point in more nearly
   the same direction. This produces the single frame score used in Panel A.
   <a href="https://arxiv.org/pdf/2112.07957v2#page=6" target="_blank" rel="noopener">Paper §3.1, similarity module</a>

<div class="quiz"><p>What role do classification scores play inside the similarity module?</p><label><input type="radio" name="m2q4">They decide which of the two template views to keep</label><label><input type="radio" name="m2q4" data-correct>They give likely target cells more influence on the search summary</label><label><input type="radio" name="m2q4">They set the size of the predicted bounding box</label><button type="button" class="quiz-check" data-explanation="The module uses one classification score per cell to weight that cell’s search features before comparing the summaries.">Check answer</button><p class="quiz-result" role="status"></p></div>

During training, the paper also gives the model examples of the target and of
background without the target. The **triplet loss** teaches the feature
summaries for the template and target crop to be closer than the summaries for
the template and background crop. The course tracker uses the static template
throughout the video. [Module 3 shows the blend in PyTorch](../03-forward-pass/index.md#where-the-dual-template-fits).
<a href="https://arxiv.org/pdf/2112.07957v2#page=8" target="_blank" rel="noopener">Paper §3.2, Equation 2</a>

---

### How pixel-wise fusion works

Imagine looking for familiar parts of the cyclist in the search crop. A piece
of the template might match the rider's shirt in one spot, while another
piece matches a wheel nearby. The fusion block gives the network both kinds
of information at each search cell. It keeps **how well the template parts
match here** alongside **what this part of the current frame looks like**.
Here, *pixel-wise* means locations in the encoder's feature grids.

1. **Prepare the search grid.** The paper uses a `3 × 3` convolution followed by
   normalization and ReLU. This lets a search cell's description include clues
   from nearby cells.
2. **Compare each pair of cells.** At every template cell and every search cell,
   the encoder supplies a list of feature numbers. Multiply corresponding
   entries and add the results. This is a **dot product**. One template cell
   gets one full map of match scores over the search grid.
3. **Join the match scores and search features.** At each search cell, put the
   scores alongside the prepared search feature numbers. This joining operation
   is called **concatenation**. The paper then uses a `1 × 1` convolution,
   normalization, and ReLU to mix those numbers at each cell, keeping the
   search grid in place. <a href="https://arxiv.org/pdf/2112.07957v2#page=7" target="_blank" rel="noopener">Paper §3.1, Figure 4</a>

Here is a tiny example with two template cells, three search cells, and two
feature numbers per cell. Each table entry is one dot product.

| Template feature vector | Search A `[3, 4]` | Search B `[1, 5]` | Search C `[2, 0]` |
| --- | ---: | ---: | ---: |
| `[2, 1]` | 10 | 7 | 4 |
| `[0, 2]` | 8 | 10 | 0 |

For the first template cell at Search A, the calculation is `2 × 3 + 1 × 4 = 10`.
Read down the Search B column to find its two match scores, `7` and `10`.
Putting them beside its search features `[1, 5]` gives `[1, 5, 7, 10]` at that
cell before the final mixer. In the actual tracker, both prediction branches
have their own fusion block. One branch uses the fused features to score where
the object is and the other predicts how far its box edges are from each cell.
[See the fusion diagram and implementation in Module 3](../03-forward-pass/index.md#pixel-wise-fusion).

<div class="quiz"><p>What enters the final mixer at Search B in the example?</p><label><input type="radio" name="m2q3">Only the two match scores, [7, 10]</label><label><input type="radio" name="m2q3">Only the two search features, [1, 5]</label><label><input type="radio" name="m2q3" data-correct>The two search features and both match scores, [1, 5, 7, 10]</label><button type="button" class="quiz-check" data-explanation="Concatenation gives the mixer both the search features and the match scores at the same location.">Check answer</button><p class="quiz-result" role="status"></p></div>

---

## The shape ledger

The template crop is `[B, 3, 128, 128]` and the search crop is `[B, 3, 256, 256]`.
At stride 16, their feature maps are `[B, C, 8, 8]` and `[B, C, 16, 16]`.

## Derive the shapes

The toy table has one row per template cell and one column per search cell.
The real template has `8 × 8 = 64` cells and the real search grid has
`16 × 16 = 256` cells. The same comparison table therefore has `64` rows and
`256` columns. Fold each row back into a `16 × 16` map, then stack all 64 maps
to get `[B, 64, 16, 16]` for a batch of `B` crop pairs. The paper computes the
table with one matrix multiplication. <a href="https://arxiv.org/pdf/2112.07957v2#page=20" target="_blank" rel="noopener">Paper Appendix B.1, Equation 6</a>

## Cached state

The course tracker computes static template features once. Each update encodes
the new search crop and uses that same cached map to find the target.

---

## Exercise

Draw the network on paper. Put a shape and unit beside every arrow. Explain why
the correlation is `[B, 64, 16, 16]` before opening the implementation.
Then replace Search B in the toy table with `[2, 2]`. Calculate its two match
scores and write the four values that enter its final mixer.

## Checkpoint

<div class="quiz"><p>Why are there 64 correlation channels?</p><label><input type="radio" name="m2q1" data-correct>The template has 8 × 8 feature locations</label><label><input type="radio" name="m2q1">The search image has 64 channels</label><label><input type="radio" name="m2q1">The batch size is 64</label><button type="button" class="quiz-check" data-explanation="Each template location becomes one similarity channel, and 8 × 8 equals 64.">Check answer</button><p class="quiz-result" role="status"></p></div>

Next: [Module 3](../03-forward-pass/index.md).
