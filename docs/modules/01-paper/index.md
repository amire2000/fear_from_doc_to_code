# Module 1: Read the paper for its claims

## By the end, you will be able to

- Build a **[literature search](#how-to-find-papers-like-fear)** from a tracking problem.
- Use **[three-pass reading](#three-pass-reading)** to extract a method and break it into implementation steps.
- Separate a **[claim from its evidence](#claims-and-evidence)**.
- Explain why FEAR targets speed, accuracy, and energy together.

---

## What this kind of research paper does

A computer vision methods paper defines a task, proposes a method, and tests
it against existing approaches. The abstract and introduction summarize the
problem and contributions. The method explains what the system computes. The
experiments report how well it works, under which conditions, and which parts
contribute to the result. The appendix and released code can fill in details
needed for implementation.

FEAR studies **single-object tracking**. Given the location of one object in the
first video frame, the tracker predicts its bounding box in later frames. The
authors ask how to do this accurately while keeping inference fast and energy
use low enough for a phone. Start with the abstract and Figure 2. <a href="https://arxiv.org/pdf/2112.07957v2" target="_blank" rel="noopener">FEAR paper PDF</a> · <a href="https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/6990_ECCV_2022_paper.php" target="_blank" rel="noopener">ECCV 2022 paper page</a>

---

## How to find papers like FEAR

1. **Start with the task and a constraint.** Search Google Scholar or arXiv for
   `single-object tracking mobile real-time`. If the results are broad, add a
   method term such as `Siamese` or a metric such as `energy consumption`.
2. **Screen the abstract and one results table.** Check that the paper follows
   one designated object through video. For mobile efficiency, look for the
   device used, how speed was measured, and whether energy was measured too.
   For an implementation project, check for an architecture figure, a method
   section, and an author-linked code repository.
3. **Follow citations in both directions.** Read FEAR's references for earlier
   methods and comparison trackers such as LightTrack. Search the exact FEAR
   title in Scholar and use **Cited by** to find later work or **Related
   articles** to find similar work. Open the proceedings or arXiv record to
   confirm the title, authors, and version. [Google Scholar search guide](https://scholar.google.com/intl/en/scholar/help.html) · <a href="https://arxiv.org/abs/2112.07957" target="_blank" rel="noopener">FEAR arXiv record</a>

---

## Three-pass reading

### Pass 1 — Explain the problem and the idea

Read the abstract, introduction, Figure 2, and conclusion. Write three short
answers in your own words. What goes in and comes out? What does the paper
change? Which result would support the change? For FEAR, a small template crop
shows what to look for and a larger search crop shows where to look. The tracker
compares their features and predicts where the target is and how big its box
should be. The authors add pixel-wise fusion and a template that can adapt as
the target changes appearance. <a href="https://arxiv.org/pdf/2112.07957v2#page=5" target="_blank" rel="noopener">FEAR paper, Figure 2 and §3.1</a>

---

### Pass 2 — Follow the data and split the method

Trace one prediction through Figure 2. For each arrow, write the tensor's name,
shape, and what its axes mean. For each block, write what it receives, what it
computes, and what it returns. Use §3.1 and Figure 4 to resolve details, then
separate what runs on a pair of crops, what runs during training, and what must
persist across video frames. <a href="https://arxiv.org/pdf/2112.07957v2#page=7" target="_blank" rel="noopener">FEAR paper, Figure 4 and §3.1</a>

| Part | First implementation check |
| --- | --- |
| Shared encoder | Confirm that the template becomes an `8 × 8` grid and the search crop becomes a `16 × 16` grid. |
| Fusion and prediction | Check correlation against one hand-calculated dot product, then check that each search cell has one logit and four box distances. |
| Training | Check that a known box produces the expected targets before running a training loop. |
| Tracking across frames | Initialize the template once, reuse it on the next frame, and check that the predicted box maps back to frame coordinates. |

For example, Figure 4's correlation block asks how well each template location
matches each search location. The `8 × 8` template grid gives 64 locations.
Each location gets one full `16 × 16` similarity map, so the correlation tensor
has shape `[B, 64, 16, 16]`, where `B` is the batch size. This gives you a shape
to check before implementing the rest of fusion.

---

### Pass 3 — Turn the notes into code you can check

Compare your notes with the appendix and the authors' implementation. Record
which details come from the paper, which you confirmed in code, and which are
choices made for this course. Start with a single crop pair and check the
forward pass with synthetic tensors. Then add training targets and losses, and
finally add the frame-to-frame tracking loop. The course builds the static
template path first, so template updates can be studied separately. [Official FEAR code](https://github.com/PinataFarms/FEARTracker)

---

## Claims and evidence

An **ablation** tests how changing a component affects the measured results.
In Table 4, compare rows 2 and 3 to see what happens when pixel-wise fusion is
added. Compare rows 3 and 4 to see the effect of adding dynamic template updates.
For each comparison, record which component changed, what the accuracy and
robustness metrics did, and how much speed changed on the iPhone 11. <a href="https://arxiv.org/pdf/2112.07957v2#page=14" target="_blank" rel="noopener">FEAR paper, Table 4</a>

---

## Exercise

Write two sentences answering what FEAR predicts and why it is designed for
phones. From Table 4, calculate the FPS ratio between 208.41 and 122.19.
Then pick one block from Figure 2, write its inputs and outputs, and name one
small test you would run before connecting it to the rest of the network.

## Checkpoint

<div class="quiz"><p>What is the strongest evidence for the contribution of pixel-wise fusion?</p><label><input type="radio" name="m1q1" data-correct>Compare Table 4 rows 2 and 3</label><label><input type="radio" name="m1q1">Compare the baseline with the final model in Table 4</label><label><input type="radio" name="m1q1">Compare FEAR-XS with LightTrack</label><button type="button" class="quiz-check" data-explanation="Rows 2 and 3 differ by the addition of pixel-wise fusion.">Check answer</button><p class="quiz-result" role="status"></p></div>

<div class="quiz"><p>Which search best matches the task and deployment constraint in FEAR?</p><label><input type="radio" name="m1q2">Mobile real-time object detection</label><label><input type="radio" name="m1q2" data-correct>Single-object tracking mobile real-time</label><label><input type="radio" name="m1q2">Multi-object tracking accuracy benchmark</label><button type="button" class="quiz-check" data-explanation="The query specifies the task of following one object and the constraint of running on a mobile device.">Check answer</button><p class="quiz-result" role="status"></p></div>

<div class="quiz"><p>What can you check first when implementing the correlation block?</p><label><input type="radio" name="m1q3">The tracker's accuracy on a full video benchmark</label><label><input type="radio" name="m1q3">The bounding box mapped back to frame coordinates</label><label><input type="radio" name="m1q3" data-correct>One output value from a hand-calculated dot product and the output shape</label><button type="button" class="quiz-check" data-explanation="A tiny input checks the block's computation and tensor layout independently of training and tracking.">Check answer</button><p class="quiz-result" role="status"></p></div>

Previous module · [PyTorch foundations](../00-foundations/index.md)

Next module · [Turn the architecture into a specification](../02-spec/index.md)
