# Module 4: Build targets, losses, and training

## By the end, you will be able to

- Encode a box as **[grid targets](#grid-targets)**.
- Explain **[IoU loss](#losses)** and balanced classification loss.
- Train on synthetic template/search pairs and measure IoU.

---

## Grid targets

Each grid point gets distances to the four box edges. Points inside the box are
positive classification targets. A small region near the centre receives the
regression weight.

## Losses

The tutorial uses BCE averaged separately over positive and negative cells, plus
`1 - IoU` for the weighted regression cells. The paper adds focal and triplet
losses for its full dynamic-template system.

---

## Try it

```bash
uv run python mini_fear.py train --steps 300
```

## Exercise

Encode a known box, decode its perfect distances, and assert that the original
box is recovered. Then overfit one fixed synthetic batch and report validation
IoU.

## Checkpoint

<div class="quiz"><p>Why average positive and negative BCE separately?</p><label><input type="radio" name="m4q1" data-correct>Negative cells greatly outnumber positive cells</label><label><input type="radio" name="m4q1">Regression has no labels</label><label><input type="radio" name="m4q1">It removes the need for gradients</label><button type="button" class="quiz-check" data-explanation="Separate averages prevent the many background cells from dominating the classification objective.">Check answer</button><p class="quiz-result" role="status"></p></div>

Next: [Module 5](../05-tracker/index.md).
