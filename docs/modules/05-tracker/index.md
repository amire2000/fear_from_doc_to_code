# Module 5: Track across frames

## By the end, you will be able to

- Maintain **[tracker state](#the-tracker-loop)** across frames.
- Map a crop prediction back to image coordinates.
- Use a cosine window and size smoothing to stabilize updates.

---

## The tracker loop

Initialization crops the first box and caches its features. Each update crops
around the previous box, predicts a new box in crop pixels, converts it back to
frame pixels, smooths its size, and stores it for the next frame.

The companion tracker includes the window and smoothing. Its tutorial path leaves
the scale and ratio penalty as an exercise.

---

## Exercise

Create a seeded moving rectangle sequence. Track it for 20 frames and print each
IoU. Test a non-square crop so you use separate horizontal and vertical scales.

## Checkpoint

<div class="quiz"><p>Why cache template features?</p><label><input type="radio" name="m5q1" data-correct>The first-frame representation is reused on every update</label><label><input type="radio" name="m5q1">It freezes the search image</label><label><input type="radio" name="m5q1">It changes the loss into accuracy</label><button type="button" class="quiz-check" data-explanation="Caching avoids recomputing the unchanged template branch on every frame.">Check answer</button><p class="quiz-result" role="status"></p></div>

Next: [Module 6](../06-audit/index.md).
