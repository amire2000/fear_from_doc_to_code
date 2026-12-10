# Module 6: Audit paper and code

## By the end, you will be able to

- Build a **[paper-to-code map](#comparison)** with evidence.
- Distinguish an implementation choice from a paper claim.
- Run one controlled ablation and explain its result.

---

## Comparison

The official repository releases FEAR-XS without dynamic template update. The
tutorial uses MobileNetV2 instead of FBNet, GroupNorm instead of the official
BatchNorm path, and balanced BCE instead of the paper’s focal loss. These choices
keep the learning path portable and make the synthetic example easy to run.

## Final experiment

Remove search jitter from the synthetic data generator. Predict whether the model
will become less useful away from the centre, then train and compare IoU on
off-centre validation pairs. Record the command, seed, metric, and conclusion.

---

## Checkpoint

<div class="quiz"><p>Which source should settle what the released checkpoint actually supports?</p><label><input type="radio" name="m6q1" data-correct>The official repository and its README</label><label><input type="radio" name="m6q1">A guessed architecture diagram</label><label><input type="radio" name="m6q1">The training loss alone</label><button type="button" class="quiz-check" data-explanation="The repository and README describe the released code and checkpoint behavior.">Check answer</button><p class="quiz-result" role="status"></p></div>

## Capstone

Submit your tracker, shape checks, synthetic IoU report, and a one-page audit of
three paper-to-code differences. Include one failed prediction and what the
experiment taught you.
