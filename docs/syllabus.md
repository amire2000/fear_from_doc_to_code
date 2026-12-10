# Syllabus

## [0. PyTorch foundations](modules/00-foundations/index.md)

- Learn tensors, modules, gradients, and a minimal training loop.
- Run a shape-and-gradient example before touching the tracker.

## [1. Read the paper for its claims](modules/01-paper/index.md)

- Use three passes to identify the task, contributions, and evidence.
- Read the abstract, architecture figures, results, and ablation table.

## [2. Turn the architecture into a specification](modules/02-spec/index.md)

- Convert the diagram into named tensors, coordinate systems, and cached state.
- Derive the `8×8`, `16×16`, and `64` dimensions.

## [3. Build the forward pass](modules/03-forward-pass/index.md)

- Implement separable convolution, feature extraction, pixel-wise fusion, and heads.
- Check a matrix-multiplication correlation against a simple reference.

## [4. Build targets, losses, and training](modules/04-training/index.md)

- Encode boxes as left, top, right, and bottom distances.
- Train and validate on synthetic template/search pairs.

## [5. Track across frames](modules/05-tracker/index.md)

- Cache template features and map predictions back to frame coordinates.
- Add windowing and size smoothing to a stateful tracker loop.

## [6. Audit paper and code](modules/06-audit/index.md)

- Explain differences between the paper, official release, and tutorial code.
- Test one hypothesis by removing search jitter and measuring the effect.
