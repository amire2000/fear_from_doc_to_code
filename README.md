# Paper to PyTorch — Build the FEAR Tracker

Learn how to turn a computer vision paper into a working PyTorch model. This
course is for readers who know basic Python and want to learn how to read a
research paper, turn its method into code, and check that the implementation
behaves as expected. It starts with PyTorch tensors, modules, and gradients.

## Why FEAR?

**FEAR** stands for **Fast, Efficient, Accurate and Robust Visual Tracker**.
Give it a box around an object in the first frame of a video, and it predicts
the object's box in later frames. A shared encoder processes a template of the
object and a larger crop from the current frame. The model compares their
features and predicts where the object is and how large its box should be.
<a href="https://arxiv.org/pdf/2112.07957v2" target="_blank" rel="noopener">Read the FEAR paper</a>

Tracking one object gives the course a concrete way to test each idea. You can
check one feature match by hand, check a predicted box against a known target,
and then see whether the same model follows an object across several frames.
The companion implementation uses MobileNetV2, a fixed first-frame template,
and synthetic training data. The lessons explain how those choices relate to
the paper, including its dynamic-template design.

## How the course works

| Stage | What you do |
| --- | --- |
| [PyTorch foundation](docs/modules/00-foundations/index.md) | Learn the tensor and layer operations used later, with small examples you can run and check. |
| [Paper literacy](docs/modules/01-paper/index.md) | Read FEAR in three passes. Identify the problem and claims, then turn the architecture diagram into a specification with tensor shapes and coordinate systems. |
| [Model implementation](docs/modules/03-forward-pass/index.md) | Build the shared encoder, feature matching, and prediction heads. Train on synthetic crop pairs and check the losses and predicted boxes. |
| [Tracker capstone](docs/modules/05-tracker/index.md) | Reuse template features across frames, map boxes back into video coordinates, and evaluate the tracker on a moving target. Compare the result with the paper and released code. |

The workflow applies to other papers too. Start with an input and an expected
output, trace the operations between them, and verify a small part before
connecting it to the rest of the model. The [Roadmap](docs/roadmap.md) shows
the progression, and the [Syllabus](docs/syllabus.md) lists each lesson.

## Run the course site locally

From the repository root, use `uv` to install the dependencies and preview the
lessons.

```bash
uv sync
uv run mkdocs serve
```

Validate the documentation before publishing.

```bash
uv run mkdocs build --strict
```

## Layout

- `docs/` — MkDocs pages
- `docs/modules/` — lessons grouped by module
- `examples/` — runnable examples matching modules
- `mini_fear.py` — the reference implementation used throughout the lessons
- `.vscode/tasks.json` — build and preview tasks
- `AGENTS.md` and `CONTEXT.md` — Codex project guidance
