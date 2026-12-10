# Roadmap

## The tracker you will build

**FEAR** stands for **Fast, Efficient, Accurate and Robust Visual Tracker**.
The research task is to follow one object through a video, starting from a
known bounding box. FEAR learns to compare a template of the target with a
search crop from the current frame, then predicts a new box. The paper studies
how to do this quickly, with low energy use, with accurate boxes, and through
changes in the target's appearance. <a href="https://arxiv.org/pdf/2112.07957v2" target="_blank" rel="noopener">FEAR paper PDF</a>

The course first builds the network that predicts a box from two crops. It then
adds training and a tracking loop that reuses the first-frame template. The
capstone checks whether the resulting tracker follows a moving object on a
synthetic sequence.

## Final goal

Build and explain a small Siamese visual tracker from a research paper, then
defend the implementation with tensor-shape checks and a synthetic tracking
experiment.

| Milestone | Modules | Outcome |
| --- | --- | --- |
| PyTorch foundation | 0 | Run a model, loss, and optimizer. |
| Paper literacy | 1–2 | Turn claims and diagrams into a written specification. |
| Model implementation | 3–4 | Produce boxes from template/search tensors and train them. |
| Tracker capstone | 5–6 | Track a moving object and audit the design against sources. |

## Recommended sequence

1. Finish Module 0 and keep a scratch implementation for later exercises.
2. Read the paper in Module 1 before copying architecture code.
3. Validate each tensor and coordinate conversion in Modules 2–4.
4. Integrate the tracker in Module 5, then run the audit in Module 6.
