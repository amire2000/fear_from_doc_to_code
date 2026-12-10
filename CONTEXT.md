# Paper to PyTorch — Build the FEAR Tracker

## Domain model

This course teaches a paper-reading and implementation workflow through FEAR,
a Siamese single-object tracker. A template crop is compared with a search crop
to produce a score map and four box distances. The learner builds the model in
PyTorch, trains it on synthetic pairs, and tracks a moving object.

Stable terms: template, search region, backbone, neck, pixel-wise fusion,
correlation, score map, regression distances, grid cell, IoU, tracker state.

The companion implementation uses MobileNetV2 and GroupNorm for portability. It
omits FEAR's dynamic template update and uses balanced BCE for the tutorial path.
