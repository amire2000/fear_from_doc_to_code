"""Run the tensor warm-up for Module 0."""

import torch


def main() -> None:
    """Print a batch shape and one gradient result."""
    x = torch.randn(2, 3, 128, 128)
    weight = torch.tensor(2.0, requires_grad=True)
    loss = (weight * x.mean()).square()
    loss.backward()
    print("image batch", tuple(x.shape))
    print("weight gradient", round(float(weight.grad), 4))


if __name__ == "__main__":
    main()
