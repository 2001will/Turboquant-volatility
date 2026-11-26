import platform
import sys

import numpy as np
import pandas as pd
import torch


def main() -> None:
    print("TurboQuant Mac setup check")
    print("-" * 35)
    print(f"Python version: {sys.version.split()[0]}")
    print(f"Operating system: {platform.platform()}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"NumPy version: {np.__version__}")
    print(f"Pandas version: {pd.__version__}")
    print(f"Apple MPS available: {torch.backends.mps.is_available()}")

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    test_tensor = torch.tensor([1.0, 2.0, 3.0], device=device)
    print(f"Selected device: {device}")
    print(f"Test tensor: {test_tensor}")
    print("Setup completed successfully.")


if __name__ == "__main__":
    main()
