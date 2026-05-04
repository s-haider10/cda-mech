"""Global seeding for reproducibility.

Sets `random`, `numpy`, and `torch` (CPU + CUDA) seeds. We do *not* enforce
deterministic CUDA kernels — the speedup penalty is severe and the workshop
paper itself runs at temperature 0.7, so exact replay isn't a goal.
"""

import random


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np  # type: ignore[import-not-found]

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
