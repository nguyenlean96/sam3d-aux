"""Known, harmless warnings from pinned third-party code (detectron2, MoGe, timm).

Filtered by message so anything new, like an MPS fallback warning, still shows.
"""

import logging
import warnings

KNOWN: list[tuple[str, type[Warning]]] = [
    (r"torch\.meshgrid. in an upcoming release", UserWarning),
    (
        r"In MPS autocast, but the target dtype is not supported",
        UserWarning,
    ),  # fp32 is intended (Decision 01)
    (r"`torch\.jit\.script` is deprecated", FutureWarning),
    (r"pkg_resources is deprecated", UserWarning),  # why setuptools<81 is pinned
    (r"Importing from timm\.models\.layers is deprecated", FutureWarning),
]


def silence_known() -> None:
    for message, category in KNOWN:
        warnings.filterwarnings("ignore", message=message, category=category)
    # torch logs this one through `logging`, not `warnings`.
    logging.getLogger("torch.fx._symbolic_trace").setLevel(logging.ERROR)
