"""TextAware: SoftWhere selection trained through a language model.

Ported from the Flamingo-style Tiny Aya Vision stack in expedition-tayavision
(branch ``trishanu/flamingo-softwhere``, commit 7e088f1). Text tokens
cross-attend to SoftWhere media tokens, and a straight-through keep-gate lets
the language-modelling loss train which patches the selector keeps.

``resampler`` and ``flamingo`` need only torch. ``config``, ``model``,
``data`` and ``train`` need the ``textaware`` extra (transformers).
"""

import sys
from pathlib import Path

# lookwhere/ is a flat script directory, not a package; its modules import
# each other by bare name (``from device_utils import ...``).
_LOOKWHERE = str(Path(__file__).resolve().parents[1] / "lookwhere")
if _LOOKWHERE not in sys.path:
    sys.path.insert(0, _LOOKWHERE)
