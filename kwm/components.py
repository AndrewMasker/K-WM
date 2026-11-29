"""Imports every module that registers a component, so the registries are full.

``kwm.registry._lookup`` imports this module before every lookup. Anything
that registers with ``@register_model`` or ``@register_suite`` has to be
imported from here, or its name will be missing from the registry.

For K-WM: this is where the K-WM model gets wired in. A builder like the
DINO-WM one below, registered as ``@register_model("kwm")``, that builds the
model from configs/model/kwm.yaml is all train and eval need. The ``norm``
choice arrives inside that dict as ``cfg["norm"]`` (configs/model/norm/);
the ``loss`` group does not (see the note in kwm/train.py).
"""

from kwm.registry import register_model

import kwm.suites.suites  # noqa: F401,E402  (registers the eval suites)
import kwm.suites.viz  # noqa: F401,E402  (registers the viz suite)


@register_model("dino_wm")
def _build_dino_wm(cfg: dict):
    """Build DINO-WM from the resolved ``model`` config (fields of DinoWMConfig)."""
    # Imported here so that importing the registry does not pull in torch.hub.
    from kwm.models.dino_wm import DinoWM

    # cfg is checked against DinoWMConfig (kwm/models/dino_wm/config.py) inside from_config.
    # With cached tokens set model.load_encoder=false and DINOv2 is never downloaded.
    return DinoWM.from_config(cfg)
