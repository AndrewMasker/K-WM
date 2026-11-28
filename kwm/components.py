"""Imports every module that registers a component, so the registries are full."""

from kwm.registry import register_model

import kwm.suites.suites  # noqa: F401,E402  (registers the eval suites)


@register_model("dino_wm")
def _build_dino_wm(cfg: dict):
    # Imported here so that importing the registry does not pull in torch.hub.
    from kwm.models.dino_wm import DinoWM

    # The frozen DINOv2 is only needed when images are fed in; with cached
    # tokens set model.load_encoder=false and nothing is downloaded.
    return DinoWM.from_config(cfg, load_encoder=cfg.get("load_encoder", True))
