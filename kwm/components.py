"""Import every module that registers a component, so the registries are full."""

import kwm.data.datasets  # noqa: F401
import kwm.encoders.base  # noqa: F401
import kwm.envs.base  # noqa: F401
import kwm.suites.suites  # noqa: F401
import kwm.losses  # noqa: F401
import kwm.models.dino_wm  # noqa: F401
import kwm.models.kwm  # noqa: F401
import kwm.modules.norms  # noqa: F401
import kwm.planning.cem  # noqa: F401
import kwm.planning.costs  # noqa: F401
import kwm.planning.mppi  # noqa: F401
