"""The HTTP client the installed huggingface_hub uses, for tests that fake its answers."""

import importlib
from types import ModuleType

from huggingface_hub.errors import HfHubHTTPError

_CLIENTS = ("httpx2", "httpx")


def hub_http_client(hub_error: type[BaseException] = HfHubHTTPError) -> ModuleType:
    """Return the module huggingface_hub makes its requests with: httpx2 on 2.x, httpx on 1.x.

    Read from the base class of the hub's own HTTP error, not from what happens to be installed:
    both packages can be present, and their responses and errors are unrelated. A hub built on
    anything else raises RuntimeError.
    """
    for base in hub_error.__mro__:
        package = base.__module__.partition(".")[0]
        if package in _CLIENTS:
            return importlib.import_module(package)
    raise RuntimeError(
        f"huggingface_hub uses neither httpx2 nor httpx: the bases of {hub_error.__name__} are "
        f"{[f'{base.__module__}.{base.__name__}' for base in hub_error.__mro__[1:]]}"
    )
