"""`mem audit` and `from memd.audit import ...`: the memory-audit skill's scanner, re-exported.

Single source of truth: skills/memory-audit/scripts/audit_workspace.py. That folder must stay
self-contained and stdlib-only because users copy it into their skills directory, so this module
holds no audit logic of its own:

- built wheels ship the script as memd/_audit_workspace.py (hatch ``force-include`` in pyproject.toml);
- editable installs and source checkouts load it from the repo's skills/ folder.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

_IMPL_NAME = "memd._audit_workspace"
SKILL_SCRIPT = Path(__file__).resolve().parents[2] / "skills" / "memory-audit" / "scripts" / "audit_workspace.py"


def _load_impl() -> ModuleType:
    """Import the wheel-bundled scanner, else load the repo's canonical skill script under the same name."""
    try:
        from memd import _audit_workspace  # type: ignore[attr-defined]  # present only in built wheels
    except ImportError:
        pass
    else:
        return _audit_workspace
    if _IMPL_NAME in sys.modules:
        return sys.modules[_IMPL_NAME]
    spec = importlib.util.spec_from_file_location(_IMPL_NAME, SKILL_SCRIPT)
    if spec is None or spec.loader is None or not SKILL_SCRIPT.is_file():
        raise ImportError(f"memory-audit scanner not found (expected {SKILL_SCRIPT} or a wheel-bundled copy)")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_IMPL_NAME] = mod  # dataclasses resolve their module through sys.modules while executing
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(_IMPL_NAME, None)
        raise
    return mod


_impl = _load_impl()
__all__ = [  # the scanner's own public functions, classes and constants (not its stdlib imports)
    n
    for n, v in vars(_impl).items()
    if not n.startswith("_") and (n.isupper() or getattr(v, "__module__", None) == _impl.__name__)
]
globals().update({n: getattr(_impl, n) for n in __all__})
IMPL_FILE = Path(_impl.__file__ or "")

if __name__ == "__main__":
    raise SystemExit(_impl.main())
