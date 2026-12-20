# Streamlit source overview (Task 1)

Basis: the Streamlit 1.66.0 package installed in the build environment (380 Python files, about 123,000 lines).
The wheel does not ship the repository's `lib/tests`, `e2e_playwright` or requirements files, so the testing notes come
from public documentation and were not checked against the source tree.

- **Structure.** One `streamlit` package split by responsibility: `elements/` (one module per UI element), `runtime/`
  (sessions, caching, script execution), `commands/`, `connections/`, `components/`, `watcher/`, `web/` (server, CLI),
  `proto/` (generated protobuf messages for the front-end protocol), plus utilities (`util.py`, `logger.py`, `errors.py`).
- **Techniques.** Extensive typing (`py.typed`, 331 `Literal[...]` uses), 178 `@overload` declarations, 133 dataclasses,
  55 `Protocol` mentions, 65 abstract-base-class markers, `from __future__ import annotations` with `TYPE_CHECKING`
  imports against cycles, and a `DeltaGenerator` on which every element method is defined.
- **Decorators.** 480 `@property` uses; 154 uses of `@gather_metrics` (usage-telemetry wrapper); `functools` wrappers and
  `lru_cache`; `st.cache_data` / `st.cache_resource` implemented under `runtime/caching`.
- **Logging and errors.** `get_logger(__name__)` in 78 modules via a small `logger.py` with a global level; an `Error`
  base class with user-facing `StreamlitAPIException` subclasses.
- **Docstrings.** Numpy-style with examples; licence header in every file.
- **Tests (public documentation).** pytest unit tests under `lib/tests`, Vitest for the front-end, Playwright end-to-end
  tests; `streamlit.testing.v1.AppTest` is public and used by this project.
- **Observation.** A protobuf contract between Python and the React front-end keeps the Python API a thin declarative layer.
