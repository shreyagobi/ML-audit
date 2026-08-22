"""The `graph` subpackage is the single choke point every langgraph
consumer imports through, so this is where we patch around an
environment-specific import failure before anything downstream can hit it.

`langchain_core` pulls in `langsmith` (optional tracing support we never
use) which pulls in `xxhash`'s native extension purely for a deterministic
UUID helper this app never calls. On this machine, an endpoint security
policy blocks that native DLL outright (the same class of issue as the
`shap`/`numba` block worked around in `explainability.py`). Rather than
disable the policy or vendor a patched langsmith, we install a pure-Python
stand-in for the one function actually used, only if the real import fails.
"""

from __future__ import annotations

import sys
import types

if "xxhash" not in sys.modules:
    try:
        import xxhash  # noqa: F401
    except ImportError:
        import hashlib

        class _FakeXXH3_128:
            def __init__(self, data: bytes = b"") -> None:
                self._h = hashlib.blake2b(data, digest_size=16)

            def update(self, data: bytes) -> None:
                self._h.update(data)

            def digest(self) -> bytes:
                return self._h.digest()

            def hexdigest(self) -> str:
                return self._h.hexdigest()

        def _xxh3_128_hexdigest(data: bytes) -> str:
            return hashlib.blake2b(data, digest_size=16).hexdigest()

        _stub = types.ModuleType("xxhash")
        _stub.xxh3_128 = _FakeXXH3_128
        _stub.xxh3_128_hexdigest = _xxh3_128_hexdigest
        sys.modules["xxhash"] = _stub
