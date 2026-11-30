"""Binary Ninja entry point for Exception Flow.

Binary Ninja imports this folder as a package under a name it chooses, so every
import below is relative.
"""

try:
    from .exception_flow.plugin import register as _r

    _r()
except ImportError:
    pass
