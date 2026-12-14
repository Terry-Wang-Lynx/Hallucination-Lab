"""Core computation modules for Hallucination Lab.

This package initializer intentionally avoids eager JAX or AF3 imports so that
stdlib-only submodules (e.g., ``hallucination_lab.core.alphabet``) remain free
of accelerator initialization side effects.
"""

__all__: list[str] = []
