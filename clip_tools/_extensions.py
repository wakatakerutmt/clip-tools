"""The compiled (Cython) kernels are required, not optional."""


def missing_extension_message(module: str, error: ImportError) -> str:
    """Message for an ``ImportError`` raised when ``module`` cannot be loaded."""
    return (
        f"{module} could not be imported ({error}). clip-tools needs its "
        "compiled Cython kernels; build them with "
        "`python setup.py build_ext --inplace` (a source checkout) or "
        "reinstall the package. A stale build that lacks a newer kernel "
        "fails the same way."
    )
