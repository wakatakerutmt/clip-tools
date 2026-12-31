"""A missing compiled kernel is an import error, not a silent numpy fallback."""

import subprocess
import sys
import textwrap

import pytest


@pytest.mark.parametrize(
    ("blocked", "importer"),
    [
        ("clip_tools._rendering_fast", "clip_tools.rendering"),
        ("clip_tools.composite._composite_fast", "clip_tools.composite.compositor"),
    ],
)
def test_missing_kernel_raises(blocked, importer):
    # ``sys.modules[name] = None`` makes ``import name`` raise ImportError,
    # as if the extension had never been built. A fresh interpreter keeps
    # the already-imported modules of this test session out of the way.
    code = textwrap.dedent(
        f"""
        import sys
        sys.modules[{blocked!r}] = None
        try:
            import {importer}
        except ImportError as e:
            print(e)
            sys.exit(3)
        sys.exit(0)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 3, result.stdout + result.stderr
    assert blocked in result.stdout
    assert "build_ext --inplace" in result.stdout


def test_kernels_load():
    import clip_tools.composite.compositor as c
    import clip_tools.rendering as r

    assert r._stamp_discs_fast is not None
    assert c._apply_source_normal_fast is not None
    assert c._apply_source_multiply_fast is not None
