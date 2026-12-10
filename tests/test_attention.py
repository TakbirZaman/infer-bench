import pytest

from src.attention import UnsupportedAttention, resolve_attention
from src.hardware import NOT_INSTALLED, SUPPORTED, UNSUPPORTED


def _audit(**caps):
    base = {"cuda_available": False, "capabilities": {"sdpa": SUPPORTED, "flash_attention_2": NOT_INSTALLED}}
    base.update(caps)
    return base


def test_eager_baseline():
    d = resolve_attention("eager", _audit(), "float32")
    assert d.transformers_impl == "eager" and not d.fallback_used


def test_flash2_not_installed_falls_back_honestly():
    d = resolve_attention("flash_attention_2", _audit(), "float16")
    assert d.transformers_impl == "sdpa" and d.fallback_used and d.status == NOT_INSTALLED


def test_flash2_unsupported_arch():
    a = _audit()
    a["cuda_available"] = True
    a["capabilities"]["flash_attention_2"] = UNSUPPORTED
    d = resolve_attention("flash_attention_2", a, "float32")
    assert d.fallback_used and d.transformers_impl == "sdpa"


def test_unknown_backend_raises():
    with pytest.raises(UnsupportedAttention):
        resolve_attention("bogus", _audit(), "float32")
