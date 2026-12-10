import pytest

from src.quantization import UnsupportedQuantization, build_quant_config, estimate_weight_gb


def _cpu_audit():
    return {"cuda_available": False, "packages": {"bitsandbytes": "0.42.0"},
            "capabilities": {"int8_bitsandbytes": "UNSUPPORTED", "nf4_bitsandbytes": "UNSUPPORTED"}}


def test_none_is_dtype_only():
    d = build_quant_config("none", "float32", _cpu_audit())
    assert d["method"] == "none"


def test_int8_on_cpu_raises_not_fakes():
    with pytest.raises(UnsupportedQuantization):
        build_quant_config("int8", "float16", _cpu_audit())


def test_nf4_on_cpu_raises():
    with pytest.raises(UnsupportedQuantization):
        build_quant_config("nf4", "float16", _cpu_audit())


def test_weight_only_labelled():
    a = {"cuda_available": True, "packages": {"bitsandbytes": "0.43"},
         "capabilities": {"int8_bitsandbytes": "NOT VERIFIED"}}
    d = build_quant_config("int8", "float16", a)
    assert "weight-only" in d["kind"]


def test_memory_estimates():
    assert estimate_weight_gb(7.0, "float16") == 14.0
    assert estimate_weight_gb(7.0, "nf4") == 3.5
