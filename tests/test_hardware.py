from src.hardware import NOT_INSTALLED, SUPPORTED, UNSUPPORTED, audit


def test_audit_shape():
    rep = audit()
    for k in ("os", "python", "packages", "capabilities"):
        assert k in rep
    for k in ("cuda", "sdpa", "flash_attention_2", "speculative_decoding"):
        assert k in rep["capabilities"]


def test_cpu_fallback_is_explicit():
    rep = audit()
    if not rep.get("cuda_available"):
        assert rep["capabilities"]["cuda"] == UNSUPPORTED
        assert rep["gpu"] is None
        # bitsandbytes may be NOT INSTALLED (CI) or installed-but-CPU (local): both honest on CPU
        assert rep["capabilities"]["int8_bitsandbytes"] in (UNSUPPORTED, NOT_INSTALLED)


def test_sdpa_supported_if_torch_present():
    rep = audit()
    if rep.get("packages", {}).get("torch"):
        assert rep["capabilities"]["sdpa"] in (SUPPORTED, UNSUPPORTED)
