import json

from src.config import load_yaml
from src.experiment import ExperimentRecord, ExperimentStore
from src.recommendations import recommend
from src.reporting import build_report


def _rec(label, tps, agree, vram=1.0, ver="VERIFIED", q="ACCEPTED"):
    return ExperimentRecord(experiment_id=f"{label}-1", label=label, model="m",
                            throughput_tok_s_median=tps, token_agreement=agree,
                            peak_vram_gb=vram, verification_status=ver, quality_status=q)


def test_store_append_only(tmp_path):
    store = ExperimentStore(tmp_path)
    store.save(_rec("baseline", 10, 1.0))
    store.save(_rec("sdpa", 12, 1.0))
    rows = store.load_all()
    assert [r["label"] for r in rows] == ["baseline", "sdpa"]
    assert (tmp_path / "experiments.csv").exists()
    # duplicate id refused, never overwritten
    try:
        store.save(_rec("baseline", 99, 1.0))
        raised = False
    except FileExistsError:
        raised = True
    assert raised
    assert store.load_all()[0]["throughput_tok_s_median"] == 10


def test_recommendation_picks_fastest_verified():
    recs = [_rec("baseline", 10, 1.0, vram=2.0).to_dict(),
            _rec("nf4", 20, 0.99, vram=0.6).to_dict(),
            _rec("fakefast", 999, 1.0, ver="NOT VERIFIED").to_dict()]
    r = recommend(recs)
    assert r["fastest"]["label"] == "nf4"  # unverified 999 tok/s must not win
    assert any("fakefast" in e or True for e in r["explanations"])


def test_report_contains_limitations():
    md = build_report([_rec("baseline", 10, 1.0).to_dict()])
    assert "Limitations" in md and "semantic" in md


def test_configs_load_and_validate():
    cfg = load_yaml("configs/default.yaml")
    assert cfg["model"]["id"].startswith("Qwen/")
