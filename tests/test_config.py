import pytest

from searchr1.config import Config, load_config, parse_overrides


def test_baseline_yaml_holds_the_agreed_values():
    cfg = load_config("configs/baseline.yaml")
    assert cfg.model_name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert (cfg.steps, cfg.questions_per_step, cfg.group_size) == (150, 32, 5)
    assert cfg.sample_questions == 0
    assert cfg.minibatches_per_step == 2
    assert (cfg.lr, cfg.warmup_ratio) == (1e-6, 0.285)
    assert (cfg.clip_eps, cfg.beta) == (0.2, 0.001)
    assert cfg.mask_retrieved is True and cfg.reward == "em"
    assert (cfg.top_k, cfg.max_search_actions) == (3, 4)


def test_smoke_yaml_loads():
    assert load_config("configs/smoke.yaml").model_name == "Qwen/Qwen2.5-0.5B-Instruct"


def test_overrides_are_typed():
    cfg = load_config(None, parse_overrides(["lr=5e-6", "mask_retrieved=false", "steps=3", "sample_questions=48"]))
    assert cfg.lr == 5e-6 and isinstance(cfg.lr, float)
    assert cfg.mask_retrieved is False
    assert cfg.steps == 3
    assert cfg.sample_questions == 48


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError, match="unknown config keys"):
        load_config(None, {"learning_rate": 1e-5})


def test_bad_values_are_rejected():
    with pytest.raises(ValueError):
        load_config(None, {"mask_retrieved": "maybe"})
    with pytest.raises(ValueError):
        load_config(None, {"steps": "2.5"})
    with pytest.raises(ValueError):
        parse_overrides(["lr"])


def test_defaults_match_baseline_yaml():
    assert load_config("configs/baseline.yaml") == Config()
