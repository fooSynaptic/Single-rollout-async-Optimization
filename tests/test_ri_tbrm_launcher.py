import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("bash"), reason="Bash launcher")


@pytest.fixture
def launch_env(tmp_path: Path) -> dict[str, str]:
    env = dict(
        os.environ,
        RUN_ID="test",
        ADMIN_API_KEY="local-sao",
        PYTHON=Path(sys.executable).as_posix(),
        SAO_WS=tmp_path.as_posix(),
        MODEL_ROOT=(tmp_path / "models").as_posix(),
        RI_TBRM_VALUE_CHECKPOINT=(tmp_path / "mean.pt").as_posix(),
    )
    for key in ("RI_TBRM_VALUE_SOURCE", "SAO_VALUE_DIR", "SAO_TOKEN_BETA", "SAO_TOKEN_BASELINE"):
        env.pop(key, None)
    return env


def render(env: dict[str, str], mode: str) -> dict:
    command = ["bash", "scripts/train_ri_tbrm_b300.sh", "render"]
    if mode != "train":
        command.append(mode)
    path = subprocess.check_output(
        command, cwd=ROOT, env=env, text=True, stderr=subprocess.PIPE
    ).strip()
    return yaml.safe_load(Path(path).read_text())


@pytest.mark.parametrize(
    "source,mode", [(None, "train"), ("sao", "fixed"), ("mean", "train"), ("prompt", "fixed")]
)
def test_b300_render(tmp_path: Path, launch_env: dict[str, str], source: str | None, mode: str):
    launch_env["SAO_VALUE_DIR"] = (tmp_path / "critic").as_posix()
    if source is not None:
        launch_env["RI_TBRM_VALUE_SOURCE"] = source
    config = render(launch_env, mode)
    actor = config["actor"]
    objective = actor["ri_tbrm"]
    assert objective["learn_value_correction"] == (mode != "fixed")
    assert actor["rejection_sampling"] is None
    assert "critic" not in config
    template = yaml.safe_load((ROOT / "configs/phase2_hard_ri_tbrm.yaml").read_text())
    if source in {"mean", "prompt"}:
        assert objective["use_sao_value"] is False
        assert Path(objective["value_checkpoint"]) == tmp_path / "mean.pt"
        assert config["experiment_name"] == template["experiment_name"]
        assert (
            config["rollout"]["max_head_offpolicyness"]
            == template["rollout"]["max_head_offpolicyness"]
        )
    else:
        assert objective["use_sao_value"] is True
        assert Path(objective["value_checkpoint"]) == tmp_path / "critic"
        assert config["experiment_name"] != template["experiment_name"]
        assert config["rollout"]["max_head_offpolicyness"] == 0
        assert actor["ppo_n_minibatches"] == 1
        assert actor["attn_impl"] == config["ref"]["attn_impl"] == "flex_attention"


def test_frozen_token_keeps_sao_training_settings(tmp_path: Path, launch_env: dict[str, str]) -> None:
    sao = render(launch_env, "sao")
    checkpoint = tmp_path / "sao"
    launch_env["SAO_VALUE_DIR"] = checkpoint.as_posix()
    token = render(launch_env, "sao-token")
    assert token["experiment_name"] == "frozen-token-" + sao["experiment_name"]
    assert token["trial_name"] != sao["trial_name"]
    assert token["actor"] == dict(
        sao["actor"], sao_token=True, kl_ctl=0.002,
        ri_tbrm={"use_sao_value": True, "value_checkpoint": str(checkpoint)},
    )
    assert "critic" not in token
    assert sao["critic"]["is_critic"]
    assert token["ref"] == dict(sao["ref"], temperature="${actor.temperature}")
    assert token["rollout"] == sao["rollout"]


def test_frozen_token_uses_sao_head_directly(tmp_path: Path, launch_env: dict[str, str]) -> None:
    critic = tmp_path / "critic"
    launch_env.update(SAO_VALUE_DIR=critic.as_posix(), SAO_TOKEN_BETA="0.02", RI_TBRM_VALUE_SOURCE="mean")
    critic.mkdir()
    (critic / "value_head.pt").touch()
    config = render(launch_env, "sao-token")
    assert Path(config["actor"]["ri_tbrm"]["value_checkpoint"]) == critic
    assert config["actor"]["kl_ctl"] == 0.02
    assert "critic" not in config
    assert not (critic / "config.json").exists()


def test_frozen_token_requires_value_directory(launch_env: dict[str, str]) -> None:
    with pytest.raises(subprocess.CalledProcessError) as error:
        render(launch_env, "sao-token")
    assert "SAO_VALUE_DIR" in error.value.stderr


@pytest.mark.parametrize("beta", ["0", "nan"])
def test_frozen_token_invalid_beta(launch_env: dict[str, str], beta: str) -> None:
    launch_env.update(SAO_TOKEN_BETA=beta, SAO_VALUE_DIR="critic")
    with pytest.raises(subprocess.CalledProcessError) as error:
        render(launch_env, "sao-token")
    assert "SAO_TOKEN_BETA" in error.value.stderr


def test_reward_ref_token_uses_stored_prompt_baseline(
    tmp_path: Path, launch_env: dict[str, str]
) -> None:
    checkpoint = tmp_path / "value_mean_reward_k8.pt"
    checkpoint.touch()
    launch_env.update(
        SAO_VALUE_DIR=checkpoint.as_posix(),
        SAO_TOKEN_BASELINE="reward_ref",
        SAO_TOKEN_BETA="0.002",
    )
    config = render(launch_env, "sao-token")
    actor = config["actor"]
    assert actor["sao_token"] is True
    assert actor["kl_ctl"] == 0.002
    assert actor["ri_tbrm"] == {
        "use_sao_value": False,
        "value_checkpoint": str(checkpoint),
    }
    assert actor["ppo_n_minibatches"] == 1
    assert actor["use_decoupled_loss"] is True
    assert config["experiment_name"] == "rewardref-token-sao-math-instruct4b"
    assert "critic" not in config
    assert config["ref"]["temperature"] == "${actor.temperature}"


def test_reward_ref_token_invalid_baseline(launch_env: dict[str, str]) -> None:
    launch_env.update(SAO_VALUE_DIR="value.pt", SAO_TOKEN_BASELINE="bad")
    with pytest.raises(subprocess.CalledProcessError) as error:
        render(launch_env, "sao-token")
    assert "SAO_TOKEN_BASELINE" in error.value.stderr
