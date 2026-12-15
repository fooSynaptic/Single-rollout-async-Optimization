import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not shutil.which("bash"), reason="Bash launcher")
@pytest.mark.parametrize(
    "source,mode", [(None, "train"), ("sao", "fixed"), ("mean", "train"), ("prompt", "fixed")]
)
def test_b300_render(tmp_path: Path, source: str | None, mode: str) -> None:
    env = dict(
        os.environ,
        RUN_ID="test",
        ADMIN_API_KEY="local-sao",
        PYTHON=Path(sys.executable).as_posix(),
        SAO_WS=tmp_path.as_posix(),
        MODEL_ROOT=(tmp_path / "models").as_posix(),
        SAO_VALUE_DIR=(tmp_path / "critic").as_posix(),
        RI_TBRM_VALUE_CHECKPOINT=(tmp_path / "mean.pt").as_posix(),
    )
    if source is None:
        env.pop("RI_TBRM_VALUE_SOURCE", None)
    else:
        env["RI_TBRM_VALUE_SOURCE"] = source
    command = ["bash", "scripts/train_ri_tbrm_b300.sh", "render"]
    if mode != "train":
        command.append(mode)
    path = subprocess.check_output(command, cwd=ROOT, env=env, text=True).strip()
    config = yaml.safe_load(Path(path).read_text())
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
