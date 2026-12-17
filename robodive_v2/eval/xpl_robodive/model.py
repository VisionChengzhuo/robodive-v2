"""XPolicyLab policy server entrypoint for RoboDive v2 (`sync_baseline` vs `robodive_v2`)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from XPolicyLab.model_template import ModelTemplate  # noqa: E402

from robodive_v2.eval.xpl_policy import RoboDivePolicyHost  # noqa: E402


class Model(ModelTemplate):
    def __init__(self, deploy_cfg):
        super().__init__()
        self.host = RoboDivePolicyHost(dict(deploy_cfg))
        self.model = self.host

    def reset(self):
        return self.host.reset()

    def update_obs(self, obs):
        return self.host.update_obs(obs)

    def get_action(self):
        return self.host.get_action()

    def on_trial_end(self, result=None):
        return self.host.on_trial_end(result)

    def update_obs_batch(self, obs_list):
        raise NotImplementedError("RoboDiveV2 drives one environment per policy server (eval_batch: false)")

    def get_action_batch(self, env_idx_list=None):
        raise NotImplementedError("RoboDiveV2 drives one environment per policy server (eval_batch: false)")
