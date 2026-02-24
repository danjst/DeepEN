from typing import Dict, Any
import numpy as np
from torch.utils.data import Dataset



class DQNBuffer():
    def __init__(self, data, reward_func, states, next_states, mort_type):
        
        self.acts_buf = np.array(data['phys_actions_enteral'], dtype=int).reshape(-1, 1)
        self.obs_buf = np.array(data[states], dtype=np.float32)
        self.next_obs_buf = np.array(data[next_states], dtype=np.float32)
        self.mort = np.array(data[mort_type], dtype=int)
        self.rews_buf = np.array(data[reward_func], dtype=np.float32).reshape(-1, 1)
        self.done_buf = np.array(data['done'], dtype=int).reshape(-1, 1)
        self.future_glucose_dev_buf = np.array(data['future_glucose_dev'], dtype=np.float32).reshape(-1, 1)
        self.future_phosphate_dev_buf = np.array(data['future_phosphate_dev'], dtype=np.float32).reshape(-1, 1)
        self.future_sodium_dev_buf = np.array(data['future_sodium_dev'], dtype=np.float32).reshape(-1, 1)
        self.future_bun_dev_buf = np.array(data['future_bun_dev'], dtype=np.float32).reshape(-1, 1)



    def __len__(self) -> int:
        return len(self.obs_buf)

    def __getitem__(self, index) -> Any:
        return dict(obs=self.obs_buf[index],
        next_obs=self.next_obs_buf[index],
        acts=self.acts_buf[index],
        rews=self.rews_buf[index],
        mort=self.mort[index],
        done=self.done_buf[index],
        glucose_dev=self.future_glucose_dev_buf[index],
        phosphate_dev=self.future_phosphate_dev_buf[index],
        sodium_dev=self.future_sodium_dev_buf[index],
        bun_dev=self.future_bun_dev_buf[index],
        )
        
        