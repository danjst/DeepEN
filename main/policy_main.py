from typing import Dict, List, Tuple, Union
import numpy as np
import torch
from networks import *
import setting
from torch.nn.utils import clip_grad_norm_
from utils_main import  *
from collections import Counter

FM_list = ['FM_' + str(i) for i in range(setting.hidden_factor)]
FM_context_list = ['context_FM_' + str(i) for i in range(setting.hidden_factor)]
next_FM_list = ['next_FM_' + str(i) for i in range(setting.hidden_factor)]
next_FM_context_list = ['context_next_FM_' + str(i) for i in range(setting.hidden_factor)]

class BasePolicy():
    def __init__(self,
                models,
                optimizers,
                device,
                loss_functions
                ):
        super().__init__()
        self.models = models
        self.optimizers = optimizers
        self.loss_functions = loss_functions
        self._model_names = ['eval_models', 'target_models']
        self._opt_names = [name for name in self.optimizers.keys()]
        self.device = device
    
    def learn(self):
        pass
    
    def test(self):
        pass
    
    def validate(self):
        pass

    def save_checkpoints(self, checkpoint_path):
        save_dict = {}
        for model_name in self._model_names:
            nested_model_names = [name for name in self.models[model_name].keys()]
            model_dict = {}
            for nested_name in nested_model_names:
                model_dict.update({nested_name: self.models[model_name][nested_name].state_dict()})
            save_dict.update({model_name: model_dict})
        
        opt_dict = {optim_name: self.optimizers[optim_name].state_dict() for optim_name in self._opt_names}
        save_dict.update({"optim": opt_dict})
        
        torch.save(save_dict, checkpoint_path)

    def load_checkpoints(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        for model_name in self._model_names:
            nested_model_names = [name for name in checkpoint[model_name].keys()]
            for nested_name in nested_model_names:
                self.models[model_name][nested_name].load_state_dict(checkpoint[model_name][nested_name])
       
        for optim_name in self._opt_names:
            self.optimizers[optim_name].load_state_dict(checkpoint["optim"][optim_name])

       
class DuelingDQN(BasePolicy):
    def __init__(self,
                models: Dict[str, torch.nn.Module],
                optimizers: Union[torch.optim.Optimizer, Dict[str, torch.optim.Optimizer]],
                device,
                loss_functions = None,
                target_update: int = 10,
                gamma: float = 0.99,
                cql_alpha = 0.1,
                dqn_loss_lambda = 5,
                reward_thresh = 30
                ):
        super().__init__(models, optimizers, device, loss_functions)
        
        self.dqn_loss_lambda = dqn_loss_lambda
        self.target_update = target_update
        self.gamma = gamma
        self.cql_alpha = cql_alpha
        self.update_cnt = 0
        self.losses = []
        self.reward_threshold = reward_thresh
        
    def learn(self, batch):
        training_loss = {}
        state = batch["obs"].to(self.device) #48
        next_state = batch["next_obs"].to(self.device) #48
        action = batch["acts"].to(self.device) #4
        reward = batch["rews"].to(self.device) #1
        done = batch["done"].to(self.device) # 0/1

        curr_q_value_all = self.models["eval_models"]["dueling_dqn"](state)
        curr_q_value = curr_q_value_all.gather(1, action)
        next_q_value = self.models["target_models"]["dueling_dqn"](next_state)

        next_q_value = next_q_value.max(dim=1, keepdim=True)[0].detach()
        target = (reward + self.gamma * next_q_value * (1 - done)).to(self.device)

        # calculate loss
        dqn_loss = DuelingDQN.calc_dqn_loss(curr_q_value, target, reg_lambda= self.dqn_loss_lambda, REWARD_THRESHOLD=self.reward_threshold)
        cql_loss = DuelingDQN.calc_cql_loss(curr_q_value_all, action)
        #cql_alpha = 0.01 # [0.1,0.5,1.0]
        loss = dqn_loss + self.cql_alpha * cql_loss
        #training_loss['train/dueling_loss'] = min(loss.item(), 30)
        training_loss['train/dueling_loss'] = loss.item()

        training_loss['train/curr_q_value'] = curr_q_value.mean().item()
        training_loss['train/next_q_value'] = next_q_value.mean().item()

        self.optimizers["dueling_dqn"].zero_grad()
        loss.backward()
        clip_grad_norm_(self.models["eval_models"]["dueling_dqn"].parameters(), 5.0, error_if_nonfinite=True)
        self.optimizers["dueling_dqn"].step()

        self.update_cnt += 1
        
        # if hard update is needed
        if self.update_cnt % self.target_update == 0:
            self.models["target_models"]["dueling_dqn"].load_state_dict(self.models["eval_models"]["dueling_dqn"].state_dict())
        return training_loss

    @staticmethod
    def calc_cql_loss(q_values, actions):
        """Computes the CQL loss for a batch of Q-values and actions."""
        #actions = actions.long().unsqueeze(1)
        logsumexp = torch.logsumexp(q_values, dim=1, keepdim=True)
        q_a = q_values.gather(1, actions)
        return (logsumexp - q_a).mean()
    
    @staticmethod
    def calc_dqn_loss(curr_q_value, target, reg_lambda = 5, REWARD_THRESHOLD = 30):
        reg_vector = torch.maximum(torch.abs(curr_q_value)-REWARD_THRESHOLD,torch.tensor(0.0, device=curr_q_value.device))
        reg_term = torch.sum(reg_vector)
        #loss = torch.mean((target - curr_q_value) ** 2) + (reg_lambda * reg_term)
        loss = F.mse_loss(target , curr_q_value) + (reg_lambda * reg_term)
        return loss

    def validate(self, batch):
        val_loss = {}
        state = batch["obs"].to(self.device) #48
        next_state = batch["next_obs"].to(self.device) #48
        action = batch["acts"].to(self.device) #4
        reward = batch["rews"].to(self.device) #1
        done = batch["done"].to(self.device) # 0/1
        curr_q_value_all = self.models["eval_models"]["dueling_dqn"](state)
        curr_q_value = curr_q_value.gather(1, action)
        next_q_value = self.models["target_models"]["dueling_dqn"](next_state)

        next_q_value = next_q_value.max(
            dim=1, keepdim=True
        )[0].detach()
        target = reward + self.gamma * next_q_value * (1 - done)

        # calculate loss
        dqn_loss = DuelingDQN.calc_dqn_loss(curr_q_value, target, reg_lambda= self.dqn_loss_lambda, REWARD_THRESHOLD=self.reward_threshold)
        cql_loss = DuelingDQN.calc_cql_loss(curr_q_value_all, action)
        #alpha = 0.01 # [0.1,0.5,1.0]
        loss = dqn_loss + self.cql_alpha * cql_loss
        val_loss['val/dueling_loss'] = loss.item()
        val_loss['val/curr_q_value'] = curr_q_value.mean().item()
        val_loss['val/next_q_value'] = curr_q_value.mean().item()

        return val_loss
    
    
    
    
    
            
class SingleDQN(DuelingDQN):
    def __init__(self,
                models: Dict[str, torch.nn.Module],
                optimizers: Union[torch.optim.Optimizer, Dict[str, torch.optim.Optimizer]],
                device,
                loss_functions = None,
                target_update: int = 20,
                gamma: float = 0.99,
                FM = False,
                task = None,
                vplot_range = 3,
                plot_color = 'dimgray'
                ):
        super().__init__(models, optimizers, device, loss_functions, target_update, gamma)
        self.FM = FM
        self.task = task
        self.vplot_range = vplot_range
        self.plot_color = plot_color

    def validate(self, batch):
        val_loss = {}
        val_plots = {}
        
        state = batch["obs"].to(self.device) #48
        next_state = batch["next_obs"].to(self.device) #48
        a_phys = batch["acts"].to(self.device) # 0-3
        reward = batch["rews"].to(self.device) #1
        done = batch["done"].to(self.device) # 0/1
        
        eval_q = self.models['eval_models']["dueling_dqn"](state)
        next_eval_q = self.models["target_models"]["dueling_dqn"](next_state)

        next_eval_q = next_eval_q.max(
            dim=1, keepdim=True
        )[0].detach()
        target = reward + self.gamma * next_eval_q * (1 - done)
        a_ai = np.argmax(eval_q.detach().cpu().numpy(),axis = 1) # 0-3
        ai_q = np.max(eval_q.detach().cpu().numpy(),axis = 1)
        phys_q = eval_q.gather(1, a_phys)

        q_value_loss = dqn_loss(phys_q, target)
        
        val_loss['val/dueling_loss'] = q_value_loss.item()
        val_loss['val/ai_q'] = ai_q.mean().item()
        val_loss['val/phys_q'] = phys_q.mean().item()
        
        mortality = batch["mort"]
        # acts_con = samples["acts_con"]
        # if sub_task == 'iv':
        #     v_plot = plot_individual_v(mortality, a_ai + 1, acts_con, 'iv', -800, 900, 50, 100)
        # elif sub_task == 'vaso':
        #     v_plot = plot_individual_v(mortality, a_ai + 1, acts_con, 'vaso', -0.6, 0.6, 0.05, 0.1)
        v_plot = plot_individual_v_dis(mortality, a_ai, a_phys, self.plot_color, self.task, self.vplot_range)
        mort_plot = plot_q_vs_mortality(mortality, phys_q.squeeze().detach().cpu().numpy())
        val_plots = {'v_plot': v_plot,
                     'mort_plot': mort_plot,}
        return  val_plots, val_loss

    def test(self, data):
        #eval_obs = torch.FloatTensor(data[FM_list + FM_context_list].values).to(self.device)
        #eval_obs = torch.FloatTensor(data[setting.state_col].values).to(self.device)

        if (self.task == 's1') | (self.task == 'S1'):
            a_phys = torch.Tensor(data["s1_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif (self.task == 's2') | (self.task == 'S2'):
            a_phys = torch.Tensor(data["s2_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif (self.task == 's3') | (self.task == 'S3'):
            a_phys = torch.Tensor(data["s3_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif (self.task == 'iv') | (self.task == 'IV Fluids'):
            a_phys = torch.Tensor(data["iv_fluids_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif (self.task == 'vaso') | (self.task == 'Vasopressors'):
            a_phys = torch.Tensor(data["vaso_vol_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif (self.task == 'diuretics') | (self.task == 'Diuretics'):
            a_phys = torch.Tensor(data["diuretics_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)

        if self.FM == True:
            eval_obs = torch.FloatTensor(data[setting.FM_list + setting.FM_context_list].values).to(self.device)
        else: 
            eval_obs = torch.FloatTensor(data[setting.state_col].values).to(self.device)


        eval_q = self.models['eval_models']["dueling_dqn"](eval_obs)
        a_ai = np.argmax(eval_q.detach().cpu().numpy(),axis = 1) +1
        ai_q = np.max(eval_q.detach().cpu().numpy(),axis = 1)
        phys_q = torch.cat((torch.full((eval_q.shape[0], 1), torch.nan), eval_q.cpu()), dim=1).gather(1, a_phys.cpu()).detach().numpy()
       
        # print("UNIQUE ACTION COUNT")
        # print(np.unique(a_ai,return_counts=True))

        # print("PHYS ACTION COUNT")
        # print(np.unique(a_phys.cpu(),return_counts=True))

        phys_q_average= round(np.nanmean(phys_q.flatten()),2)
        ai_q_average = round(ai_q.mean(),2)
        print('{} - average ai Q: {:.2f}, average phys Q: {:.2f}\n'.format(self.task, ai_q_average, phys_q_average))
    
        data['ai_action_solo_{}'.format(self.task)] = a_ai

        data['q_phys_solo_{}'.format(self.task)] = phys_q
        data['q_ai_solo_{}'.format(self.task)] = ai_q

        print(data.head(1))
        print(len(data))
        return data
    



class Qmix_EN(DuelingDQN):
    '''https://github.com/Lizhi-sjtu/MARL-code-pytorch/blob/main/3.QMIX_VDN_SMAC/qmix_smac.py'''
    def __init__(self,
                models,
                optimizers,
                device,
                loss_functions,
                eval_params,
                gamma: float = 0.99,
                target_update: int = 200,
                auto_entropy=True,
                target_entropy=-2,
                soft_tau=1e-2,
                action_quantiles = 5,
                cql_alpha = 0.1
                ):
        super().__init__(models, optimizers, device, loss_functions)

        self.eval_parameters = eval_params
        self.target_update = target_update
        self.train_step = 0
        self.auto_entropy = auto_entropy
        self.target_entropy = target_entropy
        self.gamma = gamma
        self.soft_tau = soft_tau
        self.log_alpha = torch.zeros(1, dtype=torch.float32, requires_grad=True, device=self.device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=3e-4)
        self.action_quantiles = action_quantiles
        self.cql_alpha = cql_alpha

    def logsumexp(self,q_values):
        return torch.logsumexp(q_values, dim=1, keepdim=True)

    def learn(self, batch):
        training_loss = {}
        self.train_step += 1
        acts_phys_calories = batch["acts_phys_calories"].to(self.device)
        acts_phys_protein = batch["acts_phys_protein"].to(self.device)
        acts_phys_water = batch["acts_phys_water"].to(self.device)

        obs = batch["obs"].to(self.device) # obs.shape=(128,16)
        next_obs = batch["next_obs"].to(self.device)

        reward = batch["rews"].to(self.device)
        done = batch["done"].to(self.device)

        # -------- Calories Agent --------
        q_all_calories = self.models["eval_models"]["calories"](obs)  # shape: (B, A)
        q_pi_calories = q_all_calories.gather(1, acts_phys_calories.reshape(-1,1))
        cql_reg_calories = self.logsumexp(q_all_calories) - q_pi_calories
        
        # -------- Protein Agent --------
        q_all_protein = self.models["eval_models"]["protein"](obs)
        q_pi_protein = q_all_protein.gather(1, acts_phys_protein.reshape(-1,1))
        cql_reg_protein = self.logsumexp(q_all_protein) - q_pi_protein

        # -------- Water Agent --------
        q_all_water = self.models["eval_models"]["water"](obs)
        q_pi_water = q_all_water.gather(1, acts_phys_water.reshape(-1,1))
        cql_reg_water = self.logsumexp(q_all_water) - q_pi_water
        
        with torch.no_grad():
            next_q_value_calories = self.models["target_models"]["calories"](next_obs)
            next_q_pi_calories = next_q_value_calories.max(dim=1, keepdim=True)[0].detach()
            next_q_value_protein = self.models["target_models"]["protein"](next_obs)
            next_q_pi_protein = next_q_value_protein.max(dim=1, keepdim=True)[0].detach()
            next_q_value_water = self.models["target_models"]["water"](next_obs)
            next_q_pi_water = next_q_value_water.max(dim=1, keepdim=True)[0].detach()
        
        # Get QMIX loss as before
        predicted_q_values = torch.stack((q_pi_calories, q_pi_protein, q_pi_water)).swapaxes(0,1)
        q_total_eval = self.models['eval_models']["qmix"](predicted_q_values, obs)
        
        predicted_next_q_values = torch.stack((next_q_pi_calories,next_q_pi_protein,next_q_pi_water)).swapaxes(0,1)
        q_total_target = self.models['target_models']["qmix"](predicted_next_q_values, next_obs)
        
        targets = reward + self.gamma * (1 - done) * q_total_target
        qmix_loss = F.mse_loss(q_total_eval , targets)
        
        # Combine CQL and QMIX loss
        total_loss = qmix_loss + self.cql_alpha * (cql_reg_calories.mean() + cql_reg_protein.mean() + cql_reg_water.mean())

        self.optimizers["qmix_and_dqns"].zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.eval_parameters, 10)
        self.optimizers["qmix_and_dqns"].step()

        training_loss['train/qmix_loss'] = qmix_loss.item()
        training_loss['train/cql_reg'] = (cql_reg_calories.mean() + cql_reg_protein.mean() + cql_reg_water.mean()).item()

        
        # # calories q calc
        # curr_q_value_calories = self.models["eval_models"]["calories"](obs)
        # curr_q_value_calories = curr_q_value_calories.gather(1, acts_phys_calories.reshape(-1,1))
        # with torch.no_grad():
        #     next_q_value_calories = self.models["target_models"]["calories"](next_obs)
        #     next_q_value_calories = next_q_value_calories.max(dim=1, keepdim=True)[0].detach()

        # # protein q calc
        # curr_q_value_protein = self.models["eval_models"]["protein"](obs)
        # curr_q_value_protein = curr_q_value_protein.gather(1, acts_phys_protein.reshape(-1,1))
        # with torch.no_grad():
        #     next_q_value_protein = self.models["target_models"]["protein"](next_obs)
        #     next_q_value_protein = next_q_value_protein.max(dim=1, keepdim=True)[0].detach()

        # # water q calc
        # curr_q_value_water = self.models["eval_models"]["water"](obs)
        # curr_q_value_water = curr_q_value_water.gather(1, acts_phys_water.reshape(-1,1))
        # with torch.no_grad():
        #     next_q_value_water = self.models["target_models"]["water"](next_obs)
        #     next_q_value_water = next_q_value_water.max(dim=1, keepdim=True)[0].detach()

        
        # train QMIX
        # predicted_q_values = torch.stack((curr_q_value_calories,curr_q_value_protein,curr_q_value_water)).swapaxes(0,1)
        # q_total_eval = self.models['eval_models']["qmix"](predicted_q_values, obs)
        
        # predicted_next_q_values = torch.stack((next_q_value_calories,next_q_value_protein,next_q_value_water)).swapaxes(0,1)
        # q_total_target = self.models['target_models']["qmix"](predicted_next_q_values, next_obs)
        
        # targets = reward + self.gamma * (1 - done) * q_total_target

        # loss = dqn_loss(q_total_eval, targets)

        # self.optimizers["qmix_and_dqns"].zero_grad()
        # loss.backward()
        # torch.nn.utils.clip_grad_norm_(self.eval_parameters, 10)  # gradient clipping
        # self.optimizers["qmix_and_dqns"].step()

        # training_loss['train/qmix_loss'] = loss.item()

        # if self.train_step % 500 == 0:
        #     print(loss)

        if self.train_step % self.target_update == 0:
            self.models['target_models']["calories"].load_state_dict(self.models['eval_models']["calories"].state_dict())
            self.models['target_models']["protein"].load_state_dict(self.models['eval_models']["protein"].state_dict())
            self.models['target_models']["water"].load_state_dict(self.models['eval_models']["water"].state_dict())

        return training_loss

    def validate(self, batch):
        val_loss = {}
        acts_phys_calories = batch["acts_phys_calories"].to(self.device)
        acts_phys_protein = batch["acts_phys_protein"].to(self.device)
        acts_phys_water = batch["acts_phys_water"].to(self.device)

        obs = batch["obs"].to(self.device) # obs.shape=(128,16)
        next_obs = batch["next_obs"].to(self.device)

        reward = batch["rews"].to(self.device)
        done = batch["done"].to(self.device)
        
        # -------- Calories Agent --------
        q_all_calories = self.models["eval_models"]["calories"](obs)  # shape: (B, A)
        q_pi_calories = q_all_calories.gather(1, acts_phys_calories.reshape(-1,1))
        a_ai_calories = np.argmax(q_all_calories.detach().cpu().numpy(),axis = 1)

        cql_reg_calories = self.logsumexp(q_all_calories) - q_pi_calories
        
        # -------- Protein Agent --------
        q_all_protein = self.models["eval_models"]["protein"](obs)
        q_pi_protein = q_all_protein.gather(1, acts_phys_protein.reshape(-1,1))
        a_ai_protein = np.argmax(q_all_protein.detach().cpu().numpy(),axis = 1)
        cql_reg_protein = self.logsumexp(q_all_protein) - q_pi_protein

        # -------- Water Agent --------
        q_all_water = self.models["eval_models"]["water"](obs)
        q_pi_water = q_all_water.gather(1, acts_phys_water.reshape(-1,1))
        a_ai_water = np.argmax(q_all_water.detach().cpu().numpy(),axis = 1)
        cql_reg_water = self.logsumexp(q_all_water) - q_pi_water
        
        with torch.no_grad():
            next_q_value_calories = self.models["target_models"]["calories"](next_obs)
            next_q_pi_calories = next_q_value_calories.max(dim=1, keepdim=True)[0].detach()
            next_q_value_protein = self.models["target_models"]["protein"](next_obs)
            next_q_pi_protein = next_q_value_protein.max(dim=1, keepdim=True)[0].detach()
            next_q_value_water = self.models["target_models"]["water"](next_obs)
            next_q_pi_water = next_q_value_water.max(dim=1, keepdim=True)[0].detach()

        # Get QMIX loss as before
        predicted_q_values = torch.stack((q_pi_calories, q_pi_protein, q_pi_water)).swapaxes(0,1)
        q_total_eval = self.models['eval_models']["qmix"](predicted_q_values, obs)
        
        predicted_next_q_values = torch.stack((next_q_pi_calories,next_q_pi_protein,next_q_pi_water)).swapaxes(0,1)
        q_total_target = self.models['target_models']["qmix"](predicted_next_q_values, next_obs)
        
        targets = reward + self.gamma * (1 - done) * q_total_target
        qmix_loss = F.mse_loss(q_total_eval , targets)
        
        # Combine CQL and QMIX loss
        total_loss = qmix_loss + self.cql_alpha * (cql_reg_calories.mean() + cql_reg_protein.mean() + cql_reg_water.mean())

        self.optimizers["qmix_and_dqns"].zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.eval_parameters, 10)
        self.optimizers["qmix_and_dqns"].step()

        val_loss['val/qmix_loss'] = qmix_loss.item()
        val_loss['val/cql_reg'] = (cql_reg_calories.mean() + cql_reg_protein.mean() + cql_reg_water.mean()).item()

        mortality = batch["mort"]
        #v_plot = plot_all_v_dis_validate_cardio(mortality, a_ai, a_phys)
        
        v_plot_calories = plot_individual_v_dis_validate(mortality, a_ai_calories, acts_phys_calories, action_quantiles = self.action_quantiles, treatment = 'calories', color = 'green')
        v_plot_protein = plot_individual_v_dis_validate(mortality, a_ai_protein, acts_phys_protein,  action_quantiles = self.action_quantiles, treatment = 'protein', color = 'red')
        v_plot_water = plot_individual_v_dis_validate(mortality, a_ai_water, acts_phys_water, action_quantiles = self.action_quantiles, treatment = 'water', color = 'blue')

        mort_plot = plot_q_vs_mortality(mortality, q_total_eval.squeeze().detach().cpu().numpy())

        val_plots = {'calories_plot': v_plot_calories,
                     'protein_plot': v_plot_protein,
                     'water_plot': v_plot_water,
                     'mort_plot': mort_plot,}
        return  val_plots, val_loss
    
    def test(self, df):
        for model in list(self.models['eval_models'].values()):
            model.eval()

        eval_obs = np.array(df[setting.state_col_full])
        eval_obs = torch.FloatTensor(eval_obs).to(self.device)

        acts_phys_calories = torch.Tensor(df['calories_quantile']).to(torch.int64).to(self.device).reshape(-1,1)
        acts_phys_protein = torch.Tensor(df['protein_quantile']).to(torch.int64).to(self.device).reshape(-1,1)
        acts_phys_water = torch.Tensor(df['water_quantile']).to(torch.int64).to(self.device).reshape(-1,1)

        with torch.no_grad():
            calories_qs = self.models['eval_models']["calories"](eval_obs)
            protein_qs = self.models['eval_models']["protein"](eval_obs)
            water_qs = self.models['eval_models']["water"](eval_obs)


        phys_calories_qs = calories_qs.gather(1,acts_phys_calories.reshape(-1,1))
        phys_protein_qs = protein_qs.gather(1,acts_phys_protein.reshape(-1,1))
        phys_water_qs = water_qs.gather(1,acts_phys_water.reshape(-1,1))


        ai_calories_qs = torch.max(calories_qs,dim=1)[0]
        ai_protein_qs = torch.max(protein_qs,dim=1)[0]
        ai_water_qs = torch.max(water_qs,dim=1)[0]


        df['ai_calories_quantile'] = torch.argmax(calories_qs,dim=1).cpu()
        df['ai_protein_quantile'] = torch.argmax(protein_qs,dim=1).cpu()
        df['ai_water_quantile'] = torch.argmax(water_qs,dim=1).cpu()

        phys_agent_qs = torch.stack((phys_calories_qs,phys_protein_qs,phys_water_qs)).swapaxes(0,1)
        ai_agent_qs = torch.stack((ai_calories_qs,ai_protein_qs,ai_water_qs)).swapaxes(0,1)

        # evaluate physician mixed action
        phys_qmix = self.models['eval_models']["qmix"](phys_agent_qs, eval_obs).squeeze(1).cpu().detach().numpy()
        ai_qmix = self.models['eval_models']["qmix"](ai_agent_qs, eval_obs).squeeze(1).cpu().detach().numpy()
        # phys_qmix[phys_qmix>25]=25
        # ai_qmix[ai_qmix>25]=25
        print('qmix - average ai Q: {:.2f}, average phys Q: {:.2f}\n'.format(round(ai_qmix.mean(),2), round(phys_qmix.mean(),2)))

        df['q_phys_qmix'] = phys_qmix
        df['q_ai_qmix'] = ai_qmix

        #df['q_phys_qmix'] = df['q_phys_qmix'].apply(lambda x: -setting.Q_threshold if x<-setting.Q_threshold else x if x<setting.Q_threshold else setting.Q_threshold)
        print(df.head(1))
        print(len(df))

        return df
    


## enteral

class enteral_policy(DuelingDQN):
    def __init__(self,
                models: Dict[str, torch.nn.Module],
                optimizers: Union[torch.optim.Optimizer, Dict[str, torch.optim.Optimizer]],
                device,
                action_map,
                state_col,
                action_quantiles,
                loss_functions = None,
                target_update: int = 200,
                gamma: float = 0.99,
                task = None,
                cql_alpha = 0.1,
                dqn_loss_lambda = 5,
                reward_thresh = 30,
                ):
        super().__init__(models, optimizers, device, loss_functions, target_update, gamma, cql_alpha, dqn_loss_lambda, reward_thresh)
        self.task = task
        self.action_map = action_map
        self.state_col = state_col
        self.reward_threshold = reward_thresh
        self.action_quantiles = action_quantiles
        
    def validate(self, batch):
        val_loss = {}
        val_plots = {}
        
        state = batch["obs"].to(self.device) #48
        next_state = batch["next_obs"].to(self.device) #48
        a_phys = batch["acts"].to(self.device) #4
        reward = batch["rews"].to(self.device) #1
        done = batch["done"].to(self.device) # 0/1
        glucose_dev = np.array(batch['glucose_dev']).flatten()
        phosphate_dev = np.array(batch['phosphate_dev']).flatten()
        sodium_dev = np.array(batch['sodium_dev']).flatten()
        bun_dev = np.array(batch['bun_dev']).flatten()

        
        eval_q = self.models['eval_models']["dueling_dqn"](state)
        next_eval_q = self.models["target_models"]["dueling_dqn"](next_state)

        next_eval_q = next_eval_q.max(
            dim=1, keepdim=True
        )[0].detach()
        
        target = reward + self.gamma * next_eval_q * (1 - done)
        a_ai = np.argmax(eval_q.detach().cpu().numpy(),axis = 1)
        ai_q = np.max(eval_q.detach().cpu().numpy(),axis = 1)
        phys_q = eval_q.gather(1, a_phys)
        a_phys = a_phys.flatten().cpu().numpy()


        mixed_individual_agent_actions = mapping_to_action_quantiles(a_ai, inv_action_map=self.action_map) 
        mixed_individual_phys_actions = mapping_to_action_quantiles(np.array(a_phys.squeeze()), inv_action_map=self.action_map)

        calories_quantile_ai  = [item[0] for item in mixed_individual_agent_actions]
        protein_quantile_ai  = [item[1] for item in mixed_individual_agent_actions]
        water_quantile_ai  = [item[2] for item in mixed_individual_agent_actions]

        calories_quantile  = [item[0] for item in mixed_individual_phys_actions]
        protein_quantile  = [item[1] for item in mixed_individual_phys_actions]
        water_quantile  = [item[2] for item in mixed_individual_phys_actions]
        
        calories_quantile_ai = np.array(calories_quantile_ai).flatten()
        calories_quantile = np.array(calories_quantile).flatten()

        protein_quantile_ai = np.array(protein_quantile_ai).flatten()
        protein_quantile = np.array(protein_quantile).flatten()

        water_quantile_ai = np.array(water_quantile_ai).flatten()
        water_quantile = np.array(water_quantile).flatten()
        
                
        df = pd.DataFrame({
            "done": done.squeeze().cpu().numpy(),
            "glucose_dev": glucose_dev,
            "phosphate_dev": phosphate_dev,
            "sodium_dev": sodium_dev,
            "bun_dev": bun_dev,
            "calories_quantile": calories_quantile,
            "protein_quantile": protein_quantile,
            "water_quantile": water_quantile,
            "calories_quantile_ai": calories_quantile_ai,
            "protein_quantile_ai": protein_quantile_ai,
            "water_quantile_ai": water_quantile_ai,

        })

        df["step_id"] = df.groupby(df["done"].shift(fill_value=0).cumsum()).cumcount()
        df[df["done"]!=1]
        df.reset_index(inplace=True,drop=True)
        
        df_3days = df[df.step_id<=18] # first 3 days to represent early EN
        df_3days.reset_index(drop=True,inplace=True)

        # q_value_loss = dqn_loss(phys_q, target)
        
        # val_loss['val/dueling_loss'] = q_value_loss.item()
        # val_loss['val/ai_q'] = ai_q.mean().item()
        # val_loss['val/phys_q'] = phys_q.mean().item()
        

        # calc loss
        dqn_loss = enteral_policy.calc_dqn_loss(phys_q, target, reg_lambda= self.dqn_loss_lambda, REWARD_THRESHOLD=self.reward_threshold)
        a_phys_tensor = torch.tensor(a_phys).unsqueeze(1)
        cql_loss = enteral_policy.calc_cql_loss(eval_q, a_phys_tensor)
        q_value_loss = dqn_loss + self.cql_alpha * cql_loss
        #q_value_loss = sepsis_policy.calc_dqn_loss(phys_q, target)
        
        val_loss['val/dueling_loss'] = q_value_loss.item()
        val_loss['val/ai_q'] = ai_q.mean().item()
        val_loss['val/phys_q'] = phys_q.mean().item()
        
        mortality = batch["mort"]

        v_plot = plot_all_v_dis_validate(mortality, a_ai, a_phys, inv_action_map=self.action_map, action_quantiles = self.action_quantiles)
        
        glucose_plot = plot_biomarker_uplot_valid(phys_action=df['calories_quantile'],
                                                     ai_action=df['calories_quantile_ai'], bio_dev=df['glucose_dev'],
                                                     biomarker_name='glucose', action_name='calories')
        
        # phosphate_plot = plot_biomarker_uplot_valid(phys_action=df['calories_quantile'],
        #                                         ai_action=df['calories_quantile_ai'], bio_dev=df['phosphate_dev'],
        #                                         biomarker_name='phosphate', action_name='calories', color='yellowgreen')
        
        # protein phopshate
        phosphate_plot = plot_biomarker_uplot_valid(phys_action=df['protein_quantile'],
                                        ai_action=df['protein_quantile_ai'], bio_dev=df['phosphate_dev'],
                                        biomarker_name='phosphate', action_name='protein', color='yellowgreen')

        # refeeding only 3 days of phosphate dev
        # phosphate_plot = plot_biomarker_uplot_valid(phys_action=df_3days['calories_quantile'],
        #                                         ai_action=df_3days['calories_quantile_ai'], bio_dev=df_3days['phosphate_dev'],
        #                                         biomarker_name='phosphate', action_name='calories', color='yellowgreen')
        
        sodium_plot = plot_biomarker_uplot_valid(phys_action=df['water_quantile'],
                                        ai_action=df['water_quantile_ai'], bio_dev=df['sodium_dev'],
                                        biomarker_name='sodium', action_name='water', color ='goldenrod', units='mmol/L')
        
        bun_plot = plot_biomarker_uplot_valid(phys_action=df['protein_quantile'],
                                ai_action=df['protein_quantile_ai'], bio_dev=df['bun_dev'],
                                biomarker_name='bun', action_name='protein',color='maroon')

        mort_plot = plot_q_vs_mortality(mortality, phys_q.squeeze().detach().cpu().numpy())
        val_plots = {'v_plot': v_plot,
                     'glucose_plot': glucose_plot,
                     'phosphate_plot': phosphate_plot,
                     'sodium_plot': sodium_plot,
                     'bun_plot': bun_plot,
                     #'mixed_v_plot': mixed_v_plot,
                     'mort_plot': mort_plot}
        return val_plots, val_loss

    def test(self, data):
        self.models['eval_models']["dueling_dqn"].eval()

        acts_phys = np.array(data['phys_actions_enteral']).reshape(-1,1)
        acts_aspen = np.array(data['aspen_actions_enteral']).reshape(-1,1)
        acts_bc = np.array(data['bc_actions_enteral']).reshape(-1,1)
        acts_random = np.array(data['random_actions_enteral']).reshape(-1,1)


        eval_obs = torch.FloatTensor(np.array(data[self.state_col])).to(self.device)

        eval_q = self.models['eval_models']["dueling_dqn"](eval_obs)
        eval_q = eval_q.detach().cpu().numpy()

        ai_action = np.argmax(np.array(eval_q),axis = 1)
        ai_q = np.max(np.array(eval_q),axis = 1)

        phys_qs = np.take_along_axis(eval_q,acts_phys,1)
        aspen_qs = np.take_along_axis(eval_q,acts_aspen,1)
        bc_qs = np.take_along_axis(eval_q,acts_bc,1)
        random_qs = np.take_along_axis(eval_q,acts_random,1)



        print(self.task +' ACTIONS')
        print(str(len(np.unique(ai_action))) + ' Unique Actions out of '+ str(len(self.action_map)))
        #print(Counter(ai_action))
        print(Counter(int(x) for x in ai_action))
        #print(np.unique(ai_action,return_counts=True))

        print('Mean AI Q: {:.2f}, Mean Phys Q: {:.2f}, Mean Aspen Q: {:.2f}, Mean BC Q: {:.2f}, Mean Random Q: {:.2f}\n'.format(round(ai_q.mean(),2),\
                                                                            round(np.nanmean(phys_qs.flatten()),2), round(np.nanmean(aspen_qs.flatten()),2),\
                                                                            round(np.nanmean(bc_qs.flatten()),2), round(np.nanmean(random_qs.flatten()),2)))         

        data['ai_actions_enteral'] = ai_action
        data['q_phys_enteral'] = phys_qs
        data['q_ai_enteral'] = ai_q
        data['q_aspen_enteral'] = aspen_qs
        data['q_bc_enteral'] = bc_qs
        data['q_random_enteral'] = random_qs


        individual_actions = mapping_to_action_quantiles(ai_action,inv_action_map=self.action_map) 

        data['calories_quantile_ai']  = [item[0] for item in individual_actions]
        data['protein_quantile_ai']  = [item[1] for item in individual_actions]
        data['water_quantile_ai']  = [item[2] for item in individual_actions]

        print(data.head(1))
        print(len(data))

        return data
    

class single_EN(DuelingDQN):
    def __init__(self,
                models: Dict[str, torch.nn.Module],
                optimizers: Union[torch.optim.Optimizer, Dict[str, torch.optim.Optimizer]],
                device,
                state_col,
                action_quantiles,
                en_action,
                loss_functions = None,
                target_update: int = 200,
                gamma: float = 0.99,
                cql_alpha = 0.1,
                dqn_loss_lambda = 5,
                reward_thresh = 30,
                ):
        super().__init__(models, optimizers, device, loss_functions, target_update, gamma, cql_alpha, dqn_loss_lambda, reward_thresh)
        self.state_col = state_col
        self.reward_threshold = reward_thresh
        self.action_quantiles = action_quantiles
        self.en_action = en_action
        
    def validate(self, batch):
        val_loss = {}
        val_plots = {}
        
        state = batch["obs"].to(self.device) #48
        next_state = batch["next_obs"].to(self.device) #48
        a_phys = batch["acts"].to(self.device) #4
        reward = batch["rews"].to(self.device) #1
        done = batch["done"].to(self.device) # 0/1
        
        eval_q = self.models['eval_models']["dueling_dqn"](state)
        next_eval_q = self.models["target_models"]["dueling_dqn"](next_state)

        next_eval_q = next_eval_q.max(
            dim=1, keepdim=True
        )[0].detach()
        
        target = reward + self.gamma * next_eval_q * (1 - done)
        a_ai = np.argmax(eval_q.detach().cpu().numpy(),axis = 1)
        ai_q = np.max(eval_q.detach().cpu().numpy(),axis = 1)
        phys_q = eval_q.gather(1, a_phys)
        a_phys = a_phys.flatten().cpu().numpy()

        # calc loss
        dqn_loss = single_EN.calc_dqn_loss(phys_q, target, reg_lambda= self.dqn_loss_lambda, REWARD_THRESHOLD=self.reward_threshold)
        a_phys_tensor = torch.tensor(a_phys).unsqueeze(1)
        cql_loss = single_EN.calc_cql_loss(eval_q, a_phys_tensor)
        q_value_loss = dqn_loss + self.cql_alpha * cql_loss
        
        val_loss['val/dueling_loss'] = q_value_loss.item()
        val_loss['val/ai_q'] = ai_q.mean().item()
        val_loss['val/phys_q'] = phys_q.mean().item()
        
        mortality = batch["mort"]

        v_plot = plot_individual_v_dis_validate(mortality, a_ai, a_phys, action_quantiles = self.action_quantiles, treatment = self.en_action)

        mort_plot = plot_q_vs_mortality(mortality, phys_q.squeeze().detach().cpu().numpy())
        val_plots = {'v_plot': v_plot,
                     #'mixed_v_plot': mixed_v_plot,
                     'mort_plot': mort_plot}
        return val_plots, val_loss

    def test(self, data):
        self.models['eval_models']["dueling_dqn"].eval()

        acts_phys = np.array(data[self.en_action + '_quantile']).reshape(-1,1)
        eval_obs = torch.FloatTensor(np.array(data[self.state_col])).to(self.device)

        eval_q = self.models['eval_models']["dueling_dqn"](eval_obs)
        eval_q = eval_q.detach().cpu().numpy()

        ai_action = np.argmax(np.array(eval_q),axis = 1)
        ai_q = np.max(np.array(eval_q),axis = 1)

        phys_qs = np.take_along_axis(eval_q,acts_phys,1)

        print(self.en_action +' ACTIONS')
        print(Counter(ai_action))
        #print(np.unique(ai_action,return_counts=True))

        print('average ai Q: {:.2f}, average phys Q: {:.2f}\n'.format(round(ai_q.mean(),2), round(np.nanmean(phys_qs.flatten()),2)))

        data['ai_' + self.en_action + '_quantile'] = ai_action
        data['q_phys_enteral'] = phys_qs
        data['q_ai_enteral'] = ai_q


        print(data.head(1))
        print(len(data))

        return data

