
import random
import pandas as pd
import argparse
from policy_main import *
from trainer import *
import setting
from utils_main import *
import os
import shutil
import json

import xgboost as xgb
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import numpy as np


def train_behavior_policy(df, filename ):
    
    import xgboost as xgb
    from sklearn.model_selection import ParameterGrid
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    import numpy as np



    def evaluate_model(model, X_val, y_val):
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)

        accuracy = round(accuracy_score(y_val, y_pred), 3)
        f1 = round(f1_score(y_val, y_pred, average='weighted'), 3)
        precision = round(precision_score(y_val, y_pred, average='weighted', zero_division=0), 3)
        recall = round(recall_score(y_val, y_pred, average='weighted', zero_division=0), 3)

        try:
            auc = round(roc_auc_score(y_val, y_proba, multi_class='ovr'), 3)
        except ValueError:
            auc = float('nan')

        return {
            "Accuracy": accuracy,
            "F1 Score": f1,
            "Precision": precision,
            "Recall": recall,
            "AUC": auc
        }

    def run_xgb_grid_search(X_train, y_train, X_val, y_val, param_grid, num_classes):
        best_model = None
        best_metrics = None
        best_params = None
        best_score = float('-inf')

        for params in ParameterGrid(param_grid):
            print(f"Training with parameters: {params}")
            model = xgb.XGBClassifier(
                objective='multi:softprob',
                num_class=num_classes,
                eval_metric='mlogloss',
                random_state=42,
                **params
            )
            model.fit(X_train, y_train)
            metrics = evaluate_model(model, X_val, y_val)

            score = metrics["AUC"] if not np.isnan(metrics["AUC"]) else metrics["F1 Score"]
            if score > best_score:
                best_score = score
                best_model = model
                best_metrics = metrics
                best_params = params
            
            #print(f"Metrics: {metrics}")

        print(f"Best model parameters: {best_params}")
        print(f"Best validation metrics: {best_metrics}")
        return best_model, best_metrics, best_params


    from sklearn.model_selection import train_test_split

    # Define inputs
    X_train = df[df['train_test'] == 'train'][setting.state_col_full].to_numpy()
    X_val = df[df['train_test'] == 'test'][setting.state_col_full].to_numpy()
    y_train = df[df['train_test'] == 'train']['phys_actions_enteral'].to_numpy()
    y_val = df[df['train_test'] == 'test']['phys_actions_enteral'].to_numpy()

    num_classes = len(np.unique(y_train))

    # Define hyperparameter grid
    # param_grid = {
    #     'max_depth': [6],
    #     'learning_rate': [0.1],
    #     'n_estimators': [200],
    #     'subsample': [0.8],
    #     'colsample_bytree': [1.0]
    # }

    # param_grid = {
    #     'max_depth': [4, 6, 8],
    #     'learning_rate': [0.1],
    #     'n_estimators': [100, 200, 300],
    #     'subsample': [0.8],
    #     'colsample_bytree': [1.0]
    # }
    
    param_grid = {
        'max_depth': [6],
        'learning_rate': [0.1],
        'n_estimators': [200],
        'subsample': [0.8],
        'colsample_bytree': [1.0]
    }


    # Run grid search
    _, _, best_params = run_xgb_grid_search(X_train, y_train, X_val, y_val, param_grid, num_classes)

    # Combine train and validation data
    X_full = df[df['train_test'].isin(['train', 'test'])][setting.state_col_full].to_numpy()
    y_full = df[df['train_test'].isin(['train', 'test'])]['phys_actions_enteral'].to_numpy()

    best_model = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=num_classes,
        eval_metric='mlogloss',
        random_state=42,
        **best_params
    )

    best_model.fit(X_full, y_full)

    # ==== Evaluate on the same full dataset ====
    metrics = evaluate_model(best_model, X_full, y_full)

    # ==== Output ====
    print(f"Full BM trained with params: {best_params}")
    print(f"BM Evaluation Metrics on Full Dataset: {metrics}")

    best_model.save_model(filename)  # or .model, .bin
    
    return best_model


def get_baseline_policies(df,filename):
    
    df = df.copy()
    
    if not os.path.exists(filename):
        print('training behavior policy')
        bpm = train_behavior_policy(df,filename)   # else load existing transition model
    else:
        print('loading behavior policy')
        bpm = xgb.XGBClassifier()
        bpm.load_model(filename)
        print('behavior policy model loaded')
        

    # 1. Prepare the state inputs and actions taken from your offline dataset
    X_offline = df[setting.state_col_full].to_numpy()  # shape: (N, state_dim)
    actions_taken = df['phys_actions_enteral'].to_numpy()  # shape: (N,)

    # 2. Use trained model to get predicted probabilities
    behavior_probs = bpm.predict_proba(X_offline)  # shape: (N, num_actions)

    # 3. Extract the probability for the action actually taken by the clinician
    # Each row i in behavior_probs corresponds to state i, and we want behavior_probs[i, actions_taken[i]]
    clinician_action_probs = behavior_probs[np.arange(len(actions_taken)), actions_taken]
   
   # get behavior cloning policy
    bc_actions = np.argmax(behavior_probs, axis=1)
    df['bc_actions_enteral'] = bc_actions
    df['random_actions_enteral'] = np.random.randint(min(df.phys_actions_enteral), max(df.phys_actions_enteral), size=len(df))

    df['clinician_action_prob'] = clinician_action_probs

    return df



def calculate_cwpdis(
    df, num_actions, reward_col, ai_col, trajectory_col, step_col, gamma=0.99, 
    num_bootstrap=1000, ci=0.95, behavior_probs_col=None, soften=0.95):
    
    df = df.copy()

    phys_actions = torch.tensor(df['phys_actions_enteral']).view(-1, 1)

    model_probs = np.full((len(df), num_actions), (1 - soften) / (num_actions - 1))
    model_probs[np.arange(len(df)), df[ai_col]] = soften
    model_probs_for_phys_action = torch.tensor(model_probs).gather(1, phys_actions).squeeze()

    df['rho_t'] = model_probs_for_phys_action /torch.tensor(df[behavior_probs_col], dtype=torch.float64)
    #df['rho_t'] = df['rho_t'].clip(0.01, 20)

    # Step 1: normalize rho_t per timestep (not rho_1t!)
    normalization = df.groupby(step_col)['rho_t'].mean().reset_index().rename(columns={'rho_t': 'w_t'})
    df = df.merge(normalization, on=step_col, how='left')
    df['normalized_rho_t'] = df['rho_t'] / df['w_t']

    # Step 2: compute discounted reward per step
    df['discounted_reward'] = (gamma ** df[step_col]) * df[reward_col]

    # Step 3: compute weighted discounted reward per step
    df['weighted_discounted_reward'] = df['normalized_rho_t'] * df['discounted_reward']

    # Step 4: group by trajectory and sum over time to get CWPDIS return per trajectory
    trajectory_returns = df.groupby(trajectory_col)['weighted_discounted_reward'].sum().reset_index(name='V_CWPDIS_i')

    # Step 5: estimate mean, std, CI with bootstrapping
    cwpdis_estimate = trajectory_returns['V_CWPDIS_i'].mean()

    bootstrap_estimates = [
        trajectory_returns.sample(frac=1, replace=True)['V_CWPDIS_i'].mean()
        for _ in range(num_bootstrap)
    ]

    std_dev = np.std(bootstrap_estimates)
    lower = np.percentile(bootstrap_estimates, (1 - ci) / 2 * 100)
    upper = np.percentile(bootstrap_estimates, (1 + ci) / 2 * 100)

    results = {
        "CWPDIS Estimate": round(cwpdis_estimate, 2),
        "Standard Deviation": round(std_dev, 2),
        f"{int(ci*100)}% CI Lower Bound": round(lower, 2),
        f"{int(ci*100)}% CI Upper Bound": round(upper, 2),
    }

    print(f"{ai_col} CWPDIS Estimate: {results['CWPDIS Estimate']} ± {results['Standard Deviation']} "
          f"[{results[f'{int(ci*100)}% CI Lower Bound']} - {results[f'{int(ci*100)}% CI Upper Bound']}]")

    return results, df



def calculate_wis(
    df, num_actions, reward_col, ai_col, trajectory_col, step_col, gamma=0.9, num_bootstrap=1000, ci=0.95, behavior_probs_col=None,
    soften=0.95):
    """
    Computes Weighted Importance Sampling (WIS) using model and behavior policy probabilities.
    Softens the deterministic model policy so that the best action gets 0.95 probability, and other actions share the remaining probability equally.

    Args:
    - df (pd.DataFrame): Dataset with trajectories.
    - num_actions (int): Total number of possible actions.
    - model (str): Model name for extracting action probabilities.
    - reward_col (str): Column name for observed rewards.
    - trajectory_col (str): Column name identifying different trajectories.
    - step_col (str): Column name indicating the step in the trajectory.
    - gamma (float): Discount factor for rewards (default = 0.99).
    - num_bootstrap (int): Number of bootstrap resamples for confidence intervals.
    - ci (float): Confidence interval level (default = 0.95).
    - behavior_probs_col (str): Column containing probabilities assigned by behavior policy.

    Returns:
    - results (dict): Contains WIS estimate, standard deviation, and confidence bounds.
    """
    df = df.copy()  # Avoid modifying the original DataFrame

    phys_actions = torch.tensor(df['phys_actions_enteral']).view(-1, 1)

    model_probs = np.full((len(df), num_actions), (1 - soften) / (num_actions - 1))  # Assign equal probability to non-selected actions
    model_probs[np.arange(len(df)), df[ai_col]] = soften  # Assign 0.95 to the chosen AI action
    model_probs_for_phys_action = torch.tensor(model_probs).gather(1, phys_actions).squeeze()  # Get probs of true actions
    
    # Step 2: Compute per-step importance ratio (rho_t) using model and behavior probabilities
    df['rho_t'] = model_probs_for_phys_action / torch.tensor(df[behavior_probs_col], dtype=torch.float64)
    
    #Clip importance ratios to prevent extreme values
    df['rho_t'] = df['rho_t'].clip(0.01, 20)
    # lower_clip = np.percentile(df['rho_t'], 5)  # 5th percentile
    # upper_clip = np.percentile(df['rho_t'], 95)  # 95th percentile
    # df['rho_t'] = df['rho_t'].clip(lower_clip, upper_clip)
    
    # Step 3: Compute cumulative importance ratio (rho_1:t)
    df['rho_1t'] = df.groupby(trajectory_col)['rho_t'].cumprod()
    
    # Step 4: Compute discounted rewards
    df['discounted_reward'] = (gamma ** df[step_col]) * df[reward_col]
    
    # Step 5: Compute normalization factor w_t (averaging rho_1t across all trajectories at each step)
    normalization_factor = df.groupby(step_col)['rho_1t'].mean().reset_index().rename(columns={'rho_1t': 'w_t'})
    
    # Merge with the original dataframe to apply normalization
    df = df.merge(normalization_factor, on=step_col, how='left')
    
    # Step 6: Compute per-step normalized importance weight
    df['rho_1t_normalized'] = df['rho_1t'] / df['w_t']
    
    df2 = df.copy()
    
    # Step 7: Compute per-trajectory WIS estimate V_WIS^(i)
    trajectory_wis = df.groupby(trajectory_col).apply(
        lambda x: x['rho_1t_normalized'].iloc[-1] * np.sum(x['discounted_reward']), include_groups=False
    ).reset_index().rename(columns={0: 'V_WIS_i'})
    
    # Step 8: Compute final WIS estimate as average across trajectories
    wis_estimate = trajectory_wis['V_WIS_i'].mean()
    
    # Step 9: Bootstrapping for Confidence Intervals and Standard Deviation
    bootstrap_estimates = []
    for _ in range(num_bootstrap):
        sampled_trajectories = trajectory_wis.sample(frac=1, replace=True)  # Sample full trajectories, not individual rows
        bootstrap_estimates.append(sampled_trajectories['V_WIS_i'].mean())
    
    # Compute standard deviation
    std_dev = np.std(bootstrap_estimates)
    
    # Compute confidence intervals
    lower_bound = np.percentile(bootstrap_estimates, (1 - ci) / 2 * 100)
    upper_bound = np.percentile(bootstrap_estimates, (1 + ci) / 2 * 100)
    
    wis_values = {
        "WIS Estimate": round(wis_estimate, 2),
        "Standard Deviation": round(std_dev, 2),
        f"{int(ci*100)}% CI Lower Bound": round(lower_bound, 2),
        f"{int(ci*100)}% CI Upper Bound": round(upper_bound, 2),
    }
    
    print(f"{ai_col} WIS Estimate: {wis_values['WIS Estimate']} ± {wis_values['Standard Deviation']} "
          f"[{wis_values['95% CI Lower Bound']} - "
          f"{wis_values['95% CI Upper Bound']}]")
    
    return wis_values, df2


def calculate_IS_metrics(test_data,num_actions,rew_func):
    print('')

    wis_results_fixed_bootstrap,check = calculate_wis(
    test_data, num_actions=num_actions,  ai_col='ai_actions_enteral', behavior_probs_col='clinician_action_prob',
    reward_col=rew_func, trajectory_col="stay_id", step_col="step_id"
)

    wis_results_fixed_bootstrap,check = calculate_wis(
        test_data, num_actions=num_actions,  ai_col='phys_actions_enteral', behavior_probs_col='clinician_action_prob',
        reward_col=rew_func, trajectory_col="stay_id", step_col="step_id"
    )
    
    wis_results_fixed_bootstrap,check = calculate_wis(
        test_data, num_actions=num_actions,  ai_col='aspen_actions_enteral', behavior_probs_col='clinician_action_prob',
        reward_col=rew_func, trajectory_col="stay_id", step_col="step_id"
    )
    
    wis_results_fixed_bootstrap,check = calculate_wis(
        test_data, num_actions=num_actions,  ai_col='bc_actions_enteral', behavior_probs_col='clinician_action_prob',
        reward_col=rew_func, trajectory_col="stay_id", step_col="step_id"
    )
    
    wis_results_fixed_bootstrap,check = calculate_wis(
        test_data, num_actions=num_actions,  ai_col='random_actions_enteral', behavior_probs_col='clinician_action_prob',
        reward_col=rew_func, trajectory_col="stay_id", step_col="step_id"
    )
    
    
    cwpis_results_fixed_bootstrap,check = calculate_cwpdis(
    test_data, num_actions=num_actions,  ai_col='ai_actions_enteral', behavior_probs_col='clinician_action_prob',
    reward_col=rew_func, trajectory_col="stay_id", step_col="step_id"
)

    cwpis_results_fixed_bootstrap,check = calculate_cwpdis(
        test_data, num_actions=num_actions,  ai_col='phys_actions_enteral', behavior_probs_col='clinician_action_prob',
        reward_col=rew_func, trajectory_col="stay_id", step_col="step_id"
    )
    
    cwpis_results_fixed_bootstrap,check = calculate_cwpdis(
        test_data, num_actions=num_actions,  ai_col='aspen_actions_enteral', behavior_probs_col='clinician_action_prob',
        reward_col=rew_func, trajectory_col="stay_id", step_col="step_id"
    )
    
    cwpis_results_fixed_bootstrap,check = calculate_cwpdis(
        test_data, num_actions=num_actions,  ai_col='bc_actions_enteral', behavior_probs_col='clinician_action_prob',
        reward_col=rew_func, trajectory_col="stay_id", step_col="step_id"
    )
    
    cwpis_results_fixed_bootstrap,check = calculate_cwpdis(
        test_data, num_actions=num_actions,  ai_col='random_actions_enteral', behavior_probs_col='clinician_action_prob',
        reward_col=rew_func, trajectory_col="stay_id", step_col="step_id"
    )