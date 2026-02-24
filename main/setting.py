import numpy as np
import pandas as pd
import torch

device = "cuda:7" if torch.cuda.is_available() else "cpu"
device = "cpu"


state_col= ['propofol', 'MechVent', 'readmission', 'rrt','burns','ckd','iv_fluids',
                 'diabetes','sepsis3','trauma', 'gender',
            'age', 'weight','shock_index','elixhauser_vanwalraven',
              'heartrate', 'respiratoryrate', 'spo2', 'temperature',
              'sbp', 'dbp', 'mbp', 'lactate', 'bicarbonate','phosphate', 'pao2', 'paco2', 'pH',
              'hemoglobin', 'baseexcess', 'chloride', 'glucose', 'calcium','ionized_calcium',
              'potassium', 'sodium', 'co2', 'pao2fio2ratio', 'wbc', 'platelet', 'bun',
              'creatinine', 'ptt', 'pt', 'inr', 'ast', 'alt', 'bilirubin_total','albumin','magnesium',
              'gcs', 'fio2', 'urine_output', 'output_total', 'sofa_24hours','bloc','calories_prev','protein_prev',
              'water_prev','calories_cumsum','protein_cumsum', 'vaso_vol', 'insulin','insulin_cumsum_24h']

state_col_full = state_col + [i + '_roc' for i in state_col]
non_roc = ['MechVent', 'height', 'readmission', 'rrt', 'burns', 'ckd', 'diabetes', 'sepsis3', 'trauma', 'age', 'gender', 'elixhauser_vanwalraven', 'bloc',
           'calories_prev','protein_prev','water_prev','calories_cumsum','protein_cumsum', 'insulin', 'insulin_cumsum_24h', 'iv_fluids','propofol','vaso_vol',
           'output_total']
non_roc = [i + '_roc' for i in non_roc]

state_col_full = sorted(list(set(state_col_full) - set(non_roc)))

next_state_col_full = ['next_' + i for i in state_col_full]

binary_vars = ['gender','MechVent','readmission', 'rrt', 'burns','ckd','diabetes','sepsis3','trauma']

n_features = len(state_col)

n_action = 5
action_level = 5
str_quant = '_quantile'



