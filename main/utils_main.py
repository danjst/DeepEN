import pandas as pd
import numpy as np
import wandb
import torch
import matplotlib.pyplot as plt
from scipy.stats import sem
import setting
import copy
from matplotlib.ticker import FormatStrFormatter
import json
import seaborn as sns
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
import re
from matplotlib.ticker import FormatStrFormatter
from sklearn.preprocessing import StandardScaler, MinMaxScaler


###############   training   ###################
def dqn_loss(curr_q_value, target, reg_lambda = 5, REWARD_THRESHOLD = 20):
    reg_vector = torch.maximum(torch.abs(curr_q_value)-REWARD_THRESHOLD,torch.tensor(0.0))
    reg_term = torch.sum(reg_vector)
    loss = torch.mean((target - curr_q_value) ** 2) + (reg_lambda * reg_term)
    return loss

###############   evaluation   ###################
action_types = ['calories', 'protein', 'water']
#n_action = 5

        
def tag_conc_rate_and_diff_mean(dt):
    for v in action_types:
        dt[v + '_conc_rate'] = dt[v + '_conc'].mean()
        dt[v + '_diff_mean'] = dt[v + '_diff'].mean()
    return dt


def plot_SOFA_diff_dis(data, res_dir):
    # Low SOFA
    df_test_orig_low = data[data['ori_sofa_24hours'] <= 5]

    # Mid SOFA
    df_test_orig_mid = data[data['ori_sofa_24hours'] > 5]
    df_test_orig_mid = df_test_orig_mid[df_test_orig_mid['ori_sofa_24hours'] < 15]

    # High SOFA
    df_test_orig_high = data[data['ori_sofa_24hours'] >= 15]

    inv_action_map = {}
    count = 0
    for i in range(n_action):
        for j in range(n_action):
            inv_action_map[count] = [i,j]
            count += 1

    plot_all_v_dis(df_test_orig_low, inv_action_map, 'Low SOFA', res_dir)
    plot_all_v_dis(df_test_orig_mid, inv_action_map, 'Medium SOFA', res_dir)
    plot_all_v_dis(df_test_orig_high, inv_action_map, 'High SOFA', res_dir)
    




def action_concordant_rate(data, res_dir):
    conc_dt = pd.DataFrame()
    for i,v in enumerate(action_types):
        phys_col = v + setting.str_quant
        ai_col = v + '_level_ai' 
        conc_dt.loc[v, 'concordant_rate'] = str(round(np.mean(data[phys_col] == data[ai_col])*100,1)) + '%'
        
    conc_dt.loc['all', 'concordant_rate'] = str(round(np.mean(data['phys_actions_cardio'] == data['cardio_only_ai_action'])*100,1)) + '%'
    
    conc_dt.to_csv(res_dir + 'action_concordant_rate.csv', encoding = 'gb18030')
    
    return conc_dt

def sliding_mean(data_array, window=1):
    new_list = []
    for i in range(len(data_array)):
        indices = range(max(i - window + 1, 0),
                        min(i + window + 1, len(data_array)))
        avg = 0
        for j in indices:
            avg += data_array[j]
        avg /= float(len(indices))
        new_list.append(avg)     
    return np.array(new_list)



def make_plot_data(df_diff, start_i, end_i, inter_i, step_i):
    bin_medians = []
    mort = []
    mort_std= []
    i = start_i
    while i <= end_i:
        count =df_diff.loc[(df_diff['diff']>i-inter_i) & (df_diff['diff']<i+inter_i)]
        try:
            res = sum(count['mort'])/float(len(count))
            if len(count) >=2:
                bin_medians.append(i)
                mort.append(res)
                mort_std.append(sem(count['mort']))
        except ZeroDivisionError:
            pass
        i += step_i
    return bin_medians, mort, mort_std
    

def plot_q_vs_mortality(mortality, q_vals_phys):
    pp = pd.Series(q_vals_phys)
    # phys_df = pd.DataFrame(pp, columns=['value'])
    phys_df = pd.DataFrame(pp)
    phys_df['mort'] = copy.deepcopy(mortality)
    
    bin_medians = []
    mort = []
    mort_std = []
    
    increment = round((pp.quantile(0.99)- pp.quantile(0.01))/20, 5)
    half_increment = increment/2
    i = pp.quantile([0.01,0.99]).values[0]
    while (i <= pp.quantile([0.05,0.90]).values[1]):
        count =phys_df.loc[(phys_df.iloc[:, 0]>i-half_increment) & (phys_df.iloc[:, 0]<i+half_increment)]
        try:
            res = sum(count['mort'])/float(len(count))
            if len(count) >=2:
                bin_medians.append(i)
                mort.append(res)
                mort_std.append(sem(count['mort']))
        except ZeroDivisionError:
            pass
        i += half_increment
        
    fig =plt.figure(figsize=(5, 4.5), facecolor='white')
    ax = fig.add_subplot(111)
    ax.plot(bin_medians, sliding_mean(mort))
    ax.fill_between(bin_medians, sliding_mean(mort) - 1*sliding_mean(mort_std),  
                     sliding_mean(mort) + 1*sliding_mean(mort_std), color='#ADD8E6')
    ax.grid()
    #plt.xticks(range(0,20,5))

    plt.xticks(fontsize=16)
    r = [float(i)/10 for i in range(0,11,1)]
    _ = plt.yticks(r, fontsize = 16)
    # _ = plt.title("Mortality vs Expected Return", fontsize=22)  
    _ = plt.ylabel("Mortality",fontsize=20, labelpad=10) 
    _ = plt.xlabel("Expected Return",fontsize=20, labelpad=10) 
    fig.tight_layout()
    # fig.savefig(res_dir+f'q_vs_mortality_{name}.png',dpi = 300, bbox_inches='tight') 
    plt.close(fig)
    return fig
    
def sliding_mean(data_array, window=2):
    new_list = []
    for i in range(len(data_array)):
        indices = range(max(i - window + 1, 0),
                        min(i + window + 1, len(data_array)))
        avg = 0
        for j in indices:
            avg += data_array[j]
        avg /= float(len(indices))
        new_list.append(avg)     
    return np.array(new_list)
        
def tag_conc_rate_and_diff_mean(dt):
    for v in action_types:
        dt[v + '_conc_rate'] = dt[v + '_conc'].mean()
        dt[v + '_diff_mean'] = dt[v + '_diff'].mean()
    return dt 

def diff_plot(med, mort, std, col, sub_task):
    title = f"$M_{{{sub_task}}}$"
    f, ax = plt.subplots(1, 1, sharex='col', sharey='row', figsize = (4.5,4))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.tick_params(axis='both', which='major', pad=0)
    step = 2
    if col == 'r':
        fillcol = 'lightsalmon'
    elif col == 'g':
        fillcol = 'palegreen'
        step = 1
    elif col == 'b':
        fillcol = 'lightblue'
    elif col == 'mediumslateblue':
        fillcol = 'lavender'
    elif col == 'darkgoldenrod':
        fillcol = 'wheat'

    ax.plot(med, sliding_mean(mort), color=col)
    ax.fill_between(med, sliding_mean(mort) - 1*std,  
                        sliding_mean(mort) + 1*std, color=fillcol)
    ax.set_title(title)
    if sub_task == 'iv':
        x_iv = [i for i in range(-800,900,400)]
        ax.set_xticks(x_iv)
        ax.grid()
        f.text(0.55, 0.01, 'Difference in IV Fluids', ha='center', fontsize=20)
        f.text(0.0, 0.5, 'Mortality', va='center', rotation='vertical', fontsize = 20)
        plt.rc('xtick', labelsize=15)    # fontsize of the tick labels
        plt.rc('ytick', labelsize=15)    # fontsize of the tick labels
    elif sub_task == 'vaso':
        x_vaso = [i/10.0 for i in range(-6,8,2)]
        y_vaso = [i/20.0 for i in range(0,20,step)]
        ax.set_xticks(x_vaso)
        ax.set_yticks(y_vaso)
        ax.grid()
        f.text(0.6, 0.01, 'Difference in Vasopressor', ha='center', fontsize=20)
        f.text(0.0, 0.5, 'Mortality', va='center', rotation='vertical', fontsize = 20)

    ax.title.set_fontsize(25)
    plt.subplots_adjust(left=0.2, right=0.95, top=0.9, bottom=0.15)
    plt.close(f) 
    return f 

def plot_individual_v(mortality, acts_ai, intervention, sub_task, start_i, end_i, inter_i, step_i):
    adjusted_value = intervention[intervention>0]
    vals = [0]
    vals.extend(np.quantile(adjusted_value, [0.125, 0.375, 0.625, 0.875]))
    
    op_med = []
    for i in range(len(acts_ai)):
        act_ai = acts_ai[i]
        op_med.append(vals[act_ai])
        
    diff = np.array(op_med) - np.array(intervention)
    df_diff = pd.DataFrame()
    df_diff['mort'] = mortality
    df_diff['diff'] = diff

    bin_med_deep, mort_deep, mort_std_deep = make_plot_data(df_diff, start_i, end_i, inter_i, step_i)
    v_plot = diff_plot(bin_med_deep, mort_deep, mort_std_deep, 'darkgoldenrod', sub_task)
    return v_plot



def make_plot_data_dis(df_diff, name, bootstrap_round=200):
    x_s = [-4, -3, -2, -1, 0, 1, 2, 3, 4]

    # Initialize result dictionary
    res = {k: [] for k in x_s}
    for i in range(bootstrap_round):
        if bootstrap_round == 1:
            df_index = df_diff.index.tolist()
        else:
            df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
        aa = df_diff.loc[df_index].groupby(f'diff_{name}').apply(lambda dt: dt['mort'].mean())
        for k in x_s:
            res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
    
    res_025, res_500, res_975 = [], [], []

    for k in (x_s):
        cur = np.percentile(res[k], [2.5, 50, 97.5]) 
        res_025.append(cur[0])
        res_500.append(cur[1])
        res_975.append(cur[2])
    return x_s, res_025, res_500, res_975

def plot_all_v_dis(df_test_orig, inv_action_map, title, res_dir):
    deeprl2_actions = df_test_orig['cardio_only_ai_action'].values
    decoded_actions = [inv_action_map[code] for code in deeprl2_actions]
    iv, vaso = zip(*decoded_actions)
    acts_phys_iv = df_test_orig['iv_fluids_quantile']
    acts_phys_vaso = df_test_orig['vasopressors_quantile']
    diff_iv = acts_phys_iv - np.array(iv)
    diff_vaso = acts_phys_vaso - np.array(vaso)

    df_diff = pd.DataFrame()
    df_diff['mort'] = df_test_orig['mortality_hospital']
    df_diff['diff_iv'] = diff_iv
    df_diff['diff_vaso'] = diff_vaso

    x_s_iv, res_025_iv, res_500_iv, res_975_iv = make_plot_data_dis(df_diff, 'iv')
    x_s_vaso, res_025_vaso, res_500_vaso, res_975_vaso = make_plot_data_dis(df_diff, 'vaso')
    
    f, ((ax1, ax2)) = plt.subplots(1, 2, sharex='col', sharey='row', figsize = (10,4))
    f.set_facecolor('white')
    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax2.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.tick_params(axis='both', which='major', pad=0)
    ax2.tick_params(axis='both', which='major', pad=0)
    
    ax1.plot(x_s_iv, res_500_iv, color='r')
    ax1.fill_between(x_s_iv,res_025_iv, res_975_iv, color='lightsalmon')
    t = title + ": IV fluids"
    ax1.set_title(t)
    ax1.set_xticks(x_s_iv)
    ax1.grid()

    ax2.plot(x_s_vaso, res_500_vaso, color='g')
    ax2.fill_between(x_s_vaso,res_025_vaso, res_975_vaso, color='palegreen')
    t = title + ": Vasopressor"
    ax2.set_title(t)
    ax2.set_xticks(x_s_vaso)
    ax2.grid()

    f.text(0.725, 0.01, 'Difference in IV dose', ha='center', fontsize=18)
    f.text(0.3, 0.01, 'Difference in Vasopressor dose', ha='center', fontsize=18)
    f.text(0.05, 0.5, 'Mortality', va='center', rotation='vertical', fontsize = 20)
    f.set_facecolor("white")
    SMALL_SIZE = 12
    MEDIUM_SIZE = 15
    BIGGER_SIZE = 18


#     plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
#     plt.rc('axes', labelsize=SMALL_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels

    ax1.title.set_fontsize(20)
    ax2.title.set_fontsize(20)
    f.savefig(res_dir +title+'_Action_vs_mortality.png',dpi = 300)
    plt.close(f)
    
###############  logger  ###################
class WandbLogger(object):
    def __init__(self, project, name, entity, config, tags=None, notes=None):
        wandb.init(
            config=config,
            project=project,
            name=name,
            entity=entity,
            tags=tags,
            notes=notes,
        )
        self.table = None

    def update(self, metrics):
        wandb.log(metrics)

    def watch(self, model, criterion):
        wandb.watch(model,criterion, log="all", log_freq=100)
    
    def init_table(self, fig_dict):
        columns = list(fig_dict.keys())
        self.table = wandb.Table(columns=columns)

    def log_image_table(self, fig_dict):
        row_data = []
        for _, fig in fig_dict.items():
            row_data.append(wandb.Image(fig))
        self.table.add_data(*row_data)
        
    def finish(self):
        wandb.finish()

def standardize(arr):
    mean = np.mean(arr)
    std = np.std(arr)
    # Normalize the array
    normalized_arr = (arr - mean) / std
    return normalized_arr


###############  argparse  ###################
def to_bool(value):
    valid = {'true': True, 't': True, '1': True,
             'false': False, 'f': False, '0': False,
             }

    if isinstance(value, bool):
        return value

    lower_value = value.lower()
    if lower_value in valid:
        return valid[lower_value]
    else:
        raise ValueError('invalid literal for boolean: "%s"' % value)

def tensor_to_one_hot(indices, num_classes):
    # Create a zero tensor of size [len(indices), num_classes]
    one_hot = torch.zeros(indices.shape[0], indices.shape[1], num_classes)

    # Use scatter_ to set the appropriate indices to 1
    one_hot.scatter_(-1, indices, 1)

    return one_hot



def plot_q_vs_mortality2(mortality, q_vals_phys, name, res_dir):
    pp = pd.Series(q_vals_phys)
    # phys_df = pd.DataFrame(pp, columns=['value'])
    phys_df = pd.DataFrame(pp)
    phys_df['mort'] = copy.deepcopy(mortality)
    
    bin_medians = []
    mort = []
    mort_std = []
    
    increment = round((pp.quantile(0.99)- pp.quantile(0.01))/20, 5)
    half_increment = increment/2
    i = pp.quantile([0.01,0.99]).values[0]
    while (i <= pp.quantile([0.05,0.90]).values[1]):
        count =phys_df.loc[(phys_df.iloc[:, 0]>i-half_increment) & (phys_df.iloc[:, 0]<i+half_increment)]
        try:
            res = sum(count['mort'])/float(len(count))
            if len(count) >=2:
                bin_medians.append(i)
                mort.append(res)
                mort_std.append(sem(count['mort']))
        except ZeroDivisionError:
            pass
        i += half_increment
        
    fig =plt.figure(figsize=(5, 4.5), facecolor='white')
    ax = fig.add_subplot(111)
    ax.plot(bin_medians, sliding_mean(mort))
    ax.fill_between(bin_medians, sliding_mean(mort) - 1*sliding_mean(mort_std),  
                     sliding_mean(mort) + 1*sliding_mean(mort_std), color='#ADD8E6')
    ax.grid()
    #     plt.xticks(range(-15,20,5))

    plt.xticks(fontsize=16)
    r = [float(i)/10 for i in range(0,11,1)]
    _ = plt.yticks(r, fontsize = 16)
    # _ = plt.title("Mortality vs Expected Return", fontsize=22)  
    _ = plt.ylabel("Mortality",fontsize=30) 
    _ = plt.xlabel("Expected Return",fontsize=30, labelpad=0) 
    fig.tight_layout()
    fig.savefig(res_dir+f'q_vs_mortality_{name}.png',dpi = 300, bbox_inches='tight') 
    plt.close(fig)
    return fig


def v_plot_single(data, ai_col, phys_col,res_dir, name):
    # Low SOFA
    df_test_orig_low = data[data['ori_sofa_24hours'] <= 5]

    # Mid SOFA
    df_test_orig_mid = data[data['ori_sofa_24hours'] > 5]
    df_test_orig_mid = df_test_orig_mid[df_test_orig_mid['ori_sofa_24hours'] < 15]

    # High SOFA
    df_test_orig_high = data[data['ori_sofa_24hours'] >= 15]

    def plot_individual_v_dis2(data, title, bootstrap_round = 200):
        mortality = data['mortality_hospital']
        acts_ai = data[ai_col]
        acts_phys = data[phys_col]

        diff = acts_phys - acts_ai
        df_diff = pd.DataFrame()
        df_diff['mort'] = mortality
        df_diff['diff'] = diff
        # x_s = sorted(set(df_diff['diff']))
        # res = {}
        # for k in x_s:
        #     res[k] = []
        # Fixed x-axis values
        x_s = [-3, -2, -1, 0, 1, 2, 3]

        # Initialize result dictionary
        #TODO: integrate this into make plot data dis 
        res = {k: [] for k in x_s}
        for i in range(bootstrap_round):
            if bootstrap_round == 1:
                df_index = df_diff.index.tolist()
            else:
                df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
            aa = df_diff.loc[df_index].groupby('diff').apply(lambda dt: dt['mort'].mean())
            for k in x_s:
                res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
        
        res_025, res_500, res_975 = [], [], []

        for k in (x_s):
            cur = np.percentile(res[k], [2.5, 50, 97.5]) 
            res_025.append(cur[0])
            res_500.append(cur[1])
            res_975.append(cur[2])

        f, ax = plt.subplots(1, 1, sharex='col', sharey='row', figsize = (4.5,4))
        ax.plot(x_s,res_500, color='brown', lw=1.5, ls='-', ms=4)
        ax.fill_between(x_s,res_025, res_975, color='brown', alpha=0.6)
        ax.set_xticks(x_s)
        ax.grid(True)
        plt.xlabel('Phys action - Model Action', fontsize=17)
        plt.ylabel('Mortality', fontsize=17)
        plt.title('Difference in Intervention', fontsize=18)
        f.savefig(res_dir +title+'_Action_vs_mortality.png',dpi = 300)
        plt.close(f)
        #return f
        
    plot_individual_v_dis2(data, name + '_All SOFA')
    # plot_individual_v_dis2(df_test_orig_low, 'Low SOFA')
    # plot_individual_v_dis2(df_test_orig_mid, 'Medium SOFA')
    # plot_individual_v_dis2(df_test_orig_high,'High SOFA')
    



def compute_treatments_from_neuro(action):
    if action ==1: 
        s1 = 1
        s2 = 0 
        s3 = 0
    elif action == 2: 
        s1 = 0
        s2 = 1 
        s3 = 0
    elif action == 3: 
        s1 = 0
        s2 = 0 
        s3 = 1
    elif action == 4: 
        s1 = 1
        s2 = 1 
        s3 = 0
    elif action == 5: 
        s1 = 1
        s2 = 0 
        s3 = 1
    elif action == 6: 
        s1 = 0
        s2 = 1 
        s3 = 1
    elif action == 7: 
        s1 = 1
        s2 = 1 
        s3 = 1
    return s1,s2,s3



def cwpdis_ess_eval(df, phys_action, ai_action):
    df = df[:]

    df = df.sort_values(by = ['stay_id','step_id'])
    data = df.copy()
    data['step_id'] = pd.to_numeric(df['step_id'], downcast='integer')
    data['concordant'] = data.apply(lambda x: (x[phys_action] == x[ai_action]),axis = 1)

    def cal_pnt(dt):
        dt['conc_cumsum'] = dt['concordant'].cumsum()
        dt['pnt'] = (dt['conc_cumsum'] == (dt['step_id'] + 1))+0
        return dt
    
    # tag pnt
    data = data.groupby('stay_id').apply(cal_pnt)
    v_cwpdis = 0
    for t in range(1, max(data['step_id'])+1):
        tmp = data[data['step_id'] == t-1]
        if sum(tmp['concordant']) > 0:
            v_cwpdis += 0.99**t * (sum(tmp['reward']*tmp['concordant'])/sum(tmp['concordant']))

    ess = sum(data['concordant'])

    print("CWPDIS: " + str(round(v_cwpdis,3)))
    print("ESS: " + str(round(ess,3)))

    return v_cwpdis, ess


action_map_125 = {}
count = 0
for i in range(5):
    for j in range(5):
        for k in range(5):
            action_map_125[count] = [i,j,k]
            count += 1

def normalize(df):   
    
    def min_max_scale_columns(df, columns):
        """
        Applies min-max scaling to specified columns and their 'next_' counterparts
        using the min and max of the original (current) columns.

        Parameters:
            df (pd.DataFrame): The input DataFrame (will not be modified in place).
            columns (list): List of 'current' state column names to apply min-max scaling to.

        Returns:
            pd.DataFrame: A new DataFrame with scaled current and next state columns.
        """
        df_scaled = df.copy()

        for col in columns:
            next_col = 'next_' + col
            min_val = df_scaled[col].min()
            max_val = df_scaled[col].max()

            if max_val == min_val:
                df_scaled[col] = 0.0
                if next_col in df_scaled.columns:
                    df_scaled[next_col] = 0.0
            else:
                df_scaled[col] = (df_scaled[col] - min_val) / (max_val - min_val)
                if next_col in df_scaled.columns:
                    df_scaled[next_col] = (df_scaled[next_col] - min_val) / (max_val - min_val)

        return df_scaled

    
    df['ori_weight'] = df['weight']
    df['ori_glucose'] = df['glucose']
    df['ori_phosphate'] = df['phosphate']
    df['ori_potassium'] = df['potassium']
    df['ori_sodium'] = df['sodium']
    df['ori_bun'] = df['bun']
    df['ori_sofa_24hours'] = df['sofa_24hours']
    df['next_ori_glucose'] = df['next_glucose']
    df['next_ori_phosphate'] = df['next_phosphate']
    df['next_ori_potassium'] = df['next_potassium']
    df['next_ori_bun'] = df['next_bun']     
    
    state_cols= ['age', 'gender', 'weight','readmission','shock_index','elixhauser_vanwalraven','burns',
            'ckd','diabetes','sepsis3','trauma','MechVent', 'rrt',
            'heartrate', 'respiratoryrate', 'spo2', 'temperature',
            'sbp', 'dbp', 'mbp', 'lactate', 'bicarbonate','phosphate' , 'pao2', 'paco2', 'pH',
            'hemoglobin', 'baseexcess', 'chloride', 'glucose', 'calcium','ionized_calcium',
            'potassium', 'sodium', 'co2', 'pao2fio2ratio', 'wbc', 'platelet', 'bun',
            'creatinine', 'ptt', 'pt', 'inr', 'ast', 'alt', 'bilirubin_total','albumin','magnesium',
            'gcs', 'fio2', 'urine_output', 'output_total', 'sofa_24hours','iv_fluids','propofol','bloc']

    # all roc has to be normalized normally (not lognorm) because they contain negative numbers
    roc_cols  = [i +'_roc' for i in state_cols]
    
    non_roc = ['MechVent',  'readmission', 'rrt', 'burns', 'ckd', 'diabetes', 'sepsis3', 'trauma', 'age', 'gender', 'elixhauser_vanwalraven', 'bloc',
           'calories_prev','protein_prev','water_prev','calories_cumsum','protein_cumsum', 'vaso_vol', 'insulin','insulin_cumsum_24h']
    non_roc = [i + '_roc' for i in non_roc]
    
    roc_cols = sorted(list(set(roc_cols) - set(non_roc)))


    norm_fields= ['age','gcs','heartrate','sbp','mbp','dbp','respiratoryrate','temperature',
    'potassium','sodium','chloride','glucose','magnesium','calcium', 'weight',
    'hemoglobin','pH','baseexcess','bicarbonate','sofa_24hours', 'elixhauser_vanwalraven', 'albumin', 'co2', 'ionized_calcium']

    norm_fields = norm_fields + roc_cols

    lognorm_fields = ['bun','creatinine','alt','ast','bilirubin_total','inr', 'wbc', 'vaso_vol',
            'output_total','urine_output', 'propofol','iv_fluids', 'calories_prev','protein_prev','water_prev',
    'calories_cumsum','protein_cumsum', 'shock_index','pao2fio2ratio', 'lactate', 'pao2',
    'paco2', 'phosphate', 'ptt','pt','platelet', 'insulin','insulin_cumsum_24h']
    
    minmax_fields = ['bloc', 'spo2', 'gcs', 'fio2', 'sofa_24hours']
    prefix = "next_"

    # normal columns
    norm_dict = {
    col: {
            'mean': df[col].mean(),
            'std': df[col].std()
    }
    for col in norm_fields
    }


    # Add new keys with the prefix
    for key in list(norm_dict.keys()):
            new_key = prefix + key
            norm_dict[new_key] = norm_dict[key].copy()


    # lognorm columns
    df[lognorm_fields] = np.log(0.001 + df[lognorm_fields]) # make them lognorm
    next_lognorm_fields = ['next_' + i for i in lognorm_fields]
    df[next_lognorm_fields] = np.log(0.001 + df[next_lognorm_fields]) # dont forget to make next cols lognorm

    lognorm_dict = {
    col: {
            'mean': df[col].mean(),
            'std': df[col].std()
    }
    for col in lognorm_fields
    }

    for key in list(lognorm_dict.keys()):
            new_key = prefix + key
            lognorm_dict[new_key] = lognorm_dict[key].copy()


    combined_dict = {**norm_dict, **lognorm_dict}

    for col in combined_dict:
            mean = combined_dict[col]['mean']
            std = combined_dict[col]['std']

            # Create a new normalized column
            df[col] = (df[col] - mean) / std
            
    df = min_max_scale_columns(df,minmax_fields)

    return df


def compress_action_space(df,quantiles,action_count_threshold=1000):
    inv_action_map = {}
    count = 0
    for i in range(quantiles):
        for j in range(quantiles):
            for k in range(quantiles):
                inv_action_map[count] = [i,j,k]
                count += 1

    def enteral_mapping(input_list):
        try:
            mapped_value = (list(inv_action_map.keys())[list(inv_action_map.values()).index(input_list)]) 
        except: 
            mapped_value = None
        return(mapped_value)

    df['phys_actions_enteral'] = list(map(enteral_mapping, (df[["calories_quantile", "protein_quantile","water_quantile"]]).values.tolist()))
    
    counts = df['phys_actions_enteral'].value_counts() 
    filtered_counts = counts[counts > action_count_threshold]
    filtered_actions = list(filtered_counts.index)

    df = df[df['phys_actions_enteral'].isin(filtered_actions)]
    
    available_actions = (list(set(df.phys_actions_enteral)))
    filtered_action_map = {key: inv_action_map[key] for key in available_actions if key in inv_action_map}
    dict_length = len(filtered_action_map)
    filtered_action_map = dict(zip(list(range(0,dict_length)), list(filtered_action_map.values())))  # replace keys in dictionary

    def map_to_phys_action(input_list, map = filtered_action_map):
        try:
            mapped_value = (list(map.keys())[list(map.values()).index(input_list)]) 

        except: 
            mapped_value = None
        return(mapped_value)

    df.loc[:, 'phys_actions_enteral'] = list(map(map_to_phys_action, df[["calories_quantile", "protein_quantile", "water_quantile"]].values.tolist()))

    return df, filtered_action_map



def compress_action_space(df, quantiles, action_count_threshold=0):
    # Step 1: Create action map
    inv_action_map = {}
    count = 0
    for i in range(quantiles):
        for j in range(quantiles):
            for k in range(quantiles):
                inv_action_map[count] = [i, j, k]
                count += 1

    # Step 2: Create reverse map for safe lookup
    reverse_map = {tuple(v): k for k, v in inv_action_map.items()}

    # Step 3: Map quantile triplets to action IDs
    def enteral_mapping(input_list):
        return reverse_map.get(tuple(input_list), None)

    df['phys_actions_enteral'] = list(map(enteral_mapping, df[["calories_quantile", "protein_quantile", "water_quantile"]].values.tolist()))

    # Optional: warn if some mappings failed
    unmapped_count = df['phys_actions_enteral'].isnull().sum()
    if unmapped_count > 0:
        print(f"Warning: {unmapped_count} rows could not be mapped to any action.")

    # Step 4: Filter actions by frequency, only if threshold > 0
    if action_count_threshold > 0:
        counts = df['phys_actions_enteral'].value_counts()
        filtered_actions = counts[counts > action_count_threshold].index
        df = df[df['phys_actions_enteral'].isin(filtered_actions)]

    # Step 5: Reindex and remap action space
    available_actions = df['phys_actions_enteral'].dropna().unique()
    filtered_action_map = {key: inv_action_map[key] for key in available_actions}
    remapped_action_map = dict(zip(range(len(filtered_action_map)), filtered_action_map.values()))

    # Step 6: Final remapping using remapped_action_map
    reverse_remap = {tuple(v): k for k, v in remapped_action_map.items()}

    def map_to_phys_action(input_list):
        return reverse_remap.get(tuple(input_list), None)

    df.loc[:, 'phys_actions_enteral'] = list(map(map_to_phys_action, df[["calories_quantile", "protein_quantile", "water_quantile"]].values.tolist()))
    df.loc[:, 'aspen_actions_enteral'] = list(map(map_to_phys_action, df[["calories_quantile_aspen", "protein_quantile_aspen", "water_quantile_aspen"]].values.tolist()))

    return df, remapped_action_map


def discretize(df, num_quantiles, action_count_min):
    df_new = df.copy()
    def assign_quantiles(df, column, num_categories=num_quantiles):
        """
        Discretizes a column into quantile-based categories.
        Zero values are assigned to category 0.
        """
        if num_categories < 1:
            raise ValueError("num_categories must be at least 1.")

        # Isolate non-zero values
        non_zero_values = df.loc[df[column] != 0, column]

        # Compute quantile edges (excluding 0s)
        quantile_edges = non_zero_values.quantile(
            [i / num_categories for i in range(1, num_categories)]
        ).values
        print(quantile_edges)
        # Categorize function
        def categorize(x):
            if x == 0:
                return 0
            for i, edge in enumerate(quantile_edges):
                if x <= edge:
                    return i + 1
            return num_categories

        return df[column].apply(categorize), quantile_edges

    # Apply quantization
    df_new['calories_quantile'], calories_q = assign_quantiles(df, 'calories_per_kg')
    df_new['protein_quantile'], protein_q  = assign_quantiles(df, 'protein_per_kg')
    df_new['water_quantile'], water_q = assign_quantiles(df, 'water_per_kg')
    
    
    def categorize(x, total_quantiles, thresh):
        if x == 0:
            return 0
        for i, edge in enumerate(thresh):
            if x <= edge:
                return i + 1
        return total_quantiles


    df_new['calories_quantile_aspen'] = df_new['calories_per_kg_aspen'].apply(categorize, args = (4,calories_q))
    df_new['protein_quantile_aspen'] = df_new['protein_per_kg_aspen'].apply(categorize, args = (4,protein_q))
    df_new['water_quantile_aspen'] = df_new['water_per_kg_aspen'].apply(categorize, args = (4,water_q))
    

    # Compress action space and filter low-frequency actions
    df_new, filtered_action_map = compress_action_space(df_new, num_quantiles+1, action_count_min)
    
    # fill na with most common actions
    most_common_aspen = df_new['aspen_actions_enteral'].mode().iloc[0]  # get the most frequent value
    df_new['aspen_actions_enteral'] = df_new['aspen_actions_enteral'].fillna(most_common_aspen)

    df_new['aspen_actions_enteral'] = df_new['aspen_actions_enteral'].astype('Int64')

    quantiles = np.stack([calories_q,protein_q,water_q], axis=0)  # shape: (3, ...)

    return df_new, filtered_action_map, quantiles


def mapping_to_action_quantiles(input_list,inv_action_map):

    mapped_values = [inv_action_map[x] for x in input_list]
    return(mapped_values)



def compute_biomarker_reward_new(
    df,
    biomarkers,
    mort="mortality_icu",
    terminal_reward=15.0,
    scale=True,
    lambda_coef=0.2,
    prefix="",
    normalize_components=True,
    formulation="huber"  # NEW ARGUMENT: "huber", "berhu", "quadratic"
):
    """
    Flexible intermediate biomarker reward.

    formulation options:
        "huber"      -> quadratic near target, linear tail
        "berhu"      -> linear near target, quadratic tail
        "quadratic"  -> pure squared deviation

    biomarkers format:
    {
        'glucose':   {'range': [140,180], 'coef': 1.0},
        'phosphate': {'range': [2.5,4.5], 'coef': 1.0},
        ...
    }
    """

    df = df.copy()

    # ------------------------------------------------------------
    # Loss functions
    # ------------------------------------------------------------
    def compute_loss(abs_u):

        if formulation == "huber":
            loss = np.where(abs_u <= 1, 0.5 * abs_u**2, abs_u - 0.5)

        elif formulation == "berhu":
            loss = np.where(abs_u <= 1, abs_u, 0.5 * (abs_u**2 + 1))

        elif formulation == "quadratic":
            loss = 0.5 * abs_u**2

        else:
            raise ValueError("formulation must be 'huber', 'berhu', or 'quadratic'")

        return loss

    # ------------------------------------------------------------
    # Single biomarker reward
    # ------------------------------------------------------------
    def compute_single_biomarker_reward(data, biomarker, target_range):

        low, high = target_range
        center = (low + high) / 2
        half_width = (high - low) / 2

        before_col = f"{prefix}{biomarker}"
        after_col = f"future_{biomarker}"

        if before_col not in data.columns:
            raise ValueError(f"Missing column: {before_col}")
        if after_col not in data.columns:
            raise ValueError(f"Missing column: {after_col}")

        after = data[after_col]

        valid = after.notna()
        reward = pd.Series(0.0, index=data.index, dtype=float)

        if valid.sum() == 0:
            return reward

        x = after[valid].astype(float).values

        # normalized deviation from center of range
        u = (x - center) / half_width
        abs_u = np.abs(u)

        loss = compute_loss(abs_u)

        # convert loss to reward (peak at 1 inside range)
        r = 1 - loss

        reward.loc[valid] = r

        return reward

    # ------------------------------------------------------------
    # Compute per-biomarker rewards
    # ------------------------------------------------------------
    biomarker_rewards = {}

    for biomarker, config in biomarkers.items():

        target_range = config["range"]
        coef = config.get("coef", 1.0)

        single_reward = compute_single_biomarker_reward(df, biomarker, target_range)

        biomarker_rewards[biomarker] = single_reward
        df[f"reward_{biomarker}"] = single_reward

    # ------------------------------------------------------------
    # Optional per-biomarker normalization
    # ------------------------------------------------------------
    if normalize_components and "done" in df.columns:

        non_terminal = df["done"] != 1

        for biomarker in biomarker_rewards:

            comp = biomarker_rewards[biomarker]
            median_abs = comp.loc[non_terminal].abs().median()

            if median_abs > 0:
                biomarker_rewards[biomarker] = comp / median_abs
                df[f"reward_{biomarker}"] = biomarker_rewards[biomarker]

    # ------------------------------------------------------------
    # Combine components using coefficients
    # ------------------------------------------------------------
    total_reward = pd.Series(0.0, index=df.index, dtype=float)

    for biomarker, config in biomarkers.items():
        coef = config.get("coef", 1.0)
        total_reward += coef * biomarker_rewards[biomarker]

    df["reward_biomarker"] = total_reward

    # ------------------------------------------------------------
    # Trajectory-level scaling
    # ------------------------------------------------------------
    if scale and "stay_id" in df.columns and "done" in df.columns:

        non_terminal = df["done"] != 1

        per_stay_abs_sum = (
            df.loc[non_terminal]
              .groupby("stay_id")["reward_biomarker"]
              .sum()
              .abs()
        )

        if len(per_stay_abs_sum) > 0:

            median_abs_sum = per_stay_abs_sum.median()

            if median_abs_sum > 0:
                target = lambda_coef * terminal_reward
                scale_factor = target / median_abs_sum

                df.loc[non_terminal, "reward_biomarker"] *= scale_factor

                print(f"[Trajectory Scaling] Median abs cumulative before: {median_abs_sum:.3f}")
                print(f"[Trajectory Scaling] Target magnitude: {target:.3f}")
                print(f"[Trajectory Scaling] Applied scale factor: {scale_factor:.5f}")

    # ------------------------------------------------------------
    # Terminal override
    # ------------------------------------------------------------
    if "done" in df.columns:

        df.loc[(df["done"] == 1) & (df[mort] == 1),
               "reward_biomarker"] = -terminal_reward

        df.loc[(df["done"] == 1) & (df[mort] == 0),
               "reward_biomarker"] = +terminal_reward

    return df


def create_future_biomarker(df, biomarker_col, window_steps=(3, 6), 
                            stay_col="stay_id", time_col="time"):
    """
    Creates a future mean biomarker column over a forward window.

    Parameters
    ----------
    df : pd.DataFrame
    biomarker_col : str
        Column name of biomarker (e.g., 'bun', 'glucose')
    window_steps : tuple (start_offset, end_offset)
        Future window in number of rows ahead (e.g., (3,6))
        Means use rows t+3 through t+6 (inclusive)
    stay_col : str
        Column identifying ICU stay
    time_col : str
        Column used to sort temporally within each stay

    Returns
    -------
    pd.DataFrame with new column:
        'future_<biomarker_col>'
    """

    df = df.copy()
    future_col = f"future_{biomarker_col}"
    df[future_col] = np.nan

    start_offset, end_offset = window_steps

    for stay_id, group in df.groupby(stay_col):

        # Sort robustly by time (not step_id)
        group = group.sort_values(time_col)

        values = group[biomarker_col].values
        indices = group.index.tolist()
        n = len(values)

        future_vals = []

        for i in range(n):
            start_idx = i + start_offset
            end_idx = i + end_offset + 1  # inclusive

            if start_idx >= n:
                # No future values available
                future_vals.append(np.nan)
                continue

            # Use as many future rows as available
            window_vals = values[start_idx:min(end_idx, n)]

            # Remove NaNs inside window
            window_vals = window_vals[~np.isnan(window_vals)]

            if len(window_vals) == 0:
                future_vals.append(np.nan)
            else:
                future_vals.append(np.mean(window_vals))

        # Assign back to original dataframe
        df.loc[indices, future_col] = future_vals

    return df

def add_biomarker_deviations(df, biomarkers):

    df = df.copy()

    for biomarker, (xmin, xmax) in biomarkers.items():

        dev_col = f"{biomarker}_dev"

        if biomarker not in df.columns:
            raise ValueError(f"Column '{biomarker}' not found in DataFrame.")

        values = df[biomarker]

        # Absolute deviation from range (0 if within range)
        df[dev_col] = (
            np.maximum(0, xmin - values) +
            np.maximum(0, values - xmax)
        )

    return df




def use_top_n_state_vars(df,state_cols,n, target_col):


    target_col = [target_col]
    full_cols = state_cols + target_col 


    correlation_matrix = df[full_cols].corr()[target_col]
    correlation_matrix['abs_sum'] = correlation_matrix.abs().sum(axis=1)


    correlation_matrix = correlation_matrix.sort_values(by='abs_sum', key=abs,ascending=False) # change to glucose_dev if only want glucose

    #correlation_matrix = correlation_matrix.drop(correlation_matrix.index[correlation_matrix.index.str.contains('_dev')])
    
        # Join the keywords into a regex pattern
    pattern = '|'.join(map(re.escape, target_col))

    # Drop rows where index matches any keyword
    correlation_matrix = correlation_matrix.drop(
        correlation_matrix.index[correlation_matrix.index.str.contains(pattern)]
    )

    final_state = list(correlation_matrix.index[0:n])
    final_next_state = ['next_'+i for i in final_state]
 
    return final_state, final_next_state

def compare_dev(full_df, match_df, dev_column = "glucose_dev"):
    
    phys_dev = round(full_df[dev_column].mean(),3)
    ai_dev = round(match_df[dev_column].mean(),3)

    conclusion = (
    f"AI Better by {((phys_dev - ai_dev) / phys_dev) * 100:.2f}%" 
    if phys_dev > ai_dev 
    else "Phys Better"
    )

    print(f" {dev_column} for phys: {phys_dev} and ai: {ai_dev}. {conclusion}")


def compare_percent_optimal(full_df, match_df, dev_col = "glucose_dev",min = 140,max = 180):
    
    phys_percent_optimal = (full_df[dev_col] == 0).sum()/len(full_df)
    ai_percent_optimal = (match_df[dev_col] == 0 ).sum()/len(match_df)

    conclusion = (
    f"AI Better by {((ai_percent_optimal - phys_percent_optimal)*100):.2f}%" 
    if ai_percent_optimal > phys_percent_optimal
    else "Phys Better"
    )

    print(f" optimal {dev_col} for phys: {phys_percent_optimal:.2f} and ai: {ai_percent_optimal:.2f}. {conclusion}")

def boxplot(full_df, match_df, biomarker = "Glucose", min_val = 140, max_val = 180, units = "mg/dL"):

    var = 'next_ori_' + biomarker.lower()
    combined_df = pd.concat([
        pd.DataFrame({'Category': 'learned policy', 'Values': match_df[var]}),
        pd.DataFrame({'Category': 'clinician policy', 'Values': full_df[var]})
    ])

    plt.figure(figsize=(6, 6))  # Width=4, Height=6 (adjust as needed)

    sns.boxplot(x='Category', y='Values', data=combined_df, width = 0.3, hue= 'Category', palette={'learned policy': 'green', 'clinician policy': 'blue'})

    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.ylabel(biomarker + " (" + units + ")")
    plt.xlabel("")
    plt.axhspan(min_val, max_val, color='yellow', alpha=0.2)  # Highlight y=10 to y=20 with light yellow

    plt.title(biomarker + ' Distribution by Policy')

    # Ensure the folder exists
    os.makedirs("result/figures", exist_ok=True)
    
    # Save the plot
    save_path = f"result/figures/{biomarker}_distribution_boxplot.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {save_path}")

    #plt.show()

glucose_min = setting.glucose_min
glucose_max = setting.glucose_max
phosphate_min = setting.phosphate_min
phosphate_max = setting.phosphate_max
potassium_min = setting.potassium_min
potassium_max = setting.potassium_max
bcr_min = setting.bcr_min
bcr_max = setting.bcr_max
bun_min = setting.bun_min
bun_max = setting.bun_max



def fast_get_outlier_rows(df, columns, threshold=2, lower_pct=0.1, upper_pct=99.9):
    # Precompute percentile thresholds for each column
    lower_bounds = df[columns].quantile(q=lower_pct / 100.0)
    upper_bounds = df[columns].quantile(q=upper_pct / 100.0)

    # Compare each column's values to thresholds
    lower_mask = df[columns].lt(lower_bounds)
    upper_mask = df[columns].gt(upper_bounds)

    # Count number of outlier features in each row
    num_outliers = (lower_mask | upper_mask).sum(axis=1)

    # Return rows with more than 'threshold' outliers
    df_outliers = df.copy()
    df_outliers['num_outliers'] = num_outliers

    return df_outliers[df_outliers['num_outliers'] > threshold]

def plot_all_v_dis_validate(mortality, a_ai,a_phys, inv_action_map, action_quantiles = 4):
    decoded_actions = [inv_action_map[code] for code in a_ai]
    cal, pro, wat = zip(*decoded_actions)
    decoded_actions_phys = [inv_action_map[code] for code in (a_phys)] 
    acts_phys_cal, acts_phys_pro, acts_phys_wat = zip(*decoded_actions_phys)
    diff_cal = acts_phys_cal - np.array(cal)
    diff_pro = acts_phys_pro - np.array(pro)
    diff_wat = acts_phys_wat - np.array(wat)

    df_diff = pd.DataFrame()
    df_diff['mort'] = mortality
    df_diff['diff_cal'] = diff_cal
    df_diff['diff_pro'] = diff_pro
    df_diff['diff_wat'] = diff_wat

    def make_plot_data_dis(df_diff, name, bootstrap_round=200):
        x_s = list(range(-action_quantiles+1, action_quantiles )) 

        # Initialize result dictionary
        res = {k: [] for k in x_s}
        for i in range(bootstrap_round):
            if bootstrap_round == 1:
                df_index = df_diff.index.tolist()
            else:
                df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
            aa = df_diff.loc[df_index].groupby(f'diff_{name}').apply(lambda dt: dt['mort'].mean())
            for k in x_s:
                res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
        
        res_025, res_500, res_975 = [], [], []

        for k in (x_s):
            cur = np.percentile(res[k], [2.5, 50, 97.5]) 
            res_025.append(cur[0])
            res_500.append(cur[1])
            res_975.append(cur[2])
        return x_s, res_025, res_500, res_975

    x_s_cal, res_025_cal, res_500_cal, res_975_cal = make_plot_data_dis(df_diff, 'cal')
    x_s_pro, res_025_pro, res_500_pro, res_975_pro = make_plot_data_dis(df_diff, 'pro')
    x_s_wat, res_025_wat, res_500_wat, res_975_wat = make_plot_data_dis(df_diff, 'wat')
    
    f, ((ax1, ax2, ax3)) = plt.subplots(1, 3, sharex='col', sharey='row', figsize = (15,4))
    f.set_facecolor('white')
    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax2.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax3.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.tick_params(axis='both', which='major', pad=0)
    ax2.tick_params(axis='both', which='major', pad=0)
    ax3.tick_params(axis='both', which='major', pad=0)
    
    ax1.plot(x_s_cal, res_500_cal, color='g')
    ax1.fill_between(x_s_cal,res_025_cal, res_975_cal, color='palegreen')
    t =  "Calories"
    ax1.set_title(t)
    ax1.set_xticks(x_s_cal)
    ax1.grid()

    ax2.plot(x_s_pro, res_500_pro, color='r')
    ax2.fill_between(x_s_pro,res_025_pro, res_975_pro, color='lightsalmon')
    t = "Protein"
    ax2.set_title(t)
    ax2.set_xticks(x_s_pro)
    ax2.grid()

    ax3.plot(x_s_wat, res_500_wat, color='b')
    ax3.fill_between(x_s_wat,res_025_wat, res_975_wat, color='lightblue')
    t = "Water"
    ax3.set_title(t)
    ax3.set_xticks(x_s_wat)
    ax3.grid()

    # f.text(0.27, 0.01, 'Phys - AI', ha='center', fontsize=18)
    # f.text(0.52, 0.01, 'Phys - AI', ha='center', fontsize=18)
    # f.text(0.8, 0.01, 'Phys - AI', ha='center', fontsize=18)
    f.text(0.06, 0.5, 'Mortality', va='center', rotation='vertical', fontsize = 20)
    # Shared axis labels
    f.text(0.5, 0.03, 'Dosage Difference (Clinician - Model)', ha='center', fontsize=20)

    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax2.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax3.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    

    SMALL_SIZE = 12
    MEDIUM_SIZE = 15
    BIGGER_SIZE = 18

#     plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
#     plt.rc('axes', labelsize=SMALL_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels

    ax1.title.set_fontsize(20)
    ax2.title.set_fontsize(20)
    ax3.title.set_fontsize(20)
    #f.savefig(res_dir +title+'_Action_vs_mortality_neuro.png',dpi = 300)
    plt.subplots_adjust(bottom=0.2)  # Increase bottom margin space


    plt.close(f)
    return f


def plot_individual_v_dis_validate(mortality, acts_ai, acts_phys, treatment, action_quantiles=3 ,bootstrap_round = 200,color='green'):
    diff = acts_phys.squeeze() - acts_ai
    df_diff = pd.DataFrame()
    df_diff['mort'] = mortality
    df_diff['diff'] = diff
    # x_s = sorted(set(df_diff['diff']))
    # res = {}
    # for k in x_s:
    #     res[k] = []
    # Fixed x-axis values

    x_s = list(range(-action_quantiles,action_quantiles+1,1))

    # Initialize result dictionary
    #TODO: integrate this into make plot data dis 
    res = {k: [] for k in x_s}
    for i in range(bootstrap_round):
        if bootstrap_round == 1:
            df_index = df_diff.index.tolist()
        else:
            df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
        aa = df_diff.loc[df_index].groupby('diff').apply(lambda dt: dt['mort'].mean())
        for k in x_s:
            res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
    
    res_025, res_500, res_975 = [], [], []

    for k in (x_s):
        cur = np.percentile(res[k], [2.5, 50, 97.5]) 
        res_025.append(cur[0])
        res_500.append(cur[1])
        res_975.append(cur[2])

    f, ax = plt.subplots(1, 1, sharex='col', sharey='row', figsize = (4.5,4))
    ax.plot(x_s,res_500, color=color, lw=1.5, ls='-', ms=4)
    ax.fill_between(x_s,res_025, res_975, color=color, alpha=0.6)
    ax.set_xticks(x_s)
    ax.grid(True)

    # plt.xlabel('Phys action - Model action', fontsize=17)
    # plt.ylabel('Mortality', fontsize=17)
    plt.title(treatment, fontsize=18)
    plt.close(f)
    return f



def add_next_columns(df):
    state_cols= ['age', 'gender','weight','readmission','shock_index','elixhauser_vanwalraven','burns',
                    'ckd','diabetes','sepsis3','trauma','MechVent', 'rrt',
                'heartrate', 'respiratoryrate', 'spo2', 'temperature',
                'sbp', 'dbp', 'mbp', 'lactate', 'bicarbonate','phosphate' , 'pao2', 'paco2', 'pH',
                'hemoglobin', 'baseexcess', 'chloride', 'glucose', 'calcium','ionized_calcium',
                'potassium', 'sodium', 'co2', 'pao2fio2ratio', 'wbc', 'platelet', 'bun',
                'creatinine', 'ptt', 'pt', 'inr', 'ast', 'alt', 'bilirubin_total','albumin','magnesium',
                'gcs', 'fio2', 'urine_output', 'output_total', 'sofa_24hours','iv_fluids','propofol','bloc']

    roc_cols= ['iv_fluids','propofol', 
                'weight','shock_index',
                'heartrate', 'respiratoryrate', 'spo2', 'temperature',
                'sbp', 'dbp', 'mbp', 'lactate', 'bicarbonate','phosphate', 'pao2', 'paco2', 'pH',
                'hemoglobin', 'baseexcess', 'chloride', 'glucose', 'calcium','ionized_calcium',
                'potassium', 'sodium', 'co2', 'pao2fio2ratio', 'wbc', 'platelet', 'bun',
                'creatinine', 'ptt', 'pt', 'inr', 'ast', 'alt', 'bilirubin_total','albumin','magnesium',
                'gcs', 'fio2', 'urine_output', 'output_total', 'sofa_24hours']

    roc_cols = [i +'_roc' for i in roc_cols]

    state_and_roc_cols = state_cols + roc_cols

    next_rename = {i:'next_'+i for i in state_and_roc_cols}

    next_data = df.copy().rename(columns=next_rename)
    

    for i in range(1, next_data.shape[0]):
        if next_data.loc[i,'stay_id']==df.loc[i-1,'stay_id']:
            next_data.loc[i,'step_id'] = df.loc[i-1,'step_id']
            
            
    df = pd.merge(df, next_data[['stay_id','step_id']+list(next_rename.values())], on=['stay_id','step_id'], how='left')
    df = df.drop_duplicates(['stay_id','step_id'],keep= 'last')

    df['length']=df[['stay_id', 'step_id']].groupby(['stay_id'])['step_id'].transform('count') 
    df['first_step_id']=df[['stay_id', 'step_id']].groupby(['stay_id'])['step_id'].transform('min') 
    df['last_step_id']=df[['stay_id', 'step_id']].groupby(['stay_id'])['step_id'].transform('max') 

    df['start'] = df.apply(lambda x: 1 if x['step_id']==x['first_step_id'] else 0, axis=1)
    df['done'] = df.apply(lambda x: 1 if x['step_id']==x['last_step_id'] else 0, axis=1)
    prefix = "next_"
    columns_with_prefix = [col for col in df.columns if col.startswith(prefix)]

    # Replace NaN values with 0 in those columns (fill next columns for last 'done' row, so it doesn't mess up training later)
    #df[columns_with_prefix] = df[columns_with_prefix].fillna(0)
    df.loc[:, columns_with_prefix] = df.loc[:, columns_with_prefix].fillna(0)

    return df



def get_reward_thresh(df,rew):
    
    episode_returns = df.groupby("stay_id")[rew].sum()
    max_return = episode_returns.max()

    threshold = max_return * 1  # e.g., 10% buffer
    threshold = np.ceil(threshold)
    print(f'reward threshold: {str(threshold)}')
    return int(threshold)

class TeeOutput:
    def __init__(self, *outputs):
        self.outputs = outputs

    def write(self, message):
        for output in self.outputs:
            output.write(message)
            output.flush()

    def flush(self):
        for output in self.outputs:
            output.flush()


def subset_df(df,subset_type = 'uniform', hours=72, percent=0.5,direction='greater'):
    def proportional_subset(df,percent,direction ='greater'):
    
        df['step_cutoff'] = (df.length*percent).astype(int)
        df = df[df.step_cutoff>1]

        if direction =='greater':
            df = df[df.step_cutoff < df.step_id]
        else:
            df = df[df.step_cutoff > df.step_id]
        
        return df
    
    
    def hours_subset(df, hours):
        time_cutoff = hours * 60
        df= df[df.time<=time_cutoff]
        
        return df
    
    
    if subset_type == 'hours':
        df = hours_subset(df,hours)
    elif subset_type =='proportional':
        df = proportional_subset(df,percent,direction)
    elif subset_type =='pci':
        df = df[df.en_start_to_pci_mins>df.time]
    
    df = df.reset_index(drop=True)
    
    last_idxs = df.groupby('stay_id')['step_id'].idxmax()
    df.loc[last_idxs, 'done'] = 1

    df.loc[last_idxs, 'reward_mortality_hospital'] = df.loc[last_idxs, 'mortality_hospital'].apply(lambda x: 15 if x == 0 else -15)
    df.loc[last_idxs, 'reward_mortality_icu'] = df.loc[last_idxs, 'mortality_icu'].apply(lambda x: 15 if x == 0 else -15)
    df.loc[last_idxs, 'reward_mortality_icu_relaxed'] = df.loc[last_idxs, 'mortality_icu'].apply(lambda x: 15 if x == 0 else -15)
    df.loc[last_idxs, 'reward_mortality_en'] = df.loc[last_idxs, 'mortality_en'].apply(lambda x: 15 if x == 0 else -15)
    #df.loc[last_idxs, 'reward_mortality_pci'] = df.loc[last_idxs, 'mortality_pci'].apply(lambda x: 15 if x == 0 else -15)
    
    
    df.loc[last_idxs, 'reward_mortality_hospital_long'] = df.loc[last_idxs, 'mortality_hospital'].apply(lambda x: 15 if x == 0 else -15)
    df.loc[last_idxs, 'reward_mortality_icu_long'] = df.loc[last_idxs, 'mortality_icu'].apply(lambda x: 15 if x == 0 else -15)
    df.loc[last_idxs, 'reward_mortality_icu_relaxed_long'] = df.loc[last_idxs, 'mortality_icu'].apply(lambda x: 15 if x == 0 else -15)
    df.loc[last_idxs, 'reward_mortality_en_long'] = df.loc[last_idxs, 'mortality_en'].apply(lambda x: 15 if x == 0 else -15)
    #df.loc[last_idxs, 'reward_mortality_pci_long'] = df.loc[last_idxs, 'mortality_pci'].apply(lambda x: 15 if x == 0 else -15)
    
    return df
    


def filter_suitable_rewards_patients(df, reward = 'reward_mortality_hospital'):
    
    gamma = 0.99
    min_total_magnitude = 1.0

    # Lists to store results
    passing_stays = []
    failing_stays = []
    terminal_ratios = []

    unique_patient_ids = df["stay_id"].unique()
    for pid in unique_patient_ids:
        group = df[df["stay_id"] == pid].sort_values("step_id")
        rewards = group[reward].values
        T = len(rewards) - 1  # last is terminal
        intermediate = rewards[:-1]
        terminal = rewards[-1]

        discounted_intermediate = sum([gamma**t * r for t, r in enumerate(intermediate)])
        discounted_terminal = gamma**T * terminal

        total_magnitude = abs(discounted_intermediate) + abs(discounted_terminal)

        if total_magnitude < min_total_magnitude:
            failing_stays.append(pid)
            terminal_ratios.append(None)
            continue

        terminal_ratio = abs(discounted_terminal) / total_magnitude
        terminal_ratios.append(terminal_ratio)

        if 0.05 < terminal_ratio < 0.95:
            passing_stays.append(pid)
        else:
            failing_stays.append(pid)

    # Build summary DataFrame
    summary_df = pd.DataFrame({
        "stay_id": unique_patient_ids,
        "terminal_ratio": terminal_ratios,
        "filter_status": ["pass" if pid in passing_stays else "fail" for pid in unique_patient_ids]
    })
    
    return summary_df.loc[summary_df.filter_status =='pass','stay_id']



def print_action_quantiles(df):
    
    print('')
    
    phys_calories_quantile = round(df.calories_quantile.mean(),2)
    phys_protein_quantile = round(df.protein_quantile.mean(),2)
    phys_water_quantile = round(df.water_quantile.mean(),2)
    
    ai_calories_quantile = round(df.calories_quantile_ai.mean(),2)
    ai_protein_quantile = round(df.protein_quantile_ai.mean(),2)
    ai_water_quantile = round(df.water_quantile_ai.mean(),2)
    
    aspen_calories_quantile = round(df.calories_quantile_aspen.mean(),2)
    aspen_protein_quantile = round(df.protein_quantile_aspen.mean(),2)
    aspen_water_quantile = round(df.water_quantile_aspen.mean(),2)
    

    print(f'Phys Mean Quantiles: Calories- {phys_calories_quantile}, Protein- {phys_protein_quantile}, Water- {phys_water_quantile}')
    print(f'AI Mean Quantiles: Calories- {ai_calories_quantile}, Protein- {ai_protein_quantile}, Water- {ai_water_quantile}')
    print(f'ASPEN Mean Quantiles: Calories- {aspen_calories_quantile}, Protein- {aspen_protein_quantile}, Water- {aspen_water_quantile}')
    print ('')


def filter_patients_by_min_hours(df, patient_id_col, interval_hours=4, min_total_hours=24):
    """
    Filters a DataFrame to include only patients with at least `min_total_hours` of data,
    where each row represents `interval_hours`.

    Parameters:
        df (pd.DataFrame): Input DataFrame with one row per interval.
        patient_id_col (str): Name of the column identifying patients.
        interval_hours (int): Number of hours each row represents (e.g., 4, 6, 8).
        min_total_hours (int): Minimum total hours of data required per patient.

    Returns:
        pd.DataFrame: Filtered DataFrame with only patients meeting the criteria.
    """
    rows_required = min_total_hours // interval_hours
    counts = df[patient_id_col].value_counts()
    eligible_ids = counts[counts >= rows_required].index
    return df[df[patient_id_col].isin(eligible_ids)].copy()



def preprocess(df, all_state_vars):
    
    def add_feeding_context_features(df):
        df['calories_prev'] = df.groupby('stay_id')['calories_per_kg'].shift(1)
        df['protein_prev'] = df.groupby('stay_id')['protein_per_kg'].shift(1)
        df['water_prev'] = df.groupby('stay_id')['water_per_kg'].shift(1)

        cols_to_fill = ['calories_prev', 'protein_prev', 'water_prev']
        df[cols_to_fill] = df[cols_to_fill].fillna(0)

        df['calories_cumsum'] = df.groupby('stay_id')['calories_per_kg'].cumsum()
        df['protein_cumsum'] = df.groupby('stay_id')['protein_per_kg'].cumsum()
        
        
        # clamp new features to their 99th percentile
        df['calories_prev'] = df['calories_prev'].clip(upper=df['calories_prev'].quantile(0.99))
        df['protein_prev'] = df['protein_prev'].clip(upper=df['protein_prev'].quantile(0.99))
        df['water_prev'] = df['water_prev'].clip(upper=df['water_prev'].quantile(0.99))
        df['calories_cumsum'] = df['calories_cumsum'].clip(upper=df['calories_cumsum'].quantile(0.99))
        df['protein_cumsum'] = df['protein_cumsum'].clip(upper=df['protein_cumsum'].quantile(0.99))

        return df
    
    def add_next_columns(df, full_state=all_state_vars):

        next_rename = {i:'next_'+i for i in full_state}

        next_data = df.copy().rename(columns=next_rename)

        for i in range(1, next_data.shape[0]):
            if next_data.loc[i,'stay_id']==df.loc[i-1,'stay_id']:
                next_data.loc[i,'step_id'] = df.loc[i-1,'step_id']
                
                
        df = pd.merge(df, next_data[['stay_id','step_id']+list(next_rename.values())], on=['stay_id','step_id'], how='left')
        df = df.drop_duplicates(['stay_id','step_id'],keep= 'last')

        df['length']=df[['stay_id', 'step_id']].groupby(['stay_id'])['step_id'].transform('count') 
        df['first_step_id']=df[['stay_id', 'step_id']].groupby(['stay_id'])['step_id'].transform('min') 
        df['last_step_id']=df[['stay_id', 'step_id']].groupby(['stay_id'])['step_id'].transform('max') 

        df['start'] = df.apply(lambda x: 1 if x['step_id']==x['first_step_id'] else 0, axis=1)
        df['done'] = df.apply(lambda x: 1 if x['step_id']==x['last_step_id'] else 0, axis=1)
        prefix = "next_"
        columns_with_prefix = [col for col in df.columns if col.startswith(prefix)]

        # Replace NaN values with 0 in those columns (fill next columns for last 'done' row, so it doesn't mess up training later)
        #df[columns_with_prefix] = df[columns_with_prefix].fillna(0)
        df.loc[:, columns_with_prefix] = df.loc[:, columns_with_prefix].fillna(0)

        return df
    
    
    def add_deviations(df):
        glucose_min = 140 #7.8
        glucose_max = 180 # 10

        phosphate_min = 2.5
        phosphate_max = 4.5 
        #phosphate_max = float("inf")

        potassium_min = 3.5
        potassium_max = 5

        # bcr_min = 10
        # bcr_max = 20

        bun_min = 10
        bun_max = 30

        lactate_min = 0
        lactate_max = 2

        ## calculate absolute deviations of next states

        df['glucose_dev'] = df['next_glucose'].apply(
            lambda x: max(glucose_min - x, 0) if x < glucose_min else max(x - glucose_max, 0)
        )

        df['phosphate_dev'] = df['next_phosphate'].apply(
            lambda x: max(phosphate_min - x, 0) if x < phosphate_min else max(x - phosphate_max, 0)
        )

        df['potassium_dev'] = df['next_potassium'].apply(
            lambda x: max(potassium_min - x, 0) if x < potassium_min else max(x - potassium_max, 0)
        )

        df['bun_dev'] = df['next_bun'].apply(
            lambda x: max(bun_min - x, 0) if x < bun_min else max(x - bun_max, 0)
        )

        df['lactate_dev'] = df['next_lactate'].apply(
            lambda x: max(lactate_min - x, 0) if x < lactate_min else max(x - lactate_max, 0)
        )
        
        return df
    
    # actions normalize with kg
    df['calories_per_kg'] = df['calories']/df['weight']
    df['protein_per_kg'] = df['protein']/df['weight']
    df['water_per_kg'] = df['water']/df['weight']

    df = add_feeding_context_features(df)
    
    df = add_next_columns(df)

    df = add_deviations(df)
            
    return df


def calculate_aspen_recommendations_new(df, n_hours):
    """
    Operationalized ASPEN-style EN targets.

    All outputs are expressed per kg ACTUAL body weight per n_hours,
    consistent with the model action space.

    Parameters
    ----------
    df : DataFrame
    n_hours : int
        Length of decision interval (e.g., 4)

    Required columns:
        height (cm)
        weight (kg)
        bmi
        gender (0=female, 1=male)
        burns (0/1)
        rrt (0/1)
        time (minutes since EN initiation; midpoint of window)
    """

    df = df.copy()

    # -----------------------------------
    # 1️⃣ Ideal Body Weight (Devine)
    # -----------------------------------
    df['height_in'] = df['height'] / 2.54

    df['ideal_weight'] = np.where(
        df['gender'] == 0,
        45.5 + 2.3 * (df['height_in'] - 60),
        50.0 + 2.3 * (df['height_in'] - 60)
    )

    # Clip unrealistic IBW
    df['ideal_weight'] = df['ideal_weight'].clip(lower=30)

    # -----------------------------------
    # Time-Based Early Phase Logic
    # -----------------------------------
    hours_from_start = df['time'] / 60.0

    early_48h = hours_from_start < 48
    early_96h = hours_from_start < 96
    early_72h = hours_from_start < 72

    # -----------------------------------
    # Calorie Targets (kcal/kg/day)
    # -----------------------------------
    base_kcal_per_kg = np.where(
        df['bmi'] < 30, 25,
        np.where(df['bmi'] > 50, 11, 22)
    )

    # Apply hypocaloric feeding for obese using IBW internally
    use_ibw = df['bmi'] >= 30
    weight_for_calorie = np.where(use_ibw, df['ideal_weight'], df['weight'])

    # Early permissive underfeeding first 72h
    kcal_multiplier = np.where(early_72h, 0.7, 1.0)

    kcal_per_day_total = base_kcal_per_kg * weight_for_calorie * kcal_multiplier

    # Convert back to per kg actual per n_hours
    df['calories_per_kg_aspen'] = (
        (kcal_per_day_total / df['weight']) / 24.0
    ) * n_hours

    # -----------------------------------
    # Protein Targets (g/kg/day)
    # -----------------------------------
    # Special populations first (burns / RRT)
    protein_normal = np.where(
        df['burns'] == 1, 2.0,
        np.where(df['rrt'] == 1, 2.5,
            np.where(df['bmi'] < 30, 1.2,
                np.where(df['bmi'] <= 40, 2.0, 2.5)
            )
        )
    )

    # Early ramping (only for non-burn/non-RRT)
    early_protein = np.select(
        [
            early_48h,
            early_96h
        ],
        [
            0.8,
            1.0
        ],
        default=protein_normal
    )

    # Preserve high-protein populations immediately
    protein_target = np.where(
        (df['burns'] == 1) | (df['rrt'] == 1),
        protein_normal,
        early_protein
    )

    weight_for_protein = np.where(use_ibw, df['ideal_weight'], df['weight'])

    grams_per_day = protein_target * weight_for_protein

    df['protein_per_kg_aspen'] = (
        (grams_per_day / df['weight']) / 24.0
    ) * n_hours

    # -----------------------------------
    # Water Targets
    # -----------------------------------
    # Use 1–1.5 mL per kcal (use 1.5 here as conservative upper)
    daily_water_ml = base_kcal_per_kg * weight_for_calorie * 1.5

    df['water_per_kg_aspen'] = (
        (daily_water_ml / df['weight']) / 24.0
    ) * n_hours

    return df



def quantitative_eval(
    data,
    mort_col,
    glucose_dev_col,
    phosphate_dev_col,
    sodium_dev_col,
    q_phys_col,
    q_ai_col,
    q_aspen_col,
    q_bc_col,
    q_random_col,
):

    # ==========================================================
    # Helper
    # ==========================================================
    def sliding_mean(arr, window=1):
        arr = np.asarray(arr)
        if window <= 1:
            return arr
        new = []
        for i in range(len(arr)):
            inds = range(max(i-window+1,0), min(i+window+1,len(arr)))
            new.append(np.mean(arr[list(inds)]))
        return np.array(new)

    # ==========================================================
    # Build calibration curve (Q vs outcome)
    # ==========================================================
    def build_q_curve(q_col, outcome_col, mode="mortality"):

        q_vals = data[q_col]
        df = pd.DataFrame({
            "q": q_vals,
            "outcome": data[outcome_col]
        }).replace([np.inf, -np.inf], np.nan).dropna()

        increment = round(
            (q_vals.quantile(0.99) - q_vals.quantile(0.01)) / 20,
            5
        )
        half_increment = increment / 2

        i = q_vals.quantile(0.01)
        q_stop = q_vals.quantile(0.99)

        bin_centers = []
        vals = []
        ci_lower = []
        ci_upper = []

        while i <= q_stop:

            subset = df[
                (df["q"] > i - half_increment) &
                (df["q"] < i + half_increment)
            ]

            if len(subset) >= 2:

                if mode == "mortality":
                    y = subset["outcome"]

                elif mode == "percent_in_range":
                    y = (subset["outcome"] == 0).astype(float)

                else:
                    raise ValueError("Invalid mode")

                value = np.mean(y)
                se = sem(y)

                lower = value - 1.96 * se
                upper = value + 1.96 * se

                bin_centers.append(i)
                vals.append(value)
                ci_lower.append(lower)
                ci_upper.append(upper)

            i += half_increment / 5

        return pd.DataFrame({
            "q_value": bin_centers,
            "mean": sliding_mean(vals, 1),
            "ci_lower": sliding_mean(ci_lower, 1),
            "ci_upper": sliding_mean(ci_upper, 1)
        })

    # ==========================================================
    # Build curves using physician Q distribution
    # ==========================================================
    mort_curve = build_q_curve(q_phys_col, mort_col, mode="mortality")
    glu_curve  = build_q_curve(q_phys_col, glucose_dev_col, mode="percent_in_range")
    pho_curve  = build_q_curve(q_phys_col, phosphate_dev_col, mode="percent_in_range")
    sod_curve  = build_q_curve(q_phys_col, sodium_dev_col, mode="percent_in_range")

    # ==========================================================
    # Policy Q aggregation (mean only)
    # ==========================================================
    def aggregate_q(q_col):
        return data[q_col].mean()

    policies = {
        "phys": q_phys_col,
        "ai": q_ai_col,
        "bc": q_bc_col,
        "aspen": q_aspen_col,
        "random": q_random_col
    }

    results = pd.DataFrame()

    def nearest_from_curve(Q_val, curve):
        idx = np.argmin(np.abs(curve["q_value"] - Q_val))
        return curve.iloc[idx]

    for name, q_col in policies.items():

        Q_val = aggregate_q(q_col)
        results.loc[name, "Q"] = Q_val

        # Mortality
        row = nearest_from_curve(Q_val, mort_curve)
        results.loc[name, "Mortality_%"] = row["mean"] * 100
        results.loc[name, "Mortality_CI_Lower"] = row["ci_lower"] * 100
        results.loc[name, "Mortality_CI_Upper"] = row["ci_upper"] * 100

        # Glucose
        row = nearest_from_curve(Q_val, glu_curve)
        results.loc[name, "Glucose_%InRange"] = row["mean"] * 100
        results.loc[name, "Glucose_CI_Lower"] = row["ci_lower"] * 100
        results.loc[name, "Glucose_CI_Upper"] = row["ci_upper"] * 100

        # Phosphate
        row = nearest_from_curve(Q_val, pho_curve)
        results.loc[name, "Phosphate_%InRange"] = row["mean"] * 100
        results.loc[name, "Phosphate_CI_Lower"] = row["ci_lower"] * 100
        results.loc[name, "Phosphate_CI_Upper"] = row["ci_upper"] * 100

        # Sodium
        row = nearest_from_curve(Q_val, sod_curve)
        results.loc[name, "Sodium_%InRange"] = row["mean"] * 100
        results.loc[name, "Sodium_CI_Lower"] = row["ci_lower"] * 100
        results.loc[name, "Sodium_CI_Upper"] = row["ci_upper"] * 100

    return results



def plot_all_v_dis_validate(mortality, a_ai,a_phys, inv_action_map, action_quantiles = 4):
    decoded_actions = [inv_action_map[code] for code in a_ai]
    cal, pro, wat = zip(*decoded_actions)
    decoded_actions_phys = [inv_action_map[code] for code in (a_phys)] 
    acts_phys_cal, acts_phys_pro, acts_phys_wat = zip(*decoded_actions_phys)
    diff_cal = acts_phys_cal - np.array(cal)
    diff_pro = acts_phys_pro - np.array(pro)
    diff_wat = acts_phys_wat - np.array(wat)

    df_diff = pd.DataFrame()
    df_diff['mort'] = mortality
    df_diff['diff_cal'] = diff_cal
    df_diff['diff_pro'] = diff_pro
    df_diff['diff_wat'] = diff_wat

    def make_plot_data_dis(df_diff, name, bootstrap_round=200):
        x_s = list(range(-action_quantiles+1, action_quantiles )) 

        # Initialize result dictionary
        res = {k: [] for k in x_s}
        for i in range(bootstrap_round):
            if bootstrap_round == 1:
                df_index = df_diff.index.tolist()
            else:
                df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
            aa = df_diff.loc[df_index].groupby(f'diff_{name}', group_keys=False)[['mort']].apply(lambda dt: dt['mort'].mean())
            for k in x_s:
                res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
        
        res_025, res_500, res_975 = [], [], []

        for k in (x_s):
            cur = np.percentile(res[k], [2.5, 50, 97.5]) 
            res_025.append(cur[0])
            res_500.append(cur[1])
            res_975.append(cur[2])
        return x_s, res_025, res_500, res_975

    x_s_cal, res_025_cal, res_500_cal, res_975_cal = make_plot_data_dis(df_diff, 'cal')
    x_s_pro, res_025_pro, res_500_pro, res_975_pro = make_plot_data_dis(df_diff, 'pro')
    x_s_wat, res_025_wat, res_500_wat, res_975_wat = make_plot_data_dis(df_diff, 'wat')
    
    f, ((ax1, ax2, ax3)) = plt.subplots(1, 3, sharex='col', sharey='row', figsize = (15,4))
    f.set_facecolor('white')
    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax2.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax3.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.tick_params(axis='both', which='major', pad=0)
    ax2.tick_params(axis='both', which='major', pad=0)
    ax3.tick_params(axis='both', which='major', pad=0)
    
    ax1.plot(x_s_cal, res_500_cal, color='g')
    ax1.fill_between(x_s_cal,res_025_cal, res_975_cal, color='palegreen')
    t =  "Calories"
    #ax1.set_title(t)
    ax1.set_xticks(x_s_cal)
    ax1.grid()

    ax2.plot(x_s_pro, res_500_pro, color='r')
    ax2.fill_between(x_s_pro,res_025_pro, res_975_pro, color='lightsalmon')
    t = "Protein"
    #ax2.set_title(t)
    ax2.set_xticks(x_s_pro)
    ax2.grid()

    ax3.plot(x_s_wat, res_500_wat, color='b')
    ax3.fill_between(x_s_wat,res_025_wat, res_975_wat, color='lightblue')
    t = "Water"
    #ax3.set_title(t)
    ax3.set_xticks(x_s_wat)
    ax3.grid()

    # f.text(0.27, 0.01, 'Phys - AI', ha='center', fontsize=18)
    # f.text(0.52, 0.01, 'Phys - AI', ha='center', fontsize=18)
    # f.text(0.8, 0.01, 'Phys - AI', ha='center', fontsize=18)
    #f.text(0.06, 0.5, 'Mortality', va='center', rotation='vertical', fontsize = 20)
    # Shared axis labels
    #f.text(0.5, 0.03, 'Dosage Difference (Clinician - Random Policy)', ha='center', fontsize=20)

    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax2.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax3.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    

    SMALL_SIZE = 12
    MEDIUM_SIZE = 15
    BIGGER_SIZE = 18

#     plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
#     plt.rc('axes', labelsize=SMALL_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels

    ax1.title.set_fontsize(20)
    ax2.title.set_fontsize(20)
    ax3.title.set_fontsize(20)
    #f.savefig(res_dir +title+'_Action_vs_mortality_neuro.png',dpi = 300)
    
    #f.suptitle("Random", fontsize=20, y = 1.08)
    #f.text(-0.05, 0.5, "DeepVent", fontsize=20, fontweight='bold', va='center', rotation='horizontal')

    plt.subplots_adjust(bottom=0.2)  # Increase bottom margin space

    plt.close(f)
    return f





def plot_biomarker_uplot(
    df,
    action_type,
    biomarker,
    units="",
    color="darkslategray",
    bootstrap_rounds=200,
    x_range=None,
    show=True,
    return_data=True
):
    """
    Generates U-plot of biomarker deviation vs dosage difference.

    Returns
    -------
    fig, ax, summary_df (optional)
    """

    df = df.copy()

    # ------------------------------------
    # Determine column names
    # ------------------------------------
    action_col = f"{action_type}s_quantile"
    action_ai_col = f"{action_type}s_quantile_ai"
    dev_col = f"future_{biomarker}_dev"

    if action_col not in df.columns:
        raise ValueError(f"Missing column: {action_col}")
    if action_ai_col not in df.columns:
        raise ValueError(f"Missing column: {action_ai_col}")
    if dev_col not in df.columns:
        raise ValueError(f"Missing column: {dev_col}")

    # ------------------------------------
    # Compute dosage difference
    # ------------------------------------
    diff = df[action_col] - df[action_ai_col]

    plot_df = pd.DataFrame({
        "diff": diff,
        "dev": df[dev_col]
    }).dropna()

    # ------------------------------------
    # X-axis values
    # ------------------------------------
    if x_range is None:
        x_vals = sorted(plot_df["diff"].unique())
    else:
        x_vals = x_range

    # ------------------------------------
    # Bootstrap
    # ------------------------------------
    results = {k: [] for k in x_vals}

    for _ in range(bootstrap_rounds):
        sample_idx = np.random.choice(
            plot_df.index, replace=True, size=len(plot_df)
        )
        sampled = plot_df.loc[sample_idx]

        grouped = sampled.groupby("diff")["dev"].mean()

        for k in x_vals:
            results[k].append(grouped.get(k, np.nan))

    lower, median, upper = [], [], []

    for k in x_vals:
        cur = np.percentile(results[k], [2.5, 50, 97.5])
        lower.append(cur[0])
        median.append(cur[1])
        upper.append(cur[2])

    # ------------------------------------
    # Plot
    # ------------------------------------
    fig, ax = plt.subplots(figsize=(5, 4))

    ax.plot(x_vals, median, color=color, lw=1.8)
    ax.fill_between(x_vals, lower, upper,
                    color=color, alpha=0.4)

    ax.set_xlabel(
        f"{action_type.capitalize()} Dosage Difference "
        "(Clinician - Model)"
    )

    ax.set_ylabel(
        f"{biomarker.capitalize()} Deviation from Target ({units})" )

    ax.grid(True)
    fig.tight_layout()

    if show:
        plt.show()

    # ------------------------------------
    # Prepare summary dataframe
    # ------------------------------------
    summary_df = pd.DataFrame({
        "dosage_difference": x_vals,
        "median_deviation": median,
        "ci_lower_2.5": lower,
        "ci_upper_97.5": upper
    })

    if return_data:
        return fig, ax, summary_df
    else:
        return fig, ax


def plot_biomarker_uplot_valid(
    phys_action, ai_action, bio_dev, biomarker_name, action_name,
    units="mg/dL",
    color="darkslategray",
    bootstrap_rounds=200,
    x_range=None,
):
    """
    Generates U-plot of biomarker deviation vs dosage difference.

    Returns
    -------
    fig, ax, summary_df (optional)
    """

    # ------------------------------------
    # Compute dosage difference
    # ------------------------------------
    diff = phys_action - ai_action

    plot_df = pd.DataFrame({
        "diff": diff,
        "dev": bio_dev
    }).dropna()

    # ------------------------------------
    # X-axis values
    # ------------------------------------
    if x_range is None:
        x_vals = sorted(plot_df["diff"].unique())
    else:
        x_vals = x_range

    # ------------------------------------
    # Bootstrap
    # ------------------------------------
    results = {k: [] for k in x_vals}

    for _ in range(bootstrap_rounds):
        sample_idx = np.random.choice(
            plot_df.index, replace=True, size=len(plot_df)
        )
        sampled = plot_df.loc[sample_idx]

        grouped = sampled.groupby("diff")["dev"].mean()

        for k in x_vals:
            results[k].append(grouped.get(k, np.nan))

    lower, median, upper = [], [], []

    for k in x_vals:
        cur = np.percentile(results[k], [2.5, 50, 97.5])
        lower.append(cur[0])
        median.append(cur[1])
        upper.append(cur[2])

    # ------------------------------------
    # Plot
    # ------------------------------------
    fig, ax = plt.subplots(figsize=(5, 4))

    ax.plot(x_vals, median, color=color, lw=1.8)
    ax.fill_between(x_vals, lower, upper,
                    color=color, alpha=0.4)

    # 🔥 Force discrete integer ticks
    ax.set_xticks(x_vals)
    ax.set_xlim(min(x_vals), max(x_vals))

    ax.set_xlabel(
        f"{action_name.capitalize()} Dosing-Level Difference", fontsize = 16
    )

    ax.set_ylabel(
        f"{biomarker_name.capitalize()} Deviation ({units})", fontsize = 16
    )

    ax.grid(True)
    fig.tight_layout()
    plt.close(fig)
    # ------------------------------------
    # Prepare summary dataframe
    # ------------------------------------
    summary_df = pd.DataFrame({
        "dosage_difference": x_vals,
        "median_deviation": median,
        "ci_lower_2.5": lower,
        "ci_upper_97.5": upper
    })

    return fig
