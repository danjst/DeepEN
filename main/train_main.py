import random
import pandas as pd
import numpy as np
import torch
import argparse
from policy_main import *
from trainer import *
import setting
from networks import *
from utils_main import *
from dataset_discrete import *
import os
from torch.utils.data import DataLoader
import shutil
import seaborn as sns
from datetime import datetime
from importance_sampling_eval import *



def make_agent(network, input_size, output_size, hidden_size, optim, learning_rate, num_layers, device):
    if network == 'dueling_q':
        agent = DuelingNet(input_size, output_size, hidden_size, num_layers).to(device)
        agent_target = DuelingNet(input_size, output_size, hidden_size, num_layers).to(device)
    agent_target.load_state_dict(agent.state_dict())
    agent_target.eval()
    if optim == 'rms':
        optim = torch.optim.RMSprop(agent.parameters(), lr = learning_rate)
    elif optim == 'adam':
        optim = torch.optim.Adam(agent.parameters(), lr = learning_rate)
    return agent, agent_target, optim


def make_dqn(in_dim, out_dim, hidden_dim_list, lr, device):
    agent = DuelingNet(in_dim, out_dim, hidden_dim_list).to(device)
    agent_target = DuelingNet(in_dim, out_dim, hidden_dim_list).to(device)
    agent_target.load_state_dict(agent.state_dict())
    agent_target.eval()
    optim = torch.optim.Adam(agent.parameters(), lr = lr)
    return agent, agent_target, optim

def train_function(args):
    # seeds
    seed = args.seed
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
    
    logdir = './result/'
    device = 'cpu'

    # load data
    if args.data_hours == 4:
        df = pd.read_csv('./data/data_4hr.csv')
    elif args.data_hours == 6:
        df = pd.read_csv('./data/data_6hr.csv')
    
    df = calculate_aspen_recommendations_new(df,args.data_hours)

    # filter no weight patients
    if args.drop_na_weight ==True:
        df = df[df.missing_weight==0]
    df = df[~(df['protein'] == 0)]

        
    df = filter_patients_by_min_hours(df,patient_id_col='stay_id', interval_hours = args.data_hours, min_total_hours=args.min_stay_hrs)
    
    

    days = 7
    df = subset_df(df= df,subset_type='hours',hours= days * 24)
    
    df = create_future_biomarker(df, biomarker_col="bun", window_steps=(3,6))
    df = create_future_biomarker(df, biomarker_col="phosphate", window_steps=(2,4))
    df = create_future_biomarker(df, biomarker_col="glucose", window_steps=(1,1))
    df = create_future_biomarker(df, biomarker_col="potassium", window_steps=(1,1))
    df = create_future_biomarker(df, biomarker_col="bcr", window_steps=(3,6))
    df = create_future_biomarker(df, biomarker_col="sodium", window_steps=(3,6))


    biomarkers = {
    'future_glucose': (100, 180),
    'future_bun': (7, 28),
    'future_phosphate': (2.5, 4.5),
    'future_potassium': (3.5, 4.5),
    'future_bcr': (10, 20),
    'future_sodium': (135,145)}


    df = add_biomarker_deviations(df, biomarkers)
    
    df = normalize(df)

    print('discretizing')
    quantile_num = 4 
    min_action_samples = args.mas

    df, filtered_action_map, quantiles = discretize(df,quantile_num, min_action_samples)
    total_actions = len(Counter(df.phys_actions_enteral))
    print('TOTAL ACTIONS: ' + str(total_actions))


    mort_target = args.mort_target
    
    reward_biomarkers = {
    'glucose': {'range': [100,180], 'coef': 1.0},
    'phosphate': {'range' : [2.5,4.5], 'coef': 1.0},
    'sodium': {'range': [135,145],'coef': 1.0},
    }

    df = compute_biomarker_reward_new(df, biomarkers=reward_biomarkers, prefix="ori_", lambda_coef=args.reward_lambda,normalize_components=True, formulation='berhu')


    rew_func = 'reward_biomarker'
    reward_thresh = get_reward_thresh(df,rew_func)
    
    
    chosen_states = setting.state_col_full
    n_filtered_states = len(chosen_states)

    filtered_states, filtered_next_states = use_top_n_state_vars(df,chosen_states,n_filtered_states,mort_target)

    
    print('getting baselines')
    bm_filename = './data/behavior_policy/bm_' + 'ds_' + str(args.data_subset_type) + '_dh_' + str(args.data_hours) + '_mh_' + str(args.min_stay_hrs) + '_mas_' + str(min_action_samples) +'_daw_' +str(args.drop_na_weight) + '.json'
    print(bm_filename)
    df = get_baseline_policies(df,bm_filename) # makes bc and random policy, also gets clinician action probabilities for IS evaluation
    
    eval_models, target_models, optimizers = {}, {}, {}

    if args.task =='dqn':
        log_dir = "print_logs"
        original_stdout = sys.stdout  # Save original stdout


        df = df.reset_index(drop=True)
        print("TRAINING Enteral")
        logdir = './result/'

        df = df.reset_index(drop=True)

        train_data = df[df.train_test=='train']
        train_data = train_data.reset_index(drop=True)
        train_buffer = DQNBuffer(train_data, rew_func, filtered_states, filtered_next_states, mort_type = mort_target)

        test_data = df[df.train_test=='test']
        test_data = test_data.reset_index(drop=True)
        valid_buffer = DQNBuffer(test_data, rew_func, filtered_states, filtered_next_states, mort_type = mort_target)

        train_dataloader = DataLoader(train_buffer, batch_size=args.batch_size, shuffle=False)
        val_dataloader = DataLoader(valid_buffer, batch_size=len(valid_buffer), shuffle=False)

        cql_alpha = args.cql_alpha
        

        dqn_loss_lambda = 5
        out_dim = len(filtered_action_map)
        in_dim = len(filtered_states)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"run_{timestamp}"
        
        #run_name =  'tue_' + str(args.data_hours) + 'hours_'  + args.task + '_' + str(args.data_subset_type)+ '_cql' + str(cql_alpha) + '_lambda' + '_hs-' + str(hidden_size) + '_hl-' + str(hidden_layers)  + 'dqn_lambda_' + str(dqn_loss_lambda) + '_' + str(rew_func) +'_ss'+ str(in_dim) + 'rt_'+ str(reward_thresh) + '_q' + str(quantile_num) + '_mas' + str(min_action_samples) + '_bs-' + str(args.batch_size) + '_lr-' +str(args.lr) + '_seed-' +str(args.seed)
        #filename = run_name.replace(".", "_")
        
        log_path = os.path.join(log_dir, run_name + '.txt')
        log_file = open(log_path, "w")

        # Redirect stdout to both console and file
        sys.stdout = TeeOutput(sys.stdout, log_file)
        
        # logger
        if args.wandb:
            logger = WandbLogger(args.proj_name, run_name, args.entity, args)
        else: 
            logger = None


        eval_models["dueling_dqn"], target_models["dueling_dqn"], optimizers["dueling_dqn"] = make_dqn(in_dim, out_dim, args.hidden_dim_list, args.lr, device)

   
        
        policy = enteral_policy(models = {'eval_models': eval_models,
                                    'target_models': target_models,}, 
                        optimizers = optimizers,
                        device=device, task = "enteral", action_map = filtered_action_map, state_col=filtered_states,
                        cql_alpha = cql_alpha, dqn_loss_lambda= dqn_loss_lambda, reward_thresh=reward_thresh, action_quantiles = quantile_num,
                        gamma = args.gamma)
        
        hparameter = {'task': args.task,
                      'data_hours': args.data_hours,
                      'state_size': in_dim,
                      'num_actions': out_dim,
                      'reward': rew_func,
                      #'hidden_size': hidden_size,
                      #'hidden_layers': hidden_layers,
                      'hidden_dim_list': args.hidden_dim_list,
                      'mas': min_action_samples,
                      'data_subset': args.data_subset_type,
                      'cql': cql_alpha,
                      'dqn_lambda': dqn_loss_lambda,
                      'quantile_num': quantile_num,
                    'lr': args.lr,
                    'seed': seed,
                      'max_epoch': args.n_epochs,
                      'batch_size': args.batch_size,
                      'target_update': args.tu_rate,
                      'reward_thresh': reward_thresh,
                      'min_stay_hrs': args.min_stay_hrs,
                      'drop_na_weight': args.drop_na_weight,
                      'gamma': args.gamma,
                      'tm_type': args.tm_type
                      }
        
        
        log_dir = os.path.join(logdir, args.task, run_name)


        trainer = Trainer(policy = policy,
                    logger = logger, 
                    max_epoch = args.n_epochs,
        )
        
        print('training')
        trainer.train(train_dataloader, val_dataloader)
        
        # calculate baselines here
        print('')
        result = trainer.test(df)


        result = result[['row_id', 'stay_id', 'step_id', 'time','train_test', 'done', 'reward_biomarker', #'reward_glucose', 'reward_phosphate',
                          'calories_per_kg','protein_per_kg','water_per_kg','calories_quantile',
                          'protein_quantile','water_quantile','phys_actions_enteral', 'calories_quantile_ai', 'protein_quantile_ai', 'water_quantile_ai',
                            'ai_actions_enteral','q_phys_enteral','q_ai_enteral','mortality_hospital','mortality_icu','mortality_en',
                            'ori_weight', 'ori_sofa_24hours', 'ori_glucose','ori_phosphate','ori_potassium','ori_bun', 'next_ori_glucose','next_ori_phosphate','next_ori_potassium',
                         'next_ori_bun', 'glucose_dev','phosphate_dev','potassium_dev','bun_dev', 'height', 'bmi', 
                         'calories_per_kg_aspen','protein_per_kg_aspen','water_per_kg_aspen',
                         'calories_quantile_aspen', 'protein_quantile_aspen','water_quantile_aspen', 'aspen_actions_enteral', 'q_aspen_enteral',
                         'q_bc_enteral','q_random_enteral', 'bc_actions_enteral','random_actions_enteral', 'clinician_action_prob',
                         'future_bun','future_glucose','future_phosphate','future_bun_dev','future_glucose_dev','future_phosphate_dev',
                         'future_potassium','future_potassium_dev','future_bcr','future_bcr_dev','future_sodium','future_sodium_dev'] + setting.state_col_full + setting.next_state_col_full]

        
        # eval
        # print(quantitative_eval(result,'mortality_icu','q_phys_enteral', 'q_ai_enteral', 'q_aspen_enteral', 'q_bc_enteral','q_random_enteral'))
        
        result_test = result[result.train_test=='test']
        result_test.reset_index(drop=True,inplace=True)
        q_results = quantitative_eval(
            data=result_test,
            mort_col="mortality_hospital",
            glucose_dev_col="future_glucose_dev",
            phosphate_dev_col="future_phosphate_dev",
            sodium_dev_col="future_sodium_dev",
            q_phys_col="q_phys_enteral",
            q_ai_col="q_ai_enteral",
            q_aspen_col="q_aspen_enteral",
            q_bc_col="q_bc_enteral",
            q_random_col="q_random_enteral",
            )

        results_name = 'result_lambda_' + str(args.reward_lambda) + '.csv'
        # q_results.to_csv(f'./data/' + results_name, encoding = 'gb18030', index=True)

        print(q_results)
        
        # #WIS/CWPDIS
        print('WIS/CWPDIS Eval')
        test_data = result[result['train_test']=="test"].reset_index(drop=True)
        test_data = test_data.reset_index(drop=True)
        calculate_IS_metrics(test_data,out_dim, rew_func = rew_func)
        

        
        
        # save files
        if args.save_results == True:
            print('saving files')
            filtered_action_map_name = 'fam_' + str(args.data_hours) + '.json'
            with open('./data/' + filtered_action_map_name, 'w') as f:
                json.dump(filtered_action_map, f) 
                
            np.save('./data/quantile_thresholds_' + str(args.data_hours) + '.npy', quantiles)
            df_name = 'result_' + str(args.data_hours) + '_sepsis' + '.csv'
            result.to_csv(f'./data/' + df_name, encoding = 'gb18030', index=False)
            
        sys.stdout = original_stdout

        log_file.close()
        


    else:
        raise ValueError("Error: Wrong Argument")



if __name__ == "__main__":
    
    import ast
    def parse_hidden_dim_list(s):
        try:
            val = ast.literal_eval(s)
            if isinstance(val, list) and all(isinstance(x, int) for x in val):
                return val
            else:
                raise argparse.ArgumentTypeError("Input must be a list of integers, e.g. [128, 128]")
        except (ValueError, SyntaxError):
            raise argparse.ArgumentTypeError("Invalid format. Use brackets, e.g. [128,128]")
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default='eval', help='the task to execute, choose from single/dmix/master/eval')
    parser.add_argument("--data_path", type=str, default='./data/data_2025.csv', help='the training and testing data path')
    parser.add_argument("--lr", type=float, default=0.0005, help='learning rate for training')
    parser.add_argument("--n_epochs", type=int, default=100, help='number of training epochs')
    parser.add_argument("--seed", type=int, default=123, help='seed')
    parser.add_argument("--batch_size", type=int, default=500, help='batch size for training')
    parser.add_argument("--wandb", type=to_bool, default=True, help='whether to trigger wandb logger')
    parser.add_argument("--retest", type=to_bool, default=True, help='redo testing')
    parser.add_argument("--resume_training", type=to_bool, default=False, help='resume training from trained epoch/training from scratch')
    parser.add_argument("--reval", type=to_bool, default=False, help='redo vaidation')
    parser.add_argument("--run_name", type=str, default='en_run', help='name for this wandb run')
    parser.add_argument("--proj_name", type=str, default='enteral', help='name for the wandb project')
    parser.add_argument("--entity", type=str, default='mornin_lab', help='name for wandb entity')
    parser.add_argument("--out_path", type=str, default='output', help='name for output path')
    parser.add_argument("--hidden_layers", type=int, default=1, help='num of hidden layers')
    parser.add_argument("--hidden_size", type=int, default=64, help='hidden layer size')
    parser.add_argument("--tu_rate", type=str, default=20, help='target update rate')
    parser.add_argument("--single_action", type=str, default='water', help='choose action for single action DQN')
    parser.add_argument("--data_subset_type", type=str, default='hours', help='choose how to subset df')
    parser.add_argument("--data_hours", type=int, default=4, help='choose data hours 4 or 6')
    parser.add_argument("--cql_alpha", type=float, default=0.1, help='choose cql alpha (0 - 1)')
    parser.add_argument("--mort_target", type=str, default='mortality_icu', help='choose mortality target for reward function')
    parser.add_argument("--mas", type=int, default=0, help='filter for minimum samples per action')
    parser.add_argument("--save_results", type=to_bool, default=False, help='save result files')
    parser.add_argument("--min_stay_hrs", type=int, default=0, help='minimum ICU stay hours')
    parser.add_argument("--drop_na_weight", type=to_bool, default=False, help='drop patients with missing weight')
    parser.add_argument("--gamma", type=float, default=0.99, help='gamma discount factor')
    parser.add_argument("--tm_type", type=str, default='xgb', help='transition model type')
    parser.add_argument("--reward_lambda", type=float, default=0.2, help='gamma discount factor')


    parser.add_argument(
        "--hidden_dim_list",
        type=parse_hidden_dim_list,
        default=[128, 128],
        help="Hidden layer sizes as a bracketed list, e.g. --hidden_dim_list [256,128,64]"
    )




    args = parser.parse_args()  

    train_function(args)