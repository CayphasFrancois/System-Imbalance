import matplotlib.pyplot as plt
import numpy as np
import pandas as pd 
import torch as T
import time
import os
import sys
import gc 
from tqdm import tqdm 
from datetime import datetime
import faulthandler, psutil 

proc = psutil.Process(os.getpid())
Result_dir = r"C:\\Document_UMONS\\Thèse-Code\\SI_side_repository"
Environment_dir = r"C:\\Document_UMONS\\Thèse-Code\\System_Imbalance\\System-Imbalance\\Minute\\Environment_min_smoothed_moc"
sys.path.append(Result_dir)
sys.path.append(Environment_dir)
faulthandler.enable(open(os.path.join(Result_dir, "crash.log"), "ab"))

# --- IMPORTATION DU PIPELINE PYTORCH (Environnements & Prétraitement) ---
from Environment_min_smoothed_moc import Environment_train_val_multidays_ep, importdata #type:ignore
from SAC_torch import Agent, set_seed
Environment_type = "Smoothed_MOC"

def collect_data(environment, agent, steps, initial):
    total_reward = 0
    unfeas_action = []
    x = 16 * 20
    state = environment.reset()

    if initial == 0:
        for _ in range(int(x / 16)):
            arbitrary_actions = np.random.uniform(-1, 1, 20)
            for i in range(16):
                sample = np.array([arbitrary_actions[i]], dtype=np.float32)
                next_state, reward, _, done = environment.step(sample)
                agent.remember(state, sample, reward, next_state, done)
                total_reward += reward
                state = next_state
                if done:
                    state = environment.reset()

        for i in range(steps - x):
            new_qh =(i%15 ==0)
            action = agent.choose_action(state,new_qh)
            next_state, reward, _, done = environment.step(action)
            agent.remember(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state
            if done:
                state = environment.reset()

    else:
        for i in range(steps):
            new_qh =(i%15 ==0)
            action = agent.choose_action(state,new_qh)
            next_state, reward, _, done = environment.step(action)
            agent.remember(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state
            if done:
                state = environment.reset()

    return total_reward, unfeas_action
# %% ------- Synchronized Manual Evaluation Loop Interface (PyTorch) -------
def evaluate_agent(env,agent,num_episodes=None):
    env._episode = 0                      
    num_episodes = env.n_episodes if num_episodes is None else num_episodes
    agent.actor.eval()
    total = 0.0
    steps=0
    ep_profit_list = []
    state_reward_action_list = []
    for _ in range(num_episodes):
        state = env.reset()
        done, ep_profit = False, 0.0
        while not done:
            with T.no_grad():
                a = agent.choose_action(state,evaluate = True)
                state_pre=state.copy()
            state, r, action, done = env.step(a)
            state_reward_action_list.append((state,r,a,action))
            ep_profit += r
            steps+=1
            if steps == 1440:
                ep_profit_list.append(ep_profit)
                total += ep_profit
                ep_profit=0
                steps=0
        
    n_days = len(env._day_starts)
    gc.collect()
    return total / n_days,ep_profit_list,state_reward_action_list


def main():
    # %% -------Title of run-------
    title_of_run = ('SAC Agent Training')
    print(title_of_run)
    # %% ------- Seed (Total Performance Reproducibility Setup) -------
    seed = 1
    os.environ['PYTHONHASHSEED'] = str(seed)
    set_seed(seed)

    # %% -------Parameters + Data-------
    battery_max_power = 20  # MW
    EP_ratio = 1
    delta_t = 1/60  # time control interval (h)
    roundtrip_efficiency = 0.9
    battery_replacement_cost = 3e+5 * battery_max_power * EP_ratio
    penal = 30

    # Input training data matrices including warm-up sliding indices blocks
    path_training = os.path.normpath('C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/Split_Train_Val_Month_Test_End_Smoothed_MOC/Dataset_Train_2025_2026_Smoothed_MOC.csv')
    path_validation = os.path.normpath('C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/Split_Train_Val_Month_Test_End_Smoothed_MOC/Dataset_Val_2025_2026_Smoothed_MOC.csv')
    path_test = os.path.normpath('C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/Split_Train_Val_Month_Test_End_Smoothed_MOC/Dataset_Test_2025_2026_Smoothed_MOC.csv')
    path_merit_order = os.path.normpath('C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/merit_parsed.pkl')

    print('Importing data + preprocessing (PyTorch Pipeline)...')
    df_train,  df_val,  _, merit_order_dict, mean,std= importdata(path_training, path_validation, path_test, path_merit_order)   
    print('Preprocessed data imported')

    # %% -------Hyperparameters-------
    tuned_initial_exp = 0   
    nb_quarters_per_episode = 96
    nb_min_per_episode = 60*24
    replay_buffer_max_length = int(1e6)
    batch_size = 128 
    num_epochs = 20

    gamma = 0.99**(1/15)
    tau = 5*1e-3
    actor_lr = 1e-4
    critic_lr = 1e-4

    critic_update_T = 1

    layer_size=(500,500)

    min_lr=1e-7
    lr_factor=0.1
    lr_patience=3
    lr_threshold=0.5

    auto_entropy = True
    init_temp = 0.2
    alpha_lr = 3e-4
    Target_entropy = None
    reward_scale = 0.01

    # TIMELINE TRACKING INTERVALS
    log_interval = 60*24*50 
    eval_interval = 60*24*100    

    # %% ------- Training setup variables -------
    initial_collect_steps = batch_size * 20
    # %% ------- Print & Export Hyperparameters Summary -------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = "C:\\Document_UMONS\\Thèse-Code\\SI_side_repository\\Runs\\Minute\\" + Environment_type +"\\multiday_ep\\SAC_constant_noise"
    save_dir = os.path.join(save_dir, f'Run_SAC_PyTorch_min_{timestamp}_EARLY_STOP_S{seed}_TEST')

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # --- ENREGISTREMENT DU FICHIER DES HYPERPARAMÈTRES ---
    config_path = os.path.join(save_dir, "hyperparameters.txt")
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(f"{' Category ':*^40}\n")
        f.write(f"  - Algorithm                  : SAC (PyTorch Version)\n")
        f.write(f"  - Random Seed                : {seed}\n")
        f.write(f"  - Global Epochs              : {num_epochs}\n")
        f.write(f"  - Batch size                 : {batch_size}\n")
        f.write(f"  - Replay buffer max length   : {replay_buffer_max_length}\n")
        f.write(f"  - Gamma (Discount factor)    : {gamma}\n")
        f.write(f"  - Tau (Soft update rate)     : {tau}\n")
        f.write(f"  - Actor LR                   : {actor_lr}\n")
        f.write(f"  - Critic LR                  : {critic_lr}\n")
        f.write(f"  - Hidden layers (Actor)      : {layer_size}\n")
        f.write(f"  - Hidden layers (Critic)     : {layer_size}\n")
        f.write(f"  - Update Critic Iterations   : {critic_update_T}\n")
        f.write(f"  - Battery Max Power (MW)     : {battery_max_power}\n")
        f.write(f"  - Roundtrip Efficiency       : {roundtrip_efficiency}\n")
        f.write(f"  - Battery Replacement Cost   : {battery_replacement_cost}\n")
        f.write(f"  - Penalty (Constraint)       : {penal}\n")
        f.write(f"  - Tuned_initial_exp          : {tuned_initial_exp}\n")
        f.write(f"  - State                      : SoC + 6 calendar variables + weekday (embedlayer) + window (size = 4) * (SI_postbatteryaction, Price_final_QH, NRV_withoutIGCC_postbatteryaction) + 14 (number of minutes) * (SI_premodif, SI intégré,Price_predictionbasedonQHvalues, NRV_new_postbaterryaction,NRV_new_postbaterryaction intégré)\n")
        f.write(f"  - State dims                 : 92 \n")
        f.write(f"  - Min_lr                     : {min_lr}\n")
        f.write(f"  - Lr_factor                  : {lr_factor}\n")
        f.write(f"  - Lr_patience                : {lr_patience}\n")
        f.write(f"  - Lr_threshold               : {lr_threshold}\n")
        f.write(f"  - Auto_entropy               : {auto_entropy}\n")
        f.write(f"  - Initial Temperature        : {init_temp}\n")
        f.write(f"  - Alpha LR                   : {alpha_lr}\n")
        f.write(f"  - Target Entropy             : {Target_entropy}\n")
        f.write(f"  - Reward Scale               : {reward_scale}\n")
        f.write(f"  - Ce qui change              : reward scale 0.01, lr 1e-4")
        f.write(f"\n{'*'*40}\n")

    print(f"Dossier créé et hyperparamètres sauvés : {save_dir}")

    # %% -------Environments-------
    starting_time = time.time()

    train_env = Environment_train_val_multidays_ep(df_train,mean,std, merit_order_dict, battery_max_power,
                            1, nb_quarters_per_episode, EP_ratio, roundtrip_efficiency,
                            battery_replacement_cost, penalty=penal) 

    validation_env = Environment_train_val_multidays_ep(df_val,mean,std, merit_order_dict, battery_max_power,
                                1, nb_quarters_per_episode, EP_ratio, roundtrip_efficiency,
                                battery_replacement_cost,penalty=0) 
    
    num_training_episodes = num_epochs * train_env.n_episodes
    num_val_episodes = validation_env.n_episodes
    # %% -------Instanciation de l'Agent PyTorch-------
    input_dims = (92,)
    n_actions = 1

    agent = Agent(
            alpha=actor_lr,
            beta=critic_lr,
            input_dims=input_dims,
            env=None,
            tau=tau,
            gamma=gamma,
            n_actions=n_actions,
            max_size=replay_buffer_max_length,
            layer1_size=layer_size[0],
            layer2_size=layer_size[1],
            batch_size=batch_size,
            seed=seed,
            filename=save_dir,
            min_lr=min_lr,
            lr_factor=lr_factor,
            lr_patience=lr_patience,
            lr_threshold=lr_threshold,
            auto_entropy=auto_entropy,
            init_temperature=init_temp,
            reward_scale=reward_scale,
            alpha_lr=alpha_lr,
            target_entropy=Target_entropy)


    # %% -------Initial fill (Warm-up / Replay Buffer)-------
    start = datetime.now()
    print("\nData collection (Warm-up) ... \n")
    collect_data(train_env, agent, initial_collect_steps, tuned_initial_exp)  # Tuned_initial_exp = 1 ==> Politique de l'Agent et = 0 ==> Politique forcée pour avoir des samples variés dans le buffer
    train_env._episode = 0  

    print("\nPOLICY EVALUATION BEFORE TRAINING \n")
    avg_return_initial,_,_ = evaluate_agent(validation_env,agent)
    print(f"Average return (before training): {avg_return_initial:.2f} € / day")
    agent.save_models()
    agent.actor_scheduler.step(avg_return_initial)
    agent.critic_scheduler.step(avg_return_initial)
    # print(f"Merit hits/misfits : {validation_env.merit_hits/validation_env.merit_miss}")


    returns = [avg_return_initial]
    train_rewards = []
    average_train_rewards = []
    alpha_list = []
    
    best_avg_return = avg_return_initial

    # --- CONVERGENCE PATIENCE PARAMETERS SETUP FOR EARLY STOPPING PASS ---
    patience = 10             # Allowed sequential evaluation evaluations checks without updates
    wait_counter = 0           
    min_delta = 0.5            
    early_stop_triggered = False 

    # %% ------- TRAINING LOOP (PyTorch)-------
    print("\n START TRAINING (PyTorch) ... \n")
    global_step = 0


    for ep in tqdm(range(num_training_episodes), desc="Training Episodes", unit="ep"):

        state = train_env.reset()
        done = False 

        while not done : 
            new_qh = (global_step%15==0)
            action = agent.choose_action(state,new_qh)
            next_state, reward, _ , done = train_env.step(action)
            
            agent.remember(state, action, reward, next_state, done)

            train_rewards.append(reward)
            
            # 2. Entraînement de l'agent (Mise à jour des réseaux Critic et Actor)
            if global_step % critic_update_T == 0:
                agent.learn()              

            state = next_state
            global_step += 1

            # CONSOLE CONVERGENCE LOGS OUTPUT PIPELINE    ==> Juste pour être mis au courant pendant l'entrainement de comment ça évolue 
            if global_step % log_interval == 0:
                total_steps_collected = log_interval
                profit_per_step = np.sum(train_rewards) / (total_steps_collected)
                avg_train_per_day = profit_per_step * nb_min_per_episode
                
                average_train_rewards.append(avg_train_per_day)
                alpha_list.append(agent.alpha_ent.item())
                print(f"Step {global_step:05d} | Avg Reward (Train) : {avg_train_per_day:>8.2f} € / day")
                print(f"Step {global_step} | RAM {proc.memory_info().rss/1e9:.2f} GB | buffer {agent.memory.mem_cntr}")
                train_rewards = []
                gc.collect()

            # PERIODIC SYNCHRONIZED VALIDATION HORIZON CYCLE RUNS
            if global_step % eval_interval == 0:
                avg_return,_,_ = evaluate_agent(validation_env,agent)
                returns.append(avg_return)
                print("\n"+"-"*60)
                print(f"EVALUATION (Step {global_step:05d}) | Validation Return (full): {avg_return:>8.2f} € / day")

                # --- PROCESS CHECKPOINT WEIGHTS FOR DEFENSIVE EARLY STOPPING CRITERIA ---
                if avg_return > (best_avg_return + min_delta):
                    print(f" -> AMÉLIORATION : {avg_return:.2f} > {best_avg_return:.2f} + {min_delta}")
                    best_avg_return = avg_return
                    wait_counter = 0  
                    
                    agent.save_models()
                    print(" -> New best models saved.")
                else:
                    wait_counter += 1
                    print(f" -> Pas d'amélioration suffisante. Patience : {wait_counter} / {patience}")
                    
                print("-" * 60)

                lr_before = agent.actor.optimizer.param_groups[0]['lr']
                agent.step_schedulers(actor_metric=avg_return, critic_metric=avg_return)
                lr_after = agent.actor.optimizer.param_groups[0]['lr']
                if lr_after < lr_before:
                    print(f" -> LR réduit ({lr_before:.1e} -> {lr_after:.1e}) : rechargement du meilleur modèle")
                    agent.load_models()
                    

                if wait_counter >= patience:
                    print(f"\n[!!!] EARLY STOPPING TRIGGERED [!!!]")
                    print(f"L'agent SAC ne progresse plus. Arrêt à l'itération {global_step} pour éviter l'overfitting.")
                    early_stop_triggered = True
                    break 
                    
        if early_stop_triggered:
            break 

    # %% -------End of training time-------
    end = datetime.now()
    td = (end - start).total_seconds()
    nb_hours = td / 3600

    if early_stop_triggered:
        print(f"\n[INFO] Entraînement écourté par l'Early Stopping.")
        
    print(f"\nThe time of execution is : {td:.03f} s ({nb_hours:.03f} h)")

    # %%=============================================================================
    # HISTORICAL TRAINING PROFILE GENERATION LOGS (MULTI-SHEET EXCEL EXPORT)
    # =============================================================================
    print("\nExportation des données d'entraînement vers Excel...")

    df_val_stock = pd.DataFrame({
        'Environment_Steps': np.arange(len(returns)) * eval_interval,
        'Validation_Reward_Eur_Jour': returns,
    })

    df_train_stock = pd.DataFrame({
        'Environment_Steps': (np.arange(len(average_train_rewards)) + 1) * log_interval,
        'Train_Reward_Eur_Jour': average_train_rewards,
        'alpha' : alpha_list
    })
    df_summary = pd.DataFrame({
        'Training time (h)': [nb_hours],
        'Training time (s)': [td],
    })
    excel_path = os.path.join(save_dir, "Historique_Entrainement_SAC.xlsx")
    with pd.ExcelWriter(excel_path, engine='xlsxwriter') as writer:
        df_val_stock.to_excel(writer, sheet_name='Validation_Reward', index=False)
        df_train_stock.to_excel(writer, sheet_name='Train_Reward', index=False)
        df_summary.to_excel(writer, sheet_name='Summary', index=False)

    print(f"-> Données brutes sauvegardées avec succès dans : {excel_path}")

    # %%=============================================================================
    # PLOTTING SEPARATED CHARTS INTERFACE
    # =============================================================================
    print("\nGenerating and saving plots...")

    # 1. Training Returns Layout Plot
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    steps_train = (np.arange(len(average_train_rewards))+1) * log_interval
    ax1.plot(steps_train, average_train_rewards, color='blue', linewidth=1.5, label='Train (Raw)')
    ax1.set_title("Training Profit Evolution (SAC - PyTorch)", fontsize=14)
    ax1.set_xlabel("Environment Steps")
    ax1.set_ylabel("Profit (€ / day)")
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend()
    plt.tight_layout()
    fig1.savefig(os.path.join(save_dir, "1_Train_Reward.png"), dpi=300)

    # 2. Full Validation Horizon Performance Return Layout curve
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    steps_val = np.arange(len(returns)) * eval_interval
    ax2.plot(steps_val, returns, marker='o', color='red', linewidth=2, label='Validation (Full Dataset)')
    ax2.set_title("Evaluation Performance on Validation Set (SAC - PyTorch)", fontsize=14)
    ax2.set_xlabel("Environment Steps")
    ax2.set_ylabel("Average Profit (€ / day)")
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend()
    plt.tight_layout()
    fig2.savefig(os.path.join(save_dir, "2_Validation_Reward.png"), dpi=300)

    plt.close('all') 
    print(f"\nFin d'exécution. Les graphiques ont été sauvegardés dans : {save_dir}")

if __name__ == "__main__":
    main()