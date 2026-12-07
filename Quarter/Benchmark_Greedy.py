"""
Benchmark greedy (pseudo-agent sans apprentissage) sur le set de test, version 1/4H.

Règle :
    NRV > 0  ->  injecter dans le réseau (décharger la batterie)   -> action = -1
    NRV < 0  ->  extraire du réseau      (charger la batterie)     -> action = +1

Convention de l'environnement : action > 0 = charge (la batterie absorbe de l'énergie du réseau),
action < 0 = décharge. NRV_new = NRV + charge_réseau : décharger réduit donc un NRV positif
et charger réduit (en valeur absolue) un NRV négatif.

Deux variantes sont évaluées :
    lag = 1 : le NRV utilisé est le NRV moyen du quart d'heure PRÉCÉDENT (information réellement
              observable par un agent RL avant le début du quart d'heure).
    lag = 0 : le NRV moyen du quart d'heure COURANT (information parfaite sur le 1/4h : borne haute).

L'action est limitée pour ne jamais sortir de [0, 1] en SoC (aucune pénalité, aucune énergie perdue).
Le SoC est reporté d'un jour à l'autre, comme dans SAC_test.py (Environment_test_1ep).
"""
import os
import sys
import numpy as np
import pandas as pd  # type: ignore
import matplotlib.pyplot as plt
from datetime import datetime

Result_dir = r"C:\\Document_UMONS\\Thèse-Code\\SI_side_repository\\Runs\\Quarter\\Smoothed_MOC"
Environment_dir = r"C:\\Document_UMONS\\Thèse-Code\\System_Imbalance\\System-Imbalance\\Quarter\\Environment_quarter_smoothed_moc"
sys.path.append(Environment_dir)

from Environment_quarter_smoothed_moc import Environment_test_1ep, importdata  # type:ignore

# =============================================================================
# 1. PARAMÈTRES (identiques à SAC_test.py)
# =============================================================================
battery_max_power = 20
EP_ratio = 1
roundtrip_efficiency = 0.9
battery_replacement_cost = 3e+5 * battery_max_power * EP_ratio
nb_quarters_per_episode = 96
DT_HOURS = 0.25                        # pas de temps de l'environnement 1/4h (15 min = 0.25 h)

path_training = os.path.normpath('C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/Split_Train_Val_Month_Test_End_Smoothed_MOC/Dataset_Train_2025_2026_Smoothed_MOC.csv')
path_validation = os.path.normpath('C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/Split_Train_Val_Month_Test_End_Smoothed_MOC/Dataset_Val_2025_2026_Smoothed_MOC.csv')
path_test = os.path.normpath('C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/Split_Train_Val_Month_Test_End_Smoothed_MOC/Dataset_Test_2025_2026_Smoothed_MOC.csv')
path_merit_order = os.path.normpath('C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/merit_parsed.pkl')

# threshold : le greedy ne réagit que si |NRV| > threshold (en MW). 0 = réagit à tout signe non nul.
# power     : fraction de la puissance max utilisée (1 = pleine puissance).
CONFIGS = [
    dict(name="Greedy_lag1_NRV_qh_precedent", lag=1, threshold=0.0, power=1.0),
    dict(name="Greedy_lag0_NRV_qh_courant",   lag=0, threshold=0.0, power=1.0),
]


# =============================================================================
# 2. PSEUDO-AGENT
# =============================================================================
class GreedyNRVAgent:
    def __init__(self, env, lag=1, threshold=0.0, power=1.0, soc_aware=True):
        self.env = env
        self.lag = int(lag)
        self.threshold = float(threshold)
        self.power = float(power)
        self.soc_aware = soc_aware

    def get_nrv(self):
        """NRV moyen sur 15 min (sans batterie) du quart d'heure courant (lag=0) ou précédent (lag=1)."""
        start_idx = self.env._current_idx - 15 * self.lag
        start_idx = min(max(start_idx, 0), len(self.env._nrv_arr) - 15)
        return float(np.mean(self.env._nrv_arr[start_idx : start_idx + 15]))

    def choose_action(self, state):
        nrv = self.get_nrv()
        if abs(nrv) <= self.threshold:
            a = 0.0
        else:
            a = -np.sign(nrv) * self.power          # NRV > 0 -> -1 (injecter) ; NRV < 0 -> +1 (extraire)

        if self.soc_aware:                           # reste dans [0, 1] de SoC : new_soc = soc + a * dt / EP
            soc = float(state[0])
            a_max_charge = (1.0 - soc) * EP_ratio / DT_HOURS
            a_max_discharge = -soc * EP_ratio / DT_HOURS
            a = float(np.clip(a, a_max_discharge, a_max_charge))

        return np.array([a], dtype=np.float64)


# =============================================================================
# 3. SIMULATION SUR LE SET DE TEST
# =============================================================================
def make_env(df_test, mean, std, merit_order_dict):
    return Environment_test_1ep(
        df_test, mean, std, merit_order_dict, battery_max_power,
        1, nb_quarters_per_episode, EP_ratio, roundtrip_efficiency,
        battery_replacement_cost, penalty=0)


def run_greedy(env, agent):
    env._episode = 0
    state = env.reset()
    done = False
    quarters_per_day = env._nb_quarters_per_episode   # 96 steps par jour en version 1/4h
    capacity_mwh = battery_max_power * EP_ratio

    day_profit, day_cycles, day_last_soc = [], [], []
    soc_hist, action_hist = [], []
    ep_profit, discharged_mwh, steps = 0.0, 0.0, 0

    while not done:
        action = agent.choose_action(state)
        state, reward, fraction, done = env.step(action)

        ep_profit += reward
        battery_mw = fraction * battery_max_power
        if battery_mw < 0:
            discharged_mwh += -battery_mw * DT_HOURS
        soc_hist.append(float(state[0]))
        action_hist.append(float(action[0]))

        steps += 1
        if steps == quarters_per_day:                # fin d'une journée (96 quarts d'heure)
            day_profit.append(ep_profit)
            day_cycles.append(discharged_mwh / capacity_mwh)
            day_last_soc.append(float(state[0]))
            ep_profit, discharged_mwh, steps = 0.0, 0.0, 0

    return dict(day_profit=np.array(day_profit), day_cycles=np.array(day_cycles),
                day_last_soc=np.array(day_last_soc), soc=np.array(soc_hist),
                actions=np.array(action_hist))


# =============================================================================
# 4. SAUVEGARDE / GRAPHIQUES
# =============================================================================
def summarize(name, res):
    p = res["day_profit"]
    return {
        "Config": name,
        "Nb jours": len(p),
        "Profit total (€)": float(p.sum()),
        "Profit moyen (€/jour)": float(p.mean()),
        "Profit médian (€/jour)": float(np.median(p)),
        "Écart-type (€/jour)": float(p.std()),
        "Jours profitables (%)": float(100 * np.mean(p > 0)),
        "Cycles équivalents / jour": float(res["day_cycles"].mean()),
        "SoC fin de journée (moyen)": float(res["day_last_soc"].mean()),
    }


def save_all(results, save_dir):
    summary = pd.DataFrame([summarize(n, r) for n, r in results.items()])
    print("\n" + summary.to_string(index=False))

    with open(os.path.join(save_dir, "Benchmark_Greedy_Results.txt"), "w", encoding="utf-8") as f:
        for _, row in summary.iterrows():
            f.write("=" * 50 + "\n")
            f.write(f"{row['Config']}\n")
            f.write(f"Number of tested days: {int(row['Nb jours'])} days\n")
            f.write(f"Total Cumulative Profit: {row['Profit total (€)']:,.2f} €\n")
            f.write(f"Daily Average: {row['Profit moyen (€/jour)']:,.2f} € / day\n")
            f.write(f"Equivalent cycles / day: {row['Cycles équivalents / jour']:.2f}\n")
        f.write("=" * 50 + "\n")

    with pd.ExcelWriter(os.path.join(save_dir, "Benchmark_Greedy.xlsx"), engine='xlsxwriter') as writer:
        summary.to_excel(writer, sheet_name='Summary', index=False)
        for name, res in results.items():
            pd.DataFrame({
                'Day': np.arange(1, len(res["day_profit"]) + 1),
                'Profit_Eur': res["day_profit"],
                'Cycles_equivalents': res["day_cycles"],
                'SoC_fin_de_journee': res["day_last_soc"],
            }).to_excel(writer, sheet_name=name[:31], index=False)

    # Profit par jour
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, res in results.items():
        ax.plot(range(len(res["day_profit"])), res["day_profit"], linewidth=1.8, label=name)
    ax.set_title("Profit per day on Test Set (Greedy NRV 1/4h benchmark)", fontsize=14, fontweight='bold')
    ax.set_xlabel("Days"); ax.set_ylabel("Profit/day (€)"); ax.grid(True, linestyle='--', alpha=0.7); ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, "Greedy_Profit_per_day.png"), dpi=300)
    plt.close(fig)

    # Profit cumulé
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, res in results.items():
        cum = np.concatenate(([0.0], np.cumsum(res["day_profit"])))
        ax.plot(range(len(cum)), cum, linewidth=2.2, label=name)
    ax.set_title("Cumulative Profit on Test Set (Greedy NRV 1/4h benchmark)", fontsize=14, fontweight='bold')
    ax.set_xlabel("Days"); ax.set_ylabel("Total Profit (€)"); ax.grid(True, linestyle='--', alpha=0.7); ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, "Greedy_Global_Results.png"), dpi=300)
    plt.close(fig)


# =============================================================================
# 5. MAIN
# =============================================================================
def main():
    print("Importing data (Pipeline)...")
    _, _, df_test, merit_order_dict, mean, std = importdata(
        path_training, path_validation, path_test, path_merit_order)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(Result_dir, "Benchmarks", f"Greedy_NRV_qh_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)

    results = {}
    for cfg in CONFIGS:
        print(f"\n>>> {cfg['name']}")
        env = make_env(df_test, mean, std, merit_order_dict)      # env neuf à chaque variante
        agent = GreedyNRVAgent(env, lag=cfg["lag"], threshold=cfg["threshold"], power=cfg["power"]) #type:ignore
        res = run_greedy(env, agent)
        assert len(res["day_profit"]) == env.n_days, "Nombre de jours simulés différent de env.n_days"
        results[cfg["name"]] = res
        print(f"    Total: {res['day_profit'].sum():,.2f} € | Moyenne: {res['day_profit'].mean():,.2f} €/jour")

    save_all(results, save_dir)
    print(f"\nRésultats sauvegardés dans : {save_dir}")


if __name__ == "__main__":
    main()