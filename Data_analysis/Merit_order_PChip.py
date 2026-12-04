import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
import sys
import os 


Result_dir = r"C:\\Document_UMONS\\Thèse-Code\\SI_side_repository"
Environment_dir = r"C:\\Document_UMONS\\Thèse-Code\\System_Imbalance\\System-Imbalance\\Quarter\\Environment_quarter_smoothed_moc"
sys.path.append(Result_dir)
sys.path.append(Environment_dir)


from Environment_quarter_smoothed_moc import importdata #type:ignore

def _smooth(u):
    """u = (vols, prices, flags) comme dans l'environnement. Renvoie (edges, prices, pchip) ou None.
    Même construction que _build_dmoc : chaque marche (V_{i-1}, V_i] est représentée par son centre."""
    if u is None:
        return None
    vols, prices, _ = u
    if len(vols) < 2:
        return None
    lo = np.concatenate(([0.0], vols[:-1]))
    x = 0.5 * (lo + vols)
    keep = np.concatenate(([True], np.diff(x) > 0))      # PCHIP exige x strictement croissant
    p = PchipInterpolator(x[keep], prices[keep])
    return np.concatenate(([0.0], vols)), prices, p


def _sensitivity_curve(p, sign, v):
    """Sensibilité telle que calculée dans l'environnement : >= 0, plateau avant le 1er centre,
    0 au-delà de la dernière offre."""
    d = p.derivative()
    out = np.zeros_like(v, dtype=float)
    inside = v <= d.x[-1]
    out[inside] = np.maximum(0.0, sign * d(np.maximum(v[inside], d.x[0])))
    return out

def _step_values_on_grid(edges, prices, sign, v):
    """Évalue la MOC initiale en escalier aux points positifs v >= 0."""
    if sign > 0:
        # Intervalles (edges[i], edges[i+1]] -> prices[i]
        idx = np.clip(np.searchsorted(edges[1:], v, side="left"), 0, len(prices) - 1)
        return prices[idx]
    else:
        # Côté dec mis en miroir : x_edges croissants = (-edges)[::-1], prix associés = prices[::-1]
        x_edges = (-edges)[::-1]
        y_steps = prices[::-1]
        x_signed = -v
        idx = np.clip(np.searchsorted(x_edges[:-1], x_signed, side="right") - 1, 0, len(y_steps) - 1)
        return y_steps[idx]
    
def _sse_moc(edges, prices, p, sign, n_points=1000):
    """Calcule la somme des différences au carré (SSE) entre la MOC initiale et la MOC lissée."""
    v = np.linspace(p.x[0], p.x[-1], n_points)
    y_init = _step_values_on_grid(edges, prices, sign, v)
    y_smooth = p(v)
    return float(np.sum((y_init - y_smooth) ** 2))

def plot_smoothed_moc(merit_cache, timestamp, nrv=None, save_path=None, n_points=1000):
    """
    Graphe 1 : merit order en escalier + courbe lissée PCHIP (NRV < 0 : côté dec, NRV > 0 : côté inc).
    Graphe 2 : sensibilité dP/dNRV (>= 0) correspondante.

    merit_cache : dict {clé_qh (ns, int): (inc, dec)} renvoyé par importdata
    timestamp   : n'importe quel horodatage du quart d'heure voulu (ex. "2025-03-01 14:07")
    nrv         : (optionnel) NRV sans batterie, tracé comme ligne verticale
    """
    key = int(pd.Timestamp(timestamp).floor("15min").value)
    if key not in merit_cache:
        raise KeyError(f"Pas de merit order pour le quart d'heure {pd.Timestamp(key)}")
    inc, dec = merit_cache[key]
    sides = [("inc",_smooth(inc), +1.0, "tab:red", "inc (NRV > 0)"),
             ("dec",_smooth(dec), -1.0, "tab:blue", "dec (NRV < 0)")]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    sse_dict = {"inc": None, "dec": None, "total": 0.0}
    for name, s, sign, color, label in sides:
        if s is None:
            continue
        edges, prices, p = s

        # --- critère d'erreur : somme des différences au carré ---
        sse = _sse_moc(edges, prices, p, sign, n_points=n_points)
        sse_dict[name] = sse
        sse_dict["total"] += sse
        # --- escalier (axe NRV signé : le côté dec est mis en miroir) ---
        if sign > 0:
            x_edges, y_steps = edges, prices
        else:                                             # miroir : les bords doivent rester croissants
            x_edges, y_steps = (-edges)[::-1], prices[::-1]
        ax1.stairs(y_steps, x_edges, baseline=None, color=color, alpha=0.35, linewidth=1.2,
                   label=f"Escalier {label}")
        # --- courbe lissée sur le domaine du PCHIP ---
        v = np.linspace(p.x[0], p.x[-1], n_points)
        ax1.plot(sign * v, p(v), color=color, linewidth=2, label=f"MOC lissée {label}")
        # --- sensibilité (de 0 à la dernière offre, comme dans l'environnement) ---
        vv = np.linspace(0.0, p.x[-1] * 1.05, n_points)
        ax2.plot(sign * vv, _sensitivity_curve(p, sign, vv), color=color, linewidth=2, label=label)

    for ax in (ax1, ax2):
        ax.axvline(0, color="grey", linewidth=0.8)
        if nrv is not None:
            ax.axvline(nrv, color="black", linestyle="--", linewidth=1, label=f"NRV = {nrv:.0f} MW")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend()
    ax1.set_ylabel("Prix (€/MWh)")
    ax1.set_ylim(bottom=min(prices))
    ax1.set_title(f"Merit order lissée (PCHIP) — {pd.Timestamp(key)} | "
        f"SSE total = {sse_dict['total']:.2e}")
    ax2.set_ylabel("Sensibilité dP/dNRV (€/MWh par MW)")
    ax2.set_xlabel("NRV sans batterie (MW)")
    ax2.set_title("Sensibilité (dérivée de la MOC lissée, >= 0)")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200)
    return fig,sse_dict


if __name__ == "__main__":
    #Exemple d'utilisation avec ton fichier d'environnement :
      
    path_training = os.path.normpath('C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/Split_Train_Val_Month_Test_End_Smoothed_MOC/Dataset_Train_2025_2026_Smoothed_MOC.csv')
    path_validation = os.path.normpath('C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/Split_Train_Val_Month_Test_End_Smoothed_MOC/Dataset_Val_2025_2026_Smoothed_MOC.csv')
    path_test = os.path.normpath('C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/Split_Train_Val_Month_Test_End_Smoothed_MOC/Dataset_Test_2025_2026_Smoothed_MOC.csv')
    path_merit_order = os.path.normpath('C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/merit_parsed.pkl')
    _, _, _, merit_cache, _, _ = importdata(path_training, path_validation, path_test, path_merit_order)
    fig,sse=plot_smoothed_moc(merit_cache, "2025-03-05 00:00")
    print("SSE :", sse)
    plt.show()
    
    # inc = {50.0: (60.0, 1), 150.0: (100.0, 2), 300.0: (200.0, 2), 500.0: (450.0, 2), 600.0: (900.0, 2)}
    # dec = {50.0: (40.0, 1), 150.0: (10.0, 2), 300.0: (-50.0, 2), 500.0: (-200.0, 2)}
    # ts = pd.Timestamp("2025-03-01 14:00")
    # cache = {int(ts.value): (B._unpack(inc), B._unpack(dec))}
    # plot_smoothed_moc(cache, "2025-03-01 14:07", nrv=120, save_path="moc_demo.png")
    # plt.show()