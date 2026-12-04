import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import os

Result_dir = r"C:\Document_UMONS\Thèse-Code\SI_side_repository"
Environment_dir = r"C:\Document_UMONS\Thèse-Code\System_Imbalance\System-Imbalance\Quarter\Environment_quarter_smoothed_moc"
sys.path.append(Result_dir)
sys.path.append(Environment_dir)

from Environment_quarter_smoothed_moc import importdata #type:ignore


class _SigmoidDerivative:
    """Dérivée analytique d'un SigmoidInterpolator."""

    def __init__(self, interp):
        self._interp = interp
        self.x = interp.x

    def __call__(self, v):
        v_arr = np.asarray(v, dtype=float)
        scalar_input = v_arr.ndim == 0
        v_1d = np.atleast_1d(v_arr)[..., None]  # shape (M, 1)

        if len(self._interp._dy) == 0:
            out = np.zeros(v_1d.shape[0], dtype=float)
        else:
            z = np.clip(-self._interp._scale * (v_1d - self._interp._centers), -500.0, 500.0)
            sig = 1.0 / (1.0 + np.exp(z))
            d_sig = self._interp._scale * sig * (1.0 - sig)
            out = np.sum(self._interp._dy * d_sig, axis=1)

        return float(out[0]) if scalar_input else out


class SigmoidInterpolator:
    """
    Interpolation lisse par somme de sigmoïdes centrées entre les points (x, y).
    - `steepness` contrôle la raideur relative de chaque transition.
    """

    def __init__(self, x, y, steepness=6.0, eps=1e-6):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
            raise ValueError("x et y doivent être des vecteurs 1D de même longueur.")
        if len(x) < 2:
            raise ValueError("Il faut au moins 2 points pour interpoler.")
        if np.any(np.diff(x) <= 0):
            raise ValueError("x doit être strictement croissant.")

        self.x = x
        self.y = y
        self.y0 = y[0]
        self._dy = np.diff(y)
        self._centers = 0.5 * (x[:-1] + x[1:])
        dx = np.maximum(np.diff(x), eps)
        self._scale = steepness / dx

    def __call__(self, v):
        v_arr = np.asarray(v, dtype=float)
        scalar_input = v_arr.ndim == 0
        v_1d = np.atleast_1d(v_arr)[..., None]  # shape (M, 1)

        z = np.clip(-self._scale * (v_1d - self._centers), -500.0, 500.0)
        sig = 1.0 / (1.0 + np.exp(z))
        out = self.y0 + np.sum(self._dy * sig, axis=1)

        return float(out[0]) if scalar_input else out

    def derivative(self):
        return _SigmoidDerivative(self)


def _smooth(u, steepness=6.0):
    """u = (vols, prices, flags) comme dans l'environnement. Renvoie (edges, prices, interp) ou None.
    Chaque marche (V_{i-1}, V_i] est représentée par son centre."""
    if u is None:
        return None
    vols, prices, _ = u
    if len(vols) < 2:
        return None
    lo = np.concatenate(([0.0], vols[:-1]))
    x = 0.5 * (lo + vols)
    keep = np.concatenate(([True], np.diff(x) > 0))  # exige x strictement croissant
    p = SigmoidInterpolator(x[keep], prices[keep], steepness=steepness)
    return np.concatenate(([0.0], vols)), prices, p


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


def _sensitivity_curve(p, sign, v):
    """Sensibilité telle que calculée dans l'environnement : >= 0, plateau avant le 1er centre,
    0 au-delà de la dernière offre."""
    d = p.derivative()
    out = np.zeros_like(v, dtype=float)
    inside = v <= d.x[-1]
    out[inside] = np.maximum(0.0, sign * d(np.maximum(v[inside], d.x[0])))
    return out


def plot_smoothed_moc(merit_cache, timestamp, nrv=None, save_path=None, n_points=1000, steepness=6.0):
    """
    Graphe 1 : merit order en escalier + courbe lissée par sigmoïdes (NRV < 0 : côté dec, NRV > 0 : côté inc).
    Graphe 2 : sensibilité dP/dNRV (>= 0) correspondante.

    Renvoie (fig, sse_dict) où sse_dict contient 'inc', 'dec' et 'total'.
    """
    key = int(pd.Timestamp(timestamp).floor("15min").value)
    if key not in merit_cache:
        raise KeyError(f"Pas de merit order pour le quart d'heure {pd.Timestamp(key)}")
    inc, dec = merit_cache[key]
    sides = [
        ("inc", _smooth(inc, steepness=steepness), +1.0, "tab:red", "inc (NRV > 0)"),
        ("dec", _smooth(dec, steepness=steepness), -1.0, "tab:blue", "dec (NRV < 0)"),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    min_price = np.inf
    sse_dict = {"inc": None, "dec": None, "total": 0.0}

    for name, s, sign, color, label in sides:
        if s is None:
            continue
        edges, prices, p = s
        min_price = min(min_price, float(np.min(prices)))

        # --- critère d'erreur : somme des différences au carré ---
        sse = _sse_moc(edges, prices, p, sign, n_points=n_points)
        sse_dict[name] = sse
        sse_dict["total"] += sse

        # --- escalier (axe NRV signé : le côté dec est mis en miroir) ---
        if sign > 0:
            x_edges, y_steps = edges, prices
        else:  # miroir : les bords doivent rester croissants
            x_edges, y_steps = (-edges)[::-1], prices[::-1]
        ax1.stairs(
            y_steps, x_edges, baseline=None, color=color, alpha=0.35, linewidth=1.2,
            label=f"Escalier {label}"
        )

        # --- courbe lissée par sigmoïdes ---
        v = np.linspace(p.x[0], p.x[-1], n_points)
        ax1.plot(
            sign * v, p(v), color=color, linewidth=2,
            label=f"MOC sigmoïdes {label} (SSE={sse:.2e})"
        )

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
    if np.isfinite(min_price):
        ax1.set_ylim(bottom=min_price)
    ax1.set_title(
        f"Merit order lissée (Sigmoïdes, k={steepness}) — {pd.Timestamp(key)} | "
        f"SSE total = {sse_dict['total']:.2e}"
    )
    ax2.set_ylabel("Sensibilité dP/dNRV (€/MWh par MW)")
    ax2.set_xlabel("NRV sans batterie (MW)")
    ax2.set_title("Sensibilité (dérivée analytique de la MOC lissée, >= 0)")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200)
    return fig, sse_dict


if __name__ == "__main__":
    path_training = os.path.normpath(
        "C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/Split_Train_Val_Month_Test_End_Smoothed_MOC/Dataset_Train_2025_2026_Smoothed_MOC.csv"
    )
    path_validation = os.path.normpath(
        "C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/Split_Train_Val_Month_Test_End_Smoothed_MOC/Dataset_Val_2025_2026_Smoothed_MOC.csv"
    )
    path_test = os.path.normpath(
        "C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/Split_Train_Val_Month_Test_End_Smoothed_MOC/Dataset_Test_2025_2026_Smoothed_MOC.csv"
    )
    path_merit_order = os.path.normpath("C:/Document_UMONS/Thèse-Code/SI_side_repository/Data/merit_parsed.pkl")
    _, _, _, merit_cache, _, _ = importdata(path_training, path_validation, path_test, path_merit_order)
    fig, sse = plot_smoothed_moc(merit_cache, "2025-03-05 00:00", steepness=6.0)
    print("SSE :", sse)
    plt.show()