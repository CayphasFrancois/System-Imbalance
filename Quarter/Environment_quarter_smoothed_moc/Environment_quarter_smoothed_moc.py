import os
os.environ["PANDAPOWER_NUMBA"] = "False"
import numpy as np
import pandas as pd  # type: ignore
from scipy.interpolate import PchipInterpolator
from sklearn.preprocessing import StandardScaler
import pickle


class _BaseQuarterEnvironment:
    """
    Environnement au pas de 1/4h (fichier d'entrée à la minute, une action par quart d'heure,
    maintenue constante sur les 15 minutes). Même calcul de prix que l'environnement à la minute,
    évalué à la 15e minute :

      - Prix Elia : MIP (NRV > 0) ou MDP (NRV <= 0), lus à la dernière minute du quart d'heure.
      - Sensibilité dP/dNRV >= 0 de la merit order lissée (PCHIP), au NRV moyen SANS batterie.
      - Prix = prix Elia + sensibilité * (NRV moyen avec batterie - NRV moyen sans batterie).
      - Si la batterie fait changer le signe du NRV moyen : MIP (NRV > 0) ou MDP (NRV < 0) directement.
      - Alpha ensuite, comme avant : si |SI moyen avec batterie| > 150,
        prix + alpha si SI < 0, prix - alpha si SI > 0.
      - Le reward utilise ce prix.
    """

    def __init__(self, df_system, mean, std, df_merit, max_power: float, discount_rate: float,
                 nb_quarters_per_episode: int, EP: float, eta: float, bat_replacement_cost, penalty):
        self.df_system = df_system.reset_index(drop=True)
        ds = self.df_system
        self._si_arr  = ds['system imbalance'].to_numpy(dtype=np.float64)
        self._nrv_arr = ds['nrv_new'].to_numpy(dtype=np.float64)
        self._mip_arr = ds["MIP"].to_numpy(dtype=np.float64)
        self._mdp_arr = ds["MDP"].to_numpy(dtype=np.float64)
        self._cal_arr = ds[['min_sin', 'min_cos', 'h_sin', 'h_cos', 'day_sin', 'day_cos']].to_numpy(dtype=np.float64)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std  = np.asarray(std,  dtype=np.float64)

        self._merit_cache = df_merit          # dict déjà converti : {clé_qh: (inc, dec)}
        self._inc_keys = np.array(sorted(k for k, (i, d) in df_merit.items() if i is not None), dtype=np.int64)
        self._dec_keys = np.array(sorted(k for k, (i, d) in df_merit.items() if d is not None), dtype=np.int64)
        self._merit_key = None
        self._d_inc = self._d_dec = None      # dérivées PCHIP du quart d'heure courant
        self._last_valid_inc = self._last_valid_dec = None
        self.merit_hits, self.merit_miss, self.merit_empty = 0, 0, 0

        self._nb_quarters_per_episode = int(nb_quarters_per_episode)
        self._max_power = float(max_power)
        self._discount = float(discount_rate)
        self._EP_ratio = float(EP)
        self._eta = float(eta)
        self._R = float(bat_replacement_cost)
        self._penalty = float(penalty)

        self._episode = 0
        self._episode_ended = False

        dt = pd.to_datetime(self.df_system['datetime'])
        self._weekday_arr = dt.dt.weekday.to_numpy()
        steps = self._nb_quarters_per_episode * 15      # nombre de lignes (minutes) par jour
        self._qh_key_arr = dt.dt.floor('15min').to_numpy()
        self._qh_key_int = self._qh_key_arr.astype('datetime64[ns]').astype('int64')

        # débuts de journées à 00:00, jours complets et contigus uniquement
        midnights = np.flatnonzero(((dt.dt.hour == 0) & (dt.dt.minute == 0)).to_numpy())
        self._day_starts = np.array([
            s for s in midnights
            if s + steps <= len(dt)
            and dt.iloc[s + steps - 1] - dt.iloc[s] == pd.Timedelta(minutes=steps - 1)
        ])
        if len(self._day_starts) == 0:
            raise ValueError("Aucun jour complet commençant à 00:00 dans ce dataset")
        self.n_days = len(self._day_starts)
        self._steps_per_day = steps

        ym = (dt.dt.year * 100 + dt.dt.month).to_numpy()
        self._episodes = self._group_days(self._day_starts, ym)
        self.n_episodes = len(self._episodes)
        print(self.n_episodes, "épisodes,", self.n_days, "jours complets trouvés dans le dataset (format 1/4h)")

        self._ep_days = self._episodes[0]
        self._day_ptr = 0
        self._current_idx = int(self._ep_days[0])
        self._day_end = self._current_idx + self._steps_per_day

        self.qh_prices = []
        self._init_history_buffers()
        self._observation = self._get_current_observation(soc=0.5)

    # ---------- À surcharger : découpage des jours en épisodes ----------
    def _group_days(self, day_starts, ym):
        raise NotImplementedError

    @property
    def day_ptr(self):
        return self._day_ptr

    # ---------- Historique ----------
    def _init_history_buffers(self):
        # Tampons pour les 4 derniers quarts d'heure
        self.buf_q_si = [0.0] * 4        # SI moyen avec batterie
        self.buf_q_price = [0.0] * 4
        self.buf_q_nrv = [0.0] * 4       # NRV moyen avec batterie
        self.q_si_mean_previous = 0.0

        key0 = int(self._qh_key_int[self._current_idx])
        k_inc = self._nearest_valid_key(self._inc_keys, key0)
        k_dec = self._nearest_valid_key(self._dec_keys, key0)
        self._last_valid_inc = self._merit_cache[k_inc][0] if k_inc is not None else None
        self._last_valid_dec = self._merit_cache[k_dec][1] if k_dec is not None else None
        self._merit_key = None
        self._d_inc = self._d_dec = None

    def _nearest_valid_key(self, keys, key):
        """Dernier quart d'heure <= key, sinon (rien avant) le premier après."""
        if len(keys) == 0:
            return None
        j = int(np.searchsorted(keys, key, side="right")) - 1
        return int(keys[max(j, 0)])

    def reset(self):
        self._episode += 1
        self._episode_ended = False

        self._ep_days = self._episodes[(self._episode - 1) % self.n_episodes]
        self._day_ptr = 0
        self._current_idx = int(self._ep_days[0])
        self._day_end = self._current_idx + self._steps_per_day

        self._init_history_buffers()
        self._observation = self._get_current_observation(soc=0.5)
        return self._observation

    def _get_current_observation(self, soc: float):
        i = min(self._current_idx, len(self._si_arr) - 1)

        sel = [0, 2, 3]                             # si, nrv, prix (même ordre que mean/std de importdata)
        h4 = np.array([self.buf_q_si, self.buf_q_nrv, self.buf_q_price], dtype=np.float64)
        h4 = (h4 - self.mean[sel, None]) / self.std[sel, None]

        cal = self._cal_arr[i]                      # valeurs calendaires au début du quart d'heure
        weekday = self._weekday_arr[i]

        return np.concatenate(([soc], cal, h4.ravel(), [weekday])).astype(np.float64)

    # ---------- Merit order ----------
    @staticmethod
    def _unpack(d):
        # d = {volume_cumulé: (prix, ordre)}, trié par volume croissant, ordre 1 = aFRR, 2 = mFRR
        if not d or not isinstance(d, dict):
            return None
        vols   = np.fromiter((float(k)  for k in d),          dtype=float)
        prices = np.fromiter((v[0]      for v in d.values()), dtype=float)
        flags  = np.fromiter((int(v[1]) for v in d.values()), dtype=int)
        return vols, prices, flags

    @staticmethod
    def _build_dmoc(u):
        """Merit order en escalier -> courbe continue PCHIP (volume cumulé -> prix), on renvoie sa dérivée.
        La marche i (V_{i-1}, V_i] est représentée par son centre ; aFRR et mFRR sont traités ensemble."""
        if u is None:
            return None
        vols, prices, _ = u
        if len(vols) < 2:
            return None
        lo = np.concatenate(([0.0], vols[:-1]))
        x = 0.5 * (lo + vols)
        keep = np.concatenate(([True], np.diff(x) > 0))   # PCHIP exige x strictement croissant
        x, y = x[keep], prices[keep]
        if len(x) < 2:
            return None
        return PchipInterpolator(x, y).derivative()

    def _get_merit(self, idx):
        key = int(self._qh_key_int[idx])
        if key != self._merit_key:
            self._merit_key = key
            hit = self._merit_cache.get(key)
            if hit is None:
                self.merit_miss += 1
                inc, dec = None, None
            else:
                self.merit_hits += 1
                inc, dec = hit

            # repli sur le dernier dictionnaire valide
            if inc is not None:
                self._last_valid_inc = inc
            else:
                inc = self._last_valid_inc
                self.merit_empty += 1
            if dec is not None:
                self._last_valid_dec = dec
            else:
                dec = self._last_valid_dec

            # courbes lissées : construites une seule fois par quart d'heure
            self._d_inc = self._build_dmoc(inc)
            self._d_dec = self._build_dmoc(dec)

    # ---------- Sensibilité et prix ----------
    def _sensitivity(self, nrv):
        """dP/dNRV >= 0 de la MOC lissée au NRV donné (sans batterie).
        NRV > 0 : courbe inc ; NRV < 0 : courbe dec (le prix décroît avec le volume, donc on inverse le signe).
        Au-delà de la dernière offre, ou sans merit order exploitable : 0."""
        if nrv > 0:
            d, sign = self._d_inc, 1.0
        elif nrv < 0:
            d, sign = self._d_dec, -1.0
        else:
            return 0.0
        if d is None:
            return 0.0
        v = abs(nrv)
        if v > d.x[-1]:
            return 0.0
        return max(0.0, sign * float(d(max(v, d.x[0]))))

    def _calculate_alpha(self, q_si_mean_now, q_si_mean_previous, price):
        a = 0
        b = 200
        c = 450
        d = 65

        x = (abs(q_si_mean_now) + abs(q_si_mean_previous)) / 2

        if price >= 400:
            cp = 0
        elif 400 > price >= 200:
            cp = (400 - price) / 200
        elif 200 > price >= 0:
            cp = 1
        elif 0 > price >= -200:
            cp = (200 + price) / 200
        else:
            cp = 0

        return (a + b / (1 + np.exp((c - x) / d))) * cp

    def _calculate_quarter_price(self, idx_last, nrv_base, nrv_tot, q_si_mean, q_si_mean_previous):
        """Prix du quart d'heure. nrv_base / nrv_tot : NRV moyens sans / avec batterie ;
        q_si_mean : SI moyen avec batterie ; idx_last : dernière minute du quart d'heure (prix Elia)."""
        delta = nrv_tot - nrv_base
        mip, mdp = self._mip_arr[idx_last], self._mdp_arr[idx_last]

        if (nrv_tot > 0) != (nrv_base > 0):                   # la batterie a fait changer le signe du NRV
            price = float(mip if nrv_tot > 0 else mdp)
        else:
            ref = mip if nrv_base > 0 else mdp
            price = float(ref + self._sensitivity(nrv_base) * delta)

        # alpha, appliqué comme avant
        if abs(q_si_mean) > 150:
            alpha = self._calculate_alpha(q_si_mean, q_si_mean_previous, price)
            price = price + alpha if q_si_mean < 0 else price - alpha
        return price

    # ---------- Step ----------
    def step(self, action):
        if self._episode_ended:
            return self.reset(), 0.0, 0.0, True

        idx = self._current_idx
        action_scalar = float(action.item() if hasattr(action, 'item') else action)
        current_soc = self._observation[0]

        # Pas de temps 1/4h = 0.25 heure
        dt_hours = 0.25
        new_soc = current_soc + (action_scalar * dt_hours * (1 / self._EP_ratio))
        eps = 1e-6
        penalized = 0.0 if -eps <= new_soc <= 1 + eps else self._penalty
        new_soc = np.clip(new_soc, 0.0, 1.0)

        fraction_of_max_power = (new_soc - current_soc) * (self._EP_ratio / dt_hours)

        # Coût de dégradation sur le quart d'heure
        cost = 0.0
        if fraction_of_max_power < 0:
            cost = self._R * 5.24e-4 * (abs(fraction_of_max_power) / (4*self._EP_ratio)) ** 2.03

        battery_charge_MW = fraction_of_max_power * self._max_power
        if battery_charge_MW > 0:
            network_charge_MW = battery_charge_MW / np.sqrt(self._eta)
        else:
            network_charge_MW = battery_charge_MW * np.sqrt(self._eta)

        # Moyennes sur les 15 minutes du quart d'heure : la charge est constante sur le bloc
        block = slice(idx, idx + 15)
        si_base_mean = float(np.mean(self._si_arr[block]))
        nrv_base_mean = float(np.mean(self._nrv_arr[block]))
        q_si_mean = si_base_mean - network_charge_MW          # SI moyen avec batterie
        q_nrv_mean = nrv_base_mean + network_charge_MW        # NRV moyen avec batterie

        energy_qh_mwh = network_charge_MW * dt_hours

        self._get_merit(idx)
        idx_last = min(idx + 14, len(self._si_arr) - 1)
        final_qh_price = self._calculate_quarter_price(
            idx_last, nrv_base_mean, q_nrv_mean, q_si_mean, self.q_si_mean_previous)
        self.qh_prices.append(final_qh_price)

        profit_qh = -energy_qh_mwh * final_qh_price
        reward = profit_qh - cost - penalized

        # Mise à jour des tampons d'historique (4 derniers quarts d'heure)
        self.buf_q_si.pop(0); self.buf_q_si.append(q_si_mean)
        self.buf_q_price.pop(0); self.buf_q_price.append(final_qh_price)
        self.buf_q_nrv.pop(0); self.buf_q_nrv.append(q_nrv_mean)
        self.q_si_mean_previous = q_si_mean

        # Avancement de 15 lignes dans le fichier minute pour atteindre le prochain 1/4h
        self._current_idx += 15
        done = False

        if self._current_idx >= self._day_end:              # fin de la journée courante
            self._day_ptr += 1
            if self._day_ptr < len(self._ep_days):          # saut vers le prochain jour de l'épisode, sans reset
                self._current_idx = int(self._ep_days[self._day_ptr])
                self._day_end = self._current_idx + self._steps_per_day
            else:                                           # fin de l'épisode
                done = True

        if done:
            self._episode_ended = True
            self._current_idx = min(self._current_idx, len(self._si_arr) - 1)

        self._observation = self._get_current_observation(soc=new_soc)
        return self._observation, reward, fraction_of_max_power, done


class Environment(_BaseQuarterEnvironment):
    """1 épisode = 1 jour (cycle sur les jours complets)."""
    def _group_days(self, day_starts, ym):
        return [np.array([s], dtype=np.int64) for s in day_starts]


class Environment_train_val_multidays_ep(_BaseQuarterEnvironment):
    """1 épisode = 1 mois (jours complets enchaînés sans reset)."""
    def _group_days(self, day_starts, ym):
        episodes = {}
        for s in day_starts:
            episodes.setdefault(int(ym[s]), []).append(int(s))
        return [np.array(v, dtype=np.int64) for _, v in sorted(episodes.items())]


class Environment_test_1ep(_BaseQuarterEnvironment):
    """1 seul épisode contenant tous les jours complets du dataset."""
    def _group_days(self, day_starts, ym):
        return [np.asarray(day_starts, dtype=np.int64)]


def importdata(path_training, path_validation, path_test, path_merit):
    df_train = pd.read_csv(path_training, sep=";") if path_training.endswith('.csv') else pd.read_excel(path_training)
    df_val = pd.read_csv(path_validation, sep=";") if path_validation.endswith('.csv') else pd.read_excel(path_validation)
    df_test = pd.read_csv(path_test, sep=";") if path_test.endswith('.csv') else pd.read_excel(path_test)

    with open(path_merit, "rb") as f:
        raw = pickle.load(f)
    merit_cache = {k: (Environment._unpack(i), Environment._unpack(d)) for k, (i, d) in raw.items()}
    del raw

    # Colonnes à scaler (même ordre que l'environnement à la minute : SI, SI intégré, NRV, prix)
    cols_to_scale = ["system imbalance", "system imbalance intégré", "nrv_new", "imbalance price"]

    scaler = StandardScaler()
    scaler.fit(df_train[cols_to_scale])

    mean = scaler.mean_  # type:ignore
    std = scaler.scale_  # type:ignore

    print("--- Données chargées avec succès ---")
    return df_train, df_val, df_test, merit_cache, mean, std


def collect_data(environment, agent, steps, initial):
    total_reward = 0
    unfeas_action = []
    x = int(np.floor(steps/20)*20)
    state = environment.reset()

    if initial == 0:
        for _ in range(int(x / 20)):
            arbitrary_actions = np.random.uniform(-1, 1, 20)
            for i in range(20):
                sample = np.array([arbitrary_actions[i]], dtype=np.float32)
                next_state, reward, _, done = environment.step(sample)
                agent.remember(state, sample, reward, next_state, done)
                total_reward += reward
                state = next_state
                if done:
                    state = environment.reset()

        for _ in range(steps - x):
            action = agent.choose_action(state)
            next_state, reward, _, done = environment.step(action)
            agent.remember(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state
            if done:
                state = environment.reset()

    else:
        for _ in range(steps):
            action = agent.choose_action(state)
            next_state, reward, _, done = environment.step(action)
            agent.remember(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state
            if done:
                state = environment.reset()

    return total_reward, unfeas_action