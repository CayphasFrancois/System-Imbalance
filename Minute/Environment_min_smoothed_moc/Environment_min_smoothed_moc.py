import os
os.environ["PANDAPOWER_NUMBA"] = "False"
import numpy as np
import pandas as pd  # type: ignore
from scipy.interpolate import PchipInterpolator
from sklearn.preprocessing import StandardScaler
import pickle


class _BaseEnvironment:
    """
    Logique commune aux trois environnements (seul le découpage des épisodes change).

    Prix du quart d'heure (nouvelle méthode) :
      - Elia fournit deux prix à la minute : MIP (NRV > 0) et MDP (NRV <= 0).
      - On construit, par quart d'heure, une merit order lissée (PCHIP) de chaque côté
        (inc pour NRV > 0, dec pour NRV < 0) et on en tire la sensibilité dP/dNRV >= 0
        au NRV SANS batterie.
      - Prix = prix Elia + sensibilité * (variation de NRV déjà causée par la batterie).
      - Si la batterie fait changer le signe du NRV sur le quart d'heure : on prend directement
        le prix Elia du nouveau signe (NRV > 0 -> MIP, NRV < 0 -> MDP), sans sensibilité.
      - Puis alpha est appliqué comme avant : si |SI moyen so far (batterie incluse)| > 150,
        prix + alpha si SI < 0 (pénurie), prix - alpha si SI > 0 (surplus).
      - Le reward utilise le prix calculé à la dernière minute du quart d'heure.
    Les prix Elia MIP et MDP sont lus à la minute courante (colonnes `mip` et `mdp` de df_system).
    """

    def __init__(self, df_system, mean, std, df_merit, max_power: float, discount_rate: float,
                 nb_quarters_per_episode: int, EP: float, eta: float, bat_replacement_cost, penalty):
        
        self.df_system = df_system.reset_index(drop=True)
        ds = self.df_system
        self._si_arr   = ds['system imbalance'].to_numpy(dtype=np.float64)
        # self._ace_arr  = ds['ace'].to_numpy(dtype=np.float64)
        # self._igcc_arr = ds['igcc'].to_numpy(dtype=np.float64)
        self._nrv_arr  = ds['nrv_new'].to_numpy(dtype=np.float64)
        self._mip_arr  = ds["MIP"].to_numpy(dtype=np.float64)
        self._mdp_arr  = ds["MDP"].to_numpy(dtype=np.float64)
        self._cal_arr  = ds[['min_sin', 'min_cos', 'h_sin', 'h_cos', 'day_sin', 'day_cos']].to_numpy(dtype=np.float64)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std  = np.asarray(std,  dtype=np.float64)

        self._merit_cache = df_merit          # dict déjà converti : {clé_qh: (inc, dec)}
        self._inc_keys = np.array(sorted(k for k, (i, d) in df_merit.items() if i is not None), dtype=np.int64)
        self._dec_keys = np.array(sorted(k for k, (i, d) in df_merit.items() if d is not None), dtype=np.int64)
        self._merit_key = None
        self._merit_inc = self._merit_dec = None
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
        steps = self._nb_quarters_per_episode * 15
        self._min_in_qh_arr = (dt.dt.minute.to_numpy() % 15)
        self._qh_key_arr = dt.dt.floor('15min').to_numpy()
        self._qh_key_int = self._qh_key_arr.astype('datetime64[ns]').astype('int64')

        midnights = np.flatnonzero(((dt.dt.hour == 0) & (dt.dt.minute == 0)).to_numpy())
        # on ne garde que les jours complets et contigus (pas de trou, pas de changement d'heure)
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
        print(self.n_episodes, "épisodes,", self.n_days, "jours complets trouvés dans le dataset")

        self._ep_days = self._episodes[0]
        self._day_ptr = 0
        self._current_idx = int(self._ep_days[0])
        self._start_idx = self._current_idx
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
        self.buf_q_si = [0.0] * 4
        self.buf_q_price = [0.0] * 4
        self.buf_q_nrv = [0.0] * 4

        # Accumulateurs pour le quart d'heure en cours
        self._qh_energy_mwh = 0.0
        self._qh_cost_sum = 0.0
        self._qh_penalty = 0.0
        self._qh_si_list = []           # SI avec batterie (pour l'état)
        self._qh_si_intégré_list = []   # SI avec batterie (pour l'état)
        self._qh_nrv_base_list = []     # NRV sans batterie (pour la sensibilité)
        self._qh_nrv_list = []          # NRV avec batterie (pour l'état)
        self._qh_nrv_intégré_list = []  # NRV avec batterie (pour l'état)
        self._qh_minutes_price = []     # 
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
        self._start_idx = self._current_idx
        self._day_end = self._current_idx + self._steps_per_day

        self._init_history_buffers()
        self._observation = self._get_current_observation(soc=0.5)
        return self._observation

    def _get_current_observation(self, soc: float):
        i = min(self._current_idx, len(self._si_arr) - 1)
        m = len(self._qh_nrv_list)

        h = np.zeros((5, 14))                       # lignes : si_inst,si_integ, nrv inst, nrv integ, prix
        if m > 0:
            idx = i - 1 - np.arange(m)              # minute la plus récente d'abord
            h[0, :m] = self._si_arr[idx]
            h[1, :m] = self._qh_si_intégré_list[::-1]
            h[2, :m] = self._qh_nrv_list[::-1]      # avec effet batterie
            h[3, :m] = self._qh_nrv_intégré_list[::-1]
            h[4, :m] = self._qh_minutes_price[::-1]     

        sel1 = [0,1,2,2,3]
        h = (h - self.mean[sel1,None]) / self.std[sel1, None]

        sel2 = [0,2,3]                             # si, nrv, prix
        h4 = np.array([self.buf_q_si, self.buf_q_nrv, self.buf_q_price], dtype=np.float64)
        h4 = (h4 - self.mean[sel2, None]) / self.std[sel2, None]

        weekday = self._weekday_arr[i]

        return np.concatenate(([soc], self._cal_arr[i], h.ravel(), h4.ravel(), [weekday])).astype(np.float64)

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

            self._merit_inc, self._merit_dec = inc, dec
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

    def _calculate_quarter_price(self, idx, q_si_mean, q_si_mean_previous):
        """Prix « so far » du quart d'heure, sur les minutes écoulées (à la 15e minute = prix final)."""
        nrv_base = float(np.mean(self._qh_nrv_base_list))     # NRV moyen sans batterie
        nrv_tot = float(np.mean(self._qh_nrv_list))           # NRV moyen avec batterie
        delta = nrv_tot - nrv_base                            # ce que la batterie a déjà appliqué au réseau
        mip, mdp = self._mip_arr[idx], self._mdp_arr[idx]     # prix Elia de la minute courante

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

        # Pas de temps 1min = 1/60 heure
        dt_hours = 1 / 60
        new_soc = current_soc + (action_scalar * dt_hours * (1 / self._EP_ratio))
        eps = 1e-6
        penalized = 0.0 if -eps <= new_soc <= 1 + eps else self._penalty
        self._qh_penalty += penalized
        new_soc = np.clip(new_soc, 0.0, 1.0)

        fraction_of_max_power = (new_soc - current_soc) * (self._EP_ratio / (1 / 60))

        cost = 0.0
        if fraction_of_max_power < 0:
            cost = (1 / 15) * self._R * 5.24e-4 * (abs(fraction_of_max_power) / (4*self._EP_ratio)) ** 2.03

        battery_charge_MW = fraction_of_max_power * self._max_power
        if battery_charge_MW > 0:
            network_charge_MW = battery_charge_MW / np.sqrt(self._eta)
        else:
            network_charge_MW = battery_charge_MW * np.sqrt(self._eta)

        base_si = self._si_arr[idx]
        base_nrv = self._nrv_arr[idx]
        nrv_new_val = base_nrv + network_charge_MW
        energy_min_mwh = network_charge_MW * dt_hours

        self._get_merit(idx)

        self._qh_energy_mwh += energy_min_mwh
        self._qh_cost_sum += cost
        self._qh_si_list.append(base_si - network_charge_MW)
        self._qh_si_intégré_list.append(np.mean(self._qh_si_list))
        self._qh_nrv_base_list.append(base_nrv)
        self._qh_nrv_list.append(nrv_new_val)
        self._qh_nrv_intégré_list.append(np.mean(self._qh_nrv_list))

        current_minute_price = self._calculate_quarter_price(
            idx, float(np.mean(self._qh_si_list)), self.q_si_mean_previous)
        self._qh_minutes_price.append(current_minute_price)

        is_end_of_qh = (self._min_in_qh_arr[idx] == 14)
        reward = 0

        if is_end_of_qh:
            q_si_mean = np.mean(self._qh_si_list)
            q_nrv_mean = np.mean(self._qh_nrv_list)
            final_qh_price = current_minute_price

            self.qh_prices.append(final_qh_price)

            profit_qh = -self._qh_energy_mwh * final_qh_price
            reward = profit_qh - self._qh_cost_sum - self._qh_penalty

            self.buf_q_si.pop(0); self.buf_q_si.append(q_si_mean)  # type:ignore
            self.buf_q_price.pop(0); self.buf_q_price.append(final_qh_price)
            self.buf_q_nrv.pop(0); self.buf_q_nrv.append(q_nrv_mean)  # type:ignore
            self.q_si_mean_previous = float(np.mean(self._qh_si_list))

            # Réinitialisation des accumulateurs du quart d'heure
            self._qh_energy_mwh = 0.0
            self._qh_cost_sum = 0.0
            self._qh_penalty = 0.0
            self._qh_si_list = []
            self._qh_si_intégré_list = []
            self._qh_nrv_base_list = []
            self._qh_nrv_list = []
            self._qh_nrv_intégré_list = []
            self._qh_minutes_price = []

        self._current_idx += 1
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


class Environment(_BaseEnvironment):
    """1 épisode = 1 jour (cycle sur les jours complets)."""
    def _group_days(self, day_starts, ym):
        return [np.array([s], dtype=np.int64) for s in day_starts]


class Environment_train_val_multidays_ep(_BaseEnvironment):
    """1 épisode = 1 mois (jours complets enchaînés sans reset)."""
    def _group_days(self, day_starts, ym):
        episodes = {}
        for s in day_starts:
            episodes.setdefault(int(ym[s]), []).append(int(s))
        return [np.array(v, dtype=np.int64) for _, v in sorted(episodes.items())]


class Environment_test_1ep(_BaseEnvironment):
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

    # Colonnes à scaler
    cols_to_scale = ["system imbalance","system imbalance intégré" ,"nrv_new", "imbalance price"]

    scaler = StandardScaler()
    scaler.fit(df_train[cols_to_scale])

    # Gestion des moyennes et écarts-types personnalisés
    mean = scaler.mean_  # type:ignore
    std = scaler.scale_ # type:ignore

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