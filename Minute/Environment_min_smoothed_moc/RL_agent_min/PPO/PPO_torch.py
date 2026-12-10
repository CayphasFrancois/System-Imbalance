import torch as T
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os as os
os.environ["PANDAPOWER_NUMBA"] = "False"
import random


def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    T.manual_seed(seed)
    T.cuda.manual_seed(seed)
    T.cuda.manual_seed_all(seed)

    T.backends.cudnn.deterministic = True
    T.backends.cudnn.benchmark = False


def _state_dim(input_dims):
    """Taille de l'entrée des réseaux (état continu + embedding), ex. (92,) -> 92."""
    return int(sum(input_dims)) if isinstance(input_dims, (list, tuple)) else int(input_dims)


class ReplayBuffer(object):
    """Mémoire on-policy : contient les n_steps dernières transitions, vidée après chaque mise à jour."""
    def __init__(self, max_size, input_shape, n_actions):
        self.mem_size = max_size
        self.mem_cntr = 0
        self.state_memory = np.zeros((self.mem_size, *input_shape), dtype=np.float32)
        self.new_state_memory = np.zeros((self.mem_size, *input_shape), dtype=np.float32)
        self.action_memory = np.zeros((self.mem_size, n_actions), dtype=np.float32)
        self.log_prob_memory = np.zeros(self.mem_size, dtype=np.float32)
        self.reward_memory = np.zeros(self.mem_size, dtype=np.float32)
        self.terminal_memory = np.zeros(self.mem_size, dtype=np.uint8)

    def store_transition(self, state, action, log_prob, reward, state_, done):
        index = self.mem_cntr
        self.state_memory[index] = state
        self.action_memory[index] = action
        self.log_prob_memory[index] = log_prob
        self.reward_memory[index] = reward
        self.new_state_memory[index] = state_
        self.terminal_memory[index] = 1 - done
        self.mem_cntr += 1

    def get_buffer(self):
        n = self.mem_cntr
        return (self.state_memory[:n], self.action_memory[:n], self.log_prob_memory[:n],
                self.reward_memory[:n], self.new_state_memory[:n], self.terminal_memory[:n])

    def clear(self):
        self.mem_cntr = 0


class CriticNetwork(nn.Module):  # objectif du critic : estimer V
    def __init__(self, beta, input_dims, fc1_dims, fc2_dims, n_actions, name,
                 embed_dim=3, chkpt_dir='C:/Document_UMONS/Thèse-Code'):
        super(CriticNetwork, self).__init__()
        self.input_dims = input_dims
        self.fc1_dims = fc1_dims
        self.fc2_dims = fc2_dims
        self.n_actions = n_actions
        self.embed_dim = embed_dim
        self.checkpoint_file = os.path.join(chkpt_dir, name + '_PPO')

        # Embedding propre à ce réseau (7 jours de la semaine)
        self.embed = nn.Embedding(7, embed_dim)

        # input_dims contient déjà (état continu + embedding) ; V(s) ne dépend pas de l'action
        in_dim = _state_dim(input_dims)

        self.fc1 = nn.Linear(in_dim, self.fc1_dims)
        f1 = 1 / np.sqrt(self.fc1.weight.data.size()[0])
        T.nn.init.uniform_(self.fc1.weight.data, -f1, f1)
        T.nn.init.uniform_(self.fc1.bias.data, -f1, f1)
        self.bn1 = nn.LayerNorm(self.fc1_dims)

        self.fc2 = nn.Linear(self.fc1_dims, self.fc2_dims)
        f2 = 1 / np.sqrt(self.fc2.weight.data.size()[0])
        T.nn.init.uniform_(self.fc2.weight.data, -f2, f2)
        T.nn.init.uniform_(self.fc2.bias.data, -f2, f2)
        self.bn2 = nn.LayerNorm(self.fc2_dims)

        f3 = 0.003
        self.v = nn.Linear(self.fc2_dims, 1)
        T.nn.init.uniform_(self.v.weight.data, -f3, f3)
        T.nn.init.uniform_(self.v.bias.data, -f3, f3)

        # L'optimiseur est créé après l'embedding : il est donc bien appris
        self.optimizer = optim.Adam(self.parameters(), lr=beta)
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')

        self.to(self.device)

    def _process_state(self, state):
        weekday_idx = state[:, -1].long()
        continuous_state = state[:, :-1]
        embedded_weekday = self.embed(weekday_idx)
        return T.cat([continuous_state, embedded_weekday], dim=1)

    def forward(self, state):
        # Estimation V
        v = self.fc1(self._process_state(state))
        v = self.bn1(v)
        v = F.relu(v)
        v = self.fc2(v)
        v = self.bn2(v)
        v = F.relu(v)

        return self.v(v)

    def save_checkpoint(self):
        print('... saving checkpoint ...')
        T.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        print('... loading checkpoint ...')
        self.load_state_dict(T.load(self.checkpoint_file))


class ActorNetwork(nn.Module):
    def __init__(self, alpha, input_dims, fc1_dims, fc2_dims, n_actions, name,
                 embed_dim=3, chkpt_dir='C:/Document_UMONS/Thèse-Code', init_std=0.5):
        super(ActorNetwork, self).__init__()
        self.input_dims = input_dims
        self.n_actions = n_actions
        self.fc1_dims = fc1_dims
        self.fc2_dims = fc2_dims
        self.embed_dim = embed_dim
        self.checkpoint_file = os.path.join(chkpt_dir, name + '_PPO')

        # Embedding propre à ce réseau (7 jours de la semaine)
        self.embed = nn.Embedding(7, embed_dim)

        # input_dims contient déjà (état continu + embedding)
        in_dim = _state_dim(input_dims)

        self.fc1 = nn.Linear(in_dim, self.fc1_dims)
        f1 = 1 / np.sqrt(self.fc1.weight.data.size()[0])
        T.nn.init.uniform_(self.fc1.weight.data, -f1, f1)
        T.nn.init.uniform_(self.fc1.bias.data, -f1, f1)
        self.bn1 = nn.LayerNorm(self.fc1_dims)

        self.fc2 = nn.Linear(self.fc1_dims, self.fc2_dims)
        f2 = 1 / np.sqrt(self.fc2.weight.data.size()[0])
        T.nn.init.uniform_(self.fc2.weight.data, -f2, f2)
        T.nn.init.uniform_(self.fc2.bias.data, -f2, f2)
        self.bn2 = nn.LayerNorm(self.fc2_dims)

        f3 = 0.003
        self.mu = nn.Linear(self.fc2_dims, self.n_actions)
        T.nn.init.uniform_(self.mu.weight.data, -f3, f3)
        T.nn.init.uniform_(self.mu.bias.data, -f3, f3)

        # Politique stochastique : écart-type appris (avant l'optimiseur)
        self.log_std = nn.Parameter(T.full((n_actions,), float(np.log(max(init_std, 1e-3)))))

        self.optimizer = optim.Adam(self.parameters(), lr=alpha)
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def _mu_brut(self, state):
        weekday = self.embed(state[:, -1].long())
        x = T.cat([state[:, :-1], weekday], dim=1)
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        return self.mu(x)

    def forward(self, state):
        return T.tanh(self._mu_brut(state))      # utilisé par evaluate_agent

    def distribution(self, state):
        mu = self._mu_brut(state)                # pas de tanh ici
        return T.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def save_checkpoint(self):
        print('... saving checkpoint ...')
        T.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        print('... loading checkpoint ...')
        self.load_state_dict(T.load(self.checkpoint_file))


class Agent(object):
    def __init__(self, alpha, beta, input_dims, env, gamma=0.99, n_actions=2,
                 max_size=1000000, layer1_size=400, layer2_size=300, batch_size=64,
                 exploration_noise=0.1,
                 learn_step_cntr=0, seed=42, filename='_',
                 embed_dim=3,min_lr=1e-7,lr_factor=0.5,lr_patience=5,lr_threshold=1e-4,
                 n_steps=2048, n_epochs=10, gae_lambda=0.95, policy_clip=0.2,
                  max_grad_norm=0.5, init_std=0.5):

        self.gamma = gamma
        self.n_steps = n_steps
        self.n_epochs = n_epochs
        self.gae_lambda = gae_lambda
        self.policy_clip = policy_clip
        self.max_grad_norm = max_grad_norm
        # Le buffer stocke l'état brut (avec l'indice du weekday, 1 valeur) :
        # taille brute = input_dims - embed_dim + 1
        raw_state_dim = _state_dim(input_dims) - embed_dim + 1
        self.memory = ReplayBuffer(n_steps, (raw_state_dim,), n_actions)
        self._last = None  # (action avant clamp, log_prob) du dernier choose_action
        self.batch_size = batch_size
        self.learn_step_cntr = learn_step_cntr
        self.exploration_noise = exploration_noise
        self.seed = seed
        self.filename = filename
        self.embed_dim = embed_dim

        self.min_lr = min_lr
        self.lr_factor = lr_factor
        self.lr_patience =  lr_patience 
        self.lr_threshold = lr_threshold

        set_seed(seed)
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')

        # Chaque réseau possède son propre embedding
        self.actor = ActorNetwork(alpha, input_dims, layer1_size, layer2_size,
                                  n_actions=n_actions, name='Actor',
                                  embed_dim=embed_dim, chkpt_dir=filename,
                                  init_std=init_std)

        self.critic = CriticNetwork(beta, input_dims, layer1_size, layer2_size,
                                    n_actions=n_actions, name='Critic',
                                    embed_dim=embed_dim, chkpt_dir=filename)

        self.actor_scheduler = T.optim.lr_scheduler.ReduceLROnPlateau(
            self.actor.optimizer,
            mode='max',        # 'max' si tu passes un score/reward à maximiser, 'min' pour une loss
            factor=self.lr_factor,
            patience=self.lr_patience,
            min_lr=self.min_lr,
            threshold=self.lr_threshold,
            threshold_mode='abs')
        
        self.critic_scheduler = T.optim.lr_scheduler.ReduceLROnPlateau(
            self.critic.optimizer,
            mode='max',        
            factor=self.lr_factor,
            patience=self.lr_patience,
            min_lr=self.min_lr,
            threshold=self.lr_threshold,
            threshold_mode='abs')

    def choose_action(self, observation):
        self.actor.eval()  # obligatoire pour une évaluation propre
        observation = T.tensor(observation, dtype=T.float).unsqueeze(0).to(self.actor.device)
        with T.no_grad():
            dist = self.actor.distribution(observation)
            # exploration_noise = 0 -> action déterministe (évaluation), comme en TD3
            raw_action = dist.mean if self.exploration_noise == 0 else dist.sample()
            log_prob = dist.log_prob(raw_action).sum(dim=1)
            mu_prime = T.tanh(raw_action)

        self._last = (raw_action.cpu().numpy()[0], log_prob.item())
        self.actor.train()
        return mu_prime.cpu().numpy()

    def remember(self, state, action, reward, new_state, done):
        # PPO a besoin de l'action avant clamp et de sa log-probabilité
        if self._last is None:
            raise RuntimeError("remember() doit suivre un appel à choose_action().")
        if self.memory.mem_cntr == self.memory.mem_size:
            raise RuntimeError("Mémoire pleine : appelez learn() après chaque remember().")
        raw_action, log_prob = self._last
        self.memory.store_transition(state, raw_action, log_prob, reward, new_state, done)
        self._last = None

    def learn(self,Check=False):
        if (self.memory.mem_cntr < self.n_steps) and (Check==False):
            return
        n=self.memory.mem_cntr
        self.critic.train()
        self.actor.train()

        state, action, log_prob, reward, new_state, done = self.memory.get_buffer()
        # Un épisode est aussi coupé si l'état suivant stocké n'est pas new_state (reset)
        continues = np.append(np.all(state[1:] == new_state[:-1], axis=1), False)

        device = self.critic.device
        state = T.tensor(state, dtype=T.float).to(device)
        new_state = T.tensor(new_state, dtype=T.float).to(device)
        action = T.tensor(action, dtype=T.float).to(device)
        old_log_prob = T.tensor(log_prob, dtype=T.float).to(device)

        # Avantages GAE, calculés de la fin vers le début
        with T.no_grad():
            value = self.critic(state).squeeze(1).cpu().numpy()
            value_ = self.critic(new_state).squeeze(1).cpu().numpy()

        advantage = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            delta = reward[t] + self.gamma * value_[t] * done[t] - value[t]  # done contient 1 - done
            gae = delta + self.gamma * self.gae_lambda * done[t] * continues[t] * gae
            advantage[t] = gae

        advantage = T.tensor(advantage, dtype=T.float).to(device)
        target = advantage + T.tensor(value, dtype=T.float).to(device)
        advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)

        for _ in range(self.n_epochs):
            for batch in T.randperm(n, device=device).split(self.batch_size):
                # Critic
                critic_loss = F.mse_loss(self.critic(state[batch]).squeeze(1), target[batch])
                self.critic.optimizer.zero_grad()
                critic_loss.backward()
                T.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic.optimizer.step()

                # Actor : objectif clippé
                dist = self.actor.distribution(state[batch])
                new_log_prob = dist.log_prob(action[batch]).sum(dim=1)
                ratio = T.exp(new_log_prob - old_log_prob[batch])
                clipped = T.clamp(ratio, 1 - self.policy_clip, 1 + self.policy_clip)
                actor_loss = -T.min(ratio * advantage[batch], clipped * advantage[batch]).mean()
                self.actor.optimizer.zero_grad()
                actor_loss.backward()
                T.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor.optimizer.step()

                self.learn_step_cntr += 1

        self.memory.clear()

    def save_models(self):
        self.actor.save_checkpoint()
        self.critic.save_checkpoint()

    def load_models(self):
        self.actor.load_checkpoint()
        self.critic.load_checkpoint()
        self.memory.clear()

    def step_schedulers(self, actor_metric, critic_metric=None):
        self.actor_scheduler.step(actor_metric)
        if critic_metric is not None:
            self.critic_scheduler.step(critic_metric)