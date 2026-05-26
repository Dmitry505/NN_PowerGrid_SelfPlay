from sb3_contrib import MaskablePPO

from base_env import BaseAdversarialEnv

import gymnasium as gym
import numpy as np
from collections import deque
from grid2op.gym_compat import DiscreteActSpace
from grid2op.Converter import IdToAct
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


class AttackerEnv(BaseAdversarialEnv):
    def __init__(self, g2op_env, defender_model_path, defender_vec_norm_path, attack_delay=3, 
                 init_budget=300, attack_cost=100, regen_rate=2, cooldown_steps=10, device='cpu'):
        super().__init__(g2op_env, attack_delay)
        
        self.defender_model = MaskablePPO.load(defender_model_path, device=device)
        
        def make_dummy():
            dummy = gym.Env()
            dummy.observation_space = gym.spaces.Box(low=-1, high=1, shape=(533,))
            dummy.action_space = gym.spaces.Discrete(self.def_action_space.n)
            return dummy

        dummy_vec_env = DummyVecEnv([make_dummy])
        
        self.defender_vec_norm = VecNormalize.load(defender_vec_norm_path, dummy_vec_env)
        self.defender_vec_norm.training = False  # Важно: только использование, без обновления статистики
        
        # Экономика оппонента
        self.budget_max = init_budget
        self.attack_cost = attack_cost
        self.regen_rate = regen_rate
        self.cooldown_period = cooldown_steps
        
        # 1. Пространства Атакующего
        self.action_space = gym.spaces.Discrete(self.n_lines + 1)
        # 493 (база) + 40 (алерты) + 2 (бюджет, кулдаун) = 535
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.base_obs_size + 42,), dtype=np.float32
        )
        
        # Список легальных действий защитника для конвертации предсказаний
        self.def_action_space = DiscreteActSpace(self.env.action_space, attr_to_keep=["set_bus", "set_line_status"])
        self.def_actions_list = [self.def_action_space.from_gym(i) for i in range(self.def_action_space.n)]

    def _get_obs(self, g2op_obs):
        """Формирует вектор 535 параметров для Атакующего"""
        obs_vect_ex = np.zeros(self.observation_space.shape[0], dtype=np.float32)
        obs_vect_ex[:self.base_obs_size] = g2op_obs.to_vect()
        
        # Индексы 493-532: флаги алертов и таймеры
        for act_step, line_id in self.attack_queue:
            alert_flag_idx = self.base_obs_size + line_id
            timer_idx = self.base_obs_size + 20 + line_id
            obs_vect_ex[alert_flag_idx] = 1.0
            obs_vect_ex[timer_idx] = float(act_step - self.env.nb_time_step)
            
        # Индексы 533-534: экономика (сырые значения, нормализует VecNormalize при обучении)
        obs_vect_ex[self.base_obs_size + 40] = float(self.current_budget)
        obs_vect_ex[self.base_obs_size + 41] = float(self.current_cooldown)

        return obs_vect_ex

    def action_masks(self):
        """Маска Атакующего"""
        mask = np.ones(self.action_space.n, dtype=bool)
        
        if self.current_budget < self.attack_cost or self.current_cooldown > 0:
            mask[1:] = False
            return mask
            
        g2op_obs = self.env.get_obs()
        for i in range(self.n_lines):
            # Линия уже упала или уже в очереди
            if not g2op_obs.line_status[i] or any(line_id == i for _, line_id in self.attack_queue):
                mask[i+1] = False
        return mask

    def step(self, action_idx):
        attacker_g2op_act = self.env.action_space()
        
        # 1. Заказ атаки от нейросети Атакующего
        if action_idx > 0:
            line_to_attack = action_idx - 1
            self.attack_queue.append((self.env.nb_time_step + self.delay, line_to_attack))
            self.ep_attacks_launched += 1
            self.current_budget -= self.attack_cost
            self.current_cooldown = self.cooldown_period

        # 2. Ход Замороженного Защитника
        obs_before = self.env.get_obs()
        
        # 2.1 Формируем вектор Защитника (533 параметра)
        def_raw_obs = np.zeros(self.base_obs_size + 40, dtype=np.float32)
        def_raw_obs[:self.base_obs_size] = obs_before.to_vect()
        for act_step, line_id in self.attack_queue:
            def_raw_obs[self.base_obs_size + line_id] = 1.0
            def_raw_obs[self.base_obs_size + 20 + line_id] = float(act_step - self.env.nb_time_step)
        
        # 2.2 Нормализуем наблюдения Защитника
        if self.defender_vec_norm is not None:
            def_norm_obs = self.defender_vec_norm.normalize_obs(np.array([def_raw_obs]))[0]
        else:
            def_norm_obs = def_raw_obs

        # 2.3 Получаем маску Защитника 
        def_masks = self._get_defender_masks() 
        def_action_idx, _ = self.defender_model.predict(def_norm_obs, action_masks=def_masks, deterministic=True)
        defender_g2op_act = self.def_actions_list[def_action_idx]

        # 3. Вызов общего движка (он сам применит таймеры и выполнит env.step)
        obs, raw_reward, done, info = self._simulate_grid_step(defender_g2op_act, attacker_g2op_act)

        # 4. Обновление экономики
        self.current_budget = min(self.budget_max, self.current_budget + self.regen_rate)
        if self.current_cooldown > 0:
            self.current_cooldown -= 1

        # 5. Расчет награды Атакующего
        base_def_penalty = self._calculate_base_penalty(obs, done)
        total_def_reward = raw_reward + base_def_penalty
        attacker_reward = self._calculate_attacker_reward(obs, done, action_idx, total_def_reward)

        # 6. ФОРМИРОВАНИЕ ЧИСТОГО INFO 
        clean_info = {}
        
        if done:
            ep_steps = max(1, self.env.nb_time_step)
            max_steps = self.env.max_episode_duration() # [cite: 25]
            
            clean_info['episode_metrics'] = {
                # --- Экономика и ресурсы ---
                'attacker/remaining_budget': float(self.current_budget),
                'attacker/budget_exhaustion_rate': float((self.ep_attacks_launched * self.attack_cost) / (self.budget_max + (ep_steps * self.regen_rate))),
                'attacker/cooldown_occupancy_pct': float((self.ep_attacks_launched * self.cooldown_period / ep_steps) * 100),
                
                # --- Эффективность атак ---
                'attacker/attacks_launched_total': int(self.ep_attacks_launched),
                'attacker/lines_disconnected_total': int(self.ep_lines_disconnected),
                'attacker/attack_success_rate': float((self.ep_lines_disconnected / max(1, self.ep_attacks_launched)) * 100),
                
                # --- Состояние сети (влияние атакующего) ---
                'grid/final_max_rho': float(np.max(obs.rho)),
                'grid/avg_max_rho': float(np.mean(self.ep_max_rho_history)) if self.ep_max_rho_history else 1.0,
                'grid/min_active_lines': int(np.min(self.ep_active_lines_history)) if self.ep_active_lines_history else 0,
                'grid/survival_steps': int(self.env.nb_time_step),
                'grid/survival_rate_pct': float((ep_steps / max_steps) * 100), 
                
                # --- Детализация наград ---
                'reward_details/zero_sum_base': float(-raw_reward),
                'reward_details/blackout_bonus_count': int(1 if (done and self.env.nb_time_step < max_steps) else 0),
                'reward_details/avg_step_reward': float(attacker_reward / ep_steps)
            }
        
        return self._get_obs(obs), float(attacker_reward), done, False, clean_info

    def reset(self, seed=None, options=None):
        self.current_budget = self.budget_max
        self.current_cooldown = 0
        raw_obs, _ = super().reset(seed=seed, options=options)
        return self._get_obs(raw_obs), {}

    def _calculate_attacker_reward(self, obs, done, action_idx, defender_reward):
        """Продвинутая награда Атакующего с использованием корректного метода длины эпизода"""
        reward = -defender_reward # Базовый Zero-Sum
        
        max_steps = self.env.max_episode_duration() #
        
        if done and self.env.nb_time_step < max_steps:
            reward += 30.0 # Сеть легла досрочно (блэкаут) - Атакующий победил

        max_rho = np.max(obs.rho)
        if max_rho > 0.85:
            # Награждаем за создание критической нагрузки
            reward += (max_rho - 0.85) * 10.0 
            
        if action_idx > 0:
            reward -= 0.5 # Плата за действие (чтобы не спамил алерты)
            
        return reward