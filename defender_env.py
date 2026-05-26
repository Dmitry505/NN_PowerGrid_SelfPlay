from base_env import BaseAdversarialEnv
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import gymnasium as gym
import numpy as np
from grid2op.gym_compat import DiscreteActSpace

class DefenderEnv(BaseAdversarialEnv):
    def __init__(self, g2op_env, attacker_model_path=None, attacker_vec_norm_path=None, attack_delay=3, device='cpu'):
        super().__init__(g2op_env, attack_delay)
        
        # 1. Специфичные для Защитника пространства
        self.gym_action_space = DiscreteActSpace(self.env.action_space, attr_to_keep=["set_bus", "set_line_status"])
        self.action_space = gym.spaces.Discrete(self.gym_action_space.n)
        self.actions_list = [self.gym_action_space.from_gym(i) for i in range(self.action_space.n)]
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.base_obs_size + 40,), dtype=np.float32)

        # 2. Инициализация "Замороженного" Атакующего (если переданы пути)
        self.attacker_model = None
        self.attacker_vec_norm = None
        
        if attacker_model_path and attacker_vec_norm_path:
            self.attacker_model = MaskablePPO.load(attacker_model_path, device=device)
            
            # Dummy среда для загрузки нормализатора Атакующего (размерность 535)
            def make_dummy_atk():
                dummy = gym.Env()
                dummy.observation_space = gym.spaces.Box(low=-1, high=1, shape=(self.base_obs_size + 42,))
                dummy.action_space = gym.spaces.Discrete(self.n_lines + 1)
                return dummy
            
            dummy_vec_env = DummyVecEnv([make_dummy_atk])
            self.attacker_vec_norm = VecNormalize.load(attacker_vec_norm_path, dummy_vec_env)
            self.attacker_vec_norm.training = False

        # Эмуляция экономики Атакующего для формирования его наблюдений
        self.atk_budget = 300
        self.atk_cooldown = 0
        self.atk_cost = 100
        self.atk_regen = 2

    def _get_obs(self, g2op_obs):
        """Формирует вектор 533 параметра с алертами"""
        obs_vect_ex = np.concatenate([g2op_obs.to_vect(), np.zeros(40, dtype=np.float32)])
        for act_step, line_id in self.attack_queue:
            # Индексы 493-512: флаги атаки (0 или 1)
            # Индексы 513-532: таймеры до падения линии
            alert_flag_idx = self.base_obs_size + line_id
            timer_idx = self.base_obs_size + 20 + line_id
            
            obs_vect_ex[alert_flag_idx] = 1.0
            obs_vect_ex[timer_idx] = float(act_step - self.env.nb_time_step)

        return obs_vect_ex

    def action_masks(self):
        return self._get_defender_masks()

    def step(self, action_idx):
        defender_g2op_act = self.actions_list[action_idx]

        # 1. Точная проверка легальности ТОЛЬКО для выбранного действия
        is_legal = True
        if action_idx != 0:
            # Затем точная симуляция правил для одного действия
            try:
                is_legal, _ = self.env._game_rules(defender_g2op_act, self.env)
            except Exception:
                is_legal = False

        # Флаг для отслеживания штрафа за нелегальность
        illegal_penalty = 0.0
        do_nothing_reward = 0.0
        action_penalty = 0.0

        # 2. Караем за нелегальное действие
        if not is_legal:
            illegal_penalty = -4.0
            # ЗАМЕНЯЕМ нелегальное действие на "ничего не делать" (индекс 0)
            defender_g2op_act = self.actions_list[0]
            self.ep_illegal_actions += 1
            self.ep_illegal_penalty += illegal_penalty

        attacker_g2op_act = self.env.action_space()

        # Логика замороженного Атакующего
        if self.attacker_model is not None:
            # Формируем вектор Атакующего (535 параметров)
            g2op_obs = self.env.get_obs()
            atk_raw_obs = np.zeros(self.base_obs_size + 42, dtype=np.float32)
            atk_raw_obs[:self.base_obs_size] = g2op_obs.to_vect()
            
            for act_step, line_id in self.attack_queue:
                atk_raw_obs[self.base_obs_size + line_id] = 1.0
                atk_raw_obs[self.base_obs_size + 20 + line_id] = float(act_step - self.env.nb_time_step)
            
            atk_raw_obs[-2] = float(self.atk_budget)
            atk_raw_obs[-1] = float(self.atk_cooldown)

            # Нормализация и предсказание
            atk_norm_obs = self.attacker_vec_norm.normalize_obs(np.array([atk_raw_obs]))[0]
            
            # Вычисляем маску для Атакующего
            atk_mask = np.ones(self.n_lines + 1, dtype=bool)
            if self.atk_budget < self.atk_cost or self.atk_cooldown > 0:
                atk_mask[1:] = False
            else:
                for i in range(self.n_lines):
                    if not g2op_obs.line_status[i] or any(l_id == i for _, l_id in self.attack_queue):
                        atk_mask[i+1] = False

            atk_action_idx, _ = self.attacker_model.predict(atk_norm_obs, action_masks=atk_mask, deterministic=True)
            
            # Применение действия Атакующего
            if atk_action_idx > 0:
                line_to_attack = atk_action_idx - 1
                self.attack_queue.append((self.env.nb_time_step + self.delay, line_to_attack))
                self.atk_budget -= self.atk_cost
                self.atk_cooldown = 10
                self.ep_attacks_launched += 1

        # Обновление теневой экономики Атакующего
        self.atk_budget = min(300, self.atk_budget + self.atk_regen)
        if self.atk_cooldown > 0:
            self.atk_cooldown -= 1

        # Вызов общего движка
        obs, raw_reward, done, info = self._simulate_grid_step(defender_g2op_act, attacker_g2op_act)

        opp_act = info.get('opponent_action')
        if opp_act is not None and opp_act.as_dict():
            self.ep_builtin_attacks += 1

        penalty = self._calculate_base_penalty(obs, done)
        if action_idx != 0: 
            penalty -= 2
            self.ep_actions_taken += 1

        
        total_reward = raw_reward + penalty + illegal_penalty

        clean_info = {}
        
        if done:
            ep_steps = max(1, self.env.nb_time_step)
            max_steps = self.env.max_episode_duration()
            
            clean_info['episode_metrics'] = {
                # --- Базовые метрики выживания ---
                'grid/survival_steps': float(ep_steps),
                'grid/survival_rate_pct': float((ep_steps / max_steps) * 100),
                
                # --- Состояние электросети ---
                'grid/final_max_rho': float(np.max(obs.rho)),
                'grid/avg_max_rho': float(np.mean(self.ep_max_rho_history)) if self.ep_max_rho_history else 1.0,
                'grid/min_active_lines': int(np.min(self.ep_active_lines_history)) if self.ep_active_lines_history else 0,
                
                # --- Активность Защитника ---
                'defender/actions_taken': int(self.ep_actions_taken), 
                'defender/action_rate_pct': float((self.ep_actions_taken / ep_steps) * 100),
                'defender/do_nothing_rate_pct': float(((ep_steps - self.ep_actions_taken) / ep_steps) * 100),
                'defender/illegal_act_rate_pct': float((self.ep_illegal_actions / ep_steps) * 100),
                'defender/illegal_actions_total': int(self.ep_illegal_actions),
                
                # --- Активность встроенного Атакующего ---
                'attacker_shadow/attacks_launched': int(self.ep_attacks_launched),
                'attacker_shadow/lines_disconnected': int(self.ep_lines_disconnected),
                'attacker_shadow/budget_remaining': float(self.atk_budget),
                
                # --- Активность встроенного Атакующего (GeometricOpponent) ---
                'attacker_builtin/attacks_launched': int(self.ep_builtin_attacks),

                # --- Детализация наград ---
                'reward_details/total_score': float(total_reward),
                'reward_details/illegal_penalty_sum': float(self.ep_illegal_penalty),
                'reward_details/survival_bonus_sum': float(ep_steps * 3.0),
                'reward_details/action_penalty_sum': float(self.ep_actions_taken * -1.0),
                'reward_details/do_nothing_bonus_sum': float((ep_steps - self.ep_actions_taken) * 2.0),
                'reward_details/stability_penalty': float(self.ep_reward_breakdown.get('stability_penalty', 0.0)),
                'reward_details/action_penalty': float(self.ep_reward_breakdown.get('action_penalty', 0.0)),
            }

        return self._get_obs(obs), total_reward, done, False, clean_info


    def reset(self, seed=None, options=None):
        self.ep_actions_taken = 0
        raw_obs, _ = super().reset(seed=seed, options=options)
        return self._get_obs(raw_obs), {}