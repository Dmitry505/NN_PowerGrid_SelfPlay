import gymnasium as gym
import numpy as np
from collections import deque

from grid2op.gym_compat import DiscreteActSpace

class BaseAdversarialEnv(gym.Env):
    def __init__(self, g2op_env, attack_delay=3):
        super().__init__()
        self.env = g2op_env
        self.delay = attack_delay
        self.attack_queue = deque()
        self.n_lines = self.env.n_line
        
        # Пространства действий и наблюдений ОБЯЗАНЫ быть заданы в наследниках
        self.action_space = None 
        self.observation_space = None

        self.base_obs_size = 493

        self.def_action_space = DiscreteActSpace(self.env.action_space, attr_to_keep=["set_bus", "set_line_status"])
        self.def_actions_list = [self.def_action_space.from_gym(i) for i in range(self.def_action_space.n)]

    def _get_defender_masks(self):
        """Общая логика легальности ходов Защитника"""
        mask = np.ones(self.def_action_space.n, dtype=bool)
        for i, act in enumerate(self.def_actions_list):
            is_ambiguous, _ = act.is_ambiguous()
            if is_ambiguous:
                mask[i] = False
                continue
            '''try:
                is_legal, _ = self.env._game_rules(act, self.env)
                if not is_legal:
                    mask[i] = False
            except Exception:
                mask[i] = False'''

        # 2. УМНАЯ МАСКА (Блокируем суету в мирное время)
        obs = self.env.get_obs()
        max_rho = np.max(obs.rho)
        
        # Если перегрузов нет (RHO < 0.85) и нет ожидаемых атак в очереди
        if max_rho < 0.80 and not self.attack_queue:
            mask[:] = False  # Выключаем все действия -
        
        mask[0] = True # do_nothing всегда разрешен
        return mask

    def _reset_episode_metrics(self):
        """Общие метрики для всех агентов"""
        self.ep_steps = 0
        self.ep_max_rho_history = []
        self.ep_active_lines_history = []
        self.ep_lines_disconnected = 0
        self.ep_attacks_launched = 0  
        self.ep_builtin_attacks = 0 
        self.ep_reward_breakdown = {'survival': 0.0, 'stability_penalty': 0.0}
        self.ep_illegal_actions = 0
        self.ep_illegal_penalty = 0

    def _calculate_base_penalty(self, obs, done):
        """Общая часть награды (например, штраф за перегрузку rho > 0.7)"""
        penalty = 0.0
        if done:
            return -10.0 # Базовый штраф за блэкаут
            
        penalty += 3.0 # Базовый бонус за выживание
        max_rho = np.max(obs.rho)
        # Синхронизируем штраф с порогом маски
        if max_rho > 0.85:
            penalty -= (max_rho - 0.85) * 15.0
        return penalty

    def _process_attack_queue(self):
        """Проверяет таймеры и роняет линии, используя легальный метод update()"""
        attack_act = self.env.action_space()
        
        while self.attack_queue and self.env.nb_time_step >= self.attack_queue[0][0]:
            _, line_id = self.attack_queue.popleft()
            
            attack_act.update({"set_line_status": [(line_id, -1)]})
            
            self.ep_lines_disconnected += 1
            
        return attack_act

    def _simulate_grid_step(self, defender_act, attacker_act):
        """
        ЯДРО: Принимает готовые объекты действий Grid2Op от обоих агентов.
        Выполняет шаг среды и обновляет общую статистику.
        """
        # Объединяем действие защитника, действие атакующего и падающие по таймеру линии
        falling_lines_act = self._process_attack_queue()
        combined_action = defender_act + attacker_act + falling_lines_act
        
        try:
            obs, reward, done, info = self.env.step(combined_action)
            self.ep_steps += 1
        except Exception as e:
            # Обработка краха бэкенда
            return self.env.get_obs(), -10.0, True, {"error": str(e)}

        self.ep_max_rho_history.append(np.max(obs.rho))
        self.ep_active_lines_history.append(np.sum(obs.line_status))
        
        return obs, reward, done, info

    def reset(self, seed=None, options=None):
        """Базовый сброс среды. Возвращает СЫРОЙ observation Grid2Op"""
        super().reset(seed=seed)
        self.attack_queue.clear()
        self._reset_episode_metrics()
        obs = self.env.reset()
        return obs, {}