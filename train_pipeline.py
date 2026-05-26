import os
import torch.nn as nn
import grid2op
from lightsim2grid import LightSimBackend
from grid2op.Opponent import GeometricOpponent

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList, BaseCallback

from defender_env import DefenderEnv
from attacker_env import AttackerEnv
from callbacks import TensorboardMetricsCallback 

from collections import deque
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

import warnings
warnings.simplefilter("ignore")

device = 'cuda' # cuda or cpu

# --- ГЛОБАЛЬНЫЕ НАСТРОЙКИ И ПУТИ ---
MODELS_DIR = "./models/"
CHKP_DIR = os.path.join(MODELS_DIR, "checkpoints")
LOGS_DIR = "./logs/"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(CHKP_DIR, exist_ok=True)

DEF_MODEL_PATH = os.path.join(MODELS_DIR, "defender_stage1.zip")
DEF_STATS_PATH = os.path.join(MODELS_DIR, "vec_normalize_def.pkl")

ATK_MODEL_PATH = os.path.join(MODELS_DIR, "attacker_stage2.zip")
ATK_STATS_PATH = os.path.join(MODELS_DIR, "vec_normalize_atk.pkl")

# --- КАСТОМНЫЕ КОЛЛБЭКИ ---
class SaveVecNormalizeCallback(BaseCallback):
    def __init__(self, save_freq: int, save_path: str, name_prefix: str, verbose=1):
        super(SaveVecNormalizeCallback, self).__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.name_prefix = name_prefix 

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            path = os.path.join(self.save_path, f"{self.name_prefix}_stats_{self.num_timesteps}.pkl")
            self.training_env.save(path)
            if self.verbose > 0:
                print(f"Статистика {self.name_prefix} сохранена: {path}")
        return True

class SmartEarlyStoppingCallback(BaseCallback):
    """
    Прерывает обучение, если агент стабильно переигрывает оппонента.
    """
    def __init__(self, target_survival_rate: float, role: str, window_size=20, verbose=1):
        super().__init__(verbose)
        self.target_survival_rate = target_survival_rate
        # role может быть 'defender' (цель: максимизировать выживание) 
        # или 'attacker' (цель: минимизировать выживание)
        self.role = role 
        self.survival_history = deque(maxlen=window_size)
        self.check_freq = 10 # Проверяем метрики не каждый шаг, чтобы не грузить CPU

        self.consecutive_perfect_episodes = 0 
        self.perfect_threshold = 3 # Сколько идеальных эпизодов подряд нужно для досрочного сброса

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            for info in self.locals.get("infos", []):
                # Ищем нашу метрику выживаемости из среды Защитника/Атакующего
                if "episode_metrics" in info and 'grid/survival_rate_pct' in info["episode_metrics"]:
                    # Переводим проценты в доли (0.0 - 1.0)
                    survival_rate = info["episode_metrics"]['grid/survival_rate_pct'] / 100.0
                    self.survival_history.append(survival_rate)

                    # --- ЛОГИКА ДОСРОЧНОЙ ПОБЕДЫ ---
                    # Для Защитника: выжил почти на 100%
                    if self.role == 'defender' and survival_rate >= 0.99:
                        self.consecutive_perfect_episodes += 1
                    # Для Атакующего: убил сеть почти моментально (выживаемость меньше 5%)
                    elif self.role == 'attacker' and survival_rate <= 0.05:
                        self.consecutive_perfect_episodes += 1
                    else:
                        # Сбрасываем стрик, если была ошибка
                        self.consecutive_perfect_episodes = 0

            # 1. Проверка "Чистой победы" (Срабатывает мгновенно)
            if self.consecutive_perfect_episodes >= self.perfect_threshold:
                 if self.verbose > 0:
                     print(f"\n[EarlyStop] ДОСРОЧНАЯ ПОБЕДА! {self.role.upper()} выполнил идеальный сценарий {self.perfect_threshold} раза подряд.")
                 return False

            # Начинаем проверки только когда накопится полная история (window_size эпизодов)
            if len(self.survival_history) == self.survival_history.maxlen:
                avg_survival = np.mean(self.survival_history)
                
                if self.role == 'defender' and avg_survival >= self.target_survival_rate:
                    if self.verbose > 0:
                        print(f"\n[EarlyStop] Защитник побеждает! Средняя выживаемость: {avg_survival:.1%} >= Порог {self.target_survival_rate:.1%}")
                    return False
                    
                elif self.role == 'attacker' and avg_survival <= self.target_survival_rate:
                    if self.verbose > 0:
                        print(f"\n[EarlyStop] Атакующий пробил сеть! Средняя выживаемость: {avg_survival:.1%} <= Порог {self.target_survival_rate:.1%}")
                    return False 
                    
        return True

# --- ФАБРИКИ СРЕД ---
def make_defender_env(use_attacker=False):
    def _init():
        g2op_env = grid2op.make(
            "l2rpn_case14_sandbox", 
            backend=LightSimBackend(),
            test=True,
        )
        
        # Строгая проверка: и флаг включен, и файлы существуют
        if use_attacker and os.path.exists(ATK_MODEL_PATH) and os.path.exists(ATK_STATS_PATH):
            env = DefenderEnv(
                g2op_env, 
                attacker_model_path=ATK_MODEL_PATH, 
                attacker_vec_norm_path=ATK_STATS_PATH,
                device='cpu' # Безопасно для multiprocessing
            )
        else:
            env = DefenderEnv(
                g2op_env, 
                attacker_model_path=None, 
                attacker_vec_norm_path=None,
                device='cpu'
            )
            
        env = ActionMasker(env, lambda e: e.action_masks())
        return Monitor(env)
    
    return _init # Возвращаем функцию без аргументов для SubprocVecEnv

def make_attacker_env():
    g2op_env = grid2op.make(
        "l2rpn_case14_sandbox", 
        backend=LightSimBackend(),
        test=True,)
    env = AttackerEnv(
        g2op_env, 
        defender_model_path=DEF_MODEL_PATH, 
        defender_vec_norm_path=DEF_STATS_PATH,
        device='cpu'
    )
    env = ActionMasker(env, lambda e: e.action_masks())
    return Monitor(env)

# --- БЛОКИ ОБУЧЕНИЯ ---
def train_stage1_defender(total_timesteps, num_cpu=4, save_interval=50000, target_survival_rate=None, gen=None,
    lr=5e-5, ent_coef=0.007, use_attacker=False):
    print("\n" + "="*40)
    print(f"СТАРТ СТАДИИ 1: Обучение Защитника на {num_cpu} ядрах")
    print("="*40)

    # Определяем пути для этого поколения 
    current_model_dir = os.path.join(MODELS_DIR, f"gen_{gen}") if gen else MODELS_DIR
    current_log_dir = os.path.join(LOGS_DIR, f"gen_{gen}_def") if gen else os.path.join(LOGS_DIR, "stage1_defender")
    os.makedirs(current_model_dir, exist_ok=True)
    
    env = SubprocVecEnv([make_defender_env(use_attacker=use_attacker) for _ in range(num_cpu)])
    
    custom_policy_kwargs = dict(
        activation_fn=nn.ReLU,          
        net_arch=dict(pi=[256, 256], vf=[256, 256])               
    )

    # Словарь для переопределения параметров при загрузке
    custom_objects = {
        "learning_rate": lr,
        "ent_coef": ent_coef,
        "clip_range": 0.1 
    }

    if os.path.exists(DEF_MODEL_PATH):
        print(f"Загрузка существующей модели Защитника с новыми параметрами (LR={lr}, Ent={ent_coef})...")
        env = VecNormalize.load(DEF_STATS_PATH, env)
        env.training = True
        model = MaskablePPO.load(DEF_MODEL_PATH, env=env, device=device, tensorboard_log=current_log_dir, custom_objects=custom_objects)
    else:
        print(f"Создание новой модели Защитника (LR={lr}, Ent={ent_coef})...")
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)
        model = MaskablePPO(
            "MlpPolicy", 
            env, 
            verbose=1, 
            tensorboard_log=current_log_dir,
            learning_rate=lr,        
            n_steps=2048,                   
            batch_size=1024,                  
            gamma=0.99,                     
            ent_coef=ent_coef,
            policy_kwargs=custom_policy_kwargs,
            device=device,
        )

    callbacks_to_use = [
        CheckpointCallback(save_freq=max(1, save_interval // num_cpu), 
                           save_path=CHKP_DIR, name_prefix='def_cp'),
        SaveVecNormalizeCallback(save_freq=max(1, save_interval // num_cpu), 
                                 save_path=CHKP_DIR, name_prefix='def'),
        TensorboardMetricsCallback()
    ]

    if target_survival_rate is not None:
        early_stop = SmartEarlyStoppingCallback(
            target_survival_rate=target_survival_rate, 
            role='defender', 
            window_size=25 
        )
        callbacks_to_use.append(early_stop)

    callbacks = CallbackList(callbacks_to_use)

    model.learn(total_timesteps=total_timesteps, callback=callbacks, reset_num_timesteps=False)
    
    model.save(DEF_MODEL_PATH)
    env.save(DEF_STATS_PATH)

    if gen is not None:
        model.save(os.path.join(current_model_dir, "defender.zip"))
        env.save(os.path.join(current_model_dir, "vec_normalize_def.pkl"))
    
    env.close()

def train_stage2_attacker(total_timesteps, num_cpu=4, save_interval=10000, target_survival_rate=None, gen=None):
    print("\n" + "="*40)
    print(f"СТАРТ СТАДИИ 2: Обучение Атакующего на {num_cpu} ядрах")
    print("="*40)
    
    if not os.path.exists(DEF_MODEL_PATH):
        raise FileNotFoundError("Для Стадии 2 нужна обученная модель Защитника!")

    # Организация путей для текущего поколения
    current_model_dir = os.path.join(MODELS_DIR, f"gen_{gen}") if gen else MODELS_DIR
    current_log_dir = os.path.join(LOGS_DIR, f"gen_{gen}_atk") if gen else os.path.join(LOGS_DIR, "stage2_attacker")
    os.makedirs(current_model_dir, exist_ok=True)

    env = SubprocVecEnv([make_attacker_env for _ in range(num_cpu)])
    
    custom_policy_kwargs = dict(
        activation_fn=nn.ReLU,          
        net_arch=dict(pi=[256, 256], vf=[256, 256])               
    )

    if os.path.exists(ATK_MODEL_PATH):
        print("Загрузка существующей модели Атакующего...")
        env = VecNormalize.load(ATK_STATS_PATH, env)
        env.training = True
        model = MaskablePPO.load(ATK_MODEL_PATH, env=env, device=device, tensorboard_log=current_log_dir)
    else:
        print("Создание новой модели Атакующего...")
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)
        model = MaskablePPO(
            "MlpPolicy", 
            env, 
            verbose=1, 
            seed=42,
            tensorboard_log=current_log_dir,
            learning_rate=5e-5,             
            n_steps=2048,                   
            batch_size=1024,                  
            gamma=0.99,                     
            ent_coef=0.007,                  
            clip_range=0.1,
            policy_kwargs=custom_policy_kwargs,
            device=device,
        )

    callbacks_to_use = [
        CheckpointCallback(
            save_freq=max(1, save_interval // num_cpu), 
            save_path=CHKP_DIR, 
            name_prefix='atk_cp'
        ),
        SaveVecNormalizeCallback(
            save_freq=max(1, save_interval // num_cpu), 
            save_path=CHKP_DIR, 
            name_prefix='atk'
        ),
        TensorboardMetricsCallback()
    ]

    # 2. Добавляем коллбэк ранней остановки
    if target_survival_rate is not None:
        early_stop = SmartEarlyStoppingCallback(
            target_survival_rate=target_survival_rate, 
            role='attacker', 
            window_size=25 
        )
        callbacks_to_use.append(early_stop)

    # 3. Финальная сборка
    callbacks = CallbackList(callbacks_to_use)

    model.learn(total_timesteps=total_timesteps, callback=callbacks, reset_num_timesteps=False)

    model.save(ATK_MODEL_PATH)
    env.save(ATK_STATS_PATH)    

    if gen is not None:
        model.save(os.path.join(current_model_dir, "attacker.zip"))
        env.save(os.path.join(current_model_dir, "vec_normalize_atk.pkl"))

    env.close()

# --- ГЛАВНЫЙ БЛОК УПРАВЛЕНИЯ ---
if __name__ == "__main__":
    # --- ФИКС ДЛЯ WINDOWS: Предварительная загрузка датасета ---
    import grid2op
    from lightsim2grid import LightSimBackend
    
    print("Проверка и подготовка датасета (однопоточно)...")
    # Создаем временную среду, чтобы grid2op скачал и распаковал всё сам
    #grid2op.make("l2rpn_case14_sandbox", backend=LightSimBackend(), test=False)
    grid2op.make("l2rpn_case14_sandbox", backend=LightSimBackend(), test=True)
    print("Датасет готов. Запуск основных процессов...")

    NUM_CORES = 2
    
    RUN_WARMUP_DEF = False  # Разогрев Защитника
    RUN_WARMUP_ATK = False  # Разогрев Атакующего
    RUN_SELF_PLAY = True   # Основная гонка
    
    # --- ЭТАПЫ РАЗОГРЕВА (Шоковая терапия) ---
    if RUN_WARMUP_DEF:
        print("\n>>> РАЗОГРЕВ ЗАЩИТНИКА <<<")
        train_stage1_defender(total_timesteps=200000, num_cpu=NUM_CORES, 
                              lr=5e-5, ent_coef=0.001, use_attacker=False)
        
    if RUN_WARMUP_ATK:
        print("\n>>> РАЗОГРЕВ АТАКУЮЩЕГО <<<")
        train_stage2_attacker(total_timesteps=40960, num_cpu=NUM_CORES)

    if RUN_SELF_PLAY:
        print("\n" + "="*50)
        print("СТАРТ СТАДИИ 3: SMART SELF-PLAY")
        print("="*50)
        
        GENERATIONS = 30
        MAX_STEPS_PER_GEN = 500000
        
        for gen in range(7, GENERATIONS + 1):
            print(f"\n{'='*15} ПОКОЛЕНИЕ {gen} {'='*15}")
            
            print(f"[{gen}] Фаза А: Тренировка Защитника...")
            train_stage1_defender(
                total_timesteps=MAX_STEPS_PER_GEN, 
                num_cpu=NUM_CORES,
                target_survival_rate=0.50, 
                gen=gen,
                lr=5e-5, ent_coef=0.005,
                use_attacker=True
            )
            
            print(f"[{gen}] Фаза Б: Тренировка Атакующего...")
            train_stage2_attacker(
                total_timesteps=MAX_STEPS_PER_GEN, 
                num_cpu=NUM_CORES,
                target_survival_rate=0.25,
                gen=gen
            )