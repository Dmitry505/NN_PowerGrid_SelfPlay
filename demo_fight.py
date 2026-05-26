import os
import sys
import grid2op
import imageio
from lightsim2grid import LightSimBackend

from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from defender_env import DefenderEnv

def run_battle(def_gen: int, atk_gen: int):
    print(f"\nЗапуск дуэли: Защитник (Gen {def_gen}) VS Атакующий (Gen {atk_gen})")

    # --- 1. ПУТИ К МОДЕЛЯМ ---
    MODELS_DIR = "./models"
    def_model_path = os.path.join(MODELS_DIR, f"gen_{def_gen}", "defender.zip")
    def_stats_path = os.path.join(MODELS_DIR, f"gen_{def_gen}", "vec_normalize_def.pkl")
    
    atk_model_path = os.path.join(MODELS_DIR, f"gen_{atk_gen}", "attacker.zip")
    atk_stats_path = os.path.join(MODELS_DIR, f"gen_{atk_gen}", "vec_normalize_atk.pkl")

    # --- 2. ИНИЦИАЛИЗАЦИЯ ОКРУЖЕНИЯ ---
    def make_eval_env():
        g2op_env = grid2op.make(
            "l2rpn_case14_sandbox", 
            backend=LightSimBackend(),
            test=True
        )
        # Включаем встроенный рендерер Grid2Op
        g2op_env.attach_renderer()
        
        env = DefenderEnv(
            g2op_env, 
            attacker_model_path=atk_model_path, 
            attacker_vec_norm_path=atk_stats_path,
            device='cpu'
        )
        return env

    eval_env = DummyVecEnv([make_eval_env])
    eval_env = VecNormalize.load(def_stats_path, eval_env)
    eval_env.training = False
    eval_env.norm_reward = False 

    # --- 3. ЗАГРУЗКА ЗАЩИТНИКА ---
    defender_model = MaskablePPO.load(def_model_path, env=eval_env, device='cpu')

    # --- 4. СИМУЛЯЦИЯ И СБОР КАДРОВ ---
    frames = []
    obs = eval_env.reset()
    done = False
    step_count = 0
    
    # Достаем прямую ссылку на оригинальный grid2op, чтобы дергать его родной render
    raw_g2op_env = eval_env.envs[0].env

    print("Симуляция запущена...")
    while not done:
        # Родной рендер grid2op возвращает RGB-матрицу (numpy array)
        rgb_frame = raw_g2op_env.render(mode="rgb_array")
        if rgb_frame is not None:
            frames.append(rgb_frame)

        # Шаг агента
        mask = eval_env.envs[0].action_masks()
        action, _ = defender_model.predict(obs, action_masks=mask, deterministic=True)
        obs, reward, done_vec, info_vec = eval_env.step(action)
        
        done = done_vec[0]
        step_count += 1
        print(step_count)

    # Захватываем финальный кадр (после блэкаута или завершения сценария)
    final_frame = raw_g2op_env.render(mode="rgb_array")
    if final_frame is not None:
        frames.append(final_frame)

    print(f"Симуляция завершена за {step_count} шагов.")

    # --- 5. ВЫВОД МЕТРИК ---
    final_info = info_vec[0]
    if 'episode_metrics' in final_info:
        print("\n" + "="*20 + " МЕТРИКИ ИГРЫ " + "="*20)
        for metric_name, value in final_info['episode_metrics'].items():
            print(f"  {metric_name}: {value}")
        print("="*54)

    # --- 6. СОХРАНЕНИЕ GIF ---
    gif_filename = f"battle_def_gen{def_gen}_vs_atk_gen{atk_gen}.gif"
    print(f"Сохраняем GIF: {gif_filename} (кадров: {len(frames)})...")
    
    # fps=5 означает 5 кадров в секунду (200мс на кадр)
    imageio.mimsave(gif_filename, frames, fps=5)
    print("Готово!")
    
    eval_env.close()

if __name__ == "__main__":
    if len(sys.argv) == 3:
        def_gen = int(sys.argv[1])
        atk_gen = int(sys.argv[2])
    else:
        def_gen = 10
        atk_gen = 10
        
    run_battle(def_gen, atk_gen)