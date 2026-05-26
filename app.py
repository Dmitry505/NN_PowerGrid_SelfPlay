import os
import sys
import io
import streamlit as st
import grid2op
import imageio
import numpy as np
from lightsim2grid import LightSimBackend

from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from defender_env import DefenderEnv

# Настройка страницы Streamlit
st.set_page_config(
    page_title="Grid2Op: Оружейная дуэль ИИ",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Симуляция гонки вооружений в энергосети")
st.markdown("Выберите поколения обученных агентов (Защитника и Атакующего) для проведения дуэли в реальном времени.")
st.markdown("! В процессе обучения, защитник идёт 1м, так что для его победы нужно выбирать его на 1 ген старше чем атакующий, когда он смог адаптироваться к угрозам")

# --- ИНИЦИАЛИЗАЦИЯ SESSION STATE ---
# Это защитит данные от сброса при нажатии на кнопку "Скачать GIF"
if "gif_data" not in st.session_state:
    st.session_state.gif_data = None
if "final_info" not in st.session_state:
    st.session_state.final_info = None
if "current_battle_id" not in st.session_state:
    st.session_state.current_battle_id = ""

# --- 1. СКАНИРОВАНИЕ ДОСТУПНЫХ МОДЕЛЕЙ ---
MODELS_DIR = "./models"

def get_available_generations(models_path):
    if not os.path.exists(models_path):
        return []
    gens = []
    for folder in os.listdir(models_path):
        if folder.startswith("gen_"):
            try:
                gen_num = int(folder.split("_")[1])
                gens.append(gen_num)
            except ValueError:
                pass
    return sorted(gens)

available_gens = get_available_generations(MODELS_DIR)

if not available_gens:
    st.warning(f"Папка `{MODELS_DIR}` не найдена или пуста. Используются дефолтные значения.")
    available_gens = [1, 2, 3, 7, 10, 15, 20, 30]

# --- 2. БОКОВАЯ ПАНЕЛЬ (НАСТРОЙКИ) ---
st.sidebar.header("Настройки дуэли")

def_gen = st.sidebar.selectbox(
    "Поколение ЗАЩИТНИКА (Defender)", 
    options=available_gens, 
    index=min(len(available_gens)-1, 0)
)

atk_gen = st.sidebar.selectbox(
    "Поколение АТАКУЮЩЕГО (Attacker)", 
    options=available_gens, 
    index=min(len(available_gens)-1, 0)
)

fps = st.sidebar.slider("Скорость GIF (Кадров в секунду)", min_value=1, max_value=10, value=4)
step_skip = st.sidebar.selectbox(
    "Пропуск кадров при рендере", 
    options=[1, 2, 3, 5], 
    index=0,
    help="1 — каждый шаг (медленно), 5 — каждый 5-й шаг (быстрее)."
)

start_battle = st.sidebar.button("▶ Запустить симуляцию", type="primary")

selected_battle_id = f"def_{def_gen}_vs_atk_{atk_gen}_fps_{fps}_skip_{step_skip}"

# --- 3. ЛОГИКА СИМУЛЯЦИИ ---
def run_simulation(def_gen, atk_gen, fps_rate, skip_steps):
    def_model_path = os.path.join(MODELS_DIR, f"gen_{def_gen}", "defender.zip")
    def_stats_path = os.path.join(MODELS_DIR, f"gen_{def_gen}", "vec_normalize_def.pkl")
    atk_model_path = os.path.join(MODELS_DIR, f"gen_{atk_gen}", "attacker.zip")
    atk_stats_path = os.path.join(MODELS_DIR, f"gen_{atk_gen}", "vec_normalize_atk.pkl")

    for path in [def_model_path, def_stats_path, atk_model_path, atk_stats_path]:
        if not os.path.exists(path):
            st.error(f"Критический файл не найден: `{path}`")
            return None, None

    def make_eval_env():
        g2op_env = grid2op.make("l2rpn_case14_sandbox", backend=LightSimBackend(), test=True)
        g2op_env.attach_renderer()
        return DefenderEnv(
            g2op_env, 
            attacker_model_path=atk_model_path, 
            attacker_vec_norm_path=atk_stats_path,
            device='cpu'
        )

    eval_env = DummyVecEnv([make_eval_env])
    eval_env = VecNormalize.load(def_stats_path, eval_env)
    eval_env.training = False
    eval_env.norm_reward = False 

    defender_model = MaskablePPO.load(def_model_path, env=eval_env, device='cpu')

    frames = []
    obs = eval_env.reset()
    done = False
    step_count = 0
    raw_g2op_env = eval_env.envs[0].env

    status_text = st.empty()

    step_count = 0
    max_steps = 575  # Дефолтная длительность для case14_sandbox 

    while not done:
        if step_count % skip_steps == 0:
            status_text.text(f"Симулируем и рендерим шаг: {step_count}...")
            rgb_frame = raw_g2op_env.render(mode="rgb_array")
            if rgb_frame is not None:
                frames.append(rgb_frame)

        mask = eval_env.envs[0].action_masks()
        action, _ = defender_model.predict(obs, action_masks=mask, deterministic=True)
        obs, reward, done_vec, info_vec = eval_env.step(action)
        
        done = done_vec[0]
        step_count += 1

    final_frame = raw_g2op_env.render(mode="rgb_array")
    if final_frame is not None:
        frames.append(final_frame)
    
    status_text.text("Сборка цикличного GIF-файла...")
    
    gif_buffer = io.BytesIO()
    imageio.mimsave(gif_buffer, frames, format="gif", fps=fps_rate, loop=0)
    gif_bytes = gif_buffer.getvalue()

    calculated_metrics = {
        "steps_completed": step_count,
        "survival_rate_pct": (step_count / max_steps) * 100,
        "total_score": float(reward[0]) 
    }

    eval_env.close()
    return gif_bytes, info_vec[0], calculated_metrics

# --- 4. ОБРАБОТКА НАЖАТИЯ КНОПКИ И СОХРАНЕНИЕ В СЕССИЮ ---
if start_battle:
    with st.spinner(f"Идет симуляция противостояния: Защитник {def_gen} против Атакующего {atk_gen}..."):
        gif_data, final_info, calc_metrics = run_simulation(def_gen, atk_gen, fps, step_skip)
        
        if gif_data and final_info:
            st.session_state.gif_data = gif_data
            st.session_state.final_info = final_info
            st.session_state.calc_metrics = calc_metrics  
            st.session_state.current_battle_id = selected_battle_id
            st.success("Симуляция успешно завершена!")

if st.session_state.gif_data is not None and st.session_state.current_battle_id == selected_battle_id:
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("🎬 Визуализация работы энергосети")
        st.image(st.session_state.gif_data, use_container_width=True)
        
        st.download_button(
            label="📥 Скачать GIF",
            data=st.session_state.gif_data,
            file_name=f"battle_def_{def_gen}_vs_atk_{atk_gen}.gif",
            mime="image/gif"
        )
        
    with col2:
        st.subheader("📊 Итоговые метрики эпизода")
        
        calc_m = st.session_state.get("calc_metrics", {})
        steps_completed = calc_m.get("steps_completed", 0)
        progress_pct = calc_m.get("survival_rate_pct", 0.0)
        
        survival_status = "ВЫЖИВАНИЕ" if progress_pct >= 100.0 else "БЛЭКАУТ"
        
        st.metric(
            label="Результат раунда", 
            value=survival_status, 
            delta="Успешно" if survival_status == "ВЫЖИВАНИЕ" else "Сеть упала",
            delta_color="normal" if survival_status == "ВЫЖИВАНИЕ" else "inverse"
        )
        
        final_info = st.session_state.get("final_info", {})
        metrics = final_info.get('episode_metrics', {})
        
        if metrics:
            with st.expander("Основные показатели", expanded=True):
                st.write(f"**Пройдено шагов:** {steps_completed}")
                st.write(f"**Прогресс сценария:** {progress_pct:.1f}%")
                st.write(f"**Итоговый счет Защитника:** {metrics.get('reward_details/total_score', 0.0):.2f}")
            
            with st.expander("Статистика Атаки (Теневой агент)"):
                st.write(f"**Запущено атак:** {metrics.get('attacker_shadow/attacks_launched', 0)}")
                st.write(f"**Отключено линий:** {metrics.get('attacker_shadow/lines_disconnected', 0)}")
                st.write(f"**Оставшийся бюджет:** {metrics.get('attacker_shadow/budget_remaining', 0.0):.1f}")
                
            with st.expander("Штрафы и бонусы Защитника"):
                st.write(f"**Сделано ходов (не do_nothing):** {metrics.get('defender/actions_taken', 0)}")
                st.write(f"**Штраф за нелегальные ходы:** {metrics.get('reward_details/illegal_penalty_sum', 0.0):.2f}")
                st.write(f"**Штрафы за переключения:** {metrics.get('reward_details/action_penalty_sum', 0.0):.2f}")
                st.write(f"**Бонус 'Do Nothing':** {metrics.get('reward_details/do_nothing_bonus_sum', 0.0):.2f}")
                
            with st.expander("Состояние сети под нагрузкой"):
                st.write(f"**Финальная макс. загрузка (Рхо):** {metrics.get('grid/final_max_rho', 0.0):.2f}")
                st.write(f"**Средняя макс. загрузка за игру:** {metrics.get('grid/avg_max_rho', 0.0):.2f}")
                st.write(f"**Минимум живых линий:** {metrics.get('grid/min_active_lines', 0)}")
        else:
            st.info("Дополнительные метрики не найдены в info.")
            with st.expander("Сырой лог info"):
                st.write(final_info)
            
elif st.session_state.gif_data is not None and st.session_state.current_battle_id != selected_battle_id:
    st.info("Параметры изменились. Нажмите **Запустить симуляцию**, чтобы обновить дуэль.")
else:
    st.info("Настройте параметры в левой панели и нажмите кнопку **Запустить симуляцию**.")