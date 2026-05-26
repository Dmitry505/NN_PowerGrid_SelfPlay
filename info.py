import grid2op

import warnings
warnings.simplefilter("ignore")

def analyze_grid(env_name="l2rpn_case14_sandbox"):
    env = grid2op.make(env_name, test=True)
    
    print(f"--- Анализ сети: {env_name} ---")
    
    # 1. Физические объекты
    print(f"Количество подстанций (substations): {env.n_sub}")
    print(f"Количество линий (lines): {env.n_line}")
    print(f"Количество генераторов (gens): {env.n_gen}")
    print(f"Количество нагрузок (loads): {env.n_load}")
    
    # 2. Структура вектора наблюдений
    obs = env.reset()
    vect = obs.to_vect()
    print(f"\nОбщая размерность вектора obs.to_vect(): {vect.shape[0]}")
    
    # 3. Детализация действий (Action Space)
    # В Grid2Op действия делятся на типы (переключения, изменение генерации и т.д.)
    print(f"\nОбщее (теоретическое) кол-во действий: {env.action_space.n}")
    
    # Пример: сколько линий можно переключить?
    print(f"\nВозможных переключений линий: {env.action_space.n_line}")
    
    return env

env_info = analyze_grid()