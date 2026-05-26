from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList, BaseCallback


class TensorboardMetricsCallback(BaseCallback):
    """
    Callback для извлечения кастомных метрик из среды и записи их в TensorBoard.
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        # Проверяем все параллельные среды (так как у нас SubprocVecEnv)
        for info in self.locals.get("infos", []):
            if "episode_metrics" in info:
                metrics = info["episode_metrics"]
                
                # Записываем каждую метрику в TensorBoard
                for key, value in metrics.items():
                    # Функция record записывает значение на текущем глобальном шаге
                    self.logger.record(key, value)
        return True