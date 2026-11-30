"""Одинаковые определения метрик для валидации и теста."""

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def regression_metrics(y, prediction):
    return {
        "R2": r2_score(y, prediction),
        "MAE": mean_absolute_error(y, prediction),
        "RMSE": root_mean_squared_error(y, prediction),
    }
