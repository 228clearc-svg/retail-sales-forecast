"""
预测模型模块
- 模型 1: 移动平均 (Moving Average)
- 模型 2: 指数平滑 (Exponential Smoothing / Holt)
- 模型 3: ARIMA (Auto-Regressive Integrated Moving Average)
- 模型 4: 多元线性回归 (Multiple Linear Regression)

每个模型提供统一的接口:
    fit(X, y)  → 训练
    predict(steps) → 预测
    evaluate(y_true, y_pred) → 评估指标
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt
from statsmodels.tsa.arima.model import ARIMA
import warnings

warnings.filterwarnings("ignore")


# ============================================================
# 评估指标
# ============================================================

def rmse(y_true, y_pred) -> float:
    """均方根误差 (Root Mean Squared Error) — 越小越好"""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true, y_pred) -> float:
    """平均绝对误差 (Mean Absolute Error) — 越小越好"""
    return float(mean_absolute_error(y_true, y_pred))


def mape(y_true, y_pred) -> float:
    """
    平均绝对百分比误差 (Mean Absolute Percentage Error) — 越小越好
    返回百分比形式，如 12.5 表示 12.5%
    """
    y_true, y_pred = np.array(y_true, dtype=float), np.array(y_pred, dtype=float)
    mask = y_true != 0  # 避免除零
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate_model(y_true, y_pred, model_name: str = "") -> dict:
    """统一评估接口，返回 RMSE, MAE, MAPE。"""
    return {
        "model": model_name,
        "RMSE": round(rmse(y_true, y_pred), 2),
        "MAE": round(mae(y_true, y_pred), 2),
        "MAPE(%)": round(mape(y_true, y_pred), 2),
    }


# ============================================================
# 模型 1: 移动平均
# ============================================================

class MovingAverageModel:
    """
    移动平均预测模型。

    原理：取最近 N 期的平均值作为下一期的预测值。
    适合无明显趋势和季节性的平稳序列。

    参数
    ----
    window : int
        移动窗口大小（默认 3）。
    """

    def __init__(self, window: int = 3):
        self.window = window
        self.history_ = None

    def fit(self, series: pd.Series):
        """存储训练序列（移动平均无真正训练过程）。"""
        self.history_ = series.copy()
        return self

    def predict(self, steps: int = 1) -> np.ndarray:
        """预测未来 steps 期。"""
        if self.history_ is None:
            raise ValueError("请先调用 fit()")

        predictions = []
        data = list(self.history_.values)

        for _ in range(steps):
            pred = np.mean(data[-self.window:])
            predictions.append(pred)
            data.append(pred)  # 滚动：把预测值加入序列

        return np.array(predictions)

    def forecast(self, steps: int = 1) -> pd.Series:
        """返回带索引的预测序列（用于可视化）。"""
        preds = self.predict(steps)
        last_idx = self.history_.index[-1]
        if isinstance(last_idx, (int, float)):
            new_idx = [last_idx + i + 1 for i in range(steps)]
        else:
            new_idx = [f"Pred_{i+1}" for i in range(steps)]
        return pd.Series(preds, index=new_idx, name="MA_Forecast")


# ============================================================
# 模型 2: 指数平滑
# ============================================================

class ExpSmoothingModel:
    """
    指数平滑预测模型。

    支持两种模式:
    - 'simple': 简单指数平滑（无趋势，适合平稳序列）
    - 'holt': Holt 线性趋势法（适合有趋势但无季节性的序列）

    原理：对历史观测值加权平均，近期数据权重更大。

    参数
    ----
    method : str
        'simple' 或 'holt'（默认 'holt'）。
    smoothing_level : float 或 None
        平滑系数 α (0-1)。None 则自动优化。
    smoothing_trend : float 或 None
        趋势平滑系数 β (0-1)，仅 Holt 模式。None 则自动优化。
    """

    def __init__(self, method: str = "holt", smoothing_level: float = None, smoothing_trend: float = None):
        self.method = method
        self.smoothing_level = smoothing_level
        self.smoothing_trend = smoothing_trend
        self.model_ = None
        self.fitted_ = None

    def fit(self, series: pd.Series):
        """拟合指数平滑模型。"""
        if self.method == "simple":
            self.model_ = SimpleExpSmoothing(series.values)
        else:
            self.model_ = Holt(series.values)

        fit_kwargs = {"smoothing_level": self.smoothing_level} if self.smoothing_level else {}
        if self.method == "holt" and self.smoothing_trend:
            fit_kwargs["smoothing_trend"] = self.smoothing_trend

        self.fitted_ = self.model_.fit(optimized=True, **fit_kwargs)
        return self

    def predict(self, steps: int = 1) -> np.ndarray:
        """预测未来 steps 期。"""
        if self.fitted_ is None:
            raise ValueError("请先调用 fit()")
        return self.fitted_.forecast(steps)

    def forecast(self, steps: int = 1) -> pd.Series:
        """返回带索引的预测序列。"""
        preds = self.predict(steps)
        last_idx = self.history_.index[-1] if hasattr(self, 'history_') else 0
        return pd.Series(preds, name="ES_Forecast")


# ============================================================
# 模型 3: ARIMA
# ============================================================

class ARIMAModel:
    """
    ARIMA 预测模型。

    原理：自回归 (AR) + 差分 (I) + 移动平均 (MA)，适合有趋势的非平稳序列。

    参数
    ----
    order : tuple
        (p, d, q) — AR 阶数, 差分阶数, MA 阶数。默认 (1,1,1)。
    auto_order : bool
        如果为 True，通过 AIC 遍历搜索最优 (p,d,q)（范围 0-2）。
    """

    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1), auto_order: bool = True):
        self.order = order
        self.auto_order = auto_order
        self.best_order_ = order
        self.fitted_ = None
        self.history_ = None

    def fit(self, series: pd.Series):
        """拟合 ARIMA 模型，可选自动选参。"""
        self.history_ = series.copy()

        if self.auto_order:
            self.best_order_ = self._auto_select_order(series)
            print(f"🔍 ARIMA 自动选参: {self.best_order_}")

        try:
            model = ARIMA(series.values, order=self.best_order_)
            self.fitted_ = model.fit()
        except Exception as e:
            print(f"⚠️  ARIMA({self.best_order_}) 失败: {e}，尝试 ARIMA(1,1,0)")
            model = ARIMA(series.values, order=(1, 1, 0))
            self.fitted_ = model.fit()
            self.best_order_ = (1, 1, 0)

        return self

    def _auto_select_order(self, series: pd.Series) -> Tuple[int, int, int]:
        """通过 AIC 选择最优 (p,d,q)，搜索范围 p∈{0,1,2}, d∈{0,1}, q∈{0,1,2}。"""
        import itertools
        best_aic = np.inf
        best_order = (1, 1, 1)

        for p, d, q in itertools.product(range(0, 3), range(0, 2), range(0, 3)):
            if p == 0 and d == 0 and q == 0:
                continue
            try:
                m = ARIMA(series.values, order=(p, d, q)).fit()
                if m.aic < best_aic:
                    best_aic = m.aic
                    best_order = (p, d, q)
            except Exception:
                continue

        return best_order

    def predict(self, steps: int = 1) -> np.ndarray:
        """预测未来 steps 期。"""
        if self.fitted_ is None:
            raise ValueError("请先调用 fit()")
        forecast_result = self.fitted_.forecast(steps=steps)
        return forecast_result

    def forecast(self, steps: int = 1) -> pd.Series:
        """返回带索引的预测序列。"""
        preds = self.predict(steps)
        return pd.Series(preds, name="ARIMA_Forecast")

    def get_residuals(self) -> np.ndarray:
        """获取模型残差（用于诊断检验）。"""
        if self.fitted_ is None:
            raise ValueError("请先调用 fit()")
        return self.fitted_.resid


# ============================================================
# 模型 4: 多元线性回归
# ============================================================

class MultipleLinearRegressionModel:
    """
    多元线性回归预测模型。

    原理：使用多个月份特征（月份哑变量、趋势项、滞后项）预测销量。

    自动生成特征:
    - month_dummy: 月份哑变量（捕捉季节效应）
    - trend: 时间趋势（1, 2, 3, ...）
    - lag_1, lag_2: 滞后 1 期 / 2 期（捕捉自相关）

    参数
    ----
    use_lags : bool
        是否加入滞后特征（默认 True）。
    """

    def __init__(self, use_lags: bool = True):
        self.use_lags = use_lags
        self.model_ = LinearRegression()
        self.feature_names_ = None
        self.last_values_ = None
        self.last_trend_ = None

    def _build_features(self, data: np.ndarray, is_train: bool = True) -> np.ndarray:
        """
        构建特征矩阵。

        参数
        ----
        data : np.ndarray
            一维时间序列。
        is_train : bool
            训练模式（需要足够长度来构建滞后特征）。

        返回
        ----
        np.ndarray
            特征矩阵 X。
        """
        n = len(data)
        features = []

        # 趋势项: 1, 2, 3, ...
        features.append(np.arange(1, n + 1))

        if self.use_lags and n >= 2:
            lag1 = np.zeros(n)
            lag1[1:] = data[:-1]
            lag1[0] = data[0]  # 第一个值用自身
            features.append(lag1)

        if self.use_lags and n >= 3:
            lag2 = np.zeros(n)
            lag2[2:] = data[:-2]
            lag2[:2] = data[:2]
            features.append(lag2)

        X = np.column_stack(features)
        # 标准化列名
        col_names = ["trend"]
        if self.use_lags:
            col_names.append("lag_1")
        if self.use_lags and n >= 3:
            col_names.append("lag_2")

        return X, col_names

    def fit(self, series: pd.Series):
        """拟合多元线性回归模型。"""
        data = series.values.astype(float)
        X, self.feature_names_ = self._build_features(data, is_train=True)
        self.model_.fit(X, data)

        # 保存最后的状态用于预测
        self.last_values_ = data[-2:] if len(data) >= 2 else data
        self.last_trend_ = len(data)

        return self

    def predict(self, steps: int = 1) -> np.ndarray:
        """预测未来 steps 期。"""
        if self.model_ is None:
            raise ValueError("请先调用 fit()")

        preds = []
        last_vals = list(self.last_values_)
        trend = self.last_trend_

        for i in range(steps):
            trend += 1
            feat = [trend]

            if self.use_lags and "lag_1" in (self.feature_names_ or []):
                feat.append(last_vals[-1] if len(last_vals) >= 1 else last_vals[0])
            if self.use_lags and "lag_2" in (self.feature_names_ or []):
                feat.append(last_vals[-2] if len(last_vals) >= 2 else last_vals[0])

            X_pred = np.array(feat).reshape(1, -1)
            pred = float(self.model_.predict(X_pred)[0])
            preds.append(pred)
            last_vals.append(pred)

        return np.array(preds)

    def forecast(self, steps: int = 1) -> pd.Series:
        """返回带索引的预测序列。"""
        preds = self.predict(steps)
        return pd.Series(preds, name="MLR_Forecast")


# ============================================================
# 模型对比工具
# ============================================================

def compare_all_models(
    train_series: pd.Series,
    test_series: pd.Series,
    ma_window: int = 3,
    es_method: str = "holt",
    arima_auto: bool = True,
) -> pd.DataFrame:
    """
    一键对比所有模型在测试集上的表现。

    参数
    ----
    train_series : pd.Series
        训练数据。
    test_series : pd.Series
        测试数据（真实值用于评估）。
    ma_window, es_method, arima_auto :
        各模型参数。

    返回
    ----
    pd.DataFrame
        每个模型的 RMSE, MAE, MAPE 对比表。
    """
    steps = len(test_series)
    results = []

    # --- 移动平均 ---
    try:
        ma_model = MovingAverageModel(window=ma_window)
        ma_model.fit(train_series)
        ma_pred = ma_model.predict(steps)
        results.append(evaluate_model(test_series.values, ma_pred, "移动平均"))
        print(f"✅ 移动平均 — RMSE={results[-1]['RMSE']:.2f}, MAPE={results[-1]['MAPE(%)']:.1f}%")
    except Exception as e:
        print(f"❌ 移动平均失败: {e}")

    # --- 指数平滑 ---
    try:
        es_model = ExpSmoothingModel(method=es_method)
        es_model.fit(train_series)
        es_pred = es_model.predict(steps)
        results.append(evaluate_model(test_series.values, es_pred, "指数平滑"))
        print(f"✅ 指数平滑 — RMSE={results[-1]['RMSE']:.2f}, MAPE={results[-1]['MAPE(%)']:.1f}%")
    except Exception as e:
        print(f"❌ 指数平滑失败: {e}")

    # --- ARIMA ---
    try:
        arima_model = ARIMAModel(auto_order=arima_auto)
        arima_model.fit(train_series)
        arima_pred = arima_model.predict(steps)
        results.append(evaluate_model(test_series.values, arima_pred, f"ARIMA{arima_model.best_order_}"))
        print(f"✅ ARIMA — RMSE={results[-1]['RMSE']:.2f}, MAPE={results[-1]['MAPE(%)']:.1f}%")
    except Exception as e:
        print(f"❌ ARIMA 失败: {e}")

    # --- 多元线性回归 ---
    try:
        mlr_model = MultipleLinearRegressionModel()
        mlr_model.fit(train_series)
        mlr_pred = mlr_model.predict(steps)
        results.append(evaluate_model(test_series.values, mlr_pred, "多元线性回归"))
        print(f"✅ 多元线性回归 — RMSE={results[-1]['RMSE']:.2f}, MAPE={results[-1]['MAPE(%)']:.1f}%")
    except Exception as e:
        print(f"❌ 多元线性回归失败: {e}")

    # 汇总
    df_results = pd.DataFrame(results)
    if not df_results.empty:
        df_results = df_results.sort_values("RMSE").reset_index(drop=True)
        print(f"\n🏆 最优模型: {df_results.iloc[0]['model']} (RMSE={df_results.iloc[0]['RMSE']:.2f})")

    return df_results
