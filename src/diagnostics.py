"""
残差检验模块
- Jarque-Bera 检验 (正态性)
- Durbin-Watson 检验 (自相关性)
- 残差可视化 (残差图、Q-Q 图、自相关图)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.stattools import durbin_watson
from statsmodels.graphics.tsaplots import plot_acf
from typing import Tuple, Dict
from .visualization import ZH, ZH_TITLE, ZH_SM


def jarque_bera_test(residuals: np.ndarray) -> Dict:
    """
    Jarque-Bera 正态性检验。

    H0: 残差服从正态分布
    H1: 残差不服从正态分布

    如果 p-value > 0.05，不能拒绝 H0 → 残差正态性 OK ✅

    参数
    ----
    residuals : np.ndarray
        模型残差。

    返回
    ----
    dict
        {statistic, p_value, is_normal (p>0.05), verdict}
    """
    residuals = np.array(residuals, dtype=float)
    residuals = residuals[~np.isnan(residuals)]  # 去除 NaN

    jb_stat, jb_pvalue = stats.jarque_bera(residuals)

    is_normal = jb_pvalue > 0.05
    verdict = (
        "✅ 残差服从正态分布（p={:.4f} > 0.05）".format(jb_pvalue)
        if is_normal
        else "❌ 残差不服从正态分布（p={:.4f} ≤ 0.05），模型可能需要改进".format(jb_pvalue)
    )

    return {
        "statistic": round(float(jb_stat), 4),
        "p_value": round(float(jb_pvalue), 4),
        "is_normal": is_normal,
        "verdict": verdict,
    }


def durbin_watson_test(residuals: np.ndarray) -> Dict:
    """
    Durbin-Watson 自相关检验。

    DW 统计量范围 [0, 4]:
    - DW ≈ 2: 无自相关 ✅
    - DW → 0: 正自相关
    - DW → 4: 负自相关

    经验法则: 1.5 < DW < 2.5 为可接受范围。

    参数
    ----
    residuals : np.ndarray
        模型残差。

    返回
    ----
    dict
        {statistic, is_acceptable (1.5 < DW < 2.5), verdict}
    """
    residuals = np.array(residuals, dtype=float)
    residuals = residuals[~np.isnan(residuals)]

    dw_stat = durbin_watson(residuals)

    is_ok = 1.5 < dw_stat < 2.5
    if dw_stat < 1.0:
        verdict = f"❌ DW={dw_stat:.3f}，存在显著正自相关"
    elif dw_stat < 1.5:
        verdict = f"⚠️  DW={dw_stat:.3f}，可能有正自相关"
    elif dw_stat <= 2.5:
        verdict = f"✅ DW={dw_stat:.3f}，无显著自相关"
    elif dw_stat <= 3.0:
        verdict = f"⚠️  DW={dw_stat:.3f}，可能有负自相关"
    else:
        verdict = f"❌ DW={dw_stat:.3f}，存在显著负自相关"

    return {
        "statistic": round(float(dw_stat), 4),
        "is_acceptable": is_ok,
        "verdict": verdict,
    }


def full_diagnostics(residuals: np.ndarray, model_name: str = "") -> pd.DataFrame:
    """
    对残差执行完整诊断检验，返回汇总 DataFrame。

    参数
    ----
    residuals : np.ndarray
        模型残差。
    model_name : str
        模型名称（用于标注）。

    返回
    ----
    pd.DataFrame
        包含 JB 和 DW 检验结果的汇总表。
    """
    jb = jarque_bera_test(residuals)
    dw = durbin_watson_test(residuals)

    return pd.DataFrame([
        {
            "模型": model_name,
            "JB统计量": jb["statistic"],
            "JB_p值": jb["p_value"],
            "正态性": "✅ 通过" if jb["is_normal"] else "❌ 不通过",
            "DW统计量": dw["statistic"],
            "自相关": "✅ 通过" if dw["is_acceptable"] else "⚠️ 存在问题",
        }
    ])


def plot_residual_diagnostics(
    residuals: np.ndarray,
    model_name: str = "",
    figsize: Tuple[int, int] = (14, 10),
):
    """
    绘制完整的残差诊断面板。

    包含 4 个子图:
    1. 残差时序图 — 检查是否随机分布
    2. 残差直方图 + KDE — 检查分布形态
    3. Q-Q 图 — 检查正态性
    4. 自相关图 (ACF) — 检查序列相关性

    参数
    ----
    residuals : np.ndarray
        模型残差。
    model_name : str
        模型名称（用于标题）。
    figsize : tuple
        图形大小。
    """
    residuals = np.array(residuals, dtype=float)
    residuals = residuals[~np.isnan(residuals)]

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(f"残差诊断面板 — {model_name}", fontproperties=ZH_TITLE, y=0.98)

    # --- 子图 1: 残差时序 ---
    ax1 = axes[0, 0]
    ax1.plot(residuals, "o-", color="#2c3e50", markersize=4, alpha=0.7)
    ax1.axhline(y=0, color="red", linestyle="--", linewidth=1, alpha=0.6)
    ax1.fill_between(range(len(residuals)), -2 * np.std(residuals), 2 * np.std(residuals),
                     alpha=0.1, color="blue", label="±2σ")
    ax1.set_title("残差时序图 (应随机分布在零附近)", fontproperties=ZH)
    ax1.set_xlabel("时间序号", fontproperties=ZH)
    ax1.set_ylabel("残差", fontproperties=ZH)
    ax1.legend(fontsize=8, prop=ZH_SM)

    # --- 子图 2: 直方图 + KDE ---
    ax2 = axes[0, 1]
    ax2.hist(residuals, bins=min(15, len(residuals) // 2), density=True,
             alpha=0.6, color="#3498db", edgecolor="white", label="残差分布")
    # KDE 曲线
    from scipy.stats import norm as scipy_norm
    x_range = np.linspace(residuals.min(), residuals.max(), 200)
    mu, sigma = np.mean(residuals), np.std(residuals)
    ax2.plot(x_range, scipy_norm.pdf(x_range, mu, sigma),
             "r-", linewidth=2, label=f"正态拟合 (μ={mu:.2f}, σ={sigma:.2f})")
    ax2.set_title("残差分布直方图 (应近似钟形)", fontproperties=ZH)
    ax2.set_xlabel("残差值", fontproperties=ZH)
    ax2.set_ylabel("密度", fontproperties=ZH)
    ax2.legend(fontsize=8, prop=ZH_SM)

    # --- 子图 3: Q-Q 图 ---
    ax3 = axes[1, 0]
    stats.probplot(residuals, dist="norm", plot=ax3)
    ax3.set_title("Q-Q 图 (点应贴近对角线)", fontproperties=ZH)
    ax3.get_lines()[0].set_markerfacecolor("#2c3e50")
    ax3.get_lines()[0].set_markeredgecolor("#2c3e50")
    ax3.get_lines()[0].set_alpha(0.7)

    # --- 子图 4: ACF ---
    ax4 = axes[1, 1]
    plot_acf(residuals, lags=min(len(residuals) // 2, 10), ax=ax4, title="")
    ax4.set_title("自相关图 ACF (柱应落在阴影区内)", fontproperties=ZH)

    plt.tight_layout()
    return fig


def diagnose_model(
    residuals: np.ndarray,
    model_name: str = "",
    print_summary: bool = True,
) -> Dict:
    """
    一站式诊断：运行 JB + DW 检验，并绘制诊断面板。

    参数
    ----
    residuals : np.ndarray
        模型残差。
    model_name : str
        模型名称。
    print_summary : bool
        是否打印文字总结。

    返回
    ----
    dict
        完整的检验结果字典。
    """
    jb = jarque_bera_test(residuals)
    dw = durbin_watson_test(residuals)

    if print_summary:
        print("=" * 55)
        print(f"🔬 残差诊断报告: {model_name}")
        print("=" * 55)
        print(f"\n📊 Jarque-Bera 正态性检验:")
        print(f"   统计量 = {jb['statistic']:.4f}")
        print(f"   p 值   = {jb['p_value']:.4f}")
        print(f"   {jb['verdict']}")
        print(f"\n📊 Durbin-Watson 自相关检验:")
        print(f"   统计量 = {dw['statistic']:.4f}")
        print(f"   {dw['verdict']}")
        print("=" * 55)

    fig = plot_residual_diagnostics(residuals, model_name)

    return {"jb": jb, "dw": dw, "figure": fig}
