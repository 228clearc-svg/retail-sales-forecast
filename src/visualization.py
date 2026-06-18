"""
可视化模块 — 使用 FontProperties 直接加载字体文件，100% 可靠。
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.font_manager as fm
import os
from typing import Optional, List, Tuple

# ============================================================
# 中文字体：直接加载文件
# ============================================================
_FONT_PATH = None
for _fp in [
    # Windows
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\msyhbd.ttc",
    # Linux / Streamlit Cloud (fonts-noto-cjk)
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansSC-Regular.otf",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
]:
    if os.path.exists(_fp):
        _FONT_PATH = _fp
        break

if _FONT_PATH:
    fm.fontManager.addfont(_FONT_PATH)
    ZH = fm.FontProperties(fname=_FONT_PATH, size=11)
    ZH_BOLD = fm.FontProperties(fname=_FONT_PATH, size=11, weight="bold")
    ZH_TITLE = fm.FontProperties(fname=_FONT_PATH, size=14, weight="bold")
    ZH_SM = fm.FontProperties(fname=_FONT_PATH, size=9)
    ZH_XS = fm.FontProperties(fname=_FONT_PATH, size=8)
    print(f"✅ 中文字体: {_FONT_PATH}")
else:
    ZH = ZH_BOLD = ZH_TITLE = ZH_SM = ZH_XS = None
    print("⚠️  未找到中文字体")

# ============================================================
# 样式
# ============================================================
plt.style.use("seaborn-v0_8-whitegrid")
matplotlib.rcParams["axes.unicode_minus"] = False

# 配色
COLORS = {
    "primary": "#2c3e50", "secondary": "#3498db", "accent": "#e74c3c",
    "success": "#27ae60", "warning": "#f39c12", "purple": "#9b59b6", "orange": "#e67e22",
}
CATEGORY_PALETTE = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6",
                    "#1abc9c", "#e67e22", "#34495e", "#16a085", "#c0392b"]

# ============================================================
# 辅助函数
# ============================================================
def _set(ax, *, title=None, xlabel=None, ylabel=None):
    """ax.set_title/set_xlabel/set_ylabel 一键带字体。"""
    if title and ZH_TITLE:
        ax.set_title(title, fontproperties=ZH_TITLE)
    elif title:
        ax.set_title(title)
    if xlabel and ZH:
        ax.set_xlabel(xlabel, fontproperties=ZH)
    elif xlabel:
        ax.set_xlabel(xlabel)
    if ylabel and ZH:
        ax.set_ylabel(ylabel, fontproperties=ZH)
    elif ylabel:
        ax.set_ylabel(ylabel)

def _suptitle(fig, text):
    if ZH_TITLE:
        fig.suptitle(text, fontproperties=ZH_TITLE, y=1.01)
    else:
        fig.suptitle(text, fontsize=14, fontweight="bold", y=1.01)

def set_style():
    """在 Notebook 中调用此函数设置全局样式。"""
    matplotlib.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 150,
        "font.size": 11, "axes.titlesize": 14, "axes.labelsize": 12,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.fontsize": 9, "figure.titlesize": 16,
    })

# ============================================================
# 1. 销量趋势图
# ============================================================
def plot_sales_trend(df, category_col="category", month_col="month",
                     value_col="total_quantity", top_n=5, figsize=(14, 6)):
    top_cats = df.groupby(category_col)[value_col].sum().nlargest(top_n).index
    plot_df = df[df[category_col].isin(top_cats)]
    fig, ax = plt.subplots(figsize=figsize)
    for i, cat in enumerate(top_cats):
        d = plot_df[plot_df[category_col] == cat].sort_values(month_col)
        ax.plot(d[month_col], d[value_col], "o-",
                color=CATEGORY_PALETTE[i % len(CATEGORY_PALETTE)],
                linewidth=2, markersize=6, label=cat)
    _set(ax, title=f"各品类月度销量趋势 (Top {top_n})", xlabel="月份", ylabel="销量")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels([f"{m}月" for m in range(1, 13)], fontproperties=ZH_SM)
    ax.legend(loc="upper left", frameon=True, prop=ZH_SM if ZH_SM else None)
    ax.grid(True, alpha=0.3)
    return fig

# ============================================================
# 2. 季节性分解图
# ============================================================
def plot_seasonal_decomposition(decomposition, figsize=(14, 10)):
    fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)
    components = [
        ("Observed", decomposition.observed, COLORS["primary"]),
        ("Trend", decomposition.trend, COLORS["secondary"]),
        ("Seasonal", decomposition.seasonal, COLORS["accent"]),
        ("Residual", decomposition.resid, COLORS["warning"]),
    ]
    for ax, (title, data, color) in zip(axes, components):
        if data is not None:
            ax.plot(data.index if hasattr(data, 'index') else range(len(data)),
                    data.values if hasattr(data, 'values') else data,
                    color=color, linewidth=1.5)
        ax.set_ylabel(title, fontproperties=ZH_BOLD if ZH_BOLD else None)
        ax.grid(True, alpha=0.3)
        if title == "Residual":
            ax.axhline(y=0, color="red", linestyle="--", linewidth=0.8, alpha=0.5)
    _set(axes[-1], xlabel="时间")
    _suptitle(fig, "时间序列季节性分解")
    plt.tight_layout()
    return fig

# ============================================================
# 3. 模型预测对比图
# ============================================================
def plot_forecast_comparison(train_series, test_series, predictions, figsize=(14, 7)):
    fig, ax = plt.subplots(figsize=figsize)
    train_x = range(len(train_series))
    ax.plot(train_x, train_series.values, "-", color=COLORS["primary"],
            linewidth=2, label="训练数据 (历史)", alpha=0.8)
    test_start = len(train_series)
    test_x = range(test_start, test_start + len(test_series))
    ax.plot(test_x, test_series.values, "s-", color="black",
            linewidth=2.5, markersize=6, label="测试数据 (真实值)", zorder=10)
    model_colors = [COLORS["secondary"], COLORS["accent"], COLORS["success"], COLORS["purple"]]
    for i, (name, preds) in enumerate(predictions.items()):
        if preds is None or len(preds) == 0:
            continue
        pred_x = range(test_start, test_start + len(preds))
        ax.plot(pred_x, preds, "o--", color=model_colors[i % len(model_colors)],
                linewidth=2, markersize=5, label=f"{name} (预测)", alpha=0.85)
    ax.axvline(x=test_start - 0.5, color="gray", linestyle=":", linewidth=1.5, alpha=0.5)
    ax.text(test_start - 0.8, ax.get_ylim()[1] * 0.95, "← 训练 →|← 测试 →",
            fontsize=9, color="gray", ha="right")
    _set(ax, title="模型预测对比", xlabel="时间序号 (月)", ylabel="销量")
    ax.legend(loc="best", frameon=True, prop=ZH_SM if ZH_SM else None)
    ax.grid(True, alpha=0.3)
    return fig

# ============================================================
# 4. 模型精度对比图
# ============================================================
def plot_model_accuracy(df_results, figsize=(12, 5)):
    if df_results.empty:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.text(0.5, 0.5, "无模型对比数据", ha="center", va="center",
                fontproperties=ZH if ZH else None, fontsize=14)
        return fig
    metrics = ["RMSE", "MAE"]
    metric_labels = {"RMSE": "RMSE (均方根误差)", "MAE": "MAE (平均绝对误差)"}
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize)
    for i, metric in enumerate(metrics):
        ax = axes[i]
        if metric not in df_results.columns:
            continue
        bars = ax.bar(df_results["model"], df_results[metric],
                      color=CATEGORY_PALETTE[:len(df_results)],
                      edgecolor="white", linewidth=0.8)
        for bar, val in zip(bars, df_results[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02 * max(df_results[metric]),
                    f"{val:.1f}", ha="center", va="bottom",
                    fontproperties=ZH_SM if ZH_SM else None)
        _set(ax, title=metric_labels.get(metric, metric))
        ax.set_xticklabels(df_results["model"], rotation=20, ha="right",
                          fontproperties=ZH_SM if ZH_SM else None)
        ax.grid(True, alpha=0.2, axis="y")
    _suptitle(fig, "模型精度对比")
    plt.tight_layout()
    return fig

# ============================================================
# 5. EOQ 库存优化看板
# ============================================================
def plot_eoq_dashboard(df_eoq, figsize=(14, 10)):
    df = df_eoq.sort_values("EOQ最优订货量", ascending=True)
    cats = df["category"].tolist()
    n = len(cats)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    _suptitle(fig, "库存优化看板 — EOQ vs 传统经验补货")
    x = np.arange(n)
    width = 0.35

    # --- (0,0) EOQ vs 传统订货量 ---
    ax1 = axes[0, 0]
    ax1.barh(x - width / 2, df["EOQ最优订货量"], width, color=COLORS["secondary"],
             alpha=0.85, label="EOQ 最优订货量", edgecolor="white")
    ax1.barh(x + width / 2, df["传统订货量(1.5x)"], width, color=COLORS["warning"],
             alpha=0.6, label="传统订货量 (1.5x)", edgecolor="white")
    ax1.set_yticks(x)
    ax1.set_yticklabels(cats, fontproperties=ZH_SM if ZH_SM else None)
    _set(ax1, title="订货量对比: EOQ vs 传统", xlabel="订货量")
    ax1.legend(loc="lower right", prop=ZH_XS if ZH_XS else None)
    ax1.grid(True, alpha=0.2, axis="x")

    # --- (0,1) 安全库存 ---
    ax2 = axes[0, 1]
    ax2.barh(x, df["安全库存(95%)"], color=COLORS["success"], alpha=0.8,
             label="安全库存 (EOQ)", edgecolor="white")
    ax2.barh(x, df["传统安全库存(0.5x)"], color=COLORS["accent"], alpha=0.4,
             label="安全库存 (传统)", edgecolor="white")
    ax2.set_yticks(x)
    ax2.set_yticklabels(cats, fontproperties=ZH_SM if ZH_SM else None)
    _set(ax2, title="安全库存对比 (95% 服务水平)", xlabel="库存量")
    ax2.legend(loc="lower right", prop=ZH_XS if ZH_XS else None)
    ax2.grid(True, alpha=0.2, axis="x")

    # --- (1,0) 补货点 vs 当前库存 ---
    ax3 = axes[1, 0]
    ax3.barh(x - width / 2, df["补货点"], width, color=COLORS["primary"],
             alpha=0.85, label="补货点 (ROP)", edgecolor="white")
    ax3.barh(x + width / 2, df["当前库存"], width, color=COLORS["orange"],
             alpha=0.6, label="当前库存", edgecolor="white")
    ax3.set_yticks(x)
    ax3.set_yticklabels(cats, fontproperties=ZH_SM if ZH_SM else None)
    _set(ax3, title="补货点 vs 当前库存", xlabel="库存量")
    ax3.legend(loc="lower right", prop=ZH_XS if ZH_XS else None)
    ax3.grid(True, alpha=0.2, axis="x")
    for i, (idx, row) in enumerate(df.iterrows()):
        if row["当前库存"] < row["补货点"]:
            ax3.annotate("⚠️ 需补货", xy=(row["补货点"], i), fontsize=7,
                         color="red", fontweight="bold", va="center",
                         fontproperties=ZH_XS if ZH_XS else None)

    # --- (1,1) 成本节约 ---
    ax4 = axes[1, 1]
    savings = df["EOQvs传统_节约%"]
    bar_colors = [COLORS["success"] if v > 0 else COLORS["accent"] for v in savings]
    ax4.barh(x, savings, color=bar_colors, alpha=0.8, edgecolor="white")
    ax4.set_yticks(x)
    ax4.set_yticklabels(cats, fontproperties=ZH_SM if ZH_SM else None)
    _set(ax4, title="EOQ 相比传统方案节约幅度", xlabel="节约 (%)")
    ax4.axvline(x=0, color="black", linewidth=0.8)
    ax4.grid(True, alpha=0.2, axis="x")
    for i, val in enumerate(savings):
        ax4.text(val + 0.5, i, f"{val:.1f}%", va="center",
                 fontproperties=ZH_XS if ZH_XS else None)

    plt.tight_layout()
    return fig

# ============================================================
# 6. 综合仪表板
# ============================================================
def plot_comprehensive_dashboard(df, df_results, df_eoq, figsize=(16, 12)):
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.3)

    # (0,0) 销量趋势
    ax1 = fig.add_subplot(gs[0, 0])
    top_cats = df.groupby("category")["total_quantity"].sum().nlargest(4).index
    for i, cat in enumerate(top_cats):
        d = df[df["category"] == cat].sort_values("month")
        ax1.plot(d["month"], d["total_quantity"], "o-",
                 color=CATEGORY_PALETTE[i], label=cat, markersize=4)
    _set(ax1, title="各品类月度销量趋势", xlabel="月份", ylabel="销量")
    ax1.set_xticks(range(1, 13))
    ax1.legend(fontsize=7, prop=ZH_XS if ZH_XS else None)
    ax1.grid(True, alpha=0.3)

    # (0,1) 模型精度
    ax2 = fig.add_subplot(gs[0, 1])
    if not df_results.empty:
        x2 = np.arange(len(df_results))
        w = 0.35
        ax2.bar(x2 - w / 2, df_results["RMSE"], w, color=COLORS["secondary"],
                alpha=0.8, label="RMSE", edgecolor="white")
        ax2.bar(x2 + w / 2, df_results["MAE"], w, color=COLORS["accent"],
                alpha=0.6, label="MAE", edgecolor="white")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(df_results["model"], rotation=15, ha="right",
                            fontproperties=ZH_XS if ZH_XS else None)
        _set(ax2, title="模型精度对比")
        ax2.legend(prop=ZH_XS if ZH_XS else None)
        ax2.grid(True, alpha=0.2, axis="y")

    # (1,:) 占位
    ax3 = fig.add_subplot(gs[1, :])
    ax3.text(0.5, 0.5, "预测对比图 (由 plot_forecast_comparison 生成)",
             ha="center", va="center", fontsize=13, color="gray",
             transform=ax3.transAxes, fontproperties=ZH if ZH else None)
    _set(ax3, title="模型预测对比 (占位)")

    # (2,0) 库存对比
    ax4 = fig.add_subplot(gs[2, 0])
    if not df_eoq.empty:
        top_eoq = df_eoq.nlargest(6, "EOQ最优订货量")
        _cats = top_eoq["category"]
        x4 = np.arange(len(_cats))
        w4 = 0.3
        ax4.barh(x4 - w4 / 2, top_eoq["EOQ最优订货量"], w4,
                 color=COLORS["secondary"], alpha=0.8, label="EOQ", edgecolor="white")
        ax4.barh(x4 + w4 / 2, top_eoq["传统订货量(1.5x)"], w4,
                 color=COLORS["warning"], alpha=0.5, label="传统", edgecolor="white")
        ax4.set_yticks(x4)
        ax4.set_yticklabels(_cats, fontproperties=ZH_XS if ZH_XS else None)
        _set(ax4, title="订货量: EOQ vs 传统")
        ax4.legend(prop=ZH_XS if ZH_XS else None)
        ax4.grid(True, alpha=0.2, axis="x")

    # (2,1) 成本节约
    ax5 = fig.add_subplot(gs[2, 1])
    if not df_eoq.empty:
        savings = df_eoq.sort_values("EOQvs传统_节约%", ascending=True)
        colors = [COLORS["success"] if v > 0 else COLORS["accent"]
                  for v in savings["EOQvs传统_节约%"]]
        ax5.barh(range(len(savings)), savings["EOQvs传统_节约%"],
                 color=colors, alpha=0.8, edgecolor="white")
        ax5.set_yticks(range(len(savings)))
        ax5.set_yticklabels(savings["category"], fontproperties=ZH_XS if ZH_XS else None)
        _set(ax5, title="EOQ 成本节约 (%)")
        ax5.axvline(0, color="black", linewidth=0.8)
        ax5.grid(True, alpha=0.2, axis="x")

    _suptitle(fig, "零售销量预测与库存优化 — 综合看板")
    return fig
