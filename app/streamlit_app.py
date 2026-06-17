"""
零售销量预测与库存优化 — Streamlit Web 应用

运行方式:
    cd retail-sales-forecast
    streamlit run app/streamlit_app.py

功能:
    1. 数据概览 — 原始数据与聚合结果
    2. 趋势分析 — 季节性分解
    3. 销量预测 — 4 模型对比
    4. 库存优化 — EOQ 建议
    5. 综合看板 — 一页总览
"""

import sys
from pathlib import Path

# 把项目根目录加入路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.data_loader import load_and_clean
from src.sql_aggregator import aggregate_by_category_month, save_aggregated, load_aggregated
from src.models import (
    MovingAverageModel, ExpSmoothingModel, ARIMAModel,
    MultipleLinearRegressionModel, compare_all_models
)
from src.diagnostics import diagnose_model, full_diagnostics
from src.eoq import optimize_inventory, compare_manual_vs_eoq
from src.visualization import (
    set_style, plot_sales_trend, plot_seasonal_decomposition,
    plot_forecast_comparison, plot_model_accuracy, plot_eoq_dashboard,
    plot_comprehensive_dashboard, ZH, ZH_TITLE, ZH_SM
)
from statsmodels.tsa.seasonal import seasonal_decompose

# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="零售销量预测与库存优化",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

set_style()

# ============================================================
# 缓存数据加载
# ============================================================
@st.cache_data(ttl=3600)
def load_data():
    """加载并聚合数据（缓存 1 小时）。"""
    df_clean = load_and_clean(force_download=False)
    df_agg = aggregate_by_category_month(df_clean)
    return df_clean, df_agg


# ============================================================
# 侧边栏
# ============================================================
with st.sidebar:
    st.title("📊 控制面板")
    st.markdown("---")

    # 数据加载
    with st.spinner("加载数据中..."):
        try:
            df_clean, df_agg = load_data()
            st.success(f"✅ 数据已加载 ({len(df_agg)} 行)")
        except Exception as e:
            st.error(f"❌ 数据加载失败: {e}")
            st.info("请先运行 Notebook 01 下载数据。使用本地缓存中...")
            try:
                df_agg = load_aggregated("aggregated_sales.csv")
                st.success(f"✅ 使用缓存数据 ({len(df_agg)} 行)")
                df_clean = None
            except:
                st.stop()

    st.markdown("---")

    # 品类选择
    categories = sorted(df_agg["category"].unique())
    selected_cat = st.selectbox("📦 选择品类", categories)

    # 模型参数
    st.markdown("---")
    st.subheader("⚙️ 模型参数")
    ma_window = st.slider("移动平均窗口", 2, 6, 3)
    es_method = st.selectbox("指数平滑方法", ["holt", "simple"])
    arima_auto = st.checkbox("ARIMA 自动选参", value=True)

    # 库存优化参数
    st.markdown("---")
    st.subheader("📦 库存参数")
    ordering_cost = st.number_input("订货成本 (S, ¥/次)", 100, 5000, 500, step=100)
    holding_rate = st.slider("年持有成本率", 0.05, 0.40, 0.15, step=0.01)
    service_level = st.selectbox("目标服务水平", [0.90, 0.95, 0.975, 0.99],
                                  index=1, format_func=lambda x: f"{x:.0%}")

    st.markdown("---")
    st.caption("🛒 零售销量预测与库存优化系统")
    st.caption("Data: Kaggle FMCG Sales 2024")

# ============================================================
# 主页面
# ============================================================
st.title("🛒 零售销量预测与库存优化")
st.markdown("基于时间序列与回归模型的零售销量预测及库存优化系统")

# === 标签页 ===
tabs = st.tabs([
    "📋 数据概览",
    "📈 趋势分析",
    "🔮 销量预测",
    "📦 库存优化",
    "📊 综合看板",
])

# ============================================================
# Tab 1: 数据概览
# ============================================================
with tabs[0]:
    st.header("数据概览")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("品类数", df_agg["category"].nunique())
    with col2:
        st.metric("月份数", df_agg["month"].nunique())
    with col3:
        st.metric("总记录数", len(df_agg))

    st.subheader("聚合数据预览")
    st.dataframe(df_agg.head(12), use_container_width=True)

    # 销量热力图
    st.subheader("品类 × 月份 销量热力图")
    pivot = df_agg.pivot_table(
        values="total_quantity", index="category", columns="month", aggfunc="sum"
    )
    fig, ax = plt.subplots(figsize=(12, len(pivot) * 0.6 + 2))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(12))
    ax.set_xticklabels([f"{m}月" for m in range(1, 13)], fontproperties=ZH_SM)
    ax.set_yticks(range(len(pivot)))
    ax.set_yticklabels(pivot.index, fontproperties=ZH_SM)
    ax.set_title("各品类月度销量热力图", fontproperties=ZH_TITLE)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("销量", fontproperties=ZH)
    st.pyplot(fig)

# ============================================================
# Tab 2: 趋势分析
# ============================================================
with tabs[1]:
    st.header("趋势分析与季节性分解")

    # 获取选中品类数据
    cat_data = df_agg[df_agg["category"] == selected_cat].sort_values("month")
    ts = cat_data.set_index("month")["total_quantity"]

    col1, col2 = st.columns(2)
    with col1:
        st.metric("平均月销量", f"{ts.mean():,.0f}")
        st.metric("销量标准差", f"{ts.std():,.0f}")
    with col2:
        st.metric("最高月", f"{int(ts.idxmax())}月 ({ts.max():,.0f})")
        st.metric("最低月", f"{int(ts.idxmin())}月 ({ts.min():,.0f})")

    # 趋势图
    st.subheader(f"{selected_cat} — 月度销量趋势")
    fig1 = plot_sales_trend(df_agg[df_agg["category"] == selected_cat],
                             month_col="month", value_col="total_quantity",
                             top_n=1, figsize=(12, 5))
    st.pyplot(fig1)

    # 季节性分解
    st.subheader("季节性分解")
    try:
        period = min(6, len(ts) // 2)
        decomp = seasonal_decompose(ts, model="additive", period=period)
        fig2 = plot_seasonal_decomposition(decomp, figsize=(12, 8))
        st.pyplot(fig2)
    except Exception as e:
        st.warning(f"季节性分解需要更多数据: {e}")

# ============================================================
# Tab 3: 销量预测
# ============================================================
with tabs[2]:
    st.header(f"销量预测 — {selected_cat}")

    # 训练/测试拆分
    series = ts
    train_size = max(8, len(series) - 3)
    train = series.iloc[:train_size]
    test = series.iloc[train_size:]

    st.caption(f"训练集: {len(train)} 个月 | 测试集: {len(test)} 个月")

    if len(test) < 1:
        st.warning("测试集不足，需要更多数据")
    else:
        # 模型训练与对比
        with st.spinner("训练模型中..."):
            df_results = compare_all_models(
                train, test,
                ma_window=ma_window,
                es_method=es_method,
                arima_auto=arima_auto,
            )

        if not df_results.empty:
            # 精度对比
            st.subheader("模型精度对比")
            col1, col2 = st.columns([1, 1])

            with col1:
                st.dataframe(df_results, use_container_width=True)

            with col2:
                fig_acc = plot_model_accuracy(df_results, figsize=(7, 5))
                st.pyplot(fig_acc)

            # 预测曲线
            st.subheader("预测曲线对比")

            # 获取各模型预测值
            predictions = {}
            try:
                ma = MovingAverageModel(window=ma_window); ma.fit(train)
                predictions["移动平均"] = ma.predict(steps=len(test))
            except: pass
            try:
                es = ExpSmoothingModel(method=es_method); es.fit(train)
                predictions["指数平滑"] = es.predict(steps=len(test))
            except: pass
            try:
                arima = ARIMAModel(auto_order=arima_auto); arima.fit(train)
                predictions[f"ARIMA{arima.best_order_}"] = arima.predict(steps=len(test))
            except: pass
            try:
                mlr = MultipleLinearRegressionModel(); mlr.fit(train)
                predictions["多元线性回归"] = mlr.predict(steps=len(test))
            except: pass

            fig_pred = plot_forecast_comparison(train, test, predictions, figsize=(12, 6))
            st.pyplot(fig_pred)

            # 残差诊断
            st.subheader("残差诊断")
            best_model_name = df_results.iloc[0]["model"]

            # 获取最优模型残差
            if "ARIMA" in best_model_name:
                arima_model = ARIMAModel(auto_order=arima_auto)
                arima_model.fit(train)
                best_resid = arima_model.get_residuals()
                best_resid = best_resid[~np.isnan(best_resid)]
            elif "回归" in best_model_name:
                mlr_model = MultipleLinearRegressionModel()
                mlr_model.fit(train)
                preds = mlr_model.predict(steps=len(train))
                best_resid = train.values - preds
            elif "移动平均" in best_model_name:
                ma_model = MovingAverageModel(window=ma_window)
                ma_model.fit(train)
                preds = ma_model.predict(steps=len(train))
                best_resid = train.values - preds
            else:
                es_model = ExpSmoothingModel(method=es_method)
                es_model.fit(train)
                best_resid = train.values - es_model.fitted_.fittedvalues

            result = diagnose_model(best_resid, f"{best_model_name} ({selected_cat})", print_summary=False)
            st.pyplot(result["figure"])

            st.info(f"🏆 最优模型: **{best_model_name}**, RMSE={df_results.iloc[0]['RMSE']:.1f}")

# ============================================================
# Tab 4: 库存优化
# ============================================================
with tabs[3]:
    st.header("EOQ 库存优化")

    with st.spinner("计算 EOQ 中..."):
        df_eoq = optimize_inventory(
            df_agg,
            ordering_cost=ordering_cost,
            holding_rate=holding_rate,
            service_level=service_level,
        )
        df_cost = compare_manual_vs_eoq(df_eoq)

    # 总览指标
    total_eoq_cost = df_cost["EOQ方案_月总成本"].sum()
    total_trad_cost = df_cost["传统方案_月总成本"].sum()
    saving = total_trad_cost - total_eoq_cost
    saving_pct = saving / total_trad_cost * 100 if total_trad_cost > 0 else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("EOQ 月总成本", f"¥{total_eoq_cost:,.0f}")
    col2.metric("传统月总成本", f"¥{total_trad_cost:,.0f}")
    col3.metric("月成本节约", f"¥{saving:,.0f}", delta=f"{saving_pct:.1f}%")
    col4.metric("优化品类数", len(df_eoq))

    st.markdown("---")

    # EOQ 看板
    st.subheader("库存优化看板")
    fig_eoq = plot_eoq_dashboard(df_eoq, figsize=(14, 10))
    st.pyplot(fig_eoq)

    # 详细表格
    st.subheader("各品类 EOQ 详情")
    display_cols = ["category", "月均需求", "EOQ最优订货量", "安全库存(95%)",
                    "补货点", "建议补货量", "EOQvs传统_节约%"]
    available_cols = [c for c in display_cols if c in df_eoq.columns]
    st.dataframe(df_eoq[available_cols].round(1), use_container_width=True)

    st.subheader("成本对比")
    st.dataframe(df_cost.round(1), use_container_width=True)

# ============================================================
# Tab 5: 综合看板
# ============================================================
with tabs[4]:
    st.header("综合看板")

    # 快速生成模型对比结果
    top_cat = df_agg.groupby("category")["total_quantity"].sum().idxmax()
    cat_s = df_agg[df_agg["category"] == top_cat].sort_values("month").set_index("month")["total_quantity"]
    train = cat_s.iloc[:max(8, len(cat_s) - 3)]
    test = cat_s.iloc[max(8, len(cat_s) - 3):]

    try:
        df_results = compare_all_models(train, test, ma_window=3, es_method="holt", arima_auto=True)
    except:
        df_results = pd.DataFrame()

    df_eoq_all = optimize_inventory(df_agg, ordering_cost=500, holding_rate=0.15, service_level=0.95)

    st.markdown(f"### {top_cat} — 全流程分析总览")
    fig = plot_comprehensive_dashboard(df_agg, df_results, df_eoq_all, figsize=(16, 12))
    st.pyplot(fig)

    # 总结
    st.markdown("---")
    st.subheader("📝 项目总结")
    st.markdown(f"""
    | 环节 | 结论 |
    |------|------|
    | **数据聚合** | {df_agg['category'].nunique()} 个品类, {df_agg['month'].nunique()} 个月 |
    | **最优模型** | {df_results.iloc[0]['model'] if not df_results.empty else '待计算'} (RMSE={df_results.iloc[0]['RMSE']:.0f} if not df_results.empty else '') |
    | **库存优化** | EOQ 方案相比传统经验补货节约 **{saving_pct:.1f}%** 月库存成本 |
    | **安全库存** | 基于 {service_level:.0%} 服务水平，覆盖需求波动 |
    """)


# ============================================================
# 页脚
# ============================================================
st.markdown("---")
st.caption("🛒 零售销量预测与库存优化系统 | Powered by Python + Streamlit | 数据来源: Kaggle FMCG Sales 2024")
