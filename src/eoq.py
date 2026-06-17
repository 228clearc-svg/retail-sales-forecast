"""
EOQ 库存优化模块

核心公式:
    EOQ = sqrt(2 × D × S / H)
    - D: 预测需求量 (月)
    - S: 每次订货固定成本
    - H: 单位商品月持有成本

    安全库存 SS = Z × σ_d × sqrt(LT)
    - Z: 服务水平系数 (95% → 1.65)
    - σ_d: 月需求标准差
    - LT: 交货周期 (月)

    补货点 ROP = d × LT + SS
    - d: 月均需求量
"""

import numpy as np
import pandas as pd
from typing import Optional


def calculate_eoq(
    demand_forecast: float,
    ordering_cost: float,
    unit_cost: float,
    holding_rate: float = 0.15,
) -> float:
    """
    计算经济订货量 (EOQ)。

    参数
    ----
    demand_forecast : float
        预测月需求量 (D)。
    ordering_cost : float
        每次订货固定成本 (S)。
    unit_cost : float
        单位商品成本。
    holding_rate : float
        年持有成本率（默认 15%，折算到月为 holding_rate/12）。

    返回
    ----
    float
        最优单次订货量 Q*。
    """
    holding_cost_per_unit = unit_cost * holding_rate / 12  # 月持有成本
    if holding_cost_per_unit <= 0:
        return float("inf")

    eoq = np.sqrt(2 * demand_forecast * ordering_cost / holding_cost_per_unit)
    return round(float(eoq), 2)


def calculate_safety_stock(
    demand_std: float,
    lead_time_months: float,
    service_level: float = 0.95,
) -> float:
    """
    计算安全库存 (Safety Stock)。

    参数
    ----
    demand_std : float
        历史月需求标准差 (σ_d)。
    lead_time_months : float
        交货周期，单位月 (LT)。如果原始数据是天，需除以 30。
    service_level : float
        目标服务水平（默认 0.95 → Z=1.645）。

    返回
    ----
    float
        安全库存量。
    """
    z_map = {0.90: 1.282, 0.95: 1.645, 0.975: 1.960, 0.99: 2.326}
    z = z_map.get(service_level, 1.645)

    safety_stock = z * demand_std * np.sqrt(lead_time_months)
    return round(float(safety_stock), 2)


def calculate_reorder_point(
    avg_monthly_demand: float,
    lead_time_months: float,
    safety_stock: float,
) -> float:
    """
    计算补货点 (Reorder Point)。

    ROP = d × LT + SS

    参数
    ----
    avg_monthly_demand : float
        月均需求量。
    lead_time_months : float
        交货周期（月）。
    safety_stock : float
        安全库存量。

    返回
    ----
    float
        补货触发点。
    """
    return round(float(avg_monthly_demand * lead_time_months + safety_stock), 2)


def optimize_inventory(
    df_aggregated: pd.DataFrame,
    predicted_demand_col: str = "predicted_demand",
    quantity_col: str = "total_quantity",
    cost_col: str = "avg_cost",
    lead_time_days_col: str = "avg_lead_time_days",
    ordering_cost: float = 500.0,      # 默认每次订货固定成本
    holding_rate: float = 0.15,         # 默认年持有成本率 15%
    service_level: float = 0.95,
) -> pd.DataFrame:
    """
    对聚合数据执行完整的库存优化计算。

    为每个品类计算:
    - EOQ (最优订货量)
    - 安全库存
    - 补货点
    - 建议补货量

    同时对比「传统经验补货」(固定补货到月均 1.5 倍) 的效果。

    参数
    ----
    df_aggregated : pd.DataFrame
        聚合后的数据，需包含 category, month 和以下列。
    predicted_demand_col : str
        预测需求量列名（如无预测值，使用历史均值）。
    quantity_col : str
        历史销量列名。
    cost_col : str
        单位成本列名。
    lead_time_days_col : str
        交货周期（天）列名。
    ordering_cost : float
        每次订货固定成本 (S)。
    holding_rate : float
        年持有成本率。
    service_level : float
        目标服务水平。

    返回
    ----
    pd.DataFrame
        每个品类的库存优化建议表。
    """
    grouped = df_aggregated.groupby("category")

    results = []
    for cat, grp in grouped:
        # 历史需求统计
        demand_mean = grp[quantity_col].mean()
        demand_std = grp[quantity_col].std(ddof=1) if len(grp) > 1 else demand_mean * 0.3

        # 预测需求：取最后一个月
        if predicted_demand_col in grp.columns and grp[predicted_demand_col].notna().any():
            pred_demand = grp[predicted_demand_col].iloc[-1]
            if pd.isna(pred_demand) or pred_demand <= 0:
                pred_demand = demand_mean
        else:
            pred_demand = demand_mean

        # 单位成本
        unit_cost = grp[cost_col].mean() if cost_col in grp.columns else pred_demand * 0.5
        if pd.isna(unit_cost) or unit_cost <= 0:
            unit_cost = 10.0  # 默认值

        # 交货周期 (天 → 月)
        if lead_time_days_col in grp.columns:
            lead_time_days = grp[lead_time_days_col].mean()
            # 兜底：处理 Timestamp 或异常类型
        try:
            lead_time_days = float(lead_time_days)
        except (ValueError, TypeError):
            lead_time_days = 7.0
        if pd.isna(lead_time_days) or lead_time_days <= 0:
                lead_time_days = 7.0
        else:
            lead_time_days = 7.0
        lead_time_months = lead_time_days / 30.0

        # === EOQ ===
        eoq_qty = calculate_eoq(pred_demand, ordering_cost, unit_cost, holding_rate)

        # === 安全库存 ===
        ss = calculate_safety_stock(demand_std, lead_time_months, service_level)

        # === 补货点 ===
        rop = calculate_reorder_point(demand_mean, lead_time_months, ss)

        # === 传统经验补货: 固定倍数法 (1.5 × 月均需求) ===
        traditional_order = demand_mean * 1.5
        traditional_safety = demand_mean * 0.5  # 简单预留半月库存

        # === 补货建议 ===
        last_stock = grp["total_stock"].iloc[-1] if "total_stock" in grp.columns else pred_demand * 2
        optimal_replenish = max(0, eoq_qty - last_stock)  # 扣除现有库存后还需补多少

        results.append({
            "category": cat,
            "月均需求": round(float(demand_mean), 1),
            "需求标准差": round(float(demand_std), 1),
            "预测下月需求": round(float(pred_demand), 1),
            "单位成本(¥)": round(float(unit_cost), 2),
            "交货周期(天)": round(float(lead_time_days), 1),
            "EOQ最优订货量": eoq_qty,
            "安全库存(95%)": ss,
            "补货点": rop,
            "当前库存": round(float(last_stock), 1),
            "建议补货量": round(float(optimal_replenish), 1),
            # 传统方案对比
            "传统订货量(1.5x)": round(float(traditional_order), 1),
            "传统安全库存(0.5x)": round(float(traditional_safety), 1),
            "EOQvs传统_节约%": round(float((traditional_order - eoq_qty) / traditional_order * 100), 1)
            if traditional_order > 0 else 0,
        })

    df_eoq = pd.DataFrame(results)
    return df_eoq


def compare_manual_vs_eoq(df_eoq: pd.DataFrame) -> pd.DataFrame:
    """
    对比 EOQ 优化 vs 传统经验补货的总成本差异。

    总成本 = 订货成本 + 持有成本 + 缺货风险成本

    参数
    ----
    df_eoq : pd.DataFrame
        optimize_inventory() 的输出。

    返回
    ----
    pd.DataFrame
        成本对比表。
    """
    ordering_cost_per = 500  # 与 optimize_inventory 保持一致

    comparisons = []
    for _, row in df_eoq.iterrows():
        cat = row["category"]
        demand = row["预测下月需求"]
        unit_cost = row["单位成本(¥)"]
        holding_rate = 0.15 / 12  # 月持有率

        # === EOQ 方案成本 ===
        eoq_qty = row["EOQ最优订货量"]
        eoq_orders_per_month = demand / eoq_qty if eoq_qty > 0 else 1
        eoq_ordering_cost = eoq_orders_per_month * ordering_cost_per
        eoq_holding_cost = (eoq_qty / 2 + row["安全库存(95%)"]) * unit_cost * holding_rate
        eoq_total = eoq_ordering_cost + eoq_holding_cost

        # === 传统方案成本 ===
        trad_qty = row["传统订货量(1.5x)"]
        trad_orders_per_month = demand / trad_qty if trad_qty > 0 else 1
        trad_ordering_cost = trad_orders_per_month * ordering_cost_per
        trad_holding_cost = (trad_qty / 2 + row["传统安全库存(0.5x)"]) * unit_cost * holding_rate
        trad_total = trad_ordering_cost + trad_holding_cost

        comparisons.append({
            "category": cat,
            "EOQ方案_月总成本": round(float(eoq_total), 1),
            "传统方案_月总成本": round(float(trad_total), 1),
            "成本节约": round(float(trad_total - eoq_total), 1),
            "成本节约%": round(float((trad_total - eoq_total) / trad_total * 100), 1)
            if trad_total > 0 else 0,
        })

    return pd.DataFrame(comparisons)


if __name__ == "__main__":
    # 快速验证
    print("EOQ 示例计算:")
    eoq = calculate_eoq(demand_forecast=1000, ordering_cost=500, unit_cost=50, holding_rate=0.15)
    print(f"  月需求=1000, 订货成本=500, 单价=50 → EOQ={eoq}")

    ss = calculate_safety_stock(demand_std=200, lead_time_months=0.5, service_level=0.95)
    print(f"  需求标准差=200, 交货期=0.5月 → 安全库存={ss}")

    rop = calculate_reorder_point(avg_monthly_demand=1000, lead_time_months=0.5, safety_stock=ss)
    print(f"  月均需求=1000, 交货期=0.5月 → 补货点={rop}")
