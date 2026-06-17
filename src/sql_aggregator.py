"""
SQL 数据聚合模块
- 使用 SQLite 内存数据库
- 按品类 + 月份聚合销售数据
- 输出可用于建模的 DataFrame
"""

import pandas as pd
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def create_sales_db(df: pd.DataFrame, table_name: str = "sales") -> sqlite3.Connection:
    """
    将 DataFrame 加载到 SQLite 内存数据库。

    参数
    ----
    df : pd.DataFrame
        清洗后的原始销售数据。
    table_name : str
        数据库表名。

    返回
    ----
    sqlite3.Connection
        数据库连接对象。
    """
    conn = sqlite3.connect(":memory:")
    df.to_sql(table_name, conn, index=False, if_exists="replace")
    print(f"✅ 表 `{table_name}` 已创建，{len(df):,} 行导入 SQLite")
    return conn


def discover_columns(conn: sqlite3.Connection, table: str = "sales") -> list:
    """列出表的所有列名，方便后续调整 SQL 查询。"""
    cursor = conn.execute(f"PRAGMA table_info({table})")
    return [row[1] for row in cursor.fetchall()]


def aggregate_by_category_month(
    df: pd.DataFrame,
    date_col: str = None,
    category_col: str = None,
    quantity_col: str = None,
    revenue_col: str = None,
    cost_col: str = None,
    stock_col: str = None,
    lead_time_col: str = None,
) -> pd.DataFrame:
    """
    智能聚合：尝试自动检测列名，按品类+月份聚合。

    如果自动检测失败，会使用内置的列名映射表。

    参数
    ----
    df : pd.DataFrame
        原始数据。
    date_col, category_col, ... : str
        可手动指定列名；为 None 则自动检测。

    返回
    ----
    pd.DataFrame
        聚合后的数据，包含 Category, Month, Total_Qty, Total_Revenue,
        Avg_Cost, Total_Stock, Avg_Lead_Time。
    """
    cols = df.columns.str.lower()

    # === 列名自动检测映射 ===
    def find_col(keywords: list) -> str:
        """根据关键词列表查找匹配的列名。"""
        for kw in keywords:
            matches = [c for c in df.columns if kw in c.lower()]
            if matches:
                return matches[0]
        return None

    _date = date_col or find_col(["date", "order_date", "sale_date", "transaction_date"])
    _cat = category_col or find_col(["category", "product_category", "cat"])
    _qty = quantity_col or find_col(["quantity", "qty", "units", "volume", "demand"])
    _rev = revenue_col or find_col(["revenue", "sales", "selling", "total"])
    _cost = cost_col or find_col(["cost_price", "cost", "purchase_price", "unit_cost"])
    _stock = stock_col or find_col(["stock_on_hand", "stock", "inventory", "on_hand"])
    _lead = lead_time_col or find_col(["lead_time", "leadtime", "delivery"])

    # 确认找到的列
    print("=" * 50)
    print("🔍 列名检测结果")
    print(f"  日期列:    {_date or '❌ 未找到'}")
    print(f"  品类列:    {_cat or '❌ 未找到'}")
    print(f"  销量列:    {_qty or '❌ 未找到'}")
    print(f"  收入列:    {_rev or '❌ 未找到（将用销量替代）'}")
    print(f"  成本列:    {_cost or '⚠️  未找到（EOQ 将用估算值）'}")
    print(f"  库存列:    {_stock or '⚠️  未找到'}")
    print(f"  交货期列:  {_lead or '⚠️  未找到（将用默认值）'}")
    print("=" * 50)

    if not _date:
        raise ValueError("未找到日期列，请手动指定 date_col 参数")
    if not _cat:
        raise ValueError("未找到品类列，请手动指定 category_col 参数")

    # 确保日期为 datetime
    df[_date] = pd.to_datetime(df[_date])

    # 提取月份 (1-12)
    df["_month"] = df[_date].dt.month
    df["_month_name"] = df[_date].dt.strftime("%m月")

    # 构建聚合字典
    agg_dict = {}
    if _qty:
        agg_dict[_qty] = "sum"
    if _rev:
        agg_dict[_rev] = "sum"
    if _cost:
        agg_dict[_cost] = "mean"
    if _stock:
        agg_dict[_stock] = "sum"
    if _lead:
        agg_dict[_lead] = "mean"

    if not agg_dict:
        raise ValueError("至少需要一个数值列（quantity/revenue 等）")

    # 按品类 + 月份聚合
    grouped = df.groupby([_cat, "_month", "_month_name"], as_index=False).agg(agg_dict)

    # 标准化列名
    rename_map = {}
    if _qty:
        rename_map[_qty] = "total_quantity"
    if _rev:
        rename_map[_rev] = "total_revenue"
    if _cost:
        rename_map[_cost] = "avg_cost"
    if _stock:
        rename_map[_stock] = "total_stock"
    if _lead:
        rename_map[_lead] = "avg_lead_time_days"

    grouped = grouped.rename(columns={_cat: "category", "_month": "month", "_month_name": "month_name", **rename_map})

    # 排序
    grouped = grouped.sort_values(["category", "month"]).reset_index(drop=True)

    # 如果没有收入列但有销量列，补充收入为销量 * 估算价格
    if "total_revenue" not in grouped.columns and "total_quantity" in grouped.columns:
        grouped["total_revenue"] = grouped["total_quantity"] * grouped.get("avg_cost", 10)
        print("💡 total_revenue 由 total_quantity × avg_cost 估算")

    print(f"\n✅ 聚合完成: {grouped['category'].nunique()} 个品类 × {grouped['month'].nunique()} 个月 = {len(grouped)} 行")
    print(f"📊 列: {list(grouped.columns)}")

    return grouped


def run_sql_query(conn: sqlite3.Connection, query: str) -> pd.DataFrame:
    """
    执行自定义 SQL 查询并返回 DataFrame。

    参数
    ----
    conn : sqlite3.Connection
        SQLite 连接。
    query : str
        SQL 查询语句。

    返回
    ----
    pd.DataFrame
        查询结果。
    """
    return pd.read_sql_query(query, conn)


def save_aggregated(df: pd.DataFrame, filename: str = "aggregated_sales.csv") -> Path:
    """保存聚合结果到 data/processed/。"""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / filename
    df.to_csv(path, index=False)
    print(f"💾 聚合数据已保存: {path}")
    return path


def load_aggregated(filename: str = "aggregated_sales.csv") -> pd.DataFrame:
    """加载已保存的聚合数据。"""
    path = PROCESSED_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"聚合数据文件不存在: {path}\n请先运行 aggregate_by_category_month()")
    return pd.read_csv(path)
