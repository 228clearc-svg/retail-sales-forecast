"""
数据加载模块
- 从 Kaggle 下载 Retail FMCG Sales Dataset (2024)
- 数据清洗、类型转换、缺失值处理
- 保存到 data/raw/ 和 data/processed/
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path

# === 路径配置 ===
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Kaggle 数据集路径
DATASET_PATH = "arannayavadebnath/retail-fmcg-sales-dataset-2024"


def download_dataset(force: bool = False) -> pd.DataFrame:
    """
    获取 FMCG 零售数据集。

    优先级:
    1. 本地 CSV 缓存 (data/raw/fmcg_retail_sales_2024.csv)
    2. Kaggle API 自动下载

    如果 Kaggle 网络不通，请手动下载 CSV 放到 data/raw/ 目录下。

    参数
    ----
    force : bool
        如果为 True，强制重新下载，忽略本地缓存。

    返回
    ----
    pd.DataFrame
        原始数据的 DataFrame。
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RAW_DIR / "fmcg_retail_sales_2024.csv"

    # 1. 优先使用本地缓存
    if csv_path.exists() and not force:
        print(f"📂 找到本地文件: {csv_path}")
        print(f"   文件大小: {csv_path.stat().st_size / 1024:.0f} KB")
        return pd.read_csv(csv_path)

    # 2. 尝试 Kaggle API 下载
    print(f"⬇️  尝试从 Kaggle 下载数据集...")
    print(f"   如果失败，请手动下载 CSV 放到:")
    print(f"   {csv_path}")
    print()

    try:
        import kagglehub
        download_path = kagglehub.dataset_download(DATASET_PATH)
        print(f"✅ 下载完成: {download_path}")

        # 定位 CSV 文件
        import glob
        csv_files = list(glob.glob(os.path.join(download_path, "*.csv")))
        if not csv_files:
            raise FileNotFoundError(f"下载目录中未找到 CSV 文件: {download_path}")

        source_csv = csv_files[0]
        df = pd.read_csv(source_csv)

        # 缓存到本地
        df.to_csv(csv_path, index=False)
        print(f"💾 已保存到: {csv_path}")
        return df

    except Exception as e:
        print(f"❌ Kaggle 下载失败: {e}")
        print()
        print("=" * 55)
        print("📋 手动下载步骤:")
        print("=" * 55)
        print("1. 浏览器打开:")
        print("   https://www.kaggle.com/datasets/arannayavadebnath/retail-fmcg-sales-dataset-2024")
        print()
        print("2. 点击 Download 按钮，下载 fmcg_retail_sales_2024.csv")
        print()
        print("3. 将文件放到:")
        print(f"   {csv_path}")
        print()
        print("4. 重新运行本单元格")
        print("=" * 55)
        raise FileNotFoundError(
            f"\n请手动下载数据集并放到:\n  {csv_path}\n"
            f"下载地址: https://www.kaggle.com/datasets/arannayavadebnath/retail-fmcg-sales-dataset-2024"
        )


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    清洗数据：
    - 标准化列名（小写 + 下划线）
    - 日期列转换
    - 数值列类型修正
    - 缺失值处理

    参数
    ----
    df : pd.DataFrame
        原始 DataFrame。

    返回
    ----
    pd.DataFrame
        清洗后的 DataFrame。
    """
    df = df.copy()

    # 1. 列名标准化
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("-", "_")
        .str.replace("(", "")
        .str.replace(")", "")
    )

    print(f"📋 列名: {list(df.columns)}")

    # 2. 自动检测日期列并转换
    # 只匹配真正的日期列，排除 lead_time_days 这类含 time 的数字列
    date_candidates = [
        c for c in df.columns
        if ("date" in c.lower() or "time" in c.lower())
        and "lead" not in c.lower()  # lead_time_days 不是日期！
    ]
    for col in date_candidates:
        try:
            df[col] = pd.to_datetime(df[col], dayfirst=False)
            print(f"📅 日期列已转换: {col}")
        except Exception:
            pass  # 不是日期列则跳过

    # 3. 数值列清洗
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 4. 缺失值报告
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        print(f"⚠️  缺失值统计:\n{missing}")
        # 数值列填中位数
        for col in missing.index:
            if col in numeric_cols:
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna("Unknown")
    else:
        print("✅ 无缺失值")

    # 5. 去除重复行
    dupes = df.duplicated().sum()
    if dupes > 0:
        df = df.drop_duplicates()
        print(f"🗑️  去除重复行: {dupes}")

    return df


def load_and_clean(force_download: bool = False) -> pd.DataFrame:
    """
    一键下载 + 清洗，返回干净数据。

    参数
    ----
    force_download : bool
        是否强制重新下载。

    返回
    ----
    pd.DataFrame
        清洗后的数据。
    """
    df_raw = download_dataset(force=force_download)
    df_clean = clean_dataset(df_raw)

    # 保存清洗后数据
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean_path = PROCESSED_DIR / "fmcg_sales_clean.csv"
    df_clean.to_csv(clean_path, index=False)
    print(f"💾 清洗数据已保存: {clean_path}")

    return df_clean


def get_data_summary(df: pd.DataFrame) -> dict:
    """
    返回数据集摘要信息。

    返回
    ----
    dict
        包含行数、列数、列类型、基本统计等信息。
    """
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "dtypes": df.dtypes.to_dict(),
        "date_range": (
            f"{df.select_dtypes(include=['datetime64']).min().min()} ~ "
            f"{df.select_dtypes(include=['datetime64']).max().max()}"
            if len(df.select_dtypes(include=['datetime64']).columns) > 0
            else "无日期列"
        ),
        "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024**2,
    }


if __name__ == "__main__":
    # 直接运行此模块时，执行下载+清洗并打印摘要
    df = load_and_clean()
    summary = get_data_summary(df)
    print("\n" + "=" * 50)
    print("📊 数据集摘要")
    print("=" * 50)
    for k, v in summary.items():
        if k != "dtypes":
            print(f"  {k}: {v}")
    print(f"\n前 5 行:\n{df.head()}")
