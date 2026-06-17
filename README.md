# 🛒 零售销量预测与库存优化

基于时间序列与回归模型的零售销量预测及库存优化系统。

## 📋 项目概述

针对 Kaggle 零售企业历史销售数据，利用**时间序列分解**和**多元回归**对比不同预测方法的精度，并基于预测结果通过 **EOQ 模型**计算最优补货量与安全库存，最终输出可视化分析看板。

### 核心功能

| 模块 | 内容 |
|------|------|
| **SQL 聚合** | 按品类与月份聚合销售额、成本、库存 |
| **趋势分析** | Pandas 季节性分解 + 趋势分析 |
| **销量预测** | 移动平均 → 指数平滑 → ARIMA → 多元线性回归 |
| **残差诊断** | Jarque-Bera 正态性检验 + Durbin-Watson 自相关检验 |
| **库存优化** | EOQ 最优订货量 + 安全库存 + 补货点 |
| **可视化** | Matplotlib 5 张业务看板 |

## 📁 项目结构

```
retail-sales-forecast/
├── data/                              # 数据目录
│   ├── raw/                           # 原始 Kaggle 数据
│   └── processed/                     # 清洗后数据 + 聚合结果
├── notebooks/                         # Jupyter Notebooks (10 个)
│   ├── 01_environment_setup.ipynb     # 环境搭建 & 数据下载
│   ├── 02_sql_aggregation.ipynb       # SQL 聚合
│   ├── 03_eda_decomposition.ipynb     # 🎓 Pandas 教学
│   ├── 04_model_moving_average.ipynb  # 移动平均
│   ├── 05_model_exp_smoothing.ipynb   # 指数平滑
│   ├── 06_model_arima.ipynb           # ARIMA
│   ├── 07_model_linear_reg.ipynb      # 多元线性回归
│   ├── 08_residual_diagnostics.ipynb  # 残差诊断
│   ├── 09_eoq_optimization.ipynb      # EOQ 优化
│   └── 10_visualization.ipynb         # 🎓 Matplotlib 教学
├── src/                               # Python 源码
│   ├── data_loader.py                 # Kaggle 数据下载与清洗
│   ├── sql_aggregator.py              # SQLite 聚合查询
│   ├── models.py                      # 4 种预测模型
│   ├── diagnostics.py                 # 残差检验 (JB/DW)
│   ├── eoq.py                         # EOQ 库存优化算法
│   └── visualization.py               # Matplotlib 可视化函数
├── app/
│   └── streamlit_app.py               # Streamlit Web 应用
├── requirements.txt
└── README.md
```

## 🚀 快速开始

### 1. 安装依赖

```bash
cd retail-sales-forecast
pip install -r requirements.txt
```

### 2. 运行 Jupyter Notebook

```bash
jupyter notebook notebooks/
```

建议按 01 → 10 顺序运行。Notebook 03 和 10 是教学篇章。

### 3. 启动 Streamlit Web 应用

```bash
streamlit run app/streamlit_app.py
```

浏览器打开 `http://localhost:8501`。

## 📊 数据集

**[Retail FMCG Sales Dataset (2024)](https://www.kaggle.com/datasets/arannayavadebnath/retail-fmcg-sales-dataset-2024)**

- ~100,000 条交易，21 个字段
- 包含品类、成本、售价、库存、补货阈值、交货周期
- 2024 年日粒度数据，可聚合为月度

## 🛠 技术栈

| 层级 | 技术 |
|------|------|
| 语言 | Python 3.10+ |
| 数据 | Kaggle API, SQLite, pandas |
| 统计 | statsmodels (ARIMA, 季节性分解, JB/DW 检验) |
| 机器学习 | scikit-learn (多元线性回归) |
| 可视化 | matplotlib, seaborn |
| Web | Streamlit |

## 📐 核心公式

### 经济订货量 (EOQ)
$$EOQ = \sqrt{\frac{2 \times D \times S}{H}}$$

### 安全库存
$$SS = Z \times \sigma_d \times \sqrt{LT}$$

### 补货点
$$ROP = d \times LT + SS$$

## 📝 许可证

MIT License
