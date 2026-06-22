# 广告点击率（CTR）预测

基于机器学习方法，在用户-广告类目粒度上预测广告点击率（Click-Through-Rate）。参考演示文稿：[Google Slides](https://docs.google.com/presentation/d/1bPIcwX8lUZLoGcVJVeiT4bYTSnznvrhjqSJ-daNgjMA/edit?usp=sharing)

---

## 数据集

[淘宝广告展示/点击数据 — 天池平台](https://tianchi.aliyun.com/dataset/dataDetail?dataId=56)

该数据集由阿里巴巴阿里妈妈提供，包含约 **114 万用户**在淘宝平台上的行为数据，共四张表：

| 表名 | 说明 | 主要字段 |
|------|------|----------|
| `raw_sample` | 原始训练样本 | 用户 ID、广告 ID、nonclk、clk、时间戳 |
| `ad_feature` | 广告基本信息 | 广告 ID、推广计划 ID、类目 ID、品牌 |
| `user_profile` | 用户画像 | 用户 ID、年龄、性别、购物等级、职业 |
| `raw_behavior_log` | 用户行为日志 | 用户 ID、btag、类目、品牌、时间戳 |

---

## 数据预处理

使用 BigQuery 从数据集中抽样 500 万用户，并将所有表合并为宽表。

---

## 探索性数据分析

<img src="eda.png" width="700px">

---

## 模型流程

<img src="model_process.png" width="700px">

本项目实现了以下四种分类模型，全部基于 **PySpark MLlib**（每个模型独立为一个 `.py` 文件）：

| 文件 | 模型 | 说明 |
|------|------|------|
| [lr_model.py](lr_model.py) | **逻辑回归** (Logistic Regression) | 线性分类器，输出 ROC 曲线和模型系数 |
| [dt_model.py](dt_model.py) | **决策树** (Decision Tree) | 树模型 (maxDepth=3)，输出特征重要性 |
| [rf_model.py](rf_model.py) | **随机森林** (Random Forest) | 集成树模型，输出特征重要性排名 |
| [gbt_model.py](gbt_model.py) | **梯度提升树** (GBDT) | 集成模型 + 交叉验证超参数调优 |

所有模型共用同一个预处理模块 [preprocessing.py](preprocessing.py)，实现了数据加载、清洗、类别不平衡过采样、按时间划分训练/测试集、特征工程（StringIndexer + OneHotEncoder + VectorAssembler）等完整流水线。

此外，本项目也参考了以下模型方案（未在代码中实现）：

- 基于 Scikit-learn 的逻辑回归与随机森林
- [Deep Interest Network (DIN)](https://arxiv.org/pdf/1706.06978.pdf) — 引入局部激活单元，使用户兴趣表示能根据候选广告自适应变化（KDD 2018）

---

## 环境要求

- **Python 3**
- **PySpark** — 分布式数据处理与 MLlib 模型训练
- **Matplotlib** — ROC 曲线可视化
- **Databricks**（可选）— 原 Notebook 运行环境；本地运行请自行创建 `SparkSession`

---

## 快速开始

```bash
# 1. 确保 PySpark 环境可用
pip install pyspark matplotlib

# 2. 将数据文件放置到指定路径（默认 /FileStore/tables/merge_data_10k_4.csv）
#    或在 preprocessing.py 中修改 data_path 参数

# 3. 运行任一模型
python lr_model.py      # 逻辑回归
python dt_model.py      # 决策树
python rf_model.py      # 随机森林
python gbt_model.py     # 梯度提升树
```
