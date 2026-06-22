"""
逻辑回归（Logistic Regression）模型 —— 广告点击率（CTR）预测

本脚本独立运行，使用 PySpark MLlib 训练逻辑回归分类器：
  - 调用 preprocessing 模块完成数据准备
  - 训练 LogisticRegression（maxIter=10）
  - 输出 ROC 曲线图并保存为 lr_roc.png
  - 输出训练集与测试集 AUC

用法:
    python lr_model.py
    或在 Databricks Notebook 中直接运行
"""

import matplotlib.pyplot as plt
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

from preprocessing import preprocess


def main():
    # ---------- 获取 SparkSession ----------
    # Databricks 环境预置了 spark 对象；本地运行请自行创建
    try:
        spark  # noqa: F821
    except NameError:
        from pyspark.sql import SparkSession
        spark = SparkSession.builder.appName("LR_CTR_Prediction").getOrCreate()

    # ---------- 1. 数据预处理 ----------
    print("=" * 60)
    print("阶段 1：数据预处理")
    print("=" * 60)
    train_processed, test_processed = preprocess(spark)

    # ---------- 2. 训练逻辑回归模型 ----------
    print("\n" + "=" * 60)
    print("阶段 2：训练逻辑回归模型")
    print("=" * 60)

    lr = LogisticRegression(
        featuresCol="features",
        labelCol="label",
        maxIter=10,
        regParam=0.0,
        elasticNetParam=0.0,
        family="auto"
    )
    print(f"[LR] 模型超参数: maxIter={lr.getMaxIter()}, "
          f"regParam={lr.getRegParam()}, "
          f"elasticNetParam={lr.getElasticNetParam()}")

    lr_model = lr.fit(train_processed)
    print("[LR] 模型训练完成")

    # ---------- 3. 训练集评估 + ROC 曲线 ----------
    print("\n" + "=" * 60)
    print("阶段 3：评估")
    print("=" * 60)

    training_summary = lr_model.summary

    # ROC 曲线
    roc = training_summary.roc.toPandas()
    plt.figure(figsize=(8, 6))
    plt.plot(roc["FPR"], roc["TPR"], "b-", linewidth=2, label="LR (train)")
    plt.plot([0, 1], [0, 1], "r--", linewidth=1, label="Random Guess")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curve — Logistic Regression", fontsize=14)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig("lr_roc.png", dpi=150)
    plt.show()
    print("[LR] ROC 曲线已保存为 lr_roc.png")

    train_auc = training_summary.areaUnderROC
    print(f"[LR] 训练集 AUC (areaUnderROC): {train_auc:.6f}")

    # ---------- 4. 测试集评估 ----------
    predictions = lr_model.transform(test_processed)
    evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )
    test_auc = evaluator.evaluate(predictions)
    print(f"[LR] 测试集 AUC (areaUnderROC): {test_auc:.6f}")

    # ---------- 5. 输出模型系数 ----------
    print("\n" + "=" * 60)
    print("阶段 4：模型系数")
    print("=" * 60)
    print(f"[LR] 系数矩阵 (coefficientMatrix):\n{lr_model.coefficientMatrix}")
    print(f"[LR] 截距向量 (interceptVector): {lr_model.interceptVector}")

    # ---------- 汇总 ----------
    print("\n" + "=" * 60)
    print("逻辑回归模型训练与评估完成")
    print(f"  训练集 AUC: {train_auc:.6f}")
    print(f"  测试集 AUC: {test_auc:.6f}")
    print("=" * 60)

    return lr_model, train_auc, test_auc


if __name__ == "__main__":
    lr_model, train_auc, test_auc = main()
