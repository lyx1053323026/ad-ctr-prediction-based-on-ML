"""
决策树（Decision Tree）模型 —— 广告点击率（CTR）预测

本脚本独立运行，使用 PySpark MLlib 训练决策树分类器：
  - 调用 preprocessing 模块完成数据准备
  - 训练 DecisionTreeClassifier（maxDepth=3）
  - 输出训练集与测试集 AUC
  - 输出特征重要性排名

用法:
    python dt_model.py
    或在 Databricks Notebook 中直接运行
"""

from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql.functions import countDistinct, col

from preprocessing import preprocess


def main():
    # ---------- 获取 SparkSession ----------
    try:
        spark  # noqa: F821
    except NameError:
        from pyspark.sql import SparkSession
        spark = SparkSession.builder.appName("DT_CTR_Prediction").getOrCreate()

    # ---------- 1. 数据预处理 ----------
    print("=" * 60)
    print("阶段 1：数据预处理")
    print("=" * 60)
    train_processed, test_processed = preprocess(spark)

    # ---------- 2. 训练决策树模型 ----------
    print("\n" + "=" * 60)
    print("阶段 2：训练决策树模型")
    print("=" * 60)

    dt = DecisionTreeClassifier(
        featuresCol="features",
        labelCol="label",
        maxDepth=3,
        impurity="gini",
        seed=42
    )
    print(f"[DT] 模型超参数: maxDepth={dt.getMaxDepth()}, "
          f"impurity={dt.getImpurity()}, "
          f"seed={dt.getSeed()}")

    dt_model = dt.fit(train_processed)
    print("[DT] 模型训练完成")

    # ---------- 3. 评估 ----------
    print("\n" + "=" * 60)
    print("阶段 3：评估")
    print("=" * 60)

    # 测试集预测
    predictions = dt_model.transform(test_processed)

    # 预测分布
    print("[DT] 测试集预测分布：")
    predictions.groupBy("prediction").count().show()

    # AUC
    evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )
    test_auc = evaluator.evaluate(predictions)
    print(f"[DT] 测试集 AUC (areaUnderROC): {test_auc:.6f}")

    # 训练集 AUC（使用训练集上预测）
    train_predictions = dt_model.transform(train_processed)
    train_auc = evaluator.evaluate(train_predictions)
    print(f"[DT] 训练集 AUC (areaUnderROC): {train_auc:.6f}")

    # ---------- 4. 特征重要性 ----------
    print("\n" + "=" * 60)
    print("阶段 4：特征重要性")
    print("=" * 60)
    importances = dt_model.featureImportances
    print(f"[DT] 特征重要性向量: {importances}")
    print(f"[DT] 决策树深度: {dt_model.depth}")
    print(f"[DT] 节点数: {dt_model.numNodes}")

    # ---------- 汇总 ----------
    print("\n" + "=" * 60)
    print("决策树模型训练与评估完成")
    print(f"  训练集 AUC: {train_auc:.6f}")
    print(f"  测试集 AUC: {test_auc:.6f}")
    print(f"  决策树深度: {dt_model.depth}")
    print(f"  节点总数:   {dt_model.numNodes}")
    print("=" * 60)

    return dt_model, train_auc, test_auc


if __name__ == "__main__":
    dt_model, train_auc, test_auc = main()
