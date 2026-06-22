"""
随机森林（Random Forest）模型 —— 广告点击率（CTR）预测

本脚本独立运行，使用 PySpark MLlib 训练随机森林分类器：
  - 调用 preprocessing 模块完成数据准备
  - 训练 RandomForestClassifier
  - 输出训练集与测试集 AUC
  - 输出特征重要性排名与预测分布

用法:
    python rf_model.py
    或在 Databricks Notebook 中直接运行
"""

from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql.functions import countDistinct, col

from preprocessing import preprocess


def main():
    # ---------- 获取 SparkSession ----------
    try:
        spark  # noqa: F821
    except NameError:
        from pyspark.sql import SparkSession
        spark = SparkSession.builder.appName("RF_CTR_Prediction").getOrCreate()

    # ---------- 1. 数据预处理 ----------
    print("=" * 60)
    print("阶段 1：数据预处理")
    print("=" * 60)
    train_processed, test_processed = preprocess(spark)

    # ---------- 2. 训练随机森林模型 ----------
    print("\n" + "=" * 60)
    print("阶段 2：训练随机森林模型")
    print("=" * 60)

    rf = RandomForestClassifier(
        featuresCol="features",
        labelCol="label",
        numTrees=20,
        maxDepth=5,
        impurity="gini",
        seed=42,
        featureSubsetStrategy="auto"
    )
    print(f"[RF] 模型超参数: numTrees={rf.getNumTrees()}, "
          f"maxDepth={rf.getMaxDepth()}, "
          f"impurity={rf.getImpurity()}, "
          f"featureSubsetStrategy={rf.getFeatureSubsetStrategy()}")

    rf_model = rf.fit(train_processed)
    print("[RF] 模型训练完成")

    # ---------- 3. 评估 ----------
    print("\n" + "=" * 60)
    print("阶段 3：评估")
    print("=" * 60)

    # 测试集预测
    predictions = rf_model.transform(test_processed)

    # 预测分布 —— 检查各类预测数量
    print("[RF] 测试集预测分布（不同预测值的数量）：")
    predictions.agg(countDistinct(col("prediction")).alias("unique_predictions")).show()
    predictions.groupBy("prediction").count().show()

    # 测试集 AUC
    evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )
    test_auc = evaluator.evaluate(predictions)
    print(f"[RF] 测试集 AUC (areaUnderROC): {test_auc:.6f}")

    # 训练集 AUC
    train_predictions = rf_model.transform(train_processed)
    train_auc = evaluator.evaluate(train_predictions)
    print(f"[RF] 训练集 AUC (areaUnderROC): {train_auc:.6f}")

    # ---------- 4. 特征重要性 ----------
    print("\n" + "=" * 60)
    print("阶段 4：特征重要性")
    print("=" * 60)
    importances = rf_model.featureImportances
    print(f"[RF] 特征重要性向量: {importances}")

    # 如果有类别特征名称，尝试对应输出
    feature_names = (
        [c + "classVec" for c in
         ["final_gender_code", "age_level", "shopping_level", "occupation"]]
        + ["avg_price"]
    )
    importance_list = importances.toArray()
    print("\n[RF] 特征重要性排名：")
    ranked = sorted(
        zip(feature_names, importance_list),
        key=lambda x: x[1], reverse=True
    )
    for rank, (name, imp) in enumerate(ranked, 1):
        print(f"  {rank}. {name}: {imp:.6f}")

    # ---------- 汇总 ----------
    print("\n" + "=" * 60)
    print("随机森林模型训练与评估完成")
    print(f"  训练集 AUC: {train_auc:.6f}")
    print(f"  测试集 AUC: {test_auc:.6f}")
    print(f"  树的数量:   {rf_model.getNumTrees}")
    print("=" * 60)

    return rf_model, train_auc, test_auc


if __name__ == "__main__":
    rf_model, train_auc, test_auc = main()
