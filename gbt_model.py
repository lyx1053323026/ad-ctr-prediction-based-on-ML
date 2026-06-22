"""
梯度提升树（GBDT/Gradient Boosting Trees）模型 —— 广告点击率（CTR）预测

本脚本独立运行，使用 PySpark MLlib 训练梯度提升树分类器：
  - 调用 preprocessing 模块完成数据准备
  - 训练 GBTClassifier（maxIter=10）
  - 使用 CrossValidator + ParamGridBuilder 进行超参数调优（5 折交叉验证）
  - 输出最佳模型的训练集与测试集 AUC
  - 输出最佳超参数组合

用法:
    python gbt_model.py
    或在 Databricks Notebook 中直接运行
"""

from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from pyspark.sql.functions import countDistinct, col

from preprocessing import preprocess


def main():
    # ---------- 获取 SparkSession ----------
    try:
        spark  # noqa: F821
    except NameError:
        from pyspark.sql import SparkSession
        spark = SparkSession.builder.appName("GBT_CTR_Prediction").getOrCreate()

    # ---------- 1. 数据预处理 ----------
    print("=" * 60)
    print("阶段 1：数据预处理")
    print("=" * 60)
    train_processed, test_processed = preprocess(spark)

    # ---------- 2. 训练基础 GBT 模型（默认超参数） ----------
    print("\n" + "=" * 60)
    print("阶段 2：训练基础 GBT 模型（默认超参数）")
    print("=" * 60)

    gbt = GBTClassifier(
        featuresCol="features",
        labelCol="label",
        maxIter=10,
        maxDepth=5,
        seed=42
    )
    print(f"[GBT] 基础模型超参数: maxIter={gbt.getMaxIter()}, "
          f"maxDepth={gbt.getMaxDepth()}")

    gbt_model = gbt.fit(train_processed)
    print("[GBT] 基础模型训练完成")

    # 测试集预测
    predictions = gbt_model.transform(test_processed)
    print("[GBT] 测试集预测分布：")
    predictions.agg(countDistinct(col("prediction")).alias("unique_predictions")).show()
    predictions.groupBy("prediction").count().show()

    # 评估
    evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )
    base_test_auc = evaluator.evaluate(predictions)
    base_train_predictions = gbt_model.transform(train_processed)
    base_train_auc = evaluator.evaluate(base_train_predictions)
    print(f"[GBT] 基础模型 — 训练集 AUC: {base_train_auc:.6f}")
    print(f"[GBT] 基础模型 — 测试集 AUC: {base_test_auc:.6f}")

    # ---------- 3. 超参数调优（交叉验证） ----------
    print("\n" + "=" * 60)
    print("阶段 3：超参数调优（5-Fold Cross-Validation）")
    print("=" * 60)

    param_grid = (
        ParamGridBuilder()
        .addGrid(gbt.maxDepth, [2, 4, 6])
        .addGrid(gbt.maxBins, [20, 60])
        .addGrid(gbt.maxIter, [10, 20])
        .build()
    )
    print(f"[GBT] 搜索空间: maxDepth ∈ {{2, 4, 6}}, "
          f"maxBins ∈ {{20, 60}}, maxIter ∈ {{10, 20}}")
    print(f"[GBT] 共 {len(param_grid)} 组超参数组合，每组进行 5 折交叉验证")

    cv = CrossValidator(
        estimator=gbt,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        numFolds=5,
        seed=42
    )

    cv_model = cv.fit(train_processed)
    print("[GBT] 交叉验证完成")

    # ---------- 4. 最佳模型评估 ----------
    print("\n" + "=" * 60)
    print("阶段 4：最佳模型评估")
    print("=" * 60)

    best_model = cv_model.bestModel
    best_params = cv_model.getEstimatorParamMaps()[
        cv_model.avgMetrics.index(max(cv_model.avgMetrics))
    ]
    print(f"[GBT] 最佳超参数:")
    for param, value in best_params.items():
        print(f"  {param.name}: {value}")
    print(f"[GBT] 最佳交叉验证 AUC: {max(cv_model.avgMetrics):.6f}")

    # 测试集预测
    cv_predictions = cv_model.transform(test_processed)
    cv_test_auc = evaluator.evaluate(cv_predictions)
    print(f"[GBT] 最佳模型 — 测试集 AUC: {cv_test_auc:.6f}")

    # 训练集预测
    cv_train_predictions = cv_model.transform(train_processed)
    cv_train_auc = evaluator.evaluate(cv_train_predictions)
    print(f"[GBT] 最佳模型 — 训练集 AUC: {cv_train_auc:.6f}")

    # ---------- 5. 特征重要性 ----------
    print("\n" + "=" * 60)
    print("阶段 5：特征重要性")
    print("=" * 60)
    importances = best_model.featureImportances
    print(f"[GBT] 特征重要性向量: {importances}")

    feature_names = (
        [c + "classVec" for c in
         ["final_gender_code", "age_level", "shopping_level", "occupation"]]
        + ["avg_price"]
    )
    importance_list = importances.toArray()
    print("\n[GBT] 特征重要性排名：")
    ranked = sorted(
        zip(feature_names, importance_list),
        key=lambda x: x[1], reverse=True
    )
    for rank, (name, imp) in enumerate(ranked, 1):
        print(f"  {rank}. {name}: {imp:.6f}")

    # ---------- 汇总 ----------
    print("\n" + "=" * 60)
    print("梯度提升树（GBDT）模型训练与评估完成")
    print(f"  基础模型 — 训练集 AUC: {base_train_auc:.6f}")
    print(f"  基础模型 — 测试集 AUC: {base_test_auc:.6f}")
    print(f"  最佳模型 — 训练集 AUC: {cv_train_auc:.6f}")
    print(f"  最佳模型 — 测试集 AUC: {cv_test_auc:.6f}")
    print("=" * 60)

    return gbt_model, cv_model, cv_train_auc, cv_test_auc


if __name__ == "__main__":
    gbt_model, cv_model, train_auc, test_auc = main()
