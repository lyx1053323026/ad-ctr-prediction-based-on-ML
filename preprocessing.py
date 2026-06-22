"""
数据预处理模块 —— 广告点击率（CTR）预测

本模块封装了所有四个模型共用的数据预处理流水线：
  1. 数据加载与合并
  2. 数据清洗（删除冗余/无用列）
  3. 类别不平衡处理（过采样）
  4. 训练集/测试集划分（按时间）
  5. 特征工程（聚合价格 + StringIndexer + OneHotEncoder + VectorAssembler）

输出：处理完毕的 train_processed 和 test_processed DataFrame（含 label 和 features 列）
"""

from functools import reduce
from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col, countDistinct, explode, array, lit, isnan, when, count
)
from pyspark.ml.feature import (
    OneHotEncoderEstimator, StringIndexer, VectorAssembler
)
from pyspark.ml import Pipeline


# ---------------------------------------------------------------------------
# 1. 数据加载
# ---------------------------------------------------------------------------

def load_data(spark, data_path="/FileStore/tables/merge_data_10k_4.csv", num_splits=5):
    """读取并合并多个 CSV 分片，返回合并后的 DataFrame"""
    dfs = []
    for _ in range(num_splits):
        df = (
            spark.read.format("csv")
            .option("inferSchema", True)
            .option("header", True)
            .option("sep", ",")
            .load(data_path)
        )
        dfs.append(df)

    data = reduce(DataFrame.unionAll, dfs)
    print(f"[load_data] 合并完成，样本数: {data.count()}, 特征数: {len(data.columns)}")
    return data


# ---------------------------------------------------------------------------
# 2. 数据清洗
# ---------------------------------------------------------------------------

def clean_data(data):
    """删除冗余/高基数/高缺失率列"""

    # userid 与 user 重复
    data = data.drop("userid")

    # behavior 表中的列 —— 仅做 CTR 预测时不需要
    for col_name in ["cate", "num", "btag"]:
        data = data.drop(data[col_name])

    # 无关变量
    for col_name in ["cms_segid", "cms_group_id", "customer", "ad_brand", "nonclk"]:
        data = data.drop(data[col_name])

    # campaign_id —— 类别过多（基数过高），无法有效编码
    n_campaigns = data.agg(countDistinct(col("campaign_id")).alias("count")).collect()[0]["count"]
    print(f"[clean_data] campaign_id 基数: {n_campaigns}，过多样删除")
    data = data.drop(data["campaign_id"])

    # adgroup_id —— 同理
    n_adgroups = data.agg(countDistinct(col("adgroup_id")).alias("count")).collect()[0]["count"]
    print(f"[clean_data] adgroup_id 基数: {n_adgroups}，过多样删除")
    data = data.drop(data["adgroup_id"])

    # pvalue_level & new_user_class_level_ —— 空值过多
    null_counts = data.select(
        [count(when(isnan(c) | col(c).isNull(), c)).alias(c) for c in data.columns]
    )
    print("[clean_data] 空值统计：")
    null_counts.show()
    data = data.drop(data["pvalue_level"])
    data = data.drop(data["new_user_class_level_"])

    print(f"[clean_data] 清洗完成，剩余样本数: {data.count()}, 特征数: {len(data.columns)}")
    return data


# ---------------------------------------------------------------------------
# 3. 类别不平衡处理（过采样）
# ---------------------------------------------------------------------------

def oversample(data, label_col="clk"):
    """对少数类进行复制以匹配多数类样本数"""
    class_counts = data.groupBy(label_col).count().toPandas()
    print(f"[oversample] 原始类别分布:\n{class_counts}")

    major_df = data.filter(col(label_col) == 0)
    minor_df = data.filter(col(label_col) == 1)
    ratio = int(major_df.count() / minor_df.count())
    print(f"[oversample] 多数类/少数类 比例: {ratio}")

    # 复制少数类
    oversampled_df = minor_df.withColumn(
        "dummy", explode(array([lit(x) for x in range(ratio)]))
    ).drop("dummy")

    combined_df = major_df.unionAll(oversampled_df)
    print("[oversample] 过采样后类别分布：")
    combined_df.groupBy(label_col).count().show()
    return combined_df


# ---------------------------------------------------------------------------
# 4. 训练/测试集划分（按时间）
# ---------------------------------------------------------------------------

def split_by_time(data, split_date="2017-05-12"):
    """
    基于 ad_time_stamp 列按时间切分训练/测试集。
    训练集：<= split_date（前 7 天）
    测试集：>  split_date
    """
    data.createOrReplaceTempView("_temp_data")
    spark = data.sql_ctx.sparkSession

    train = spark.sql(f"""
        SELECT *
        FROM _temp_data
        WHERE FROM_UNIXTIME(ad_time_stamp) <= '{split_date}'
    """)
    train = train.drop(train["ad_time_stamp"])
    print(f"[split] 训练集大小: {train.count()}, 特征数: {len(train.columns)}")

    test = spark.sql(f"""
        SELECT *
        FROM _temp_data
        WHERE FROM_UNIXTIME(ad_time_stamp) > '{split_date}'
    """)
    test = test.drop(test["ad_time_stamp"])
    print(f"[split] 测试集大小: {test.count()}, 特征数: {len(test.columns)}")

    return train, test


# ---------------------------------------------------------------------------
# 5. 特征工程
# ---------------------------------------------------------------------------

def add_avg_price(df, spark):
    """
    为每个 (user, ad_cate_id) 组合计算 price 的均值，并 JOIN 回原 DataFrame，
    随后删除原始 price 列并去重。
    """
    df.createOrReplaceTempView("_df")
    avg_price_df = spark.sql("""
        SELECT user, ad_cate_id, AVG(price) AS avg_price
        FROM _df
        GROUP BY user, ad_cate_id
        ORDER BY user, ad_cate_id
    """)
    df = df.drop(df["price"])
    df = df.drop_duplicates()
    df.createOrReplaceTempView("_df_dedup")

    merged = spark.sql("""
        SELECT _df_dedup.*, _avg.avg_price
        FROM _df_dedup
        INNER JOIN {avg_table} _avg
          ON _df_dedup.user = _avg.user
         AND _df_dedup.ad_cate_id = _avg.ad_cate_id
        ORDER BY _df_dedup.user, _df_dedup.ad_cate_id
    """.replace("{avg_table}", "_avg"))

    # 为 avg_price_df 建临时视图供 SQL 使用
    avg_price_df.createOrReplaceTempView("_avg")

    merged = spark.sql("""
        SELECT _df_dedup.*, _avg.avg_price
        FROM _df_dedup
        INNER JOIN _avg
          ON _df_dedup.user = _avg.user
         AND _df_dedup.ad_cate_id = _avg.ad_cate_id
        ORDER BY _df_dedup.user, _df_dedup.ad_cate_id
    """)
    print(f"[add_avg_price] 合并后样本数: {merged.count()}, 特征数: {len(merged.columns)}")
    return merged


def build_pipeline(categorical_cols=None, numeric_cols=None, label_col="clk"):
    """
    构建 Spark ML Pipeline（StringIndexer → OneHotEncoder → VectorAssembler）。

    返回 Pipeline 对象，需分别对 train/test 进行 fit + transform。
    注意：测试集上应使用训练集拟合出的 PipelineModel（复用映射），
          本函数仅返回未拟合的 Pipeline，调用方自行决定拟合在哪个数据集上。
    """
    if categorical_cols is None:
        categorical_cols = ["final_gender_code", "age_level", "shopping_level", "occupation"]
    if numeric_cols is None:
        numeric_cols = ["avg_price"]

    stages = []

    for cat_col in categorical_cols:
        indexer = StringIndexer(
            inputCol=cat_col, outputCol=cat_col + "Index"
        ).setHandleInvalid("keep")
        encoder = OneHotEncoderEstimator(
            inputCols=[indexer.getOutputCol()],
            outputCols=[cat_col + "classVec"]
        )
        stages += [indexer, encoder]

    label_indexer = StringIndexer(inputCol=label_col, outputCol="label")
    stages += [label_indexer]

    assembler_inputs = [c + "classVec" for c in categorical_cols] + numeric_cols
    assembler = VectorAssembler(inputCols=assembler_inputs, outputCol="features")
    stages += [assembler]

    pipeline = Pipeline(stages=stages)
    return pipeline


# ---------------------------------------------------------------------------
# 6. 主入口：一键完成所有预处理
# ---------------------------------------------------------------------------

def preprocess(spark, data_path="/FileStore/tables/merge_data_10k_4.csv",
               split_date="2017-05-12"):
    """
    执行完整的数据预处理流水线，返回：
      - train_processed: 训练集（含 label 和 features）
      - test_processed:  测试集（含 label 和 features）

    用法:
        from preprocessing import preprocess
        train_processed, test_processed = preprocess(spark)
    """
    # 1. 加载
    data = load_data(spark, data_path)

    # 2. 清洗
    data = clean_data(data)

    # 3. 过采样
    data = oversample(data)

    # 4. 按时间划分
    train, test = split_by_time(data, split_date)

    # 5. 聚合平均价格
    train_merged = add_avg_price(train, spark)
    test_merged = add_avg_price(test, spark)

    # 6. 特征工程 Pipeline（在训练集上拟合，测试集上复用）
    pipeline = build_pipeline()
    pipeline_model = pipeline.fit(train_merged)

    train_processed = pipeline_model.transform(train_merged)
    test_processed = pipeline_model.transform(test_merged)

    # 仅保留必要列
    keep_cols = ["label", "features"] + train_merged.columns
    train_processed = train_processed.select(keep_cols)
    test_processed = test_processed.select(keep_cols)

    print(f"[preprocess] 训练集处理后: {train_processed.count()} 行")
    print(f"[preprocess] 测试集处理后: {test_processed.count()} 行")
    train_processed.printSchema()

    return train_processed, test_processed
