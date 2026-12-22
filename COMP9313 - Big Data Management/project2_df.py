from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, ArrayType
from pyspark.sql.functions import (
    col, to_date, min as sf_min, sum as sf_sum, countDistinct,
    collect_list, struct, lit, udf, explode, array, concat as sconcat
)
import sys


def sort_and_topk(rows, k):
    rows = sorted(rows, key=lambda r: (-float(r['total_profit']), str(r['later_type'])))
    rows = rows[:int(k)]
    fmt = lambda v: format(float(v), ".16g")   
    return [f"{r['later_type']} {fmt(r['total_profit'])}" for r in rows]

def main(inputPath, outputPath, k):
    spark = SparkSession.builder.appName("project2_df_final").getOrCreate()
    
    spark.conf.set("spark.sql.shuffle.partitions", "1")

    
    schema = StructType([
        StructField("OrderID", StringType(), True),
        StructField("OrderDate", StringType(), True),
        StructField("CustomerID", StringType(), True),
        StructField("Category", StringType(), True),
        StructField("Profit", DoubleType(), True),
    ])
    df = spark.read.csv(inputPath, header=False, schema=schema)
    df = df.withColumn("od", to_date(col("OrderDate"), "d/M/yyyy"))

  
    first_day = df.groupBy("CustomerID").agg(sf_min("od").alias("first_day"))

    
    first_types = (
        df.join(first_day, "CustomerID")
          .where(col("od") == col("first_day"))
          .select(col("CustomerID"), col("Category").alias("first_type"))
          .distinct()
    )


    later = (
        df.join(first_day, "CustomerID")
          .where(col("od") > col("first_day"))
          .select(col("CustomerID"), col("Category").alias("later_type"), col("Profit"))
    )

  
    pair = first_types.join(later, "CustomerID").select("first_type", "later_type", "Profit")
    agg = pair.groupBy("first_type", "later_type").agg(sf_sum("Profit").alias("total_profit"))

   
    cnt = agg.groupBy("first_type").agg(countDistinct("later_type").alias("cnt"))

   
    items = (
        agg.groupBy("first_type")
           .agg(collect_list(struct(col("later_type"), col("total_profit"))).alias("items"))
           .join(cnt, "first_type")
    )
    topk_udf = udf(lambda rows, kk: sort_and_topk(rows, kk), ArrayType(StringType()))

    header = sconcat(col("first_type"), lit(":"), col("cnt"))
    combined = items.select(
        col("first_type"),
        sconcat(array(header), topk_udf(col("items"), lit(int(k)))).alias("lines")
    ).cache()

  
    group_names = [r["first_type"] for r in combined.select("first_type").distinct().collect()]
    group_names.sort()

    
    ordered = None
    for ft in group_names:
        df_ft = combined.where(col("first_type") == ft).select(explode(col("lines")).alias("line"))
        ordered = df_ft if ordered is None else ordered.unionByName(df_ft)

    ordered.coalesce(1).write.mode("overwrite").text(outputPath)
    spark.stop()

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: project2_df.py <input> <output> <k>"); sys.exit(-1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
