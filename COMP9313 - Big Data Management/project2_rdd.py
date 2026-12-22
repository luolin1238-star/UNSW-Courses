from pyspark import SparkContext, SparkConf
from datetime import datetime
from decimal import Decimal, getcontext
import sys


getcontext().prec = 38

def parse_line(line):
    
    parts = line.split(",")
    cust = parts[2]
    dt = datetime.strptime(parts[1], "%d/%m/%Y")
    cat = parts[3]
    profit = Decimal(parts[4])
    return (cust, dt, cat, profit)

def teacher_str(d: Decimal) -> str:
    
    return str(float(d))

class Project2:
    def run(self, inputPath, outputPath, k):
        conf = SparkConf().setAppName("project2_rdd_teacher").setMaster("local")
        sc = SparkContext(conf=conf)

        lines = sc.textFile(inputPath)
        data = lines.map(parse_line)  # (cust, dt, cat, profit: Decimal)

     
        cust_min_day = data.map(lambda x: (x[0], x[1])) \
                           .reduceByKey(lambda a, b: a if a < b else b)

     
        cust_day_cat = data.map(lambda x: (x[0], (x[1], x[2], x[3])))  # (cust, (dt, cat, profit))
        first_types = cust_day_cat.join(cust_min_day) \
            .filter(lambda x: x[1][0][0] == x[1][1]) \
            .map(lambda x: (x[0], x[1][0][1])) \
            .distinct()  # (cust, first_type)

       
        first_types_set = first_types.groupByKey().mapValues(lambda it: set(it))  # (cust, {ft1,...})

   
        later_orders = cust_day_cat.join(cust_min_day) \
            .filter(lambda x: x[1][0][0] > x[1][1]) \
            .map(lambda x: (x[0], (x[1][0][1], x[1][0][2])))  # (cust, (later_type, profit: Decimal))

        
        pairs = first_types_set.join(later_orders) \
            .flatMap(lambda x: [((ft, x[1][1][0]), x[1][1][1]) for ft in x[1][0]])

    
        pair_profit = pairs.reduceByKey(lambda a, b: a + b)  # ((ft, lt), total: Decimal)

      
        num_distinct = pair_profit.map(lambda x: (x[0][0], x[0][1])) \
            .distinct() \
            .map(lambda x: (x[0], 1)) \
            .reduceByKey(lambda a, b: a + b)  # (ft, count)

       
        by_first = pair_profit.map(lambda x: (x[0][0], (x[0][1], x[1]))) \
            .groupByKey() \
            .mapValues(lambda it: sorted(list(it), key=lambda t: (-t[1], t[0])))

        k_val = int(k)
        topk = by_first.mapValues(lambda lst: lst[:k_val])  # (ft, [(lt, total: Decimal), ...])

        
        header_lines = num_distinct.map(lambda x: (x[0], 0, f"{x[0]}:{x[1]}"))
        item_lines = topk.flatMap(
            lambda x: [(x[0], 1, f"{lt} {teacher_str(total)}") for (lt, total) in x[1]]
        )

        all_lines = header_lines.union(item_lines) \
            .sortBy(lambda x: (x[0], x[1])) \
            .map(lambda x: x[2])

        all_lines.coalesce(1).saveAsTextFile(outputPath)
        sc.stop()

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: project2_rdd.py <input> <output> <k>")
        sys.exit(-1)
    Project2().run(sys.argv[1], sys.argv[2], sys.argv[3])
