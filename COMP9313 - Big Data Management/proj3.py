import sys
import math
from pyspark import SparkConf, SparkContext
from pyspark.sql.session import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *

class proj3:
    def run(self, inputpathA, inputpathB, outputpath, d, s):
        
        d = float(d)
        s = float(s)

        conf = SparkConf().setAppName("proj3")
        sc = SparkContext.getOrCreate(conf)

        
        def parse_record(line):
            line = line.strip()
            if not line:
                return None
            rid, coord_str, terms_str = line.split('#')
            coord_str = coord_str.strip()[1:-1] 
            xs, ys = coord_str.split(',')
            x = float(xs)
            y = float(ys)
            terms = terms_str.strip().split()
            return (rid, x, y, terms)

        rddA_raw = sc.textFile(inputpathA).map(parse_record).filter(lambda x: x is not None)
        rddB_raw = sc.textFile(inputpathB).map(parse_record).filter(lambda x: x is not None)

        
        all_records = rddA_raw.union(rddB_raw)

        term_freq = (all_records
                     .flatMap(lambda r: [(t, 1) for t in set(r[3])])
                     .reduceByKey(lambda a, b: a + b))

        freq_list = term_freq.collect()
        
        freq_list_sorted = sorted(freq_list, key=lambda x: (x[1], x[0]))
        term2id = {term: idx for idx, (term, _) in enumerate(freq_list_sorted)}
        term2id_bc = sc.broadcast(term2id)

        
        def prepare_record(record):
            rid, x, y, terms = record
            uniq_terms = list(set(terms))
            mapping = term2id_bc.value
            ordered = sorted(uniq_terms, key=lambda t: mapping[t])
            return (rid, x, y, ordered)

        rddA = rddA_raw.map(prepare_record)
        rddB = rddB_raw.map(prepare_record)

        
        def add_prefix(record):
            rid, x, y, ordered = record
            l = len(ordered)
            if l == 0:
                prefix = []
            else:
                p = l - int(math.ceil(s * l)) + 1
                if p < 0:
                    p = 0
                if p > l:
                    p = l
                prefix = ordered[:p]
            return (rid, x, y, ordered, prefix)

        rddA_pref = rddA.map(add_prefix)
        rddB_pref = rddB.map(add_prefix)

      
        def point_to_cell(x, y):
            cx = int(x // d)
            cy = int(y // d)
            return (cx, cy)

       
        def gen_keys_A(rec):
            rid, x, y, ordered, prefix = rec
            cx, cy = point_to_cell(x, y)
            out = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    cell_id = f"{cx+dx}_{cy+dy}"
                    for t in prefix:
                        out.append(((cell_id, t), ('A', rid, x, y, ordered)))
            return out

        
        def gen_keys_B(rec):
            rid, x, y, ordered, prefix = rec
            cx, cy = point_to_cell(x, y)
            cell_id = f"{cx}_{cy}"
            out = []
            for t in prefix:
                out.append(((cell_id, t), ('B', rid, x, y, ordered)))
            return out

        indexedA = rddA_pref.flatMap(gen_keys_A)
        indexedB = rddB_pref.flatMap(gen_keys_B)

      
        joined = indexedA.join(indexedB)  # key: (cell, token)

        def make_candidate(kv):
            key, (ainfo, binfo) = kv
            tagA, aid, ax, ay, a_terms = ainfo
            tagB, bid, bx, by, b_terms = binfo
            return ((aid, bid), (ax, ay, a_terms, bx, by, b_terms))

        candidates = joined.map(make_candidate)

 
        unique_cands = candidates.reduceByKey(lambda v1, v2: v1)


        def verify_pair(kv):
            (aid, bid), (ax, ay, a_terms, bx, by, b_terms) = kv
            dx = ax - bx
            dy = ay - by
            dist = math.sqrt(dx * dx + dy * dy)
            if dist > d:
                return None

            setA = set(a_terms)
            setB = set(b_terms)
            if not setA and not setB:
                return None
            inter = len(setA & setB)
            union = len(setA | setB)
            if union == 0:
                return None
            jac = float(inter) / union
            if jac < s:
                return None

            return (aid, bid, dist, jac)

        verified = unique_cands.map(verify_pair).filter(lambda x: x is not None)

      
        def id_num(rid):
            # A0 / B10 -> 0 / 10
            return int(rid[1:])

        sorted_records = verified.sortBy(lambda r: (id_num(r[0]), id_num(r[1])))

        def format_line(r):
            aid, bid, dist, jac = r
            return "({0},{1}):{2:.6f},{3:.6f}".format(aid, bid, dist, jac)

        lines = sorted_records.map(format_line)
        lines.saveAsTextFile(outputpath)

        
if __name__ == '__main__':
    if len(sys.argv) != 6:
        print("Wrong arguments")
        sys.exit(-1)
    proj3().run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
