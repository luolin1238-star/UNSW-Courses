from mrjob.job import MRJob
from mrjob.step import MRStep
from mrjob.compat import jobconf_from_env
import csv
from heapq import nlargest

MAX_YEAR = 9999  

class proj1(MRJob):
    def mapper(self, _, line):
        reader = csv.reader([line])
        try:
            row = next(reader)
        except Exception:
            return
        if not row or len(row) < 5:
            return

        order_date, region, category, sales_s, profit_s = row[0], row[1], row[2], row[3], row[4]
        if order_date.lower().startswith('order') or region.lower() == 'region':
            return

       
        year = None
        for i in range(len(order_date)-4, -1, -1):
            part = order_date[i:i+4]
            if part.isdigit():
                year = part
                break
        if year is None:
            return

        try:
            sales = float(sales_s)
            profit = float(profit_s)
            y_int = int(year)
        except Exception:
            return

       
        key = (region, MAX_YEAR - y_int)

       
        yield key, ('T', sales, profit, y_int)              
        yield key, ('C', category, sales, profit, y_int)

    def combiner(self, key, values):
        total_sales = 0.0
        total_profit = 0.0
        cats = {}
        y = None
        for v in values:
            tag = v[0]
            if tag == 'T':
                total_sales += v[1]
                total_profit += v[2]
                y = v[3]
            elif tag == 'C':
                c, s, p, y = v[1], v[2], v[3], v[4]
                cs, cp = cats.get(c, (0.0, 0.0))
                cats[c] = (cs + s, cp + p)
        if total_sales or total_profit:
            yield key, ('T', total_sales, total_profit, y)
        for c, (s, p) in cats.items():
            yield key, ('C', c, s, p, y)

    def reducer(self, key, values):
        try:
            k = int(jobconf_from_env('myjob.settings.k') or 3)
        except Exception:
            k = 3

        total_sales = 0.0
        total_profit = 0.0
        cats = {}
        y = None
        for v in values:
            tag = v[0]
            if tag == 'T':
                total_sales += v[1]
                total_profit += v[2]
                y = v[3]
            elif tag == 'C':
                c, s, p, y = v[1], v[2], v[3], v[4]
                cs, cp = cats.get(c, (0.0, 0.0))
                cats[c] = (cs + s, cp + p)

        if total_sales == 0.0:
            return

        total_psr = total_profit / total_sales

        items = []
        for c, (s, p) in cats.items():
            if s == 0.0:
                continue
            psr = p / s
            if psr > total_psr:
                items.append((c, psr))

        if not items:
            return

        def key_for_heap(t):
            c, psr = t
            name_boost = tuple(-ord(ch) for ch in c)
            return (psr, name_boost)

        topk = nlargest(k, items, key=key_for_heap)
        topk_sorted = sorted(topk, key=lambda t: (-t[1], t[0]))

        region, inv_year = key
        group_key = f'{region}#{y}'
        for c, psr in topk_sorted:
            yield group_key, f'{c}:{psr}'

    def steps(self):
        return [MRStep(mapper=self.mapper, combiner=self.combiner, reducer=self.reducer)]


if __name__ == '__main__':
    proj1.run()
