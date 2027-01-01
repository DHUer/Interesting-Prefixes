"""Check padded packing against exhaustive partition search on small instances."""
from functools import lru_cache
from itertools import combinations_with_replacement
import unittest

from batch import schedule, BUDGET


@lru_cache(maxsize=None)
def optimum(lengths):
    if not lengths:
        return 0
    best = len(lengths)
    # Every partition has one group containing index zero.
    for mask in range(1 << (len(lengths)-1)):
        chosen = [lengths[0]]
        remaining = []
        for i,v in enumerate(lengths[1:]):
            (chosen if mask & (1<<i) else remaining).append(v)
        if len(chosen)*max(chosen) <= BUDGET:
            best = min(best, 1+optimum(tuple(remaining)))
    return best


class PackingTest(unittest.TestCase):
    def test_optimal(self):
        count = 0
        for lengths in combinations_with_replacement([60,74,90,108,136,175,257], 8):
            plan = schedule(lengths,"sorted")
            self.assertEqual(sorted(sum(plan,[])),list(range(len(lengths))))
            self.assertTrue(all(len(b)*max(lengths[i] for i in b)<=BUDGET for b in plan))
            self.assertEqual(len(plan),optimum(lengths))
            count += 1
        self.assertEqual(count,3003)

    def test_cap(self):
        self.assertEqual(list(map(len,schedule([1]*70,"sorted"))),[32,32,6])


if __name__ == "__main__":
    unittest.main()
