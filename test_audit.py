import math
import unittest
from audit_report import upper


class BinomialLimitTest(unittest.TestCase):
    def test_edges(self):
        for n in (1,10,2048):
            self.assertAlmostEqual(upper(0,n),1-(.05/3)**(1/n),places=12)
            self.assertEqual(upper(n,n),1)

    def test_inversion(self):
        for n in (4,20,100):
            for k in range(n):
                p=upper(k,n)
                prob=sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k+1))
                self.assertAlmostEqual(prob,.05/3,places=10)


if __name__=="__main__":
    unittest.main()
