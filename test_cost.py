import itertools
import unittest

import numpy as np

from cost import fit_device, predict
from survival import PLANS


class CostTest(unittest.TestCase):
    def test_nonnegative(self):
        # Independent nonnegative fit should clamp only the negative coordinate.
        x=np.vstack([np.eye(4),2*np.eye(4)])
        y=x@np.array([-1,1,2,3])
        np.testing.assert_allclose(fit_device(x,y),[0,1,2,3],atol=1e-12)

    def test_boundary_work(self):
        lengths=np.array([64]*32)
        cuts=np.zeros(2)
        order=(0,1)
        stop=np.ones((32,2))
        survive=-stop
        np.testing.assert_array_equal(predict(lengths,survive,order,cuts,"retain"),
                                      [8,32*88,2048,2048])
        np.testing.assert_array_equal(predict(lengths,survive,order,cuts,"repack"),
                                      [2,32*152,0,0])
        np.testing.assert_array_equal(predict(lengths,survive,order,cuts,"defer"),
                                      [5,32*152,2048,0])
        for plan in ("repack","defer"):
            np.testing.assert_array_equal(predict(lengths,stop,order,cuts,plan),
                                          [1,32*76,0,0])

    def test_all_branches(self):
        for bits in itertools.product((-1,1),repeat=6):
            s=np.array(bits).reshape((3,2))
            lengths=np.array([40,50,60])
            survivors=sum(s[:,0]<0)
            for plan in PLANS:
                _,tok,writes,reads=predict(lengths,s,(0,1),np.zeros(2),plan)
                self.assertTrue(tok>=216+12*survivors)
                self.assertEqual(writes,180 if plan=="retain" else 0 if plan=="repack" or
                                 not survivors else survivors*max(lengths[s[:,0]<0]))
                self.assertEqual(reads,60*survivors if plan=="retain" else 0)


if __name__=="__main__":
    unittest.main()
