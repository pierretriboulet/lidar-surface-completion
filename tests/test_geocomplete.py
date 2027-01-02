import unittest
import numpy as np
import torch
from geocomplete.data import mask_surface, features, classical, PATTERNS
from geocomplete.model import GeoUNet, objective

class GeoTests(unittest.TestCase):
    def setUp(self):
        self.z=np.arange(256,dtype=np.float32).reshape(16,16)/10
        self.z[0,0]=np.nan

    def test_masks(self):
        for pattern in PATTERNS:
            o=mask_surface(self.z,0.4,pattern,17)
            self.assertEqual(o.sum(),102)
            self.assertFalse(o[0,0])
            np.testing.assert_array_equal(o,mask_surface(self.z,0.4,pattern,17))

    def test_no_hidden_leakage(self):
        o=mask_surface(self.z,0.4,"holes",17)
        other=self.z.copy()
        other[~o & np.isfinite(other)]+=1000
        np.testing.assert_array_equal(features(self.z,o)[0],features(other,o)[0])

    def test_baselines(self):
        o=mask_surface(self.z,0.4,"stripes",17)
        for method in ("idw","nearest","rbf"):
            p=classical(self.z,o,method)
            np.testing.assert_array_equal(p[o],self.z[o])
            self.assertTrue(np.isfinite(p[np.isfinite(self.z)]).all())

    def test_model_and_gradient(self):
        torch.set_num_threads(1)
        o=mask_surface(self.z,0.4,"random",17)
        x,y,v,*_=features(self.z,o)
        x=torch.tensor(x)[None]
        model=GeoUNet(width=8)
        mu,s=model(x)
        torch.testing.assert_close(mu,x[:,0:1])
        loss=objective(mu,s,torch.tensor(y)[None,None],torch.tensor(v)[None,None],torch.tensor(o)[None,None])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

if __name__=="__main__":
    unittest.main()
