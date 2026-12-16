import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from geocomplete.data import features, mask_surface
from geocomplete.model import GeoUNet
from geocomplete.training_state import atomic_save,capture_state,restore_state

class V3Tests(unittest.TestCase):
    def test_rbf_features_do_not_read_hidden_values_or_validity(self):
        z=np.arange(256,dtype=np.float32).reshape(16,16)/10
        observed=mask_surface(z,.4,"holes",17)
        other=z.copy()
        other[~observed]=np.nan
        x=features(z,observed,"rbf")[0]
        np.testing.assert_array_equal(x,features(other,observed,"rbf")[0])
        self.assertTrue(np.isfinite(x).all())

    def test_epoch_checkpoint_roundtrip(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        rng=np.random.default_rng(42)
        model=GeoUNet(width=4)
        opt=torch.optim.AdamW(model.parameters())
        x=torch.randn(1,3,8,8)
        x[:,1]=0
        mu,_=model(x)
        mu.square().mean().backward()
        opt.step()
        best={k:v.detach().clone() for k,v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"last.pt"
            atomic_save(capture_state("test",1,model,opt,rng,[{"epoch":1}],1.,
                         best,None,None,float("inf"),None),path)
            expected_rng=rng.integers(100000)
            expected_torch=torch.rand(4)
            state=torch.load(path,weights_only=True)
            new=GeoUNet(width=4)
            new_opt=torch.optim.AdamW(new.parameters())
            new_rng=np.random.default_rng(0)
            epoch,best_loss,history,*_=restore_state(state,new,new_opt,new_rng,None,None,"cpu")
            self.assertEqual(epoch,1)
            self.assertEqual(best_loss,1.)
            self.assertEqual(history,[{"epoch":1}])
            self.assertEqual(new_rng.integers(100000),expected_rng)
            torch.testing.assert_close(torch.rand(4),expected_torch)
            for a,b in zip(model.parameters(),new.parameters()):
                torch.testing.assert_close(a,b)
            self.assertEqual(len(opt.state),len(new_opt.state))

if __name__=="__main__":
    unittest.main()
