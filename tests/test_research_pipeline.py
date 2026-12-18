import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from geocomplete.baselines import kriging,PatchBaseline
from geocomplete.data import mask_surface,features,load_sites
from geocomplete.masked_model import PartialConv,HybridUNet
from geocomplete.calibration import fit_scale,empirical_multiplier,diagnostics
from geocomplete.synthetic import generate
from geocomplete.analyze import aggregate,paired_bootstrap
from geocomplete.acquire import validate_catalog
from geocomplete.model import objective
from geocomplete.infer import complete
from geocomplete.collect_open_lidar import parse_s3_keys, rasterize_window, DATASETS, resolve_catalog_crs
from geocomplete.run import metrics, sample, augment

class ResearchPipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.z=np.arange(256,dtype=np.float32).reshape(16,16)/10
        self.o=mask_surface(self.z,.4,"holes",17)

    def test_partial_conv_ignores_hidden(self):
        p=PartialConv(1,8)
        x=torch.randn(1,1,16,16)
        m=torch.tensor(self.o)[None,None]
        y,v=p(x,m)
        y2,v2=p(torch.where(m,x,x+1000),m)
        torch.testing.assert_close(y,y2)
        torch.testing.assert_close(v,v2)
        empty,_=p(x,torch.zeros_like(m))
        self.assertEqual(torch.count_nonzero(empty),0)

    def test_hybrid_backward(self):
        x,y,v,*_=features(self.z,self.o)
        x=torch.tensor(x)[None]
        model=HybridUNet(width=8)
        mu,s=model(x)
        torch.testing.assert_close(mu,x[:,:1])
        loss=objective(mu,s,torch.tensor(y)[None,None],torch.tensor(v)[None,None],x[:,1:2].bool())
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_overlapping_inference_preserves_observations(self):
        sparse=np.where(self.o,self.z,np.nan)
        model=HybridUNet(width=8)
        prediction,sigma,supported=complete(model,sparse,tile=12,overlap=4)
        self.assertEqual(prediction.shape,self.z.shape)
        self.assertTrue(supported.all())
        np.testing.assert_array_equal(prediction[self.o],self.z[self.o])
        self.assertTrue(np.isfinite(sigma).all())

    def test_distance_ablation_and_spatial_augmentation(self):
        x,y,v,o,_,_,_=sample(self.z,.4,"holes",17,torch.device("cpu"),use_distance=False)
        self.assertEqual(torch.count_nonzero(x[:,2:3]),0)
        ax,ay,av,ao=augment(x,y,v,o,np.random.default_rng(42))
        self.assertEqual(ax.shape,x.shape)
        self.assertEqual(ay.shape,y.shape)
        self.assertEqual(av.shape,v.shape)
        self.assertEqual(ao.shape,o.shape)
        self.assertTrue(torch.equal(ao,ao.bool()))

    def test_metric_suite_reports_bias_and_tail_error(self):
        z=np.array([[1.,2.],[3.,4.]])
        observed=np.array([[True,False],[False,True]])
        p=z+1
        result=metrics(z,p,observed)
        self.assertEqual(result["bias_m"],1.)
        self.assertEqual(result["mae_m"],1.)
        self.assertEqual(result["p95_ae_m"],1.)
        self.assertEqual(result["nrmse"],2.)

    def test_kriging_constant_surface(self):
        z=np.full_like(self.z,17)
        p=kriging(z,self.o)
        np.testing.assert_allclose(p,z,atol=1e-8)

    def test_patch_baseline(self):
        patch=PatchBaseline(17)
        patch.update(self.z,self.o,np.random.default_rng(42))
        p=patch.predict(self.z,self.o)
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_array_equal(p[self.o],self.z[self.o])

    def test_calibration(self):
        e=np.array([-2.,2.,-2.,2.])
        sigma=np.ones_like(e)
        self.assertEqual(fit_scale(e,sigma),2.)
        m=empirical_multiplier(e,sigma*2)
        self.assertEqual(m,1.)
        self.assertEqual(diagnostics(e,sigma*2,m)["coverage"],1.)

    def test_synthetic_splits(self):
        with tempfile.TemporaryDirectory() as d:
            sites=load_sites(generate(Path(d),size=16))
            self.assertEqual([len(sites[k]) for k in ("train","val","test")],[3,3,3])

    def test_region_bootstrap(self):
        rows=[]
        for i in range(3):
            for method,mae in (("idw",2),("geounet",1)):
                rows.append(dict(tile=f"site{i}:0:0",method=method,pattern="holes",keep=.4,n=20,mae_m=mae,rmse_m=mae))
        result=paired_bootstrap(aggregate(rows,{}))
        self.assertEqual(result[0]["mean_improvement_m"],1)
        self.assertEqual(result[0]["bootstrap_95"],[1,1])
        one=paired_bootstrap(aggregate(rows[:2],{}))
        self.assertIsNone(one[0]["bootstrap_95"])

    def test_public_lidar_catalog_has_independent_splits(self):
        self.assertEqual({x["split"] for x in DATASETS},{"train","val","test"})
        self.assertTrue({"de_geosn","ch_swiss_2023","ee_maa_2023","fi_nls_2023","ie_dublin_2015","si_clss_2024"}.issubset({x["site"] for x in DATASETS}))
        self.assertEqual(len({x["site"] for x in DATASETS}),len(DATASETS))
        self.assertTrue(all(x["license"] and x["license_url"] for x in DATASETS))

    def test_catalog_crs_fallback_is_explicit(self):
        crs,embedded=resolve_catalog_crs(None,3812)
        self.assertEqual(crs.to_epsg(),3812)
        self.assertFalse(embedded)
        with self.assertRaises(ValueError):
            resolve_catalog_crs(__import__("pyproj").CRS.from_epsg(4326),3812)

    def test_s3_listing_parser(self):
        xml=b'<ListBucketResult><Contents><Key>data/a.copc.laz</Key></Contents><Contents><Key>data/b.laz</Key></Contents></ListBucketResult>'
        self.assertEqual(parse_s3_keys(xml),["data/a.copc.laz","data/b.laz"])

    def test_fixed_origin_rasterizer(self):
        xyz=np.array([[1.,1.,3.],[1.2,1.3,5.],[3.,1.,4.],[7.,7.,9.]])
        grid=rasterize_window(xyz,(0.,0.),crop_m=16,cell_m=2)
        self.assertEqual(grid.shape,(8,8))
        self.assertEqual(grid[0,0],5.)
        self.assertEqual(grid[0,1],4.)
        self.assertEqual(grid[3,3],9.)

    def test_catalog_rejects_empty(self):
        with self.assertRaises(ValueError):
            validate_catalog([])

if __name__=="__main__":
    unittest.main()
