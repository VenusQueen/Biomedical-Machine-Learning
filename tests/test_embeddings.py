import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from embeddings import load_data,prepare,neighbor_overlap,run

class EmbeddingTests(unittest.TestCase):
    def test_prepare(self):
        X,y,_=load_data(True)
        self.assertEqual(prepare(X).shape,(72,30))
    def test_overlap_identity(self):
        X,_,_=load_data(True)
        self.assertAlmostEqual(neighbor_overlap(X,X),1.)
    def test_synthetic_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            run(d,True)
            m=pd.read_csv(Path(d)/"embedding_metrics.csv")
            self.assertEqual(set(m.method),{"PCA","t-SNE","UMAP","PHATE"})
            self.assertTrue(m.trustworthiness.between(0,1).all())
            self.assertTrue(m.neighbor_overlap.between(0,1).all())
            self.assertTrue(m.ari.between(-1,1).all())
            self.assertGreater((Path(d)/"embeddings.png").stat().st_size,0)
if __name__=="__main__":
    unittest.main()
