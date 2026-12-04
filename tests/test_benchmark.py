import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from benchmark import load_data, models, run

class BenchmarkTests(unittest.TestCase):
    def test_dataset(self):
        X,y = load_data()
        self.assertEqual(X.shape,(569,30))
        self.assertEqual(int(y.sum()),212)
    def test_models(self):
        self.assertEqual(set(models()),{"baseline","logistic","random_forest"})
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            run(d)
            p=Path(d)
            metrics=pd.read_csv(p/"metrics.csv")
            self.assertEqual(len(metrics),3)
            self.assertTrue(metrics.test_auc.between(0,1).all())
            self.assertAlmostEqual(metrics.loc[metrics.model=="baseline","test_auc"].iloc[0],.5)
            for name in ["roc.png","confusion_matrices.png","pca.png","logistic_coefficients.csv","run_metadata.json"]:
                self.assertGreater((p/name).stat().st_size,0)

if __name__=="__main__":
    unittest.main()
