import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from regression import run

class RegressionTests(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            m=run(d)
            self.assertEqual(set(m.model),{"baseline","linear","ridge","lasso"})
            self.assertTrue(np.isfinite(m[["test_rmse","test_mae","test_r2"]]).all().all())
            self.assertTrue((m.test_rmse>=0).all())
            self.assertTrue((Path(d)/"regression_metrics.csv").exists())
if __name__=="__main__":
    unittest.main()
