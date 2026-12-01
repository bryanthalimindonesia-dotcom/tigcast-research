"""Leakage, missingness and metric checks; run: python -m unittest discover -s ."""
import unittest
import numpy as np
import pandas as pd
from benchmark import partition,lagged_trends,numeric_distance,neighbours,predict,paired_interval,weights_for


class ProtocolChecks(unittest.TestCase):
    def test_labels_must_mature_before_cutoff(self):
        self.assertEqual(partition('2018-11-12'),'train')
        self.assertEqual(partition('2018-11-19'),'gap')
        self.assertEqual(partition('2018-11-26'),'validation')
        self.assertEqual(partition('2019-05-13'),'validation')
        self.assertEqual(partition('2019-05-20'),'gap')
        self.assertEqual(partition('2019-05-27'),'test')

    def test_future_trends_cannot_change_features(self):
        table=pd.DataFrame({'shirt':np.arange(12,dtype=float)},index=pd.date_range('2019-01-07',periods=12,freq='7D'))
        launch=pd.Timestamp('2019-03-04')
        a=lagged_trends(table,launch,['shirt'])
        table.loc[table.index>=launch,'shirt']=999999
        self.assertEqual(a,lagged_trends(table,launch,['shirt']))

    def test_missing_trends_are_not_zero(self):
        t=pd.DataFrame({'shirt':[np.nan]*8},index=pd.date_range('2019-01-07',periods=8,freq='7D'))
        self.assertTrue(np.isnan(lagged_trends(t,pd.Timestamp('2019-04-01'),['shirt'])).all())

    def test_numeric_scale_comes_only_from_references(self):
        ref=np.array([1.,2.,3.,4.])
        a=numeric_distance(ref,np.array([2.]))
        b=numeric_distance(ref,np.array([2.,1e10]))
        np.testing.assert_array_equal(a[0],b[0])
        self.assertTrue((numeric_distance(ref,np.array([np.nan]))==1).all())

    def test_weight_candidates_are_valid_not_probabilities(self):
        for w in weights_for(7,True):
            self.assertAlmostEqual(float(sum(w)),1)
            self.assertTrue((w>=0).all())

    def test_zero_weight_removes_feature_and_ties_are_stable(self):
        parts={'a':np.array([[1,0,0]],float),'b':np.array([[0,1,1]],float)}
        np.testing.assert_array_equal(neighbours(parts,['a','b'],[1,0],2),[[1,2]])
        np.testing.assert_array_equal(neighbours(parts,['a','b'],[0,1],1),[[0]])
        self.assertAlmostEqual(float(predict(np.array([[0,1]]),np.array([0.,8.]),2)[0]),2.)

    def test_paired_bootstrap_of_identical_methods_is_zero(self):
        x=paired_interval(np.array([1,3,8]),np.array([2,2,6]),np.array([2,2,6]),['a','a','b'])
        self.assertEqual(x['mae_difference'],0)
        self.assertEqual(x['lower'],0)
        self.assertEqual(x['upper'],0)
        self.assertEqual(x['release_clusters'],2)


if __name__=='__main__':unittest.main()
