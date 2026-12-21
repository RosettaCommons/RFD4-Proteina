import unittest
import numpy as np
from biotite.structure import AtomArray
from rfproteina.conditions import C_CENTROID, C_CRD
from rfproteina.metrics.metric import MetricManager

from rfproteina.metrics import centroid_metrics as after

def structure(target_indices=(2,), fixed=False):
    aa = AtomArray(4)
    aa.coord = np.array([[0.,0.,0.],[2.,0.,0.],[4.,0.,0.],[6.,0.,0.]])
    aa.chain_id = np.array(['A']*4)
    aa.atom_name = np.array(['N','CA','C','O'])
    aa.element = np.array(['N','C','C','O'])
    aa.res_id = np.ones(4, dtype=int)
    aa.res_name = np.array(['ALA']*4)
    targets = np.full((4,3), np.nan)
    targets[list(target_indices)] = [1.,0.,0.]
    C_CENTROID.set_annotation(aa, targets)
    coords = aa.coord.copy() if fixed else np.full((4,3), np.nan)
    C_CRD.set_annotation(aa, coords)
    return aa

class CentroidRegression(unittest.TestCase):
    def test_sparse_target_returns_expected_distance(self):
        aa = structure()
        self.assertAlmostEqual(after.get_centroid_conditioning_mae(aa)['centroid_conditioning_mae'], 2.)

    def test_fully_annotated_chain_unchanged(self):
        aa=structure(range(4))
        self.assertAlmostEqual(after.get_centroid_conditioning_mae(aa)['centroid_conditioning_mae'], 2.)

    def test_atom_order_invariant(self):
        aa=structure()
        for order in ([2,0,1,3], [3,1,0,2]):
            self.assertAlmostEqual(after.get_centroid_conditioning_mae(aa[order])['centroid_conditioning_mae'], 2.)

    def test_no_condition_and_fully_fixed_remain_nan(self):
        for aa in (structure(()), structure(fixed=True)):
            self.assertTrue(np.isnan(after.get_centroid_conditioning_mae(aa)['centroid_conditioning_mae']))

    def test_multiple_chain_average_and_chain_iid(self):
        a=structure(); b=structure((3,)); b.chain_id=np.array(['B']*4)
        b.coord += [4.,0.,0.]
        aa=a+b
        aa.set_annotation('chain_iid', np.array([7]*4+[9]*4))
        self.assertAlmostEqual(after.get_centroid_conditioning_mae(aa)['centroid_conditioning_mae'], 4.)

    def test_target_only_on_fixed_atoms_remains_excluded(self):
        aa=structure()
        coords=np.full((4,3),np.nan);coords[2]=aa.coord[2]
        C_CRD.set_annotation(aa,coords)
        # No generated atom has a target: this is excluded by the existing policy.
        self.assertTrue(np.isnan(after.get_centroid_conditioning_mae(aa)['centroid_conditioning_mae']))

    def test_conflicting_or_partial_targets_fail_explicitly(self):
        for target in ([9.,0.,0.],[1.,np.nan,0.]):
            aa=structure((1,2)); t=C_CENTROID.annotation(aa).copy();t[2]=target
            C_CENTROID.set_annotation(aa,t)
            with self.assertRaises(ValueError): after.get_centroid_conditioning_mae(aa)

    def test_metric_manager_namespaced_output(self):
        manager=MetricManager({'centroid_conditioning_adherence':after.CentroidConditioningAdherenceMetric()})
        result=manager(predicted_atom_array=structure())
        self.assertAlmostEqual(result['centroid_conditioning_adherence.centroid_conditioning_mae'],2.)

    def test_translation_and_no_input_mutation(self):
        aa=structure(); coords=aa.coord.copy(); targets=C_CENTROID.annotation(aa).copy()
        after.get_centroid_conditioning_mae(aa)
        np.testing.assert_array_equal(aa.coord,coords)
        np.testing.assert_array_equal(C_CENTROID.annotation(aa),targets)
        aa.coord += [10.,20.,30.]
        C_CENTROID.set_annotation(aa,targets+[10.,20.,30.])
        self.assertAlmostEqual(after.get_centroid_conditioning_mae(aa)['centroid_conditioning_mae'],2.)

if __name__=='__main__': unittest.main(verbosity=2)
