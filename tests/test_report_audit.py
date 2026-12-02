"""Independent enumeration protects the matched-random expectation and tied AUC."""
import itertools
import unittest
import numpy as np
from scripts.audit_report import expected_random_errors, exact_pixel_auc


class ReportAuditTests(unittest.TestCase):
    def test_random_expectation_matches_all_possible_side_samples(self):
        ok_errors=np.array([1,1,0,0,0]);ng_errors=np.array([1,0,0])
        outcomes=[]
        for ok in itertools.combinations(range(5),2):
            for ng in itertools.combinations(range(3),1):
                outcomes.append((ok_errors.sum()-ok_errors[list(ok)].sum(),
                                 ng_errors.sum()-ng_errors[list(ng)].sum()))
        np.testing.assert_allclose(expected_random_errors(2,1,5,3,2,1),np.mean(outcomes,axis=0))
        self.assertEqual(expected_random_errors(0,0,0,0,0,0),(0.,0.))
        with self.assertRaises(ValueError):expected_random_errors(2,0,1,0,0,0)

    def test_pair_count_auc_gives_half_credit_to_ties(self):
        # Scores: positives 1,2; negatives 0,1 -> 3.5 winning pairs of 4.
        self.assertEqual(exact_pixel_auc([0,0,1,1],[0,1,1,2]),.875)


if __name__=='__main__':unittest.main()
