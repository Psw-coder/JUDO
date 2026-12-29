import unittest

from .p2_eval import fit, metrics, evaluate_pairs
from .heads import exchange_loss
import torch


class P2Checks(unittest.TestCase):
    def test_calibration(self):
        scores = [[-10.,-3.],[-8.,-4.]]
        self.assertEqual(fit(scores), -6.)
        self.assertEqual(metrics(scores, -6.)['pair'],1.)
        self.assertEqual(metrics(scores, 0.)['pair'],0.)
        pairs = [dict(full=a,swap=a[::-1]) for a in scores]
        result = evaluate_pairs(pairs,fit(scores))
        self.assertEqual(result['full']['calibrated']['pair'],1.)
        self.assertEqual(result['swap']['calibrated']['pair'],0.)

    def test_exchange(self):
        full = torch.zeros(2, requires_grad=True)
        swapped = torch.zeros(2, requires_grad=True)
        loss = exchange_loss(full,swapped)
        self.assertEqual(loss.item(),1.)
        loss.backward()
        self.assertTrue(torch.equal(full.grad,torch.tensor([.5,-.5])))
        self.assertTrue(torch.equal(swapped.grad,-full.grad))
        self.assertEqual(exchange_loss(torch.tensor([-2.,2.]),swapped).item(),0.)
