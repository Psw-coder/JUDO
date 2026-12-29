import unittest

import numpy as np
from PIL import Image
import torch

from .heads import Normality, views, synthetic_losses


class Checks(unittest.TestCase):
    def test_pixel_blindness(self):
        a = Image.new('RGB', (448, 448), 'white')
        out = np.stack([np.asarray(x) for x in views(a)])
        self.assertTrue(((out == 127).sum(0) == 1).all())
        a.paste((0, 0, 0), (0, 0, 56, 56))
        self.assertTrue(np.array_equal(out[0], np.asarray(views(a)[0])))

    def test_gradients(self):
        torch.manual_seed(42)
        net = Normality(32, 16, 1)
        z = torch.randn(4, 256, 32)
        masked = torch.randn(4, 4, 256, 32)
        pred, h, loc, tokens = net(z, masked, z.flip(0))
        self.assertEqual(tokens.shape, (4, 17, 32))
        self.assertTrue(torch.equal(pred, net(z+1, masked, z.flip(0))[0]))
        loss = synthetic_losses(z, pred, h, loc, (torch.arange(256)<5).float())
        (sum(loss.values())+tokens[..., 0].mean()).backward()
        for name, p in net.named_parameters():
            self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all(), name)

    def test_direct(self):
        torch.manual_seed(42)
        net = Normality(32, 16, 1, direct=True)
        self.assertFalse(hasattr(net, 'blocks'))
        q = torch.randn(2, 256, 32)
        r = q.flip(0)
        pred, _, loc, tokens = net(q, None, r)
        self.assertTrue(torch.equal(pred, r))
        (loc.mean()+tokens[..., 1].mean()).backward()
        self.assertTrue(all(p.grad is not None for p in net.parameters()))

    def test_hard(self):
        import random
        from .data import intervention
        im = Image.new('RGB', (448, 448), 'gray')
        for seed in range(10):
            a, b = random.Random(seed), random.Random(seed)
            easy, _ = intervention(im, a)
            hard, mask = intervention(im, b, hard=True)
            self.assertEqual(a.getstate(), b.getstate())
            self.assertGreater(mask.sum(), 0)
            def delta(images):
                return np.abs(np.asarray(images[0], float)-np.asarray(images[1], float))
            self.assertTrue(0 < delta(hard).sum() < delta(easy).sum())
