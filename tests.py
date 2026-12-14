"""
CPU smoke tests; synthetic data is temporary
and never exported as lab results.
"""

import tempfile
import unittest
import random

from pathlib import Path

import torch

from PIL import Image
from data import prepare, load_manifest, allocation, split_counts
from pytorch_optimizer import SPAM
from engine import build_model, metric, transforms_for


class Tests(unittest.TestCase):

    def test_stratified_split_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'Images'
            root.mkdir()

            for c in range(120):
                d = root / f'n{c:08d}-Breed_{c}'
                d.mkdir()

                for i in range(10):
                    Image.new(
                        'RGB', (16, 16), (c, i, 0)
                    ).save(d / f'{i}.png')

            d = root / 'n00000000-Breed_0'

            (d / 'duplicate.png').write_bytes(
                (d / '0.png').read_bytes()
            )

            (d / 'bad.png').write_bytes(b'invalid image')

            p = Path(tmp) / 'manifest.json'

            m = prepare(
                root,
                p,
                42,
                lambda *_: None,
                lambda *_: None,
                lambda: False
            )

            self.assertEqual(
                m['counts'],
                {'train': 840, 'val': 180, 'test': 180}
            )

            self.assertEqual(len(m['duplicates']), 1)
            self.assertEqual(len(m['invalid']), 1)

            self.assertEqual(
                len({x['sha256_pixels'] for x in m['items']}),
                1200
            )

            self.assertEqual(load_manifest(p)['id'], m['id'])

            m2 = prepare(
                root,
                p,
                42,
                lambda *_: None,
                lambda *_: None,
                lambda: False
            )

            self.assertEqual(m['id'], m2['id'])

    def test_global_allocation(self):
        rng = random.Random(42)

        sizes = [
            rng.randint(100, 250)
            for _ in range(120)
        ]

        c = allocation(sizes)

        self.assertEqual(
            [sum(r[i] for r in c) for i in range(3)],
            split_counts(sum(sizes))
        )

        self.assertEqual(
            [sum(r) for r in c],
            sizes
        )

    def test_spam_clips_and_resets(self):
        p = torch.nn.Parameter(torch.tensor([1.0]))

        opt = SPAM(
            [p],
            lr=0.01,
            threshold=4,
            reset_interval=3,
            warmup_steps=0,
            grace_steps=1
        )

        p.grad = torch.tensor([1.0])
        opt.step()

        self.assertAlmostEqual(
            opt.state[p]['v'].item(),
            0.001,
            places=7
        )

        p.grad = torch.tensor([100.0])
        opt.step()

        self.assertAlmostEqual(
            opt.state[p]['v'].item(),
            0.001 * 0.999 + 0.004 * 0.001,
            places=7
        )

        p.grad = torch.tensor([1.0])
        opt.step()

        p.grad = torch.tensor([2.0])
        opt.step()

        self.assertAlmostEqual(
            opt.state[p]['v'].item(),
            0.004,
            places=7
        )

        self.assertAlmostEqual(
            opt.state[p]['m'].item(),
            0.2,
            places=6
        )

        self.assertTrue(torch.isfinite(p).all())

    def test_spam_optimizes(self):
        p = torch.nn.Parameter(torch.tensor([3.0]))

        opt = SPAM(
            [p],
            lr=0.03,
            warmup_steps=0,
            grace_steps=2,
            reset_interval=50
        )

        for _ in range(100):
            opt.zero_grad()

            (p ** 2).sum().backward()

            opt.step()

        self.assertLess(abs(p.item()), 3.0)

    def test_metric(self):
        r = metric([0, 1, 1], [0, 0, 1], 2)

        self.assertAlmostEqual(r['precision'], 0.75)
        self.assertAlmostEqual(r['recall'], 0.75)

    def test_vit_forward(self):
        torch.set_num_threads(2)

        m = build_model(120, False).eval()

        x = transforms_for()(
            Image.new('RGB', (300, 240))
        ).unsqueeze(0)

        with torch.no_grad():
            y = m(x)

        self.assertEqual(tuple(y.shape), (1, 120))
        self.assertTrue(torch.isfinite(y).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)