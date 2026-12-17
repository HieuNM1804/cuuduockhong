import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import DataLoader
from src.resident import ResidentPairs
from src.dataset import TrainDataset, WorkerInvariantSampler
from src.witness import witness_target
from src.coverage import coverage


class ResidentTests(unittest.TestCase):
    def test_epoch_resampling_and_tensors(self):
        with TemporaryDirectory() as root:
            for mod in ('photo','sketch'):
                for cat in ('a','b'):
                    path = Path(root)/mod/cat
                    path.mkdir(parents=True)
                    for i in range(7):
                        Image.new('RGB',(9,12),(i*34,42,31)).save(path/f'{i}.png')
            ds = TrainDataset(SimpleNamespace(root=root,dataset='sketchy_2',max_size=8,seed=42))
            ds.set_teacher_features(torch.randn(14,4),torch.randn(14,4))
            loader = DataLoader(ds,batch_size=3,sampler=WorkerInvariantSampler(ds,42),drop_last=True)
            resident = ResidentPairs(loader,0,device='cpu')
            for e in range(3):
                for ref, actual in zip(loader,resident.epoch(e),strict=True):
                    for x,y in zip(ref,actual,strict=True):
                        self.assertTrue(torch.equal(x.to(y.dtype),y))

            before=resident.orders[0].clone()
            resident.sampling(42,271)
            self.assertFalse(resident.orders)
            list(resident.epoch(0))
            altered=resident.orders[0]
            self.assertTrue(torch.equal(before[0],altered[0]))
            self.assertFalse(torch.equal(before[1],altered[1]))
            resident.sampling(271,271)
            list(resident.epoch(0))
            self.assertFalse(torch.equal(before[0],resident.orders[0][0]))
            resident.sampling(42,42)
            list(resident.epoch(0))
            self.assertTrue(torch.equal(before,resident.orders[0]))

    def test_witness(self):
        torch.manual_seed(42)
        unit = lambda x: torch.nn.functional.normalize(x,dim=1)
        q = unit(torch.randn(4,7)).requires_grad_()
        text = unit(torch.randn(4,7))
        photos = unit(torch.randn(214,7))
        bank = (photos,torch.arange(214)%3)
        y = torch.arange(4)
        for mode in ('uniform','precision','boundary'):
            z,ap,ok = witness_target(q,text,bank,y,.035,mode)
            self.assertFalse(z.requires_grad)
            self.assertTrue(torch.isfinite(z).all())
            self.assertFalse(ok[-1].item())
            torch.testing.assert_close(ap[:,0],coverage(q,y,bank,statistic='ap'))
            if mode=='uniform':
                ids = (q[0]@photos.T).topk(200).indices
                expected = (photos[ids[ids%3==0]]@text.T).mean(0)/.035
                torch.testing.assert_close(z[0],expected)
