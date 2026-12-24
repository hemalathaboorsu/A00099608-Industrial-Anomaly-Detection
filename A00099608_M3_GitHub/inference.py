"""Frozen PatchCore inference. All artefacts load locally, on CPU."""
from pathlib import Path
import hashlib
import json
import time
from io import BytesIO
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parent
CATEGORIES = ('bottle', 'capsule', 'hazelnut')
LIMIT = 8 * 1024 * 1024

class InputError(ValueError):
    pass

class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        r = resnet18(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        self.layer2, self.layer3 = r.layer2, r.layer3

    def forward(self, x):
        a = self.layer2(self.stem(x))
        b = F.interpolate(self.layer3(a), size=a.shape[-2:], mode='bilinear', align_corners=False)
        return torch.cat((a, b), dim=1)

def decode(raw):
    if not raw:
        raise InputError('Choose a non-empty PNG or JPEG image.')
    if len(raw) > LIMIT:
        raise InputError('The image exceeds 8 MB. Choose a smaller file.')
    try:
        with Image.open(BytesIO(raw)) as im:
            if im.format not in ('PNG', 'JPEG') or getattr(im,'n_frames',1)!=1:
                raise InputError('Choose a single PNG or JPEG image.')
            if im.width * im.height > 16_000_000:
                raise InputError('Image exceeds 16 megapixels. Resize it and retry.')
            im.load()
            return im.convert('RGB')
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError, OverflowError):
        raise InputError('Cannot read this file. Upload a valid PNG or JPEG image.') from None

def overlay(im, grid):
    # Relative colour scale for this image only. It does not define the decision.
    v = grid.numpy()
    v = (v-v.min()) / max(float(v.max()-v.min()),1e-8)
    colours = [[18,38,85],[26,89,175],[27,190,191],[251,207,85],[246,65,44]]
    rgb = np.stack([np.interp(v, np.linspace(0,1,5), ch) for ch in zip(*colours)],axis=-1)
    a = (.20+.58*v)[:,:,None]
    out = Image.fromarray(np.uint8((1-a)*np.asarray(im)+a*rgb))
    buf = BytesIO()
    out.save(buf,format='PNG')
    return buf.getvalue()

class Inspector:
    def __init__(self, folder=ROOT/'models'):
        torch.set_num_threads(3)
        cfg = self.cfg = json.loads((folder/'config.json').read_text())
        def read(filename):
            data = (folder/filename).read_bytes()
            if hashlib.sha256(data).hexdigest() != cfg[filename]:
                raise RuntimeError('Model file changed. Restore the full export.')
            return torch.load(BytesIO(data),map_location='cpu',weights_only=True)
        self.net = Backbone()
        self.net.load_state_dict(read('backbone.pt'),strict=True)
        self.net.eval()
        saved = read('detector.pt')
        self.channels, self.banks = saved['channels'], saved['banks']
        self.mean, self.std = [torch.tensor(cfg[key]).view(3,1,1) for key in ('mean','std')]
        if (cfg['model'] != 'PatchCore_frozen' or cfg['size'] != 160 or
                any(self.banks[c].shape != (768,32) for c in CATEGORIES)):
            raise RuntimeError('Unexpected model export.')

    @torch.inference_mode()
    def predict(self, raw, category):
        if category not in CATEGORIES:
            raise InputError('Choose bottle, capsule or hazelnut.')
        start = time.perf_counter()
        cfg = self.cfg
        size = cfg['size']
        image = decode(raw).resize((size,size),Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.array(image,dtype=np.float32)/255).permute(2,0,1).contiguous()
        f = self.net(((x-self.mean)/self.std)[None])[:,self.channels]
        patches = F.avg_pool2d(f,3,stride=1,padding=1,count_include_pad=False)
        q = patches.permute(0,2,3,1).reshape(-1,32)
        dist = torch.cdist(q,self.banks[category]).min(dim=1).values
        score = float(dist.max())
        grid = F.interpolate(dist.view(1,1,*patches.shape[-2:]),size=(size,size),
                             mode='bilinear',align_corners=False)[0,0]
        threshold = cfg['thresholds'][category]
        flag = int(score>threshold)
        n,k = cfg['bins'][category][flag]
        ref = cfg['calibration'][category]
        tail = sum(s>=score for s in ref)/len(ref)
        result = dict(category=category,decision=cfg['labels'][flag],flag=flag,
                      score=score,threshold=threshold,tail=tail,p_proxy=n/k,
                      confidence=(n if flag else k-n)/k,correct=n if flag else k-n,
                      bin_size=k,above_range=score>max(ref))
        result['ms'] = 1000*(time.perf_counter()-start)
        return result, overlay(image,grid)
