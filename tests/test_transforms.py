from simclr.augmentations import get_simclr_transform, TwoCropTransform
from PIL import Image
import numpy as np

def test_two_crop():
    t = TwoCropTransform(get_simclr_transform())
    img = Image.fromarray((np.random.rand(32,32,3)*255).astype('uint8'))
    q, k = t(img)
    assert q.shape == k.shape and q.shape == (3, 32, 32)
