import os

import numpy as np
import pytest
import torch

from hw.style import load_style


@pytest.mark.skipif(not (torch.cuda.is_available() and os.path.isdir("weights")
                         and os.path.exists("data/words/labels.tsv")), reason="needs GPU, weights and words")
def test_draws_ink():
    from hw.model import HandwritingModel

    img = HandwritingModel("weights").draw("hello", load_style("data/words"), seed=1)
    assert img.size == (256, 64)
    assert np.array(img).min() < 100
