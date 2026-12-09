# Third-party notices

The Apache 2.0 grant in LICENSE applies to original CAE-PA code.
Third-party portions retain their respective terms.

## conv-emotion

Source: https://github.com/declare-lab/conv-emotion

License: MIT. Copyright (c) 2019 MLURG.

Adapted portions include the bc-LSTM and DialogueRNN models, attention and
masked-loss implementations, MELD data loading, and training/evaluation
routines from `bc-LSTM-pytorch` and `DialogueRNN`. Local files containing
these portions are:

- `models/attention.py`
- `models/bclstm.py`
- `models/dialoguernn.py`
- `models/losses.py`
- `datasets/bclstm_meld.py`
- `datasets/dialoguernn.py`
- `training/ablation_iemocap.py`
- `training/ablation_meld.py`
- `training/bclstm_iemocap.py`
- `training/bclstm_meld.py`
- `training/controls_meld.py`
- `training/dialoguernn_meld.py`
- `training/fasa_meld.py`
- `training/losses_iemocap.py`

`SimpleAttention` and `MatchingAttention` in `models/mmgcn_encoder.py` also
contain conv-emotion-derived code. The MIT notice below applies to those
components.

The local adaptations integrate CAE-PA, dataset handling, and experiment
controls. The upstream copyright and permission notice is reproduced here:

```text
MIT License

Copyright (c) 2019 MLURG

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```

## MMGCN

Source: https://github.com/hujingwen6666/MMGCN

Upstream commit: `85732d984f70c1c84dd47c81aa97f1271397b899`.

Local file: `models/mmgcn_encoder.py`.

The encoder was extracted from the upstream implementation. Adaptations
remove inactive dependencies, make graph depth configurable, use the input
device, and make NumPy cross-modal diagonal indexing explicit.

## Other materials and dependencies

Datasets, pre-extracted features, checkpoints, and paper/supplementary-material
files are not covered by this code license. Installed third-party packages
remain subject to their respective licenses.
