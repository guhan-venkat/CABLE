# Code and data of others

No repository of others is copied here. Four programs contain steps that follow published code under the MIT license, whose notice is below:

| program | follows | copyright |
|---|---|---|
| `study/controls/labram_feats.py`, function `tokens` | `forward_features` in `modeling_finetune.py` of [LaBraM](https://github.com/935963004/LaBraM) | (c) 2024 Weibang Jiang |
| `study/controls/folds5.py` | `subject_folds` in `boldflow/splits.py` of [BOLDFlow](https://github.com/Prot10/boldflow) | (c) 2026 BOLDFlow Authors |
| `study/controls/connect5.py`, `study/controls/connect_sets.py` | the list of regions and the correlation of connectivity in `boldflow/metrics.py` of BOLDFlow | (c) 2026 BOLDFlow Authors |

Specified in papers and written here: SIREN (`study/fair/nets.py`) and the wavelet inputs and network of MEL (`study/fair/simple.py`, arXiv:2608.29304).

The programs that train or apply [NeuroBOLT](https://github.com/soupeeli/NeuroBOLT) and [UnEBOLT](https://github.com/neurdylab/UnEBOLT) load the authors' own code from a clone that you make. Both are under GPL-3.0. SPaRCNet is loaded from a clone of [BIOT](https://github.com/ycq091044/BIOT) (MIT).

`experiments/bridge004/Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv` is a table of the atlas of Schaefer et al. (2018), taken from the repository of the [Computational Brain Imaging Group](https://github.com/ThomasYeoLab/CBIG) (MIT license).

## MIT License (LaBraM, BOLDFlow)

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
