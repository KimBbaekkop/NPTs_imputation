# Third-party notices

Parts of this repository are adapted from the following projects, both released under the
MIT License. Their notices are reproduced below as that license requires.

| File | Origin |
|---|---|
| `ddpm/dataset.py` | The `Preprocessor` class is adapted from Harpoon. `load_dataset`, `mean_std` and `get_eval` are adapted from DiffPuter, through Harpoon. |
| `ddpm/utils.py` | `calc_diffusion_hyperparams` is unchanged from Harpoon. |
| `ddpm/model.py` | The `SiLU` module is from DiffPuter. The Transformer denoiser (`TransformerDiffusion`) and its components are new. |
| `data_prep/generate_mask.py` | Rewritten. The MAR and logistic MNAR masking procedures follow the procedure used in DiffPuter (after Muzellec et al., 2020). |
| `remasker/remasker.patch`, `remasker/remasker_imports.patch` | Changes to ReMasker (<https://github.com/tydusky/remasker>, commit `69b4108`). That repository has no license file, so its code is not included; `remasker/setup_remasker.sh` downloads it. `train_custom.py` and `infer_masked_test.py` are new. |

## Harpoon

<https://github.com/adis98/ManifoldTabularImputation>

```
MIT License

Copyright (c) 2025 adis98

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

## DiffPuter

<https://github.com/hengruizhang98/DiffPuter>

```
MIT License

Copyright (c) 2025 Hengrui Zhang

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
