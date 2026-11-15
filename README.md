# Temperature-Dependent Conditional Diffusion Model

A conditional denoising diffusion probabilistic model (DDPM) for inverse design
of temperature-dependent acoustic metasurface geometries.

The [Jupyter notebook](Temperature-Dependent-Conditional-Diffusion-Model.ipynb)
contains standalone dataset generation, training, fine-tuning, evaluation,
checkpointing, and result export. The design inputs are an absorption spectrum
sampled from 80 to 180 Hz at 0.5 Hz intervals and the operating temperature.
The model generates five bounded geometry parameters.

## License

The source code and associated documentation are available under the
[MIT License](LICENSE) (SPDX identifier: `MIT`). Reuse, modification, and
redistribution, including commercial use, are permitted under its terms.
Copies or substantial portions must retain the copyright and license notice.

Third-party dependencies retain their respective licenses. This software
license does not determine the publication license of the associated paper.

If you use this work in research, please cite the associated publication.
