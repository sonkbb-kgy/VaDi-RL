# Third-party code

## AGOD (used by the D²SAC baseline)

`third_party/AGOD/diffusion/` contains the denoising MLP and the Gaussian
reverse-diffusion process from the official implementation of

> H. Du, Z. Li, D. Niyato, J. Kang, Z. Xiong, H. Huang, S. Mao,
> "Diffusion-based Reinforcement Learning for Edge-enabled AI-Generated Content
> Services," *IEEE Trans. Mobile Comput.*, vol. 23, no. 9, pp. 8902–8918, 2024.
> doi:10.1109/TMC.2024.3356178. Original code: <https://github.com/Lizonghang/AGOD>

* Only the five files of `diffusion/` are included, **unmodified**, so that the
  D²SAC results of the paper can be reproduced. The rest of AGOD (its AIGC
  environment, Tianshou training code, and benchmarks) is not included.
* Copyright of these files remains with the original authors. They are not covered
  by the MIT License of this repository. If you use them, please cite the paper above.
* The files are imported only by `agents/d2sac_agent.py`; VaDi-RL, RL-D², PPO and
  the baselines do not use them.
* If the original authors prefer that these files not be redistributed here,
  please open an issue and they will be removed.

SHA-256 of the included files (identical to the copy used for the paper):

| File | SHA-256 |
|---|---|
| `diffusion/__init__.py` | `ede70802447d4d139d1fc4a6082b2a920448a8920886142aed7f232d830271cd` |
| `diffusion/diffusion.py` | `d4e66d7afe82d9cbc50c7dd2128050597f9182bc187e153102e2392e7591c113` |
| `diffusion/helpers.py` | `5cb06ca71876b69d0d281a529e450fc55d6ab6686c820d7302853f12b041c527` |
| `diffusion/model.py` | `4c2adaa685ac9732e0afe8a6b55e00bfa771697a50e6bc34950879d5d657f4ed` |
| `diffusion/utils.py` | `4443dac1583b3aad72959f50f8653959072dabca8996644941b05c7963d4d154` |
