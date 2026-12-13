# Rapid Learning with PCM-Based In-Memory Computing through Learning-to-Learn

A software replication of selected experiments from Ortner et al., *Nature Communications* (2025) [[1]](#references). B.Tech final-year project, Dept. of Electronics & Instrumentation Engineering, NIT Silchar (supervisor: Dr. Shivendra Kumar Pandey).

---

## About the project

Meta-learning ("learning-to-learn") trains a model across many tasks so it can adapt to a new one from a few examples and a few parameter updates. The reference study combines this with **phase-change-memory (PCM) in-memory computing**, where analog memory devices store the weights and compute in place [[1]](#references), [[7]](#references). This project checks, in software, whether rapid adaptation survives low-precision weights and PCM-like device noise.

- **Experiment 1:** a 4-block CNN trained with MAML [[2]](#references) on Omniglot [[4]](#references) (5-way 5-shot). Four inner-loop updates adapt only the final dense layer; the outer loop uses Adam on all parameters. FP32 and 4-bit meta-training are compared, with 964 training and 659 unseen test classes.
- **Experiment 2:** a recurrent spiking network (250 LIF trainee, 800-neuron learning-signal generator) trained with natural e-prop [[3]](#references) to produce two joint velocities for a simulated robot arm after a single update.
- **PCM emulation:** programming noise, drift and read noise are applied to the weights, following the PCM noise model of IBM's Analog Hardware Acceleration Kit [[6]](#references), [[5]](#references). Weights map to differential device pairs, and global drift compensation is optional.

**Headline results** (software and emulation only)

- Omniglot, 600 unseen tasks: **97.7%** (FP32) and **97.6%** (4-bit meta-trained) after four updates; the paper reports 99% and 97% on 100 tasks [[1]](#references).
- 4-bit model after one simulated year of drift: **97.5%**; with programming noise ×8: **57.8%**.
- Robot arm: one update cuts RMS velocity error from 0.426 to 0.136 rad/s (base) and from 0.354 to 0.182 rad/s (shoulder).

**Scope and differences from the paper**

- No physical PCM chip, energy measurement or real robot was used. Not modelled: DAC/ADC quantization, IR drop and device failures.
- The e-prop experiment uses simplified two-joint forward kinematics instead of the paper's full Denavit–Hartenberg model of the arm, an inner learning rate of 0.01 (the paper uses 1e-4), and 6,000 training iterations (the paper uses 100,000). The remaining unspecified settings are chosen as documented in `eprop_l2l.py`.

## Project report

Full report: [Google Drive](https://drive.google.com/file/d/1t6dre5OCaLGtB8s-Y2DKQmHaBqSvm-X-/view?usp=sharing)

## How to run the experiments on Google Colab

**Files**

| File | Purpose |
|---|---|
| `mamlCNN_and_Eprop.ipynb` | Colab notebook that runs everything below |
| `maml_omniglot.py` | Experiment 1: MAML on Omniglot (FP32 / 4-bit training and evaluation) |
| `pcm_eval.py` | PCM noise and drift emulation for a trained checkpoint (imports `maml_omniglot.py`) |
| `eprop_l2l.py` | Experiment 2: robot-arm learning with a spiking network (imports both files above) |

**Setup**

1. Open the notebook in Colab and select a GPU runtime (**Runtime → Change runtime type → GPU**).
2. Run the first cell to check the GPU and library versions.
3. In the second cell, mount Google Drive and **upload all three `.py` files** when prompted (`maml_omniglot.py`, `pcm_eval.py`, `eprop_l2l.py`). They must sit in the same folder as the notebook session, because the scripts import each other.

```python
from google.colab import drive, files
drive.mount('/content/drive')
import os; os.makedirs('/content/drive/MyDrive/fyp', exist_ok=True)
files.upload()   # select maml_omniglot.py, pcm_eval.py and eprop_l2l.py
base = "/content/drive/MyDrive/fyp"
```

Omniglot is downloaded automatically on the first run and cached in `{base}/data`. All checkpoints and results are saved to Drive. If Colab disconnects, re-run the same training command and it resumes from the last checkpoint (use `--fresh` to start over).

**Experiment 1: few-shot classification (MAML, Omniglot 5-way 5-shot)**

```python
# quick smoke test (50 iterations)
!python maml_omniglot.py --out {base}/smoke --data {base}/data --iters 50 --eval_every 50 --fresh

# meta-training: 30,000 iterations each
!python maml_omniglot.py --out {base}/fp32 --data {base}/data
!python maml_omniglot.py --out {base}/w4 --data {base}/data --wbits 4

# final evaluation on 600 unseen tasks (writes eval_w{bits}.json)
!python maml_omniglot.py --out {base}/fp32 --data {base}/data --eval_only --eval_tasks 600
!python maml_omniglot.py --out {base}/fp32 --data {base}/data --eval_only --eval_wbits 4 --eval_tasks 600   # post-training 4-bit
!python maml_omniglot.py --out {base}/w4 --data {base}/data --wbits 4 --eval_only --eval_tasks 600
```

For the paired significance tests (Wilcoxon), the evaluation must also save per-task accuracies. The notebook patches `maml_omniglot.py` for this; apply the patch cell **before** the 600-task evaluation (or re-run the evaluation afterwards), then run the statistics cell.

**PCM noise and drift emulation**

Each run starts with a noise-free sanity check that should match the ideal result, then evaluates 5 simulated chips per setting.

```python
# drift over time: 0, 1 h, 1 day, 30 days, 1 year
!python pcm_eval.py --ckpt {base}/fp32 --data {base}/data --bits 32 --t_inf 0,3600,86400,2592000,31536000
!python pcm_eval.py --ckpt {base}/fp32 --data {base}/data --bits 4  --t_inf 0,3600,86400,2592000,31536000   # post-training 4-bit
!python pcm_eval.py --ckpt {base}/w4   --data {base}/data --bits 4  --t_inf 0,3600,86400,2592000,31536000   # 4-bit meta-trained

# programming-noise sweep (x1, x2, x4, x8)
!python pcm_eval.py --ckpt {base}/fp32 --data {base}/data --bits 32 --t_inf 0 --prog_scale 1,2,4,8
!python pcm_eval.py --ckpt {base}/w4   --data {base}/data --bits 4  --t_inf 0 --prog_scale 1,2,4,8

# without drift compensation
!python pcm_eval.py --ckpt {base}/fp32 --data {base}/data --bits 32 --t_inf 86400,31536000 --no_drift_comp --out {base}/fp32/pcm_nodc.json
```

**Experiment 2: robot-arm learning (spiking network, natural e-prop)**

`eval.json` is overwritten on each evaluation, so copy it after every run.

```python
# smoke test
!python eprop_l2l.py --out {base}/eprop_smoke --iters 3 --batch 4 --n_trainee 50 --n_lsg 100 --eval_n 8 --eval_every 3 --n_chips 1 --fresh

# meta-training: 6,000 iterations, then save the main evaluation
!python eprop_l2l.py --out {base}/eprop --iters 6000
!cp {base}/eprop/eval.json {base}/eprop/eval_main.json

# stronger programming noise
!python eprop_l2l.py --out {base}/eprop --eval_only --prog_scale 2 --t_inf 0
!cp {base}/eprop/eval.json {base}/eprop/eval_prog2.json
!python eprop_l2l.py --out {base}/eprop --eval_only --prog_scale 4 --t_inf 0
!cp {base}/eprop/eval.json {base}/eprop/eval_prog4.json
```

## References

1. T. Ortner, H. Petschenig, A. Vasilopoulos, R. Renner, Š. Brglez, T. Limbacher, E. Piñero, A. Linares-Barranco, A. Pantazi, and R. Legenstein, "Rapid learning with phase-change memory-based in-memory computing through learning-to-learn," *Nature Communications*, vol. 16, art. no. 1243, 2025. [doi:10.1038/s41467-025-56345-4](https://doi.org/10.1038/s41467-025-56345-4)
2. C. Finn, P. Abbeel, and S. Levine, "Model-agnostic meta-learning for fast adaptation of deep networks," in *Proc. 34th ICML*, PMLR vol. 70, 2017, pp. 1126–1135.
3. G. Bellec et al., "A solution to the learning dilemma for recurrent networks of spiking neurons," *Nature Communications*, vol. 11, art. no. 3625, 2020.
4. B. M. Lake, R. Salakhutdinov, and J. B. Tenenbaum, "Human-level concept learning through probabilistic program induction," *Science*, vol. 350, no. 6266, pp. 1332–1338, 2015.
5. V. Joshi et al., "Accurate deep neural network inference using computational phase-change memory," *Nature Communications*, vol. 11, art. no. 2473, 2020.
6. M. J. Rasch et al., "A flexible and fast PyTorch toolkit for simulating training and inference on analog crossbar arrays," *IEEE AICAS*, 2021 (IBM Analog Hardware Acceleration Kit, [github.com/IBM/aihwkit](https://github.com/IBM/aihwkit), MIT licence).
7. Q. Xia and J. J. Yang, "Memristive crossbar arrays for brain-inspired computing," *Nature Materials*, vol. 18, no. 4, pp. 309–323, 2019. [doi:10.1038/s41563-019-0291-x](https://doi.org/10.1038/s41563-019-0291-x)

## Author

**Devanuj Rijal**, NIT Silchar · [GitHub](https://github.com/rijaldevanuj) · [LinkedIn](https://linkedin.com/in/DevanujRijal)
