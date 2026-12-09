# Running the GPU suite on a home / gaming NVIDIA GPU

This works on Windows 10/11 and Linux, on any NVIDIA card from the GTX 10-series up to the RTX 50-series.
No bash, WSL or CUDA toolkit is needed: only the NVIDIA driver, Python and PyTorch.

The suite sizes itself to the card's memory:

| Card memory | Examples | Profile picked | What changes |
| --- | --- | --- | --- |
| under 10 GB | RTX 2060, 3060 Ti, 3070, 4060, 4060 Ti 8 GB, laptop GPUs | `small` | Colab sizes; the GPT-2 merging test stores its skill updates in half precision with a smaller batch |
| 10-20 GB | RTX 3060 12 GB, 3080, 4070, 4070 Ti, 4080, 5070, 5080 | `colab` | the sizes used on free Colab |
| 20 GB and up | RTX 3090, 4090, 5090 | `full` | bigger models, 5 seeds |

Every arm inside one test uses the same settings, so comparisons stay fair whatever the card.
Cards without bf16 (GTX 10/16, RTX 20) run in fp32 automatically: same results, a bit slower.

## 1. Install (once, about 15 minutes)

1. **Update the NVIDIA driver** (GeForce Experience / NVIDIA App, or nvidia.com/drivers). A driver from the last year is fine.
2. **Install Python 3.12** from python.org. On Windows, tick **"Add python.exe to PATH"** in the installer.
3. **Install Git** (git-scm.com), or download the repository as a ZIP from GitHub and unzip it.
4. Open **PowerShell** (Windows) or a terminal (Linux) and run:

```
git clone https://github.com/sanjithVprabhu/tiny-transformer-lab
cd tiny-transformer-lab
python -m venv venv
```

Activate the environment. Windows: `venv\Scripts\activate`. Linux: `source venv/bin/activate`.
(If Windows refuses with "running scripts is disabled", run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.)

5. **Install PyTorch with GPU support first.** Pick the line for your card:

| Card | Command |
| --- | --- |
| GTX 16-series, RTX 20 / 30 / 40 / 50-series | `pip install torch --index-url https://download.pytorch.org/whl/cu128` |
| GTX 10-series (1060, 1070, 1080) | `pip install torch --index-url https://download.pytorch.org/whl/cu126` |

Plain `pip install torch` on Windows gives a CPU-only build: always use the line above. RTX 50-series cards need the cu128 build.

6. Then the rest:

```
pip install -r gpu/requirements.txt
```

## 2. Check the machine (5-15 minutes)

```
cd gpu
python check_env.py
```

It checks the driver, the card, the PyTorch build and the packages, then runs every test for a few steps at the size it will use on this card.
Every line should start with `OK`. It prints what to do if something fails (wrong PyTorch build, out of memory, no internet for GPT-2).
`python check_env.py --quick` does only the checks.

## 3. Run

```
python run_suite.py
```

That runs every test in the order of the plan (`docs/GPU_TEST_PLAN.md`): the most decision-changing first.
To run only some: `python run_suite.py "G2 G9 G10"`. To force a smaller size: `--profile small`. Two GPUs: `--gpus 0,1`.

- **Stopping is safe.** Press Ctrl+C or close the window; run the same command again later and it skips everything already finished.
- **Progress:** each run writes `gpu/logs/<run>.log`. `python monitor.py` shows a live table.
- **Results:** `gpu/results/SUITE_SUMMARY.md` is rewritten at the end of every call.

Tips for a gaming PC:
- Close games and anything else using the GPU while it runs (they take its memory).
- Set Windows sleep to "Never" while plugged in (Settings > System > Power), or the run pauses when the PC sleeps.
- Laptops: keep it plugged in and on a hard surface.
- Total time is roughly 25-35 hours on a T4-class card, less on an RTX 3080/4070 or faster. It can be spread over several evenings.

## 4. Splitting the work between friends

Each test is independent (except that G9 and G5 share their float controls), so friends can take different tests and the results are merged by copying folders:

| Friend | Command |
| --- | --- |
| 1 | `python run_suite.py G2` |
| 2 | `python run_suite.py "G9 G10"` |
| 3 | `python run_suite.py G1` |
| 4 | `python run_suite.py "G4 G5 G6 G7 G8 G11"` |
| 5 (12 GB or more ideally) | `python run_suite.py G3` |

Use the same profile on every machine that runs the same test (`--profile colab` is the safe common choice if cards differ; `small` if any card has under 10 GB).

## 5. Sending the results back

Inside `gpu`, run:

```
python run_suite.py --pack
```

It writes `results.zip` with every result file but not the large model files (usually a few MB). Send that file.

Folders from different friends never clash (every run has its own name), so they can simply be copied into one `results` folder and summarised with `python analyze_suite.py`.
