# Data, metadata and logs for replication

This project does not train any model. Both models (and the face detector) are pretrained FP32 ONNX
files that we quantize to INT8 with post-training quantization. The only "training-like" data is the
**calibration set** (128 frames), used to set INT8 ranges. All other data is test data.

Everything below is either in this repository or linked to its public source with a pinned version
(commit or SHA-256). How to run the pipeline end to end: [Version1/README.md](Version1/README.md).

## Datasets

| Dataset | Used for | Source (link) | Pinned version | In this repo |
|---|---|---|---|---|
| LFW deep-funneled | Verification test (6,000 pairs) | [Kaggle `jessicali9530/lfw-dataset`](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset) | `archive.zip` SHA-256 in [configs/models.lock.json](configs/models.lock.json) | Pair list ([lfw_pairs.json](Version1/results/raw/dataset_manifests/lfw_pairs.json)), per-image manifest |
| MSU-MFSD first-frame subset (unofficial copy) | Liveness test | [github.com/sunny3/MSU-MFSD](https://github.com/sunny3/MSU-MFSD) | Commit in [configs/models.lock.json](configs/models.lock.json) | Per-image manifest |
| Kaggle anti-spoofing, free 45-file sample | Liveness test, combined pipeline | [Kaggle `tapakah68/anti-spoofing`](https://www.kaggle.com/datasets/tapakah68/anti-spoofing) | `archive.zip` SHA-256 in [configs/models.lock.json](configs/models.lock.json) | Per-frame manifest |
| Team videos, session 1 (3 people; live, phone-screen replay; bright, dim) | **Calibration** (first 4 s of p01/p02 videos), liveness and combined-pipeline test (rest) | [Version1/private/](Version1/private/) | this repo | Videos, per-frame manifest, calibration manifest, all scores |
| Team videos, session 2 (3 people; live, paper photo; bright, dim; glasses, no glasses) | Test only | [Version1/private/session2/](Version1/private/session2/) | this repo | Videos, per-frame manifest, all scores |

**Not redistributed here:**
- **Images and videos of the public datasets.** They have their own licences and download terms; get
  them from the links above and check the hashes. CelebA-Spoof (the liveness model's training set) is
  deliberately not used for testing.
- **Cached face crops** (`private/cache/*.npz`); `eval/prepare_data.py` rebuilds them from the
  datasets and team videos.

**Team videos** are in the repo (`<name>_<kind>_<lighting>[_<glasses>].<mp4|webm>`). Results files
name people by pseudonym: mabel = `p01`, simion = `p02`, alphanso = `p03`. The per-frame manifests
list exactly which frames of each video were used for calibration and test.

### Sample manifests (which frames were calibration and test)

[Version1/results/raw/dataset_manifests/](Version1/results/raw/dataset_manifests/), one CSV per
dataset (no pixels): dataset, pseudonymised person, attack kind, lighting, glasses, source
video/file, split (`calib` / `test`), frame time, detected face width. `det320/` and `det480/` are the
same for the smaller detector inputs. Regenerate with `python eval/export_manifests.py`.

- Calibration set (seed 0, 128 frames): [quantization_manifest_s0.json](Version1/results/raw/quantization_manifest_s0.json);
  detector: [quantization_manifest_detector_det320_s0.json](Version1/results/raw/quantization_manifest_detector_det320_s0.json).

## Models and software versions

- [configs/models.lock.json](configs/models.lock.json): liveness repo commit, `buffalo_sc` download
  URL, dataset hashes and download dates, SHA-256 of every FP32 model and every INT8 model we
  produced. `app/pipeline.py` refuses to run if a model file does not match its hash.
- INT8 models are not committed (licence of the source models); `quantize/quantize.py` and
  `quantize/quantize_detector.py` rebuild them, and the rebuild reproduces the pinned hashes bit for bit.
- [configs/ablation/](configs/ablation/): one pipeline config per quantization cell (preprocessing,
  thresholds, model paths).
- [Version1/requirements.lock.txt](Version1/requirements.lock.txt): exact Python package versions
  (Python 3.11, ONNX Runtime 1.30.0).
- Hardware and OS of each run: `results/raw/bench/<pc|pi>/isolated_host.json`, and in every power run
  folder.

## Experimental data and logs

All under [Version1/results/](Version1/results/): `raw/` holds per-sample and per-run logs, `processed/`
the tables built from them, `figures/` the plots.

| What | Raw logs | Processed |
|---|---|---|
| Accuracy (LFW pair scores, liveness scores, combined attempts, embedding fidelity), PC | [raw/](Version1/results/raw/) `*.csv` | [processed/summary.md](Version1/results/processed/summary.md) |
| Accuracy on the Pi (and PC vs Pi comparison) | [raw/pi/](Version1/results/raw/pi/) | [processed/pi/](Version1/results/processed/pi/), [compare_pc_vs_pi.csv](Version1/results/processed/compare_pc_vs_pi.csv) |
| Accuracy at detector input 480 / 320 | [raw/det480/](Version1/results/raw/det480/), [raw/det320/](Version1/results/raw/det320/) | [processed/det480/](Version1/results/processed/det480/), [processed/det320/](Version1/results/processed/det320/) |
| Detect-every-K, liveness threshold tuning, smoothing (videos in frame order) | [raw/sequential/](Version1/results/raw/sequential/), [raw/sequential_det-int8nodw/](Version1/results/raw/sequential_det-int8nodw/) | [processed/sequential/](Version1/results/processed/sequential/), [processed/sequential_det-int8nodw/](Version1/results/processed/sequential_det-int8nodw/) |
| INT8 vs FP32 detector boxes and landmarks | [raw/detector_fidelity_det320.csv](Version1/results/raw/detector_fidelity_det320.csv) | [processed/detector_fidelity_det320.csv](Version1/results/processed/detector_fidelity_det320.csv) |
| Latency, memory, CPU time (PC and Pi) | [raw/bench/](Version1/results/raw/bench/) | `processed/bench_*.csv` |
| Power (Pi, FNB58 meter at 100 samples/s): meter trace, phase markers, Pi stdout, per-config summary per run | [raw/power/pi/](Version1/results/raw/power/pi/) (one folder per run) | `processed/power_pi*.csv` |

Power runs used in the report: `20261115_202340` + `20261115_212636` (main grid),
`20261116_192635` + `20261116_194915` (int8nodw), the six `20261116_2247`–`20261117_0149` runs
(detector size x detect-every), `20261117_231157` + `20261117_234249` (INT8 detector).
`raw/power/pitest/` and `raw/power/idle_check/` are short setup checks, not used for results.
RSS in runs before 2026-11-16 overstates FP32-recognizer configs (a benchmark frame-loading artifact,
explained in [AGENTS.md](AGENTS.md)); their latency and power are unaffected.
