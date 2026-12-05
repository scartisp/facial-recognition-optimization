# Optimizing Facial Recognition Models to Improve Power and Speed Efficiency

**Post-training INT8 quantization of a two-model face-authentication pipeline on a Raspberry Pi 4**

Simion Cartis, Mabel Hurd, Alphanso Davis-Moses

*Final report, Edge AI Optimization. Draft 1, 2026-12-04.*

---

## Abstract

Face authentication on a small device needs two neural networks: a recognizer that decides whether a face belongs to the enrolled user, and a liveness model that decides whether the face is real or a photo or screen held up to the camera. We asked whether both pretrained FP32 models can be quantized to 8-bit integers (INT8) to save power and time on a Raspberry Pi 4 CPU without weakening security. We built the pipeline (SCRFD-500MF face detector, MobileFaceNet recognizer, MiniFASNetV2-SE liveness model), quantized the models with ONNX Runtime static post-training quantization, and measured latency, whole-board energy with an inline USB power meter, memory, and security error rates on public datasets and on our own recorded videos.

Quantization alone saved little. Fully quantized INT8 models were **slower** than FP32 on the Pi's Cortex-A72 and cost 3.5-6.6% **more** energy per frame. Only a variant that keeps depthwise convolutions in FP32 ("INT8 except depthwise") was faster, saving about 2% energy per frame. Reducing the work of the face detector (320x320 input, detection on every fifth frame) saved far more. The final configuration, which combines those detector settings with INT8-except-depthwise for all three models, used **391 mJ per frame instead of 1,106 mJ (-65%)** and ran at **11.8 instead of 4.3 frames per second**. No impostor was accepted by FP32 or by the final configuration on our videos. However, INT8 shifts liveness scores toward "real": on recordings from a later day, paper photos passed liveness in 11.9% of frames for the final configuration versus 7.5% for the FP32 baseline. The damage is an offset rather than a loss of separability, and a threshold tuned on data from the same conditions recovers FP32-level security, but such data would not exist in a real deployment.

---

## 1. Introduction

### 1.1 Problem and motivation

Face authentication is increasingly done on the device itself (door locks, kiosks, laptops, embedded access control) instead of in the cloud. Running on the device keeps biometric data local and works without a network, but such devices have small CPUs, limited power budgets, and sometimes run on batteries. Every frame the camera delivers must be processed by several neural networks, so the cost of each inference directly sets the frame rate, the response time, and the energy drawn.

A common way to make neural networks cheaper is **quantization**: storing weights and computing activations as 8-bit integers instead of 32-bit floating-point numbers. INT8 models are four times smaller, and on hardware with fast integer arithmetic they can run faster and use less energy. The catch is accuracy. In a face-authentication system, "accuracy" is a security property: a quantized model that lets more impostors or photo attacks through is a failure, even if it saves power.

### 1.2 Research question

> **Can both models of a face-authentication pipeline be quantized from FP32 to INT8 for power and speed efficiency on a Raspberry Pi 4 while keeping security-relevant accuracy (impostors accepted, spoofs accepted, genuine users rejected)?**

We broke it into four sub-questions:

1. **Efficiency.** How much do latency (median and 95th percentile) and energy per frame change on the Pi's CPU?
2. **Security.** How do false acceptance and false rejection rates change, for each model and for the combined pipeline?
3. **Uniformity.** Is any accuracy loss spread evenly, or concentrated in a condition such as dim light, an attack type, or a person?
4. **Runtime (stretch).** Does a tuned runtime add speed beyond quantization alone?

### 1.3 Approach and summary of results

We did not train any model. We took two existing pretrained FP32 models, quantized them ourselves, and changed one thing at a time, measuring each change on the Pi against a fixed FP32 baseline. Section 2 explains the background, Section 3 the setup, and Section 4 the results in the order we obtained them: quantization alone (4.1-4.2), then the detector (4.3-4.4), then the final configuration (4.5-4.6). Section 5 interprets the results and Section 6 discusses limitations, including the fact that background activity on the Pi (Wi-Fi, desktop) was not controlled during power measurements.

In short: on this CPU, quantization by itself is close to a negative result for speed and energy, and only selective quantization helps. Most of the final 65% energy saving comes from doing less detector work. The main security cost of quantization is a shift in liveness scores that lets more photo attacks through at the unchanged threshold.

---

## 2. Background

### 2.1 A two-model authentication pipeline

A face **recognizer** maps a face image to an *embedding*, a vector of numbers (512 here) such that images of the same person give vectors pointing in similar directions. Verification compares the embedding of the live face with the embedding stored at enrollment using cosine similarity, and accepts if it is above a threshold. A recognizer cannot tell a real face from a printed photo of the same face: the photo produces nearly the same embedding. That is why a second model is needed.

A **liveness** (presentation-attack detection, or anti-spoofing) model looks at texture, reflections and other cues to decide whether the face in front of the camera is real or an attack such as a printed photo or a phone screen replaying a video. We only call a photo attack a meaningful quantization question if a liveness model is in the pipeline, so both models are in scope.

### 2.2 Post-training quantization

**Post-training quantization (PTQ)** converts a trained FP32 model to INT8 without retraining. Each tensor x is represented as `x ≈ scale × (q − zero_point)` with q an 8-bit integer. Weights are known in advance; for activations, *static* PTQ runs a small **calibration set** through the model once and records the range of values each layer produces (here with the *MinMax* method: the smallest and largest value seen). The choices we varied:

- **Per-tensor** quantization uses one scale per layer; **per-channel** uses one scale per output channel, which keeps more precision when channels have very different ranges.
- **QDQ format** (the ONNX Runtime default) inserts explicit *Quantize* and *Dequantize* nodes around each quantized tensor; the runtime then fuses them into integer kernels where it can. Where an operator has no integer kernel, the tensor is converted back to FP32 and later re-quantized, which costs time.

**Quantization-aware training (QAT)**, which fine-tunes the model while simulating quantization, usually recovers more accuracy but needs training data and a training setup. We stayed with PTQ.

### 2.3 Depthwise convolutions

Both models, and the detector, are "mobile" architectures built from *depthwise separable* convolutions: a cheap **depthwise** 3x3 convolution that filters each channel separately, followed by a **pointwise** 1x1 convolution that mixes channels. Depthwise layers hold very few weights and do very little arithmetic per output, so their cost is dominated by memory access and kernel overhead rather than by multiplications. This matters for INT8 performance (Section 5.1).

### 2.4 Security metrics

| Term | Meaning | Kind of error |
|---|---|---|
| **FAR** (false acceptance rate) | share of different-person attempts the recognizer accepts | security |
| **FRR** (false rejection rate) | share of genuine attempts rejected | convenience |
| **EER** (equal error rate) | error rate at the threshold where FAR = FRR; lower = better separation | summary |
| **TAR @ FAR = 0.1%** | share of genuine pairs accepted when the threshold allows 1 false accept in 1,000 | summary |
| **APCER** | share of attacks (photos, screens) the liveness model accepts as live | security |
| **BPCER** | share of live faces the liveness model rejects as attacks | convenience |
| **Spoof FAR** | share of attacks of the enrolled user that pass the *whole* pipeline | security |

APCER and BPCER follow ISO/IEC 30107-3 [14]. All rates are reported with counts and 95% Wilson score intervals [16] in the result files; in this report we mostly quote the rates.

---

## 3. System and Experimental Setup

### 3.1 Pipeline

![The authentication pipeline](figures/fig1_pipeline.png)

**Figure 1.** *The authentication pipeline. The detector finds the face and five landmarks (eye centres, nose tip, mouth corners). The liveness model sees a square crop around the face; the recognizer sees a crop rotated and scaled so the landmarks line up. A frame is accepted only if both checks pass. In every configuration the two thresholds stay fixed at their FP32 values, as a deployed system would keep them.*

- **Detector:** SCRFD-500MF (`det_500m.onnx`) [3] from InsightFace's `buffalo_sc` pack. It returns face boxes and five landmarks; the pipeline keeps the largest face. Its input size (640, 480 or 320 pixels square) and how often it runs are settings we varied (Section 4.3).
- **Liveness:** MiniFASNetV2-SE [5] as packaged by `facenox/face-antispoof-onnx` [6] (`best_model.onnx`, trained on CelebA-Spoof [7]). We reuse the repository's own crop and preprocessing: the face box expanded 1.5x, letterboxed to 128x128, RGB, scaled to [0, 1]. The score is the real logit minus the spoof logit, and a frame is live if the score is at least 0 (probability of "real" at least 0.5, the authors' default).
- **Recognizer:** MobileFaceNet [1] trained with ArcFace loss [2] on WebFace600K [4] (`w600k_mbf.onnx`). Input: 112x112 aligned crop, RGB, normalized to [-1, 1].
- **Verification threshold:** cosine similarity ≥ **0.2421**, the threshold at which the FP32 recognizer falsely accepts 0.1% of different-person pairs on LFW (Section 3.4).

All evaluation, calibration and benchmark code calls the same `Pipeline` class (`Version1/app/pipeline.py`), so preprocessing cannot differ between FP32 and INT8. Normalization constants are pinned in the configuration rather than inferred from the model graph, because InsightFace infers them from the first graph nodes, which quantization changes.

**Why these models.** Both are small, widely used, and available as FP32 ONNX files. The liveness repository also ships its own INT8 model; we deliberately did not use it, because the research question is about the quantization step itself, which we needed to control and record. One property of the baseline should be kept apart from quantization: according to InsightFace's model zoo, MobileFaceNet scores well below the larger ResNet-50 model on their MR-ALL benchmark (71.87 vs 91.25), with the largest gap on the East Asian subset (51.03 vs 74.96). That is a limitation of the FP32 baseline, not something quantization introduced.

### 3.2 Hardware and software

| Item | Details |
|---|---|
| Device | Raspberry Pi 4 Model B Rev 1.5, 8 GB RAM, 4x Cortex-A72 at 1.8 GHz (ARMv8.0: **no INT8 dot-product instructions**) |
| OS | Raspberry Pi OS 64-bit (Debian 13), kernel 6.18; desktop and Wi-Fi left enabled; accessed over SSH |
| Runtime | Python 3.11, ONNX Runtime 1.30.0 (CPU execution provider), OpenCV 4.12, NumPy 2.2.6 |
| Power meter | FNIRSI FNB58 USB meter inline on the Pi's USB-C supply, 100 samples/s, logged from a PC |
| Development PC | x86-64 Windows; used for quantization and accuracy evaluation |

**Why a Pi CPU and no accelerator.** An Edge TPU (Coral) would have forced us to work around operator support (PReLU, transposes, graphs split between TPU and CPU). That is a compiler problem, not a quantization one. A CPU-only target also reflects the cheapest kind of device this pipeline would run on.

Accuracy was measured on the PC. We checked that the Pi produces the same outputs: FP32 scores agree within 1e-5, and INT8 changes no LFW decision and 2 of 968 liveness decisions. Accuracy results therefore hold on the Pi.

### 3.3 Quantization variants

We applied ONNX Runtime static PTQ [8] with QDQ format, signed INT8 weights and activations, MinMax calibration, and 128 calibration frames drawn with a fixed seed (0). Four precisions were tested for each model:

| Label | What is quantized |
|---|---|
| **FP32** | nothing (baseline) |
| **INT8 per-tensor** | all supported operators, one scale per tensor |
| **INT8 per-channel** | all supported operators, one scale per output channel for weights |
| **INT8 except depthwise** | as per-channel, but every convolution with more than one group (the depthwise layers) stays FP32: 16 layers in the recognizer, 17 in the liveness model, 20 in the detector |

The recognizer was first converted from ONNX opset 11 to 13 (needed for per-channel quantization; FP32 outputs verified bit-identical). The 4 x 4 grid of recognizer and liveness precisions gives 16 configurations. The INT8 files are rebuilt from scripts and their SHA-256 hashes are pinned (Appendix A); a rebuild reproduces them bit for bit. The "except depthwise" variant was added after the first Pi measurements showed full INT8 was slow (Section 4.1); we followed the project rule of escalating one step at a time (per-tensor, then per-channel, then selective), and did not reach QAT.

The detector was kept in FP32 for most of the project, so that detector changes and model changes stayed separate. At the end we also quantized it (static 320x320 input, INT8 except depthwise, same calibration frames; Section 4.4).

### 3.4 Data

| Dataset | Contents | Used for |
|---|---|---|
| **Team videos, session 1** | 3 people; live face and phone-screen replay; bright and dim light; 1080p webcam | First 4 s of each video: calibration (two people) and enrollment. Rest: testing |
| **Team videos, session 2** | Same 3 people, later day, same room; live face and paper-photo attack; bright and dim; with and without glasses | Testing only |
| **LFW** (deep-funneled) [9] | 6,000 standard face pairs (3,000 same person, 3,000 different) | Recognizer: EER, FAR, FRR, TAR, and the verification threshold |
| **MSU-MFSD** first-frame subset [10] | 35 live and 105 attack images (printed photo, iPad and iPhone replay) | Liveness test |
| **Kaggle anti-spoofing sample** [11] | Free 45-file sample: selfies, videos, A4 and cut-out printouts, screen replays | Liveness and full-pipeline test |

**Calibration** used 128 frames from the first 4 seconds of two people's session-1 videos (p01, p02). No test frame was ever used for calibration. The third team member (p03) was recorded later and appears only in test data. The liveness model was not evaluated on CelebA-Spoof, its training set. The MSU-MFSD copy is unofficial (approved by the instructor for this project) and only its first frames are used. Team members are named by pseudonym (p01-p03) in all result files.

**Why these datasets.** LFW is the standard verification benchmark and gives a large number of impostor pairs for setting a threshold. The public liveness sets give different attack types and cameras. Our own videos are the closest to deployment (one webcam, one room, our faces), and session 2, recorded on a later day with a new attack type (paper photos), tests whether results carry over to conditions not seen in calibration.

### 3.5 Measurement method

**Latency.** Model-only latency: each model run 500 times on a fixed input after warm-up, reporting median (p50) and 95th percentile (p95), with ONNX Runtime's default thread count (4) and with 1 thread. Full-pipeline latency is the time from frame to decision, measured in the sustained power runs.

**Power and energy.** `bench/power_run.py` on the PC starts the meter logger, then runs the benchmark on the Pi over SSH. The Pi first idles for 60 s (baseline), then for each configuration: load the models, warm up, run frames back-to-back for 60 s (sustained phase), and cool down to 50 °C before the next configuration. Phase boundaries are sent to the PC with timestamps; the clocks of both machines are NTP-synced (measured agreement about 0.04 s). Each sweep was run twice, once in forward and once in reverse order, to balance drift and temperature. The main metric is **whole-board energy per frame**: mean power during the sustained phase divided by frames per second. We also report idle-subtracted ("active") energy. No run throttled (checked with the Pi firmware's `throttled` flag), and the CPU ran at 1.8 GHz throughout.

**Accuracy on still images.** Each image or sampled frame gets one decision. Rates use the fixed FP32 thresholds.

**Accuracy on video (sequential evaluation).** To test detector settings that skip frames, `eval/sequential_eval.py` plays all 36 team videos in frame order at 10 processed frames per second (about the Pi's final frame rate), runs the detector every K-th frame and reuses its box in between, and counts a frame with no face as a reject. Each person is enrolled from the first 4 s of their bright live video and also acts as the impostor for the other two. Consecutive frames are highly correlated, so the Wilson intervals from these thousands of frames are much too narrow; we treat differences of a point or two as noise.

---

## 4. Results

### 4.1 Quantization alone: INT8 is slower on the Pi, except when depthwise layers stay FP32

![Model-only latency on the Pi](figures/fig2_model_latency_pi.png)

**Figure 2.** *Model-only inference time on the Raspberry Pi 4 (ONNX Runtime, 4 threads, 500 runs after warm-up; bar = median, whisker to 95th percentile; dashed line = FP32). Full INT8 makes the recognizer 29-30% slower and the liveness model 18-19% slower. Keeping depthwise convolutions in FP32 makes the recognizer 13% faster than FP32 (45.6 vs 52.5 ms), while the liveness model stays 4% slower.*

Figure 2 contradicts the usual expectation that INT8 is faster. Both fully quantized variants are slower than FP32 for both models. The same holds with one thread (recognizer 124.5 ms FP32 vs 136.4-136.7 ms INT8; liveness 38.6 vs 42.5-42.8 ms), and it also held on the x86 PC. Only INT8 except depthwise beats FP32, and only for the recognizer (1 thread: 105.2 vs 124.5 ms, -15%). Section 5.1 explains why.

![Energy per frame by precision](figures/fig3_energy_by_precision.png)

**Figure 3.** *Whole-board energy per frame of the full pipeline on the Pi (640x640 detector on every frame), relative to FP32 measured in the same power run. Bars show the mean of the forward and reverse passes; whiskers show the range between passes. Full INT8 costs 3.5-6.6% more energy per frame; INT8 except depthwise is the only variant below FP32 (-2.1%).*

Energy follows speed (Figure 3). Full INT8 draws fewer watts (4.47-4.53 W versus 4.75-4.78 W for FP32), but only because fewer cores are busy at a time (CPU-seconds per second fall from about 3.0 to 2.8), not because the work is more efficient; it processes fewer frames per second (about 4.0 versus 4.4 fps), so each frame costs more energy. INT8 except depthwise saves about 2% (1,042 vs 1,065 mJ per frame), which is only about twice the difference between the two passes. Its full-pipeline median latency (221.5 ms) is indistinguishable from FP32 (222.8 ms), because the detector at 640x640 takes about 138 ms of each frame.

**Answer to sub-question 1 (quantization alone):** on a Cortex-A72 CPU with ONNX Runtime, standard INT8 PTQ makes this pipeline slower and costs more energy per frame. Selective quantization gives a small gain of a few percent.

### 4.2 Accuracy of the quantized models

#### Recognizer

![LFW ROC](figures/fig4_lfw_roc.png)

**Figure 4.** *Receiver operating characteristic of the four recognizer variants on LFW (6,000 pairs, detector at 320x320). The curves overlap almost everywhere; differences at the far left rest on one or two pairs. The dashed line marks the operating point, FAR = 0.1%.*

**Table 1.** Recognizer on LFW at the fixed threshold 0.2421 (detector at 320x320; 3,000 impostor pairs, 3,000 genuine pairs).

| Recognizer | EER | FAR at threshold | FRR at threshold | Mean cosine to FP32 embedding (LFW / session 2) |
|---|---|---|---|---|
| FP32 | 0.37% | 0.10% | 0.63% | 1 |
| INT8 per-tensor | 0.40% | 0.13% | 0.77% | 0.954 / 0.941 |
| INT8 per-channel | 0.33% | 0.10% | 0.67% | 0.976 / 0.961 |
| INT8 except depthwise | 0.40% | 0.10% | 0.70% | 0.991 / 0.984 |

The recognizer is robust to quantization (Figure 4, Table 1). EER moves by at most 0.07 percentage points, which is about two pairs out of 3,000. The last column shows how close each INT8 embedding is to the FP32 embedding of the same face: INT8 except depthwise is the most faithful, and per-tensor the least. On the team videos, no recognizer variant accepted a different person (0 of 1,366 cross-person attempts on sampled frames: 432 from session 1, 934 from session 2). On the small Kaggle sample, where each person is enrolled from a single selfie, 0-1 of 840 impostor attempts were accepted at 320x320, including 0 for FP32 and INT8 except depthwise; at 640x640, FP32 itself accepted 5 of 848, so this set mostly measures the weakness of one-selfie enrollment.

#### Liveness

![Liveness score shift](figures/fig5_liveness_score_shift.png)

**Figure 5.** *Difference between the INT8 and FP32 liveness score for the same face (boxes: middle 50%; whiskers: 5th-95th percentile; detector at 320x320). Positive means INT8 thinks the face is more "real". Full INT8 shifts scores upward on every set, by a median of +1.6 logits on session 1 and +3.7 on session 2 (per-channel). INT8 except depthwise shifts least (median +0.4 and +1.5; slightly negative on the public sets).*

**Table 2.** Liveness at the default threshold (score ≥ 0), detector at 320x320, one decision per image or sampled frame.

| Test set | Metric | FP32 | INT8 per-tensor | INT8 per-channel | INT8 except depthwise |
|---|---|---|---|---|---|
| Session 1 (test) | APCER / BPCER | 6.7% / 25.5% | 7.7% / 13.4% | 7.2% / 13.0% | 8.2% / 23.1% |
| Session 2 | APCER / BPCER | 9.3% / 49.0% | 17.6% / 24.4% | 25.8% / 13.7% | 12.9% / 29.3% |
| MSU-MFSD | APCER / BPCER | 45.7% / 0% | 55.2% / 0% | 64.8% / 0% | 41.9% / 0% |
| Kaggle sample | APCER / BPCER | 13.5% / 33.3% | 19.2% / 26.3% | 20.2% / 23.7% | 11.4% / 36.0% |
| | AUC, session 2 | 0.900 | 0.880 | 0.893 | 0.885 |

The liveness model is where quantization does damage (Figure 5, Table 2). INT8 moves scores toward "real" for both live faces and attacks. At a fixed threshold, this lowers BPCER (fewer live faces rejected) and raises APCER (more attacks accepted). The effect is strongest on session 2, recorded on a later day with paper photos never seen during calibration: full INT8 per-channel nearly triples APCER (9.3% to 25.8%). INT8 except depthwise roughly halves the shift and is close to FP32 on the public sets (MSU-MFSD 41.9% vs 45.7%, Kaggle 11.4% vs 13.5%), but still lets more photos through on session 2 (12.9% vs 9.3%).

The area under the ROC curve (AUC) barely changes (0.88-0.89 vs 0.90 on session 2). The ability to rank live faces above attacks is mostly intact; what changes is where the scores sit relative to the threshold. This distinction drives Section 4.6.

**Where the loss is concentrated (sub-question 3).** On session 2, the extra accepted photos come mostly from bright light. For INT8 per-channel, bright-light APCER rises from 15.7% to 39.0% while dim-light APCER moves from 0.6% to 7.8%; for INT8 except depthwise, bright rises to 21.0% and dim to 1.9%. Glasses made little difference to the shift. The baseline itself is far from ideal on our camera: FP32 rejects 49% of live session-2 frames (64% in dim light). The public liveness sets do not carry demographic labels, and with three people we cannot make demographic claims; the fairness analysis is therefore limited to lighting and attack type.

### 4.3 Detector settings: the largest saving comes from doing less detection

Profiling the full pipeline showed that the detector, not the two models we were quantizing, dominated each frame: about 138 ms of the 225 ms at 640x640. We therefore tested two detector settings:

- **Input size** 640, 480 or 320 pixels square. A smaller input means fewer pixels to process and may miss small faces.
- **Detect every K-th frame** (K = 1, 3, 5). On frames in between, the last face box is reused, and only the liveness model and the recognizer run.

We measured all 27 combinations of {FP32, INT8 per-channel, INT8 except depthwise} x {640, 480, 320} x {K = 1, 3, 5} on the Pi, each for 60 s, in a forward and a reverse pass.

![Detector sweep energy](figures/fig6_detector_sweep_energy.png)

**Figure 6.** *Whole-board energy per frame on the Pi for each detector input size (panels), detection interval (x-axis) and precision (lines; both models at the same precision). Each point is the mean of two passes; whiskers show the range (mostly under 2%, about 6% at 640/every frame). Going from 640 to 320 alone saves 47% for FP32 (1,106 to 588 mJ); adding detection on every 5th frame brings the saving to 59% (456 mJ). INT8 except depthwise is the cheapest precision at every setting, and full INT8 the most expensive.*

Figure 6 is the central efficiency result. Within any one panel, the vertical gap between precisions is small (3-12% between INT8 except depthwise and FP32); moving between panels or along the x-axis changes energy by a factor of two or more. Two further patterns:

- **Diminishing returns from skipping.** Detecting every 3rd frame already captures most of the saving from skipping; every 5th adds a little more. At 320 the detector is cheap enough that skipping matters less (588 → 456 mJ) than at 640 (1,106 → 567 mJ).
- **The quantization gain grows as the detector shrinks.** INT8 except depthwise saves 3% over FP32 at 640/every frame but 12% at 320/every 5th, because the recognizer and liveness model become a larger share of each frame.

**Speed.** Frame rate rose from 4.3 fps (FP32, 640, every frame) to 10.6 fps (FP32, 320, every 5th) and 11.5 fps (INT8 except depthwise). With K > 1, the median frame is one without detection (about 85 ms FP32, 79 ms INT8 except depthwise) and the 95th percentile is a frame with detection (about 118-124 ms at 320).

**Accuracy cost of a smaller detector.** At 320x320, the detector found as many or more faces as at 640 on all sets, and LFW EER was the same or better (FP32 0.37% vs 0.44%). Photo APCER on session 2 rose slightly (FP32 8.0% to 9.3%).

**Accuracy cost of skipping detection.** Reusing a stale box could weaken both checks, so we measured it on the team videos played in order (Section 3.5). On session 2 at 320, moving from detection on every frame to every 5th raised APCER by about one point (FP32 9.3% to 10.1%; INT8 except depthwise 13.9% to 15.0%) and raised the combined FRR for INT8 by a few points (INT8 except depthwise 30.6% to 33.8%), because stale landmarks give a slightly worse alignment and lower cosine similarity. FP32 and INT8 except depthwise accepted no impostor frame in any setting (0 of 4,622 on session 2); full INT8 per-channel accepted a single impostor frame in a few settings (1 of 2,158-4,622). We judged a one-point APCER cost acceptable for the 22-26% energy saving that every-5th-frame detection gives at 320.

### 4.4 Quantizing the detector

With the detector settings fixed at 320x320, we also quantized the detector (INT8 except depthwise, same calibration frames, static 320x320 input). On the Pi, the detector alone went from 38 ms to 27 ms (-29%), and the file from 2.52 to 0.81 MB. Whole-board energy per frame fell by 7.5-9.4% when detecting on every frame but only 2.0-2.3% when detecting on every 5th frame, since the detector then runs on one frame in five.

The INT8 detector is not free. When both versions find a face, the boxes agree closely (mean overlap, IoU, 0.97; landmark error 2.5% of the distance between the eyes). But the INT8 detector **misses 155 of the 6,153 faces** that FP32 finds (never the reverse), and the misses are concentrated: 126 of them are in one video, p03's live face in dim light (126 of 177 frames). p03 was not in the calibration set, and dim frames are darker than most calibration frames. This is exactly the kind of concentrated loss sub-question 3 asked about. A missed face is a rejection, so it costs convenience (and in fact slightly lowers APCER), not security.

### 4.5 The final configuration

![Steps to the final configuration](figures/fig7_steps_to_final.png)

**Figure 7.** *Whole-board energy per frame on the Pi, step by step from the FP32 baseline to the final configuration (whiskers: range of forward and reverse passes; frame rate above each bar). Steps 1-4 come from the detector sweep; step 5 comes from the INT8-detector runs. Detector changes (steps 2-3) account for most of the saving; quantizing all three models (steps 4-5) adds the rest.*

The final configuration quantizes all three models (INT8 except depthwise), runs the detector at 320x320 on every 5th frame, keeps both thresholds unchanged, and averages the liveness score over the last second of frames (Section 4.6). Figure 7 shows the path. Within the INT8-detector runs, quantizing all three models at the final detector settings took energy per frame from 450 to 391 mJ (-13%); the detector settings alone account for the rest of the 65%.

**Table 3.** Efficiency of the final configuration against the FP32 baseline on the Pi (60 s sustained per configuration, forward and reverse pass).

| Metric | FP32 baseline (640, every frame) | Final | Change |
|---|---|---|---|
| Whole-board energy per frame | 1,106 mJ (1,073-1,140) | 391 mJ (386-396) | -65% |
| Idle-subtracted energy per frame | 620 mJ | 224 mJ | -64% |
| Frame rate | 4.3 fps | 11.8 fps | 2.7x |
| Latency p50 / p95 | 228 / 238 ms | 79 / 106 ms | -65% (p50) |
| Mean board power | 4.80 W | 4.60 W | -4% |
| Process memory (peak RSS) | 375 MB | 334 MB | -11% |
| Model files on disk (3 models) | 18.1 MB | 5.3 MB | -71% |

Power barely changes (Table 3): the Pi draws about 4.6-4.8 W whenever it is busy, about 2 W when idle. The saving comes from finishing each frame faster, not from drawing less power while working. The final p95 latency is a frame on which the detector runs; the median is a frame on which it does not.

**Table 4.** Security of the final configuration on the team videos (per-frame rates, videos played in order at 10 frames/s).

| Metric | Session 2, FP32 | Session 2, final | Session 1 test, FP32 | Session 1 test, final |
|---|---|---|---|---|
| Attacks accepted by liveness (APCER) | 7.5% | 11.9% | 5.2% | 5.7% |
| Live faces rejected by liveness (BPCER) | 49.5% | 29.6% | 27.5% | 24.3% |
| Genuine user rejected by pipeline (FRR) | 49.5% | 33.5% | 27.7% | 25.1% |
| Impostors accepted | 0 / 4,622 | 0 / 4,622 | 0 / 2,158 | 0 / 2,158 |

Session 2 has 1,789 attack frames (paper photos) and 2,311 live frames; session 1 test has 1,015 attack frames (screen replays) and 1,079 live frames. Table 4 shows that the final configuration never accepted an impostor and is close to FP32 on session 1, whose attack type (screen replay) matches the calibration window. On session 2, more paper photos pass (11.9% vs 7.5% of frames). The lower rejection rate of live faces looks like an improvement, but it is the same upward score shift seen in Figure 5, not a better model: the final configuration accepts more of everything.

**Answer to sub-question 2:** the recognizer's security is unaffected by quantization. The liveness model's security is weakened: at the unchanged threshold, the final configuration accepts about 1.6 times as many photo-attack frames as FP32 on recordings from a later day.

### 4.6 Can a different liveness threshold or score smoothing fix the shift?

Because INT8 mostly shifts liveness scores rather than scrambling them, an obvious fix is to raise the INT8 threshold. The question is what data to choose it from. We tried three things, with the rules fixed before looking at test results:

1. **Tune on the calibration window** (session 1, first 4 s): pick the INT8 threshold that gives the same APCER as FP32 there.
2. **Tune on session 2, leave one person out:** choose the threshold on two people's session-2 frames, test on the third, and pool the three folds. Session 2 is then no longer pure test data, so this is a feasibility check.
3. **Smooth the score:** decide on the mean liveness score of the last 10 processed frames (1 s), with the threshold unchanged. This costs no extra computation.

![Session 2 operating points](figures/fig8_session2_operating_points.png)

**Figure 8.** *Liveness error trade-off on session 2 (detector 320, every 5th frame, INT8 detector for INT8 points). Lower-left is better; moving along the diagonal trades security (vertical) for convenience (horizontal). At threshold 0, the final configuration (blue circle) sits up and to the left of FP32 (grey circle). A threshold tuned on calibration frames moved the wrong way (-0.56, triangle). Only a threshold tuned on session-2 data (hollow diamond) lands on FP32's operating point. One second of smoothing (circle vs square) lowers APCER by 2.4 points at no extra cost.*

The results (Figure 8):

- **Tuning on calibration frames does not carry over.** On the calibration window, the INT8-except-depthwise shift is small, and the rule picked a *lower* threshold (-0.56), which let even more photos through on session 2 (17.6%). On session-1 test frames the same kind of tuning nearly matches FP32, because the conditions are the same. The size of the INT8 shift depends on conditions: about +0.2 logits on the calibration window, +1 to +4.6 logits needed on session 2.
- **Tuning on matching data recovers FP32-level security.** With session-2 thresholds from the other two people (+1.2 to +2.4 logits across folds), INT8 except depthwise reaches APCER 7.6% and BPCER 49.5%, essentially FP32's point. But the lower BPCER of INT8 then disappears, confirming it was the same offset. In a deployment, such data (the right attack type, recorded under the right conditions, with labels) would not normally exist.
- **Smoothing helps a little and is free.** Averaging over 1 s lowered session-2 APCER for INT8 except depthwise from 14.3% to 11.9% and for full INT8 per-channel from 25.9% to 20.2%, with BPCER unchanged or slightly lower; FP32 barely changed. Smoothing narrows the gap but does not close it, so it is in the final configuration and the threshold is not.

---

## 5. Discussion

### 5.1 Why INT8 is slower on this CPU, and why "except depthwise" is faster

The Cortex-A72 (ARMv8.0) has no INT8 dot-product instructions (`SDOT`/`UDOT`, introduced in ARMv8.2). Integer kernels must widen 8-bit values to 16 or 32 bits before multiplying, which removes much of INT8's arithmetic advantage. Three effects then decide the outcome:

- **Depthwise convolutions gain nothing and lose time.** The 16 depthwise layers of the recognizer hold only 1% of its weights (about 130 KB in FP32), which already fit in cache, and do only 9 multiply-adds per output. In INT8, ONNX Runtime spends more cycles unpacking values and zero-points than the FP32 NEON kernel spends computing.
- **PReLU forces conversions.** Both models use the PReLU activation (34 in the recognizer, 33 in the liveness model), which ONNX Runtime runs in FP32. In full INT8, each block goes INT8 → FP32 → INT8 → FP32 → INT8 around its two activations. Keeping the depthwise layer in FP32 merges the activation, the depthwise convolution and the next activation into one FP32 span and removes 96 of these conversions in the recognizer.
- **Large layers benefit from smaller weights.** 98.7% of the recognizer's weights are in 1x1 convolutions and the final fully connected layer: about 13 MB in FP32, far more than the Pi's 1 MB L2 cache. In INT8 they need a quarter of the memory traffic and run on packed matrix kernels. This is where INT8 except depthwise gains its 13%.

The liveness model gains nothing from the same treatment because it is small (1.8 MB in FP32, already mostly cache-resident) and has channel counts (13, 26, 52, 77, ...) that do not align with the 128-bit NEON vectors (16 INT8 values each). A profile of INT8 except depthwise (on the PC, 1 thread) shows that INT8 matrix operations take only about 15% of inference time; the rest is FP32 depthwise convolutions, FP32 PReLU and the conversions around them. Without retraining to replace PReLU, static PTQ on this runtime is close to its ceiling.

**Sub-question 4 (tuned runtime).** We did not test ONNX Runtime's XNNPACK execution provider. It is not included in the prebuilt Linux ARM packages (it would need a source build), it requires NHWC layout, and it does not support PReLU, so the graph would split after nearly every convolution with layout conversions in between. TFLite was not tried either. This sub-question remains unanswered.

### 5.2 What the results mean

The original hypothesis, that INT8 would make the pipeline faster and more energy-efficient, was not confirmed for quantization alone. Two findings matter more for anyone deploying a similar system:

1. **Profile the whole pipeline before optimizing a model.** The two models we set out to quantize were not the bottleneck; the shared face detector was. Shrinking its input and running it less often saved over half the energy, an order of magnitude more than quantization.
2. **Quantization error in a security model shows up as a threshold problem.** The liveness model's ranking ability survived (AUC almost unchanged), but its scores moved, and they moved by different amounts under different conditions. A fixed threshold calibrated on FP32 is then wrong for INT8 by an amount that cannot be predicted from the calibration data. A system that quantizes a liveness model needs a way to re-tune its threshold under deployment conditions, or it accepts a higher attack rate.

### 5.3 Unexpected findings

- **INT8 was slower.** We expected a modest speedup; we got a slowdown on both the PC and the Pi.
- **INT8 looked better for convenience.** Fewer live faces were rejected after quantization. This looked like an improvement until we saw that attacks were accepted more often for the same reason.
- **A memory "anomaly" was a benchmark artifact.** Early Pi runs showed about 2,000 MB of process memory with the FP32 recognizer and about 350 MB with INT8. The cause was the benchmark's frame loader, which decoded all 331 frames of a 1080p video (about 2 GB) and kept only 20; whether the C library returned the freed memory depended on what was allocated afterwards. After fixing the loader, all 16 configurations used 357-376 MB. Model precision affects process memory by only 2-5%, because the three models (about 25-30 MB together) are small next to Python, its libraries and the frame buffers.
- **The FP32 liveness model was poorly matched to our camera.** It rejected half of our live faces on session 2. Any deployment of this model would need a better-matched liveness model or threshold, regardless of precision.

---

## 6. Limitations, and What We Could Have Done About Them

### 6.1 Background processes during power measurement

The FNB58 meter measures the whole board, and we did not isolate the inference workload from everything else the Pi was doing. The Pi ran with its graphical desktop booted, Wi-Fi on (the SSH session that ran the benchmark used Wi-Fi), and the default set of background services. None of these were turned off or measured separately.

![Idle power noise](figures/fig9_idle_power_noise.png)

**Figure 9.** *Power drawn by the idle Pi over 3 minutes, from a setup check recorded with the desktop turned off and Wi-Fi on, nothing of ours running (`results/raw/power/idle_check/idle_desktop_off.csv`). Grey: raw 100 Hz samples; black: 1 s means; orange: 10 s means and their range. The board repeatedly steps between about 1.6 and 2.3 W for several seconds at a time, so 10 s means range from 1.62 to 2.18 W. Under load at the final detector settings, FP32 and INT8 except depthwise differ by only 0.24 W.*

Figure 9 shows why this matters. With nothing of ours running, and even with the desktop turned off, board power alternates between about 1.6 W and 2.0-2.3 W in blocks of a few seconds. We did not identify the source; Wi-Fi activity, the desktop and periodic system services are the likely candidates. The consequences for our results:

- **Noise.** Background activity adds variation to every 60 s mean. The swing between 10 s idle windows (0.57 W) is larger than the difference in mean power between FP32 and INT8 except depthwise under load (0.24 W). Averaging over 60 s and over two passes reduces this, and pass-to-pass spread was mostly under 2%, but small differences, such as the -2.1% of INT8 except depthwise at 640/every frame, are only about twice that spread.
- **A shifting baseline.** The idle baseline measured at the start of each run ranged from 1.94 to 2.11 W across runs. We compared configurations within the same run wherever possible, but cross-run comparisons (for example the final step in Figure 7) carry this uncertainty.
- **Diluted savings.** About 2 W of the 4.6-4.8 W under load is the board idling, including whatever the background was doing. Whole-board percentages therefore understate the saving in the work we control; the idle-subtracted figures (620 to 224 mJ, -64%) show the saving is similar either way, but idle subtraction assumes the background behaves the same while the CPU is busy, which we did not check.
- **CPU contention.** Background tasks compete with the four inference threads for the same cores, which can lengthen individual frames and inflate p95 latency.

**What we could have done:**

1. Disable Wi-Fi and Bluetooth (`rfkill block wifi`, `rfkill block bluetooth`) and either connect over Ethernet or run the benchmark unattended and copy the logs afterwards. Phase markers could have been written to a local log with timestamps instead of streamed over SSH.
2. Boot to the console instead of the desktop (`systemctl set-default multi-user.target`), turn off HDMI output, and stop unneeded services and timers (e.g. automatic package updates, printing, network discovery).
3. Fix the CPU frequency (performance governor) so the idle baseline does not depend on frequency scaling.
4. Quantify the background directly: measure idle power with Wi-Fi on and off and desktop on and off, and log per-process CPU usage during runs to attribute spikes.
5. Measure an idle baseline before *every* configuration and interleave configurations several times (A-B-A-B) rather than two passes, so slow drift cancels and confidence intervals can be computed.

### 6.2 Data

- **Three people, one room, one webcam.** Our own videos are the closest data to deployment but involve only three people, so per-person effects (such as the INT8 detector's misses on p03 in dim light) cannot be generalized, and no demographic analysis was possible. More participants, more sessions and more attack instruments (different printers, phones, masks) would make the security numbers more general.
- **Correlated frames.** Rates computed over thousands of video frames look precise, but neighbouring frames are nearly identical, so the true uncertainty is much larger than the Wilson intervals suggest. Reporting per-attempt results (for example, whether *any* frame within a 2 s attempt is accepted) would match how an attacker actually succeeds and would avoid this problem. We did not measure per-attempt rates.
- **Small or unofficial public sets.** The MSU-MFSD subset is an unofficial first-frame copy (35 live, 105 attack images) and the Kaggle set is a 45-file free sample. Full, official datasets (e.g. the complete MSU-MFSD, Replay-Attack, OULU-NPU) would give more reliable liveness numbers.
- **Calibration set.** Calibration used one seed (0), 128 frames, two of the three people, and only screen-replay attacks. Runs with seeds 1 and 2 were planned but not done, so we do not know how much the INT8 results depend on which frames were drawn. Including more people, dim frames and more attack types in calibration would likely have reduced both the INT8 detector's misses in dim light and the liveness shift on paper photos.

### 6.3 Methodology

- **Accuracy measured on the PC, efficiency on the Pi.** We verified that outputs match (FP32 within 1e-5, INT8 changing 2 of 968 liveness decisions), but the full sequential evaluation was not repeated on the Pi.
- **No live camera on the Pi.** The Pi had no webcam; the efficiency benchmark cycles 20 frames from one recorded video, and detect-every-K accuracy was evaluated by playing recordings at 10 frames/s on the PC. A live camera adds capture and decoding cost and real motion between frames.
- **End-to-end latency with separate thread pools.** The detector, liveness and recognizer sessions each create their own ONNX Runtime thread pool and contend for the CPU. We reported model-only timings where this matters, but did not tune thread settings, which could have changed the full-pipeline numbers.
- **One quantization method.** We used only MinMax calibration with ONNX Runtime. Percentile or entropy calibration, and quantization-aware training, might have reduced the liveness shift; we did not try them.

### 6.4 Scope

- **One runtime and one device.** Results are specific to ONNX Runtime's CPU kernels on a Cortex-A72. On a CPU with INT8 dot-product instructions (e.g. Raspberry Pi 5, Cortex-A76) or with another runtime, full INT8 may well be faster; the conclusion "INT8 is slower" should not be generalized beyond this setup.
- **Baseline model quality.** The MobileFaceNet recognizer's known weakness on some demographic groups and the liveness model's poor fit to our camera are properties of the FP32 models that this project did not address.

---

## 7. Conclusions and Future Work

**Can both models be quantized from FP32 to INT8 for power and speed efficiency while maintaining security?** Partly, and only selectively.

- **Efficiency.** On a Raspberry Pi 4 with ONNX Runtime, standard INT8 post-training quantization made both models slower and cost 3.5-6.6% more energy per frame. Keeping depthwise convolutions in FP32 was the only variant that paid off, saving about 2% at the original detector settings and up to 12% once the detector was cheaper.
- **Detector first.** Reducing the detector's input to 320x320 and running it on every 5th frame cut energy per frame by 59% on its own. Combined with selective quantization of all three models, the final configuration used 391 mJ per frame instead of 1,106 (-65%) at 2.7 times the frame rate.
- **Security.** The recognizer was unaffected, and the final configuration accepted no impostor on our videos. The liveness model was affected: its scores shift toward "real", so at the unchanged threshold more photo attacks pass (11.9% vs 7.5% of frames on a later day). The shift is an offset, not lost separability, and a threshold tuned on matching data restores FP32-level security, but the right threshold depends on conditions that calibration data did not cover.

**Broader impact.** On-device face authentication protects privacy by keeping biometrics local, and making it cheaper widens where it can run. Our results suggest two practical lessons. First, the gains attributed to quantization depend heavily on the hardware; on older ARM cores without integer dot-product support, engineers should measure before assuming INT8 is faster. Second, compressing a security model can change its operating point silently; INT8 even looked *better* by one convenience metric while being worse on security. Evaluations of compressed biometric models should report attack acceptance at the deployed threshold, on data from conditions not seen in calibration, and not only overall accuracy.

**Future work**, in order of expected value:

1. Re-run the power measurements with Wi-Fi, desktop and background services disabled, with repeated interleaved runs (Section 6.1).
2. Calibrate with more people, dim light and paper-photo attacks, and with seeds 1 and 2, to see whether a broader calibration set reduces the liveness shift and the INT8 detector's misses.
3. Report per-attempt attack success and evaluate on larger official liveness datasets.
4. Repeat the comparison on a CPU with INT8 dot-product instructions (Raspberry Pi 5) and with other runtimes (TFLite with XNNPACK; ONNX Runtime built with XNNPACK).
5. Implement the remaining pipeline-level savings: run liveness first and skip the recognizer when it fails, reuse the recognizer's embedding across frames between detections, and keep the small liveness model in FP32 while quantizing only the recognizer and detector (no score shift, at a small speed cost).
6. Try quantization-aware training, or replacing PReLU so more of the graph can stay in INT8.

---

## References

[1] S. Chen, Y. Liu, X. Gao, Z. Han. "MobileFaceNets: Efficient CNNs for Accurate Real-Time Face Verification on Mobile Devices." *Chinese Conference on Biometric Recognition (CCBR)*, 2018. arXiv:1804.07573.

[2] J. Deng, J. Guo, N. Xue, S. Zafeiriou. "ArcFace: Additive Angular Margin Loss for Deep Face Recognition." *CVPR*, 2019.

[3] J. Guo, J. Deng, A. Lattas, S. Zafeiriou. "Sample and Computation Redistribution for Efficient Face Detection" (SCRFD). *ICLR*, 2022.

[4] Z. Zhu et al. "WebFace260M: A Benchmark Unveiling the Power of Million-Scale Deep Face Recognition." *CVPR*, 2021.

[5] Minivision AI. "Silent-Face-Anti-Spoofing" (MiniFASNet). https://github.com/minivision-ai/Silent-Face-Anti-Spoofing

[6] facenox. "face-antispoof-onnx." https://github.com/facenox/face-antispoof-onnx (commit `fa6489f`).

[7] Y. Zhang et al. "CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations." *ECCV*, 2020.

[8] ONNX Runtime developers. "ONNX Runtime" (v1.30.0) and its quantization tool. https://onnxruntime.ai

[9] G. B. Huang, M. Ramesh, T. Berg, E. Learned-Miller. "Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments." University of Massachusetts, Amherst, Technical Report 07-49, 2007. Deep-funneled version via Kaggle: https://www.kaggle.com/datasets/jessicali9530/lfw-dataset

[10] D. Wen, H. Han, A. K. Jain. "Face Spoof Detection with Image Distortion Analysis." *IEEE Transactions on Information Forensics and Security*, 10(4), 2015 (MSU-MFSD). Copy used: https://github.com/sunny3/MSU-MFSD (commit `85df0b6`).

[11] "Anti-Spoofing" dataset, free sample. Kaggle, `tapakah68/anti-spoofing`. https://www.kaggle.com/datasets/tapakah68/anti-spoofing

[12] InsightFace. Model zoo and `buffalo_sc` model pack. https://github.com/deepinsight/insightface

[13] B. Jacob et al. "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference." *CVPR*, 2018.

[14] ISO/IEC 30107-3:2017. *Information technology - Biometric presentation attack detection - Part 3: Testing and reporting.*

[15] A. G. Howard et al. "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications." arXiv:1704.04861, 2017.

[16] E. B. Wilson. "Probable Inference, the Law of Succession, and Statistical Inference." *Journal of the American Statistical Association*, 22(158), 1927.

[17] Raspberry Pi Ltd. Raspberry Pi 4 Model B product brief and documentation. https://www.raspberrypi.com/documentation/

---

## Appendix A. Reproducibility

Everything needed to reproduce the results is in the repository or pinned by version; see `DATA.md` and `Version1/README.md` for run order.

- **Models.** SHA-256 hashes of every FP32 and INT8 model in `configs/models.lock.json`; the pipeline refuses to run if a hash does not match. INT8 models are rebuilt by `quantize/quantize.py` and `quantize/quantize_detector.py`, reproducing the pinned hashes bit for bit. Calibration samples: `results/raw/quantization_manifest_s0.json` and `quantization_manifest_detector_det320_s0.json`.
- **Software.** Exact package versions in `Version1/requirements.lock.txt` (Python 3.11, ONNX Runtime 1.30.0, OpenCV 4.12.0, NumPy 2.2.6, insightface 2.1).
- **Data.** Public datasets referenced by commit or SHA-256 in `configs/models.lock.json`; per-frame manifests of every calibration and test sample in `results/raw/dataset_manifests/`.
- **Power runs used.** Precision grid: `20261115_202340` (forward) and `20261115_212636` (reverse). INT8 except depthwise: `20261116_192635`, `20261116_194915`. Detector sweep: `20261116_224745`, `20261116_232933`, `20261117_000408` (forward) and `20261117_003852`, `20261117_011217`, `20261117_014936` (reverse). INT8 detector: `20261117_231157`, `20261117_234249`. Raw meter traces, phase markers and Pi logs are in `results/raw/power/pi/<run>/`; processed tables in `results/processed/power_pi*.csv`.
- **Figures.** Figures 1-9 are generated from the committed results by `finalReport/make_figures.py`.

## Appendix B. Glossary

| Term | Meaning |
|---|---|
| FP32 / INT8 | 32-bit floating-point / 8-bit integer number formats |
| PTQ / QAT | Post-training quantization / quantization-aware training |
| QDQ | ONNX representation of quantization with explicit Quantize and DequantizeLinear nodes |
| Calibration | Running sample images through the model to set each layer's INT8 range |
| Depthwise convolution | Convolution that filters each channel separately (group count = channel count) |
| PReLU | Parametric ReLU activation, run in FP32 by ONNX Runtime |
| Logit | Unnormalized model output; the liveness score is the real logit minus the spoof logit |
| p50 / p95 | Median and 95th-percentile latency |
| K (detect every K-th frame) | The detector runs on one frame in K; its face box is reused in between |
| RSS | Resident set size: the memory a process actually occupies |
| Whole-board / idle-subtracted energy | Energy per frame including / excluding the idle power of the board |
