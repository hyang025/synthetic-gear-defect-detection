# Class-Survey Contribution

**Working class article:** *From AI Output to Justified Use: Trust and Evidence Across Domains*  
**Project:** Evaluating Laser-Scattering and Visual Anomaly Detection for Small Gear-Tooth Impact Damage  
**Author:** Haoxuan Yang (Individual, Electrical Engineering)

---

## 1. Final One-Sentence Thesis

In simulated inspection of 0.10–0.20 mm gear-tooth dents for technician review, 512 × 512 Visual PatchCore achieves higher clean point-estimate accuracy than LISA PCA + KNN (within overlapping 95% intervals on 30 cavities) and reduces brightness-drift and stain false alarms with luminance augmentation, while LISA PCA + KNN is much faster in CPU compute, beats LISA-screen PatchCore, and gives exact noiseless gain invariance; physical deployment remains unsupported without multi-gear scans, alignment calibration, and technician fallback.

---

## 2. Standardized Case Summary

Small impact dents (0.10–0.20 mm) on steel gear teeth are hard to catch consistently during manual inspection with a magnifying glass and rod (industrial partner practice). This study evaluates whether automated anomaly detection can flag suspect teeth for technician review, where industrial standards judge detection by probability of detection versus defect size (ASTM E2862-23) and customers set acceptable false-alarm rates.

Because damaged gears are scarce, industry favors healthy-only detectors such as PatchCore (ImageNet-pretrained WideResNet-50-2). Direct cameras, however, read surface appearance rather than geometry, making them sensitive to lighting shifts and stains. Using a Mitsuba 3 physics simulation of damaged copies of a 44 mm, 35-tooth rough steel gear (GGX $\alpha=0.05$, machining marks), we compared three pipelines on the same gear-level split (35 training healthy teeth; 40 validation cavities and 18 healthy teeth; 30 test cavities and 17 healthy teeth, reused for diagnostic sweeps): 512 × 512 direct-view Visual PatchCore (12.9 µm/pixel), LISA-screen PatchCore on laser-scattering screens, and LISA (Laser Inspection via Scattering Analysis) PCA + KNN (2° angular bins over ±40°, total-light normalization, square root, 2-frame averaging, 5 healthy PCA components, $k=3$).

On clean held-out scans, 512 × 512 Visual PatchCore achieved the highest point-estimate accuracy (29/30 cavities, 0/17 FP, ROC-AUC 0.973), while LISA PCA + KNN caught 26/30 cavities with 3/17 FP (AUC 0.920, overlapping 95% Wilson intervals), ran 92× faster in CPU compute (14.5 vs. 1,334 ms on GPU, excluding capture), and beat LISA-screen PatchCore (AUC 0.412 at 128 × 128; 0.169 at 512 × 512). Diagnostic stress tests exposed clear boundaries: clean Visual PatchCore hit 17/17 FP under +25% brightness drift and 0.9 mm stains, whereas luminance augmentation (0.5×–1.5×) cut FP to 0–1/17 in-range and 3/17 on stains while failing at 1.75×. LISA was exact under noiseless gain, yet hit 17/17 FP on local stains (curved teeth map laser position to angle), ≥0.25° misalignment, and ≤$10^6$ photons/frame, and discarded 95–99% of 30°–90° slot energy under PCA-5. Multi-gear physical scans, alignment calibration, and technician review with audits of passed gears remain necessary before deployment.

---

## 3. Comparison-Matrix Entry

| Field | Entry |
|---|---|
| **Domain and decision** | Manufacturing gear-tooth impact inspection; deciding whether a tooth goes to technician review |
| **AI role** | Flags teeth whose visual appearance (PatchCore) or laser-scattering angular distribution (LISA PCA + KNN) departs from healthy teeth |
| **Current process or baseline** | Manual inspection with a magnifying glass and rod (industrial partner practice); direct-view 512 × 512 Visual PatchCore as the automated baseline |
| **Domain requirement and source** | Probability of detection versus defect size, including $a_{90/95}$ (ASTM E2862-23); false-call rate set by engineer/customer |
| **Evidence used** | Mitsuba 3 physics simulation on damaged copies of a 35-tooth steel gear: 40 validation and 30 test spherical cavities (Ø0.10–0.20 mm), 17 held-out healthy teeth, 16 rectangular slots (10 crown, 6 top-edge; 0°–90°), 17 localized-stain healthy teeth, and illumination/noise/shift sweeps |
| **Evaluation boundary or difficult condition** | Ø0.10 mm edge/flank dents; 0.5×–1.75× illumination drift; 0.9 mm localized stains; ≥0.25° angular misalignment; photon shot noise; 15°–90° rectangular slot orientations; simulation-to-real gap |
| **Strongest supported conclusion** | In simulation, 512 × 512 Visual PatchCore achieves higher clean point-estimate accuracy (29/30 TP, 0/17 FP vs. 26/30, 3/17 within overlapping 95% intervals) and luminance augmentation recovers 0.5×–1.5× drift (0–1/17 FP) and cuts stain FP (17/17 → 3/17); LISA PCA + KNN beats LISA-screen PatchCore (AUC 0.920 vs. 0.169–0.412), runs 92× faster in CPU compute, and is exact under noiseless global gain, but fails on stains, ≥0.25° shifts, low photons, and off-axis slots under PCA-5 |
| **Response when unsupported or after change** | Re-record multi-gear healthy memory, run global alignment calibration (or shade direct cameras), recheck cutoffs, route flagged teeth to technician review, and periodically audit passed gears |
| **Responsible reviewer or monitor** | Inspection technician |
| **Open question** | At what data scale and sensor regime do hand-crafted physics features beat large ImageNet-pretrained models, and how should the two be combined? |

---

## 4. Reusable Figure

- **Selected figure:** `projects/capstone/final/figures/fig_mitigations.png` (Illumination Drift Mitigation and Angular Misalignment Mitigation for LISA).
- **Self-contained caption:** *Comparison of failure modes and training-augmentation mitigations on 30 held-out simulated gear-tooth cavities and 17 healthy teeth for direct-view Visual PatchCore and LISA (Laser Inspection via Scattering Analysis) PCA + KNN. Left: luminance-augmented Visual PatchCore (0.5×–1.5×) reduces healthy-tooth false alarms from 5–17/17 to 0–1/17 inside the trained gain range but fails at unseen 1.75×, while LISA PCA + KNN remains invariant across noiseless gains. Right: shift-augmented LISA (±1.0° in 0.25°/0.5° steps; vertical axis shows both cavity detection rate [dashed] and healthy-tooth false-alarm rate [solid]) recovers detection at trained shifts (0.25°, 0.50°, 1.00°) without losing clean accuracy, but spikes to 17/17 false alarms inside the 0.50° gap at 0.75° and outside ±1.0°.*
- **Source / permission:** Original figure generated by Haoxuan Yang from Mitsuba 3 simulation outputs in `github.com/hyang025/synthetic-gear-defect-detection`; cleared for inclusion in the class survey report.

---

## 5. Central References (6)

1. W. Jakob et al. *Mitsuba 3 renderer*, 2022. `https://mitsuba-renderer.org`
2. B. Walter, S. R. Marschner, H. Li, and K. E. Torrance. Microfacet models for refraction through rough surfaces. *Eurographics Symposium on Rendering*, 2007.
3. K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, and P. Gehler. Towards total recall in industrial anomaly detection (PatchCore). *CVPR*, 2022.
4. A. Krizhevsky, I. Sutskever, and G. E. Hinton. ImageNet classification with deep convolutional neural networks. *NeurIPS*, 2012.
5. J. Fulir, L. Bosnar, H. Hagen, and P. Gospodnetić. Synthetic data for defect segmentation on complex metal surfaces. *CVPR Workshops*, 2023.
6. ASTM International. *Standard practice for probability of detection analysis for hit/miss data*. ASTM E2862-23, 2023.

---

## 6. Cross-Project Synthesis

Since AlexNet demonstrated the power of large deep models, a central question for justified AI use is when hand-selected domain features or explicit checks earn more trust than large pretrained models—and how to combine both. Comparing our gear-inspection study with Singh, Tun, Redi, and Carlson's night-time pedestrian fusion project (LLVIP visible/thermal cameras) and Ahmed, Sayeed, and Gandham's AP Computer Science partial-credit grader highlights two shared evidence lessons.

First, extra model capacity does not justify deployment when sensor physics or noise dominates. On LISA's laser-scattering screen, our 5-D physics-binned PCA + KNN detector beat applying an ImageNet-pretrained PatchCore backbone (ROC-AUC 0.920 vs. 0.169–0.412) because pretrained CNN patches fired on ray speckle; similarly, Singh et al. found that under dim lighting and simulated thermal noise on 3,463 LLVIP test pairs, a learned adaptive CNN weighting network had no consistent edge over a fixed 50/50 visible-thermal blend. Second, large pretrained models transfer well to 2D optical textures (direct gear photos) or structured code, and pairing them with explicit domain checks closes critical failure modes: Ahmed et al. layered deterministic rubric code checks onto an AI grader, raising controlled accuracy from 91.32% to 99.65% and fixing 14 of 15 errors on 2023 samples (86.11% to 99.07%). Across all three domains, justified use depends less on model size than on matching the representation to sensor physics and backing automated outputs with domain checks and human review.
