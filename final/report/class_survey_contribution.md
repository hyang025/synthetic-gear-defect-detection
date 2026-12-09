# Class-Survey Contribution

**Working class article:** *From AI Output to Justified Use: Trust and Evidence Across Domains*  
**Project:** Evaluating Laser-Scattering and Visual Anomaly Detection for Small Gear-Tooth Impact Damage  
**Author:** Haoxuan Yang (Individual, Electrical Engineering)

---

## 1. Final One-Sentence Thesis

In simulated inspection of small (0.10–0.20 mm) gear-tooth impact damage for technician review, direct high-resolution Visual PatchCore achieves higher clean accuracy than LISA PCA + KNN and gains strong illumination-drift and stain robustness through luminance augmentation, whereas LISA PCA + KNN runs much faster on CPU, outperforms applying PatchCore directly to laser screens, and gives exact global illumination invariance; neither system is supported for physical factory deployment without multi-gear healthy references, alignment calibration, and physical scans, so technician review remains necessary as a fallback.

---

## 2. Standardized Case Summary

Small impact dents (0.10–0.20 mm) on steel gear teeth are hard to catch consistently during manual inspection with a magnifying glass and rod. This study evaluates whether automated anomaly detection can flag suspect teeth for technician review, where industrial standards judge detection by probability of detection versus defect size (ASTM E2862-23) and the customer sets acceptable false-alarm rates.

Because real damaged gears are scarce, industry favors healthy-only detectors such as PatchCore (ImageNet-pretrained WideResNet-50-2). Direct cameras, however, read surface appearance rather than geometry, making them sensitive to lighting shifts and stains. Using a controlled Mitsuba 3 simulation of a 44 mm, 35-tooth rough steel gear (GGX $\alpha=0.05$, machining marks), we compared three pipelines on the exact same gear-level split (35 training healthy teeth; 40 validation cavities and 18 healthy teeth; 30 test cavities and 17 healthy teeth): 512 × 512 direct-view Visual PatchCore (12.9 µm/pixel), LISA-screen PatchCore on laser-scattering screens, and LISA PCA + KNN (2° angular bins over ±40°, total-light normalization, square root, 2-frame averaging, 5 healthy PCA components, $k=3$).

On clean held-out scans, 512 × 512 Visual PatchCore performed best (29/30 cavities, 0/17 healthy teeth flagged, ROC-AUC 0.973). LISA PCA + KNN caught 26/30 cavities with 3/17 false alarms (ROC-AUC 0.920), ran 92× faster per gear on CPU (14.5 ms vs. 1,334 ms on GPU), and beat LISA-screen PatchCore (ROC-AUC 0.412 at 128 × 128; 0.169 at 512 × 512). Stress tests revealed clear boundaries: clean Visual PatchCore hit 17/17 false alarms under +25% brightness drift and 0.9 mm localized stains, whereas luminance-augmented training (0.5×–1.5×) reduced false alarms to 0–1/17 in-range and 3/17 on stains while failing at 1.75×. LISA was exact under global gain, yet hit 17/17 false alarms on localized stains (curved teeth map laser-line position to angle), ≥0.25° misalignment, and ≤$10^6$ photons/frame, and discarded 95–99% of 30°–90° rectangular slot energy under PCA-5. Because all evidence is simulated on one gear geometry with fixed roughness and no vibration, physical scans, alignment calibration, multi-gear references, and technician review remain necessary before deployment.

---

## 3. Comparison-Matrix Entry

| Field | Entry |
|---|---|
| **Domain and decision** | Manufacturing gear-tooth impact inspection; deciding whether a tooth goes to technician review |
| **AI role** | Flags teeth whose visual appearance (PatchCore) or laser-scattering angular distribution (LISA PCA + KNN) departs from healthy teeth |
| **Current process or baseline** | Manual inspection with a magnifying glass and rod; direct-view 512 × 512 Visual PatchCore as the automated baseline |
| **Domain requirement and source** | Probability of detection versus defect size, including $a_{90/95}$ (ASTM E2862-23); false-call rate set by engineer/customer |
| **Evidence used** | Mitsuba 3 physics simulation on a 35-tooth steel gear: 40 validation and 30 test spherical cavities (Ø0.10–0.20 mm), 17 held-out healthy teeth, 16 rectangular slots (0°–90°), 17 localized-stain healthy teeth, and illumination/noise/shift sweeps |
| **Evaluation boundary or difficult condition** | Ø0.10 mm edge/flank dents; 0.5×–1.75× illumination drift; 0.9 mm localized stains; ≥0.25° angular misalignment; photon shot noise; 15°–90° rectangular slot orientations; simulation-to-real gap |
| **Strongest supported conclusion** | In simulation, 512 × 512 Visual PatchCore wins clean (29/30 TP, 0/17 FP) and luminance augmentation recovers 0.5×–1.5× drift (0–1/17 FP) and cuts stain FP (17/17 → 3/17); LISA PCA + KNN beats LISA-screen PatchCore (AUC 0.920 vs. 0.169–0.412), runs 92× faster on CPU, and is exact under global gain, but fails on localized stains, ≥0.25° shifts, low photons, and off-axis slots under PCA-5 |
| **Response when unsupported or after change** | Re-record multi-gear healthy memory, run global per-revolution alignment calibration (or shade direct cameras), recheck validation cutoffs, and route flagged/uncertain teeth to manual technician review |
| **Responsible reviewer or monitor** | Inspection technician |
| **Open question** | At what data scale and sensor regime do hand-crafted physics features beat large ImageNet-pretrained models, and how should the two be combined? |

---

## 4. Reusable Figure

- **Selected figure:** `projects/capstone/final/figures/fig_mitigations.png` (Illumination Drift Mitigation and Angular Misalignment Mitigation for LISA).
- **Self-contained caption:** *Comparison of failure modes and training-augmentation mitigations on 30 held-out simulated gear-tooth cavities and 17 healthy teeth. Left: luminance-augmented Visual PatchCore (0.5×–1.5×) reduces false alarms from 5–17/17 to 0–1/17 inside the trained gain range but fails at unseen 1.75×, while LISA PCA + KNN remains invariant across all gains. Right: shift-augmented LISA (±1.0° in 0.25°/0.5° steps) recovers detection at trained shifts (0.25°, 0.50°, 1.00°) without losing clean accuracy, but spikes to 17/17 false alarms inside the 0.50° gap at 0.75° and outside ±1.0°.*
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

Since AlexNet demonstrated the power of large deep models trained on massive datasets, a recurring question across machine learning applications is when hand-selected domain features or simple rules still outperform large pretrained models—and how to combine both. Comparing our gear-inspection study with Singh, Tun, Redi, and Carlson's night-time pedestrian fusion project (LLVIP visible/thermal cameras) and Ahmed, Sayeed, and Gandham's AP Computer Science partial-credit grader highlights two clear lessons.

First, extra model capacity does not automatically beat domain structure when sensor physics or noise dominates. On LISA's laser-scattering screen, our 5-D physics-binned PCA + KNN detector strongly beat applying an ImageNet-pretrained PatchCore backbone (ROC-AUC 0.920 vs. 0.169–0.412) because pretrained CNN patches fired on ray speckle; similarly, Singh et al. found that under dim lighting and simulated thermal noise on 3,463 LLVIP test pairs, a learned adaptive CNN weighting network had no consistent edge over a simple fixed 50/50 visible-thermal blend. Second, large pretrained models shine when inputs match their pretraining domain (high-resolution direct gear photos or Java code), and pairing them with explicit domain constraints can close critical failure modes: Ahmed et al. layered deterministic rubric code checks onto an AI grader, raising controlled accuracy from 91.32% to 99.65% and fixing 14 of 15 errors on 2023 samples (86.11% to 99.07%). Together, these three projects suggest that the strongest path forward is not replacing large models with hand-crafted features or vice versa, but combining high-resolution pretrained detectors with explicit physical checks and complementary sensors.
