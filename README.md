# Evaluating Laser-Scattering and Visual Anomaly Detection for Small Gear-Tooth Impact Damage

Source code, evaluation outputs, figures, and reports for the ECE 4424 / CS 4824 Machine Learning capstone project.

## Repository Layout

- `simulation/`: Mitsuba 3 simulation, damaged-gear builds (FreeCAD), and the baseline LISA PCA + KNN detector
- `final/scripts/`: Final three-way comparison scripts (Visual PatchCore $512\times512$, LISA-screen PatchCore $128\times128$ and $512\times512$, and LISA PCA + KNN), robustness stress tests (illumination drift, localized staining, position/angular misalignment, photon shot noise, 7-angle rectangular slot orientations), mitigation experiments (luminance augmentation, per-frame peak centering, shift augmentation, PCA-$d$ sweep), and plotting scripts
- `final/results/`: Saved JSON outputs for all final evaluations and stress tests
- `final/figures/`: Figures used in the final report and class-survey contribution
- `final/report/`: Final 5-page NeurIPS report (`final_report_v2.tex` / `final_report_v2.pdf`) and class-survey contribution (`class_survey_contribution.md` / `class_survey_contribution.pdf`)
- `report/`: Earlier milestone report, experiment plan, and figure scripts
- `rig/`: Turntable CAD scripts and STL files

## Environment and Reproduction

- **Rendering:** Mitsuba 3.9.1 (`simulation/requirements.txt`) and FreeCAD (`freecadcmd`) for gear geometry generation.
- **Detection and analysis:** Python 3 with PyTorch, torchvision, scikit-learn, scipy, matplotlib, Pillow, and safetensors. PatchCore uses pretrained ImageNet WideResNet-50-2 weights (`wide_resnet50_2`).
- Rendered raw frames (`.npz` / `.png` sequences) and `.obj` gear meshes are excluded from git; run the scripts in `simulation/collector/` and `final/scripts/` to regenerate them.
