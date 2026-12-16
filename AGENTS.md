# AGENTS.md - Baseball Pitching OBP Project

## Project Goal

This project is a baseball pitching biomechanics analysis and mechanism-note system.
The priority is reproducible analysis workflow and defensible mechanism notes, not one-off final artifacts.

## Completion Definition

For analysis questions that produce a defensible finding:

- Do not stop at chat output.
- Write the concise conclusion into the relevant note under `baseball_pitching/結論/`.
- Put detailed model evidence in a supporting note or reproducible script.
- If the finding is not ready to write, explicitly say why.

## Working Assumptions

- The active project root is `D:\baseball\pitching\obp`.
- `baseball_pitching/` contains the current data, scripts, figures, and Obsidian-style mechanism notes.
- The repository may contain many exploratory scripts and generated outputs. Do not treat all untracked files as current task scope.
- `rg` is unavailable in this environment.
- Use `PYTHONIOENCODING=utf-8` for commands that read, write, or print project text/data.
- Run Python analysis through the project virtual environment when executing project scripts.

## Repository Layout

- Organized mechanism notes live under `baseball_pitching/結論/`: the MOC, phase notes, `待辦研究.md`, and `理論整理.md` at the top level; topic analysis / supporting notes under `baseball_pitching/結論/細節/`.
- Note-facing figures live under `baseball_pitching/imgs/`.
- Source data lives under `baseball_pitching/data/`.
- Full-signal CSVs live under `baseball_pitching/data/full_sig/`.
- POI metrics live at `baseball_pitching/data/poi/poi_metrics.csv`.
- Analysis scripts usually live under `baseball_pitching/code/py/` or the project root when exploratory.

## Token-Efficient Tool Output

- Analysis scripts write full results to CSV; stdout prints only a few key lines (validation pass/fail, the handful of numbers needed for the decision).
- Do not print whole DataFrames, `describe()` tables, or wide multi-column tables to the console. Select the needed rows/columns, round, and print those.
- When reading existing outputs, read only the needed columns/rows (e.g. `usecols`, filter by name) instead of dumping files.
- Exploratory sign/convention searches should print the best one to three candidates, not every combination.

## Shell Policy

Use this PowerShell executable for project commands:

```powershell
C:\Users\User\AppData\Local\Microsoft\WindowsApps\pwsh.exe -Command "<command>"
```

For Python analysis, set UTF-8 and activate the environment first:

```powershell
[Environment]::SetEnvironmentVariable('PYTHONIOENCODING','utf-8','Process')
. 'D:\baseball\pitching\obp\baseball_pitching_env\Scripts\Activate.ps1'
```

### Cloud / Linux Sessions

Cloud agents (Claude Code on the web, Codex cloud, etc.) clone this repo from GitHub and have no local venv, no full-signal CSVs, and no local-only tools (Edge CDP bridge, Gemini MCP, Qwen CLI). Setup:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export PYTHONIOENCODING=utf-8
python baseball_pitching/code/py/setup_full_sig.py   # rebuilds data/full_sig/*.csv (~1 GB) from the tracked zips
```

`setup_full_sig.py` appends `fp_poi_time`, `fp_poi_range_ms`, `fp_poi_n` from `poi/poi_metrics.csv` and regenerates `linear_kinematics.csv`; it was verified equal to the local CSVs (2026-12-12). Never commit `full_sig/*.csv`; they exceed GitHub's 100 MB file limit.

When several agents work on the repo, each task uses its own branch; do not push to another agent's branch.

## Data Policy

- Do not silently use fallback definitions.
- If an expected column, file, or event definition is missing or inconsistent, stop and surface the issue.
- Preserve original source columns unless the user explicitly approves overwriting them.
- Prefer adding clearly named derived columns over replacing original source columns.
- When updating large CSV files, verify the updated columns directly after the write.
- Do not update zip copies of CSV files unless the task explicitly requires zip synchronization.

## Known Data Facts

- `fp_poi_time`, `fp_poi_range_ms`, and `fp_poi_n` have been added to POI and full-signal CSV files.
- `fp_poi_time` is the default FP time for project analysis.
- `force_plate.csv` has 403 pitches; most marker/joint full-signal CSVs have 411 pitches.
- Force plate data is 1,080 Hz; marker-derived data is 360 Hz.
- Do not assume `session_pitch + time` joins between force plate and marker-derived tables are lossless.
- Handedness is POI `p_throws` (`metadata.csv` has none). Left-handers (22 sessions, 83 pitches) have full-signal joint angles mirrored to right-handed convention, but `landmarks.csv` is not mirrored. When combining angles with landmarks, rebuild left-handed segment rotations as `M R M`, `M = diag(1, -1, 1)` (validated for `pelvis_angle`, ZYX). Per-axis moment x angular-velocity products also need handedness-specific signs; validate against an official power column first.
- Lab +x is toward home plate and +z is up for all pitches.
- Lower-limb joint moments are missing for 8 pitches (no force plate data).
- `torso_velo_*` and `pelvis_velo_*` (`joint_velos.csv`) are segment angular velocity relative to the lab but resolved in the segment's own local frame (`code/v3d/CMO.v3s`), not lab-frame vectors. Use `_z` only as a scalar rotation-speed series (peak, timing); rotate with a landmark-built frame before any lab-frame vector operation. `torso_velo_x` is not a trunk flexion rate (it anti-correlates with d(`torso_angle_x`)/dt over FP-BR); use the landmark sagittal pitch rate in `code/py/check_torso_velo_x_flexion.py`. See `結論/細節/torso_velo與pelvis_velo座標系稽核.md` and `軀幹前屈速度重算.md`.
- `force_plate.csv` `lead_force_y` is already mirrored for left-handers (single-support Newton check against COM acceleration). `rear_force_y` mirroring is unverified; check before use.
- `force_plate.csv` `time` is stored to 4 decimals, so the median frame step reads 0.9 ms; use the mean step (about 0.926 ms, 1,080 Hz) for rates and integration.
- `wrist_angle_x` is Extension (+)/Flexion (-) (validated). `glove_shoulder_angle_y` is abduction (+), matching POI; `README.md` states the opposite.
- `torso_pelvis_angle_y` (+) = thorax bends toward the glove side relative to the pelvis, both hands (per-pitch r >= 0.97 against the landmark thorax axis projected on the rear-to-lead hip line, PKH-BR; `code/py/analyze_hss_y_vs_z_peak_order.py`). Pelvis hip-line tilt from landmarks equals `pelvis_angle_y` in sign and size (+ = throwing-side hip higher).
- Exported shoulder moments: a thorax-balance polarity fit is unstable for left-handed throwing shoulders and right-handed glove shoulders. Cross-check shoulder-on-thorax torque with a kinematic estimate before interpreting (see `結論/細節/肩髖分離大小的來源.md`).

## Joint Angle Axis Mapping

Do not infer full-signal joint-angle meaning from `x/y/z` names. Use the project data dictionary (`baseball_pitching/data_structure.md` and `baseball_pitching/README.md`) and verify against POI fields when adding analyses.

High-use mappings:

```text
torso_angle_x          -> torso anterior tilt / trunk flexion
torso_angle_y          -> torso lateral tilt
torso_angle_z          -> torso rotation
pelvis_angle_x         -> pelvis anterior tilt
pelvis_angle_y         -> pelvis lateral tilt
pelvis_angle_z         -> pelvis rotation
torso_pelvis_angle_y   -> thorax lateral bend relative to pelvis (+ toward glove side; validated)
torso_pelvis_angle_z   -> hip-shoulder separation
shoulder_angle_x       -> shoulder horizontal abduction/adduction
shoulder_angle_y       -> shoulder abduction/adduction
shoulder_angle_z       -> shoulder external/internal rotation
elbow_angle_x          -> elbow flexion/extension
elbow_angle_z          -> forearm pronation/supination
rear_hip_angle_x       -> rear hip extension/flexion
lead_hip_angle_x       -> lead hip extension/flexion
rear_knee_angle_x      -> rear knee flexion/extension
lead_knee_angle_x      -> lead knee flexion/extension
```

Validated POI-to-full-signal shoulder FP mapping:

```text
shoulder_horizontal_abduction_fp  -> shoulder_angle_x at fp_poi_time
shoulder_abduction_fp             -> shoulder_angle_y at fp_poi_time
shoulder_external_rotation_fp     -> shoulder_angle_z at fp_poi_time
```

If a time-series/SPM figure disagrees with a POI value at FP, first check whether the full-signal axis mapping is wrong before interpreting the mechanism.

When displaying joint-angle metrics in interactive tools, figures, tables, or mechanism notes, include the positive/negative convention in the label whenever the metric has a known convention. Prefer a programmatic mapping from column name to convention over manually appending text in each output. Example:

```text
rear_hip_angle_x -> Rear Hip Angle X (Extension (+)/Flexion (-))
shoulder_angle_x -> Shoulder Angle X (Horizontal Ab (+)/Adduction (-))
torso_angle_x -> Torso Angle X (Flexion (+)/Extension (-))
```

## Foot Plant Policy

Official FP event columns are not trusted as analysis time points:

```text
fp_10_time
fp_100_time
```

They may be logged or compared for debugging only.

The project analysis FP is:

```text
fp_poi_time
```

`fp_poi_time` is reconstructed from POI FP angle values by matching these POI fields back to full-signal joint-angle columns within the PKH-to-BR window:

```text
pelvis_anterior_tilt_fp              -> pelvis_angle_x
pelvis_lateral_tilt_fp               -> pelvis_angle_y
pelvis_rotation_fp                   -> pelvis_angle_z
torso_anterior_tilt_fp               -> torso_angle_x
torso_lateral_tilt_fp                -> torso_angle_y
torso_rotation_fp                    -> torso_angle_z
rotation_hip_shoulder_separation_fp  -> torso_pelvis_angle_z
```

Current validation result:

```text
411 valid pitches
fp_poi_n = 7
fp_poi_range_ms = 0.0 for all reconstructed pitches
```

Do not use `lead_knee_extension_angular_velo_fp` to reconstruct FP unless its axis/sign/definition is separately validated. Prior checks showed it can disagree with angle-derived FP.

For FP-to-BR analyses, use:

```text
start = fp_poi_time
end = BR_time
```

and explicitly state this in any result summary or mechanism note.

## Analysis Policy

- Diagnose the data path before editing scripts or notes.
- Prefer deterministic code-side calculations over prompt or narrative fixes.
- For time-series analyses, normalize phases only after event definitions are fixed.
- For exploratory findings, report effect size and uncertainty before mechanism claims.
- For SPM or time-series correlation, first inspect pointwise relationships, then apply appropriate multiple-comparison or cluster correction.
- For SPM/time-series figures over an FP-to-BR normalized phase, mark MER timing on the plot when MER is inside the analyzed interval. Use the project-level MER median line and IQR band unless the figure is pitch-specific, in which case mark that pitch's MER.
- Do not treat weak correlations as primary mechanisms.
- If a final figure, note, or table is wrong, fix the upstream analysis workflow rather than patching only the final artifact.

## Mechanism Notes Policy

- `baseball_pitching/結論/機制.md` is a Map of Content, not a raw analysis log.
- Keep organized mechanism notes under `baseball_pitching/結論/`. Top level holds only `機制.md`, the phase notes, `待辦研究.md`, and `理論整理.md`; put every new topic analysis or supporting note in `結論/細節/` (2026-12-08 reorganisation).
- Notes in `結論/細節/` are two levels below `baseball_pitching/`, so relative links use `../../imgs/...` and `../../code/...`. Obsidian `[[note]]` links resolve by name and need no folder prefix.
- Do not create further folders inside `結論/` or `結論/細節/` until a category has enough notes to justify it.
- Prefer MOC/index notes and Obsidian links over nested folders for subtopics.
- Mechanism notes should be Markdown files containing concise conclusions only.
- Do not put algorithms, raw data dumps, long validation tables, or detailed calculation trails directly in conclusion notes.
- Put algorithms, data definitions, validation details, and reproducibility trails in separate supporting notes or scripts, then link them from the concise conclusion with Obsidian links.
- It is acceptable and preferred to connect concise mechanism conclusions to supporting material with Obsidian links, for example `[[fp_poi_time reconstruction]]` or `[[pelvis vertical displacement analysis]]`.
- Store note-facing figures under `baseball_pitching/imgs/` and reference them from conclusion notes with standard Markdown image syntax such as `![Pelvis vertical displacement r curve](../imgs/pelvis_vertical_displacement_r_curve.png)`.
- Prefer stable, descriptive English filenames for figures so notes can link to them without absolute `file:///` paths.
- Before adding a new conclusion, search existing conclusion and supporting notes for prior research on the same definition, event window, or exclusion claim. Reuse prior findings by reference instead of duplicating claims.
- Use normal Obsidian links such as `[[骨盆旋轉速度時序分析]]` for related supporting details.
- Use Obsidian block references for foundational conclusions that should have one maintained source of truth. Put a stable block id on the source paragraph, for example `^pkh-fp-duration-speed`, and embed it from dependent notes with `![[下沉or跨步#^pkh-fp-duration-speed]]`.
- Do not duplicate numeric foundation claims across multiple notes unless the duplicated sentence is intentionally historical or marked as needing recalculation.
- Put phase-specific findings in the relevant phase note:
  - `抬腳.md`
  - `下沉or跨步.md`
  - `旋轉.md`
  - `前腳煞車.md`
  - `軀幹.md`
  - `投球手.md`
  - `手套手.md`
  - `體能.md`
- Keep numeric findings traceable to a script, data source, and date.
- Use mechanism-status language such as `假說`, `初步支持`, `弱支持`, `不支持`, or `需重算`.
- Do not manually rewrite final note conclusions as a substitute for updating the calculation path.

### Textbook-Style Note Writing

- Write mechanism notes like textbook chapters, not analysis logs. The reader should understand the mechanism before seeing method details.
- In phase notes, lead with readable mechanism prose. Keep only the practical takeaway, status, and at most one or two anchor numbers; link to a supporting note for detailed statistics.
- Supporting notes should also start with a short readable summary before methods, tables, threshold sweeps, debug comparisons, or caveats.
- Do not mix untested coaching language, causal explanations, or multi-segment chain interpretations into conclusions. If an interpretation has not been directly tested, put it under `待驗證假說` or `可能解釋`, and explicitly say it has not been tested.
- Avoid turning debug-only checks into the main story. If `fp_10_time` or `fp_100_time` is mentioned, label it debug-only and keep the main claim based on `fp_poi_time`.
- Use stable, reader-facing image filenames in notes, such as `pelvis_rotation_velocity_ramp_up.png`. Method-heavy output filenames may exist in script output folders, but mechanism notes should reference concise semantic filenames.
- Use readable mechanism wording in the conclusion and put variable names in the evidence line. Example: conclusion says `骨盆旋轉速度較早進入上升段`; evidence says `pelvis_velo_z, FP -80 to +20 frames, cluster p = ...`.


## Current Finding Anchors

- Pelvis vertical displacement support status: weak support.
- Current analysis note: `baseball_pitching/結論/細節/骨盆垂直位移分析.md`.
- Current figures:
  - `baseball_pitching/imgs/pelvis_vertical_displacement_timeseries.png`
  - `baseball_pitching/imgs/pelvis_vertical_displacement_r_curve.png`
  - `baseball_pitching/imgs/pelvis_vertical_displacement_spm.png`
- Time-series cluster screen for pelvis vertical displacement: 42-100% FP-BR, cluster p = 0.019, mean r = 0.144, max r = 0.162.
- MER timing in FP-BR normalized time: median 77.1%, IQR 74.5-79.0%.

## Git And Verification Policy

- `origin` is the user's fork: `https://github.com/Hcl192088/openbiomechanics.git`.
- `upstream` is the source repo: `https://github.com/drivelineresearch/openbiomechanics`.
- Do not push to `upstream`.
- Personal/project-specific instructions are on branch `personal/agents-md`.
- After edits, run `git status --short`.
- Run a task-scoped `git diff` or equivalent verification.
- Do not stage or commit unrelated dirty files.
- Do not commit when task files have mixed ownership, large generated rewrites, or ambiguous provenance.
- If the worktree is already dirty, identify the task-owned files clearly and leave unrelated changes alone.
