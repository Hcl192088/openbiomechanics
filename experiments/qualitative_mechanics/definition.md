# Qualitative Mechanics Label Definitions

This file is a working draft for the Cloudflare labeling UI rubric.
It records current label definitions and open decisions before implementation.

Core rule: qualitative labels are visual judgments. Definitions should not
depend on camera view. Quantitative values may be shown only after submission
as reference values, and only when the mapping is explicitly defined.

## Well-defined first-pass labels

These are the first labels that are clear enough to expose in the Cloudflare UI
with definitions and post-submit reference metrics:

- `hip_shoulder_separation`
- `shoulder_horizontal_abduction`
- `torso_velo_z`
- `drift`
- `lead_leg_block`

## Post-submit POI display

The Cloudflare labeling UI should show at most one POI reference value per
label item. The value should appear in the upper-right of the item row only
after that item has been submitted.

If an item has no explicit primary POI mapping, do not show a substitute metric.
Do not silently fall back to a related metric.

## Dashboard consensus statistics

`My Statistics` uses the current coach's labels directly.

`Consensus Statistics` must not pool raw labels from all coaches. For each
`session_pitch` and label item, include the item only when:

- at least 2 coaches submitted a non-`unclear` label
- the top label has agreement >= 2/3
- there is no top-label tie

The consensus label then contributes one metric value for that pitch/item.
Dashboard agreement diagnostics should show multi-coach coverage, consensus
coverage, consensus rate, and consensus-label counts by field.

## hip_shoulder_separation

Current options:

- `good`
- `average`
- `bad`
- `unclear`

Draft definition:

Judge the visible amount of pelvis-to-torso separation during the delivery.
Post-submit POI metrics:

- `max_rotation_hip_shoulder_separation`
- `rotation_hip_shoulder_separation_fp`

Open decision:

- The Cloudflare UI shows `max:` and `fp:` on one line after submit.

## lower_body_dominance

Current options:

- `glute`
- `quad`
- `mixed`
- `unclear`

Draft definition:

Judge whether the lower-body move visually appears posterior-chain dominant or
front-knee/quadriceps dominant.

Operational cue:

- `glute`: movement appears driven more by posterior-chain loading and hip
  action.
- `quad`: movement appears driven more by front-knee/quadriceps action.
- `mixed`: both patterns are visible or neither clearly dominates.
- `unclear`: the view is not sufficient for the judgment.

Post-submit reference metric candidates:

- To be discussed. Do not silently map this label to a metric.

Open decision:

- Decide whether to keep the coaching-style option names `glute` and `quad`, or
  rename them to more directly observable visual terms.

## direction

Current options:

- `good`
- `bad`
- `unclear`

Problem:

The current `good` / `bad` split likely mixes different stride-direction
patterns. A single `bad` category may collapse open stride and cross-fire even
though they are different visual and biomechanical patterns.

Draft replacement options:

- `straight`
- `open`
- `crossfire`
- `unclear`

Draft definition:

Judge the visible stride direction relative to the intended line toward home
plate.

Post-submit reference metric candidates:

- `stride_angle`
- `stride_length`

Open decision:

- Decide the exact option names before changing the Cloudflare schema or UI.

## shoulder_horizontal_abduction

Current options:

- `good`
- `average`
- `bad`
- `unclear`

Draft definition:

Judge the visible amount of throwing-arm horizontal abduction during the
delivery.

Post-submit POI metrics:

- `max_shoulder_horizontal_abduction`
- `shoulder_horizontal_abduction_fp`

Open decision:

- The Cloudflare UI shows `max:` and `fp:` on one line after submit.

## torso_velo_z

Current options:

- `fast`
- `slow`
- `unclear`

Problem:

The field name is metric-like. The UI label should describe the visual task,
not the underlying metric.

Draft UI label:

- `Torso rotation speed`

Draft definition:

Judge whether the torso visually rotates quickly or slowly during the main
rotation phase.

Post-submit primary POI metric:

- `max_torso_rotational_velo`

Open decision:

- Keep the internal field name for compatibility, but display a clearer UI
  label.

## hip_extension

Current options:

- `good`
- `bad`
- `unclear`

Problem:

This label is hard to judge directly and may be closer to a hip-version of
early extension than a clean hip extension angle judgment.

Draft direction:

- Consider renaming or replacing this with a more visible label before another
  large labeling pass.
- Do not claim direct validation from POI hip extension angle fields unless
  those fields are explicitly available and mapped.

Post-submit reference metric candidates:

- To be discussed. Any metric shown here should be labeled as indirect unless a
  direct hip extension angle mapping exists.

Open decision:

- Decide whether this label should become `hip_extension_direction`,
  `hip_early_extension`, or another observable cue.

## heel_connection

Current options:

- `connected`
- `early_extension`
- `unclear`

Definition boundary:

This label refers to the rear heel.

Draft definition:

Judge whether the rear heel appears to stay connected long enough during the
early drive/stride phase, or whether it appears to extend/lift early.

Operational cue:

- `connected`: rear heel appears to maintain connection through the intended
  early move.
- `early_extension`: rear heel appears to lift or extend early.
- `unclear`: the rear heel cannot be judged from the current view.

Post-submit reference metric candidates:

- To be discussed. Do not silently map this label to lead knee, pelvis rise, or
  trunk rise metrics.

Open decision:

- Define the exact timing window for "long enough" before UI implementation.

## drift

Current options:

- `good`
- `average`
- `bad`
- `unclear`

Draft definition:

Judge the visible forward drift of the body toward home plate during the early
move.

Post-submit primary POI metric:

- `cog_velo_pkh`

Open decision:

- This is still an indirect representative value for the visible drift label.

## lead_leg_block

Status:

- Active Cloudflare label.

Draft options:

- `good`
- `average`
- `bad`
- `unclear`

Draft definition:

Judge how clearly the lead leg firms up or blocks after foot plant instead of
continuing to collapse forward.

Post-submit reference metric candidates:

- `lead_knee_extension_from_fp_to_br`
- `lead_knee_extension_angular_velo_fp`
- `lead_grf_x_max`
- `lead_grf_z_max`

Open decision:

- Decide whether this label should describe lead-knee extension only, or the
  broader blocking pattern that includes lead-leg force and trunk transfer.

## torso_over_rotation

Status:

- Added 2026-12-08 to the local Python UI (`qualitative_mechanics_experiment.py`).
  Not yet in the Cloudflare UI.

Options:

- `over`
- `normal`
- `unclear`

Draft definition:

Judge whether, at ball release, the torso has rotated clearly past square to
home plate, so the chest faces well toward the glove-side foul line (first
base for a right-hander) and the trunk appears to spin off the target line.

Operational cue:

- `over`: at release the chest is visibly turned past home toward the
  glove-side foul line, more than in a typical delivery.
- `normal`: at release the chest is square to home or only modestly past it.
- `unclear`: release frame or trunk orientation cannot be judged from the view.

Note: most pitchers are already past square at release (project median
`torso_rotation_br` 118.5 deg, where 90 deg = chest square to home), so
`normal` includes a typical amount of rotation past home.

Post-submit primary POI metric:

- `torso_rotation_br`

Pilot comparison metrics: `pitch_speed_mph`, `torso_rotation_mer`,
`max_torso_rotational_velo`.
