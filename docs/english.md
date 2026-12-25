# Fine-tuning SmolVLA to press an elevator button

[한국어](../README.md) · [33-second demo](../assets/demo.mp4) · [Download MP4](https://github.com/yr99032536-hue/go2-smolvla-elevator/releases/download/v1.1/demo.mp4) · [English subtitles](../assets/demo.en.srt) · [Training configuration](../data/recipe.json) · [All 12 trials](../data/trials.csv)

**Can a policy learn depth cues during training and press a button using RGB at inference?** We adapted a MonoLift-inspired teacher–student approach to SmolVLA.

A Unitree Go2 carrying a seven-motor SO-Arm has to approach the first-floor panel, press the up button, wait for the doors and enter. The policy receives front and wrist RGB, 16 state values and one instruction. It generates seven joint targets and three base velocity commands. A separate locomotion controller drives the legs.

[![External view and wrist RGB during a successful simulated call](../assets/preview.gif)](../assets/demo.mp4)

> Press the elevator call button on floor 1. Wait for the doors to open, enter the elevator, and stop inside.

## How depth cues reach the student

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/distillation-en-dark.png">
  <img src="../assets/distillation-en.png" alt="Wrist RGB, relative depth and three distillation signals passed to the RGB student" width="100%">
</picture>

The right image is wrist RGB at 20.60 simulated seconds. The left image was computed **offline** for illustration using Depth Anything V2 Small. Warm colors indicate the nearer gripper, cool colors the more distant panel. These are relative cues, with no metric distance calibration.

The two branches share vision, temporal and action weights. Only the teacher fuses RGB with estimated depth. Both learn from demonstrations. The student also matches the teacher’s patch features, changes in temporal features over 0.4 seconds and action flow predictions for the same noisy action and flow time. Distillation targets are detached. During [5,676 recorded predictions](../data/inference.csv) the RGB policy ran without the depth estimator or teacher branch.

## System stack

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/stack-en-dark.png">
  <img src="../assets/stack-en.png" alt="Training-only depth teacher and the deployed Go2 control loop" width="100%">
</picture>

## Vision LoRA

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/lora-en-dark.png">
  <img src="../assets/lora-en.png" alt="Rank-8 LoRA on the query and value projections in the final four vision blocks" width="100%">
</picture>

The eight adapters add 98,304 trainable parameters. We verified that the underlying projections matched the base checkpoint and all eight learned nonzero corrections in [both variants](../data/adapters.csv). Both used depth distillation and LoRA. The experiment below compares sampling strategies, so it cannot separate the contributions of those shared components.

## What changed during fine-tuning?

1. **Behavior cloning.** Fine-tune SmolVLA for 30,000 updates using 2,200 demonstrations across hall, cabin and corridor tasks. Predict 25 actions at 25 Hz, execute five, then replan.
2. **Visual and temporal adaptation.** Add rank-8 LoRA to the query and value projections of the last four vision blocks. A causal Transformer combines four observations spanning 0.6 seconds. A training-only branch uses estimated depth to distill flow predictions, spatial features and temporal changes into the RGB student.
3. **Sampling experiment.** Resume a common checkpoint after 4,000 additional updates. Train two branches for another 1,000 updates each, retaining the task, goal and episode draws. In the focused branch only, choose starting frames within hall episodes from the original distribution (50%), the push phase (25%) or the onset of lateral or forward motion (25%).

## What happened in Isaac Sim?

| Sampling | Accepted call | Stable boarding | Mean closest tip distance |
|---|---:|---:|---:|
| Uniform within episode | 0/6 | 0/6 | 2.108 cm |
| Event-focused | **3/6** | 0/6 | 7.109 cm |

The simulator registered a physical press from gripper contact and button displacement. Each 100-second trial counted once, even with repeated presses. The two branches used different sets of six random seeds under the same starting pose, camera setup, lighting and instruction. The small, unpaired comparison does not establish a general success rate. All demonstrations were used for training. The study covers a single simulated hall.

In the video trial, the button moved **4.56 mm** at 35.83 simulated seconds. The doors reached 99% open at 36.84 seconds. The base then moved at most 0.16 cm from its position at opening. All three successful calls ended with the arm still extended.

![Applied elbow targets aligned to the first accepted call](../assets/elbow.svg)

The first five executable actions included the call event in **428** focused windows versus **55** uniform windows. The start of arm folding appeared in only **33** versus **54**. The next experiment should vary post-contact coverage and visual feedback separately to test why the policy failed to initiate folding.

## Check the numbers

From the repository root with Python 3.10 or newer, run

```bash
python -m pip install -r requirements.txt
python reproduce.py
python -m unittest discover -s tests -v
```

This reconstructs 32,000 training draws per branch from [episode boundaries and events](../data/episodes.csv) and aggregates recorded trials. Install PyTorch to include the optional [tuning component](../src/tuning.py) tests. The complete trainer, weights, raw demonstration videos and simulator assets are outside this release. See the [technical notes and credits](training.md) for details.
