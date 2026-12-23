# CartPole Double DQN

A Double DQN agent in PyTorch that learns to balance a pole on a cart, using a custom physics
simulator. The same algorithm is trained on two observation spaces:

| Agent | Observation |
| --- | --- |
| 2-state | pole angle, pole angular velocity |
| 4-state | cart position, cart velocity, pole angle, pole angular velocity |

The simulator always tracks all four variables. The two-state agent cannot see the cart, so it
cannot tell when it is approaching the end of the track.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
source .venv/bin/activate
```

## Usage

Run these from the repository root.

```
python code/train.py --config configs/2-state.yaml
python code/train.py --config configs/4-state.yaml
python code/evaluate.py --config configs/2-state.yaml
python code/evaluate.py --config configs/2-state.yaml --render
python code/record.py --config configs/2-state.yaml
python code/record.py --compare
python code/human_player.py
```

`train.py`, `evaluate.py` and `record.py` accept `--seed`, `--device`, `--checkpoint` and
`--output-dir`. Results go to `outputs/<name>/`, which Git ignores. Evaluation and recording use
the best validated weights from there by default.

Training and recording need no display. `evaluate.py --render` and `human_player.py` open a window.

## Method

- **Actions:** push the cart left or right with a fixed force, 100 times per simulated second.
- **Failure:** the cart's centre leaves a 4 m track, or the pole tilts more than 60 degrees.
- **Time limit:** reaching it is not a failure, so the learning target still bootstraps.
- **Reward:** close to 1 when the pole is upright and still, and -5 on failure. It does not
  depend on the cart's position.
- **Checkpoint selection:** the longest mean survival over 30 s on separate validation seeds, then
  the best return. The evaluation seeds are never used for selection.

The theory is in [notes/01_double_dqn.tex](notes/01_double_dqn.tex).

## Development

```
pytest
ruff check .
```

The original implementation is preserved at the Git tag `legacy-2-state`.
