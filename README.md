# CartPole Double DQN

Two agents learn to balance a pole on a cart, using Double DQN in PyTorch and a custom physics
simulator. They are trained identically and differ only in what they observe:

| Agent | Observes | Success over 7.5 s | Success over 30 s |
| --- | --- | --- | --- |
| Random | nothing | 0% | 0% |
| 2-state | pole angle and angular velocity | 100% | 76% |
| 4-state | the same, plus cart position and velocity | 100% | 100% |

Measured on 100 held-out starts. The full results, method and limitations are in the
[model card](https://huggingface.co/samiosborn/cartpole-ddqn), which also hosts the trained weights.

## What the experiment shows

Both agents learn to balance the pole. The difference is what happens to the cart.

- **The two-state agent cannot see the cart.** The pole's motion does not depend on the cart's
  position or velocity, so nothing the agent observes reveals that the cart is drifting. Under the
  same pole states and actions, a difference in initial cart velocity persists until the episode
  ends. All its failures were the cart leaving the track, with the pole still balanced.
- **The four-state agent can see the cart** and reverses direction to stay on the track. It does
  not centre the cart, because the reward does not depend on the cart's position.

These results depend on choosing a checkpoint by validation, because performance swings widely
during training. They hold for the narrow range of starting states tested, and three training seeds
per setting are too few for statistical claims about the algorithm.

The theory, including a short proof about the cart velocity, is in
[notes/01_double_dqn.tex](notes/01_double_dqn.tex).

## Setup

Requires [uv](https://docs.astral.sh/uv/). Run all later commands from the repository root.

```
git clone https://github.com/samiosborn/cartpole.git
cd cartpole
uv sync
source .venv/bin/activate
```

## Use the trained agents

`--pretrained` downloads the published weights once, then uses the local cache. It needs no training
and runs on a CPU.

```
python code/evaluate.py --config configs/2-state.yaml --pretrained
python code/evaluate.py --config configs/4-state.yaml --pretrained
```

Watch them in a window, in real time. Side-by-side agents always start from the same state:

```
python code/play.py --compare
python code/play.py --config configs/2-state.yaml
python code/play.py --config configs/4-state.yaml
```

| Key | Action |
| --- | --- |
| P | pause or resume |
| R | restart with the next seed |
| Q | quit |

`--seed` picks the starting state, and `--duration` changes the 30 s limit. With `--seed 50005`, the
two-state agent drifts off the track after 27 s. `play.py` uses the published weights unless you
pass `--checkpoint`. To balance the pole yourself with the arrow keys, run
`python code/human_player.py`.

## Record videos

Recording needs no display. Each command writes a high-quality MP4, a smaller `-web.mp4` and a WebM
to `outputs/videos/`, with a JSON file giving the seed, the weights and how each episode ended.

```
python code/record.py --compare --pretrained --seed 50005
python code/record.py --config configs/2-state.yaml --pretrained --seed 50005
python code/record.py --config configs/4-state.yaml --pretrained --seed 50005
python code/record.py --compare-random --pretrained --seed 50005 --duration 15
```

Seed 50005 was chosen to show the drift: counting up from 50000, it is the first start on which the
two-state agent leaves the track within 30 s. It survived the five before it.

## Train

```
python code/train.py --config configs/2-state.yaml
python code/train.py --config configs/4-state.yaml
python code/evaluate.py --config configs/2-state.yaml
```

A run takes about three minutes on a desktop CPU, which was as fast as a GPU for networks this
small. Results go to `outputs/<name>/`, which Git ignores.

`train.py`, `evaluate.py` and `record.py` accept `--seed`, `--device`, `--checkpoint` and
`--output-dir`. The published agents used `--seed 2`. `analyse.py` compares several runs and
draws the learning curves, survival and trajectory plots.

## Development

```
pytest
ruff check .
```

The original two-state implementation is preserved at the Git tag `legacy-2-state`.

## Licence

[MIT](LICENSE)
