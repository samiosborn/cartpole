---
license: mit
library_name: pytorch
pipeline_tag: reinforcement-learning
tags:
  - reinforcement-learning
  - double-dqn
  - cartpole
  - partial-observability
---

# CartPole Double DQN: what a policy cannot see, it cannot correct

Two small Q-networks trained with Double DQN to balance a pole on a cart, in a custom simulator.
They were trained identically and differ only in what they observe:

| Agent | Observes | Success over 30 s |
| --- | --- | --- |
| `2-state` | pole angle and angular velocity | 76 of 100 starts |
| `4-state` | the same, plus cart position and velocity | 100 of 100 starts |

Both learn to balance the pole. The two-state agent cannot see the cart, so it often drifts off the
end of the track with the pole still upright. The four-state agent reverses direction before it
gets there.

Code: [github.com/samiosborn/Reinforcement-Learning](https://github.com/samiosborn/Reinforcement-Learning)

## Results

Measured on 100 initial states that were not used for training or for choosing the checkpoints.
The checkpoints were fixed before this evaluation ran. Values are means over episodes.

| Policy | Horizon | Success | Survival | Return | Mean pole angle | RMS cart displacement | Maximum cart displacement |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random | 7.5 s | 0% | 2.07 s | 139.1 | 15.71° | 0.28 m | 0.60 m |
| 2-state | 7.5 s | 100% | 7.50 s | 746.9 | 0.07° | 0.23 m | 0.37 m |
| 4-state | 7.5 s | 100% | 7.50 s | 740.8 | 0.73° | 0.51 m | 0.98 m |
| Random | 30 s | 0% | 2.07 s | 139.1 | 15.71° | 0.28 m | 0.60 m |
| 2-state | 30 s | 76% | 27.87 s | 2776.3 | 0.03° | 0.70 m | 1.19 m |
| 4-state | 30 s | 100% | 30.00 s | 2958.3 | 0.78° | 0.66 m | 1.10 m |

Success means reaching the horizon without the pole falling or the cart leaving the track. The pole
angle is absolute, and displacement is measured from the centre of the track. All 24 failures of
the two-state agent were the cart leaving the track. The training horizon was 7.5 s, so the 30 s
results test the agents for four times as long as any training episode.

Each folder's `metrics.json` holds these results with their standard deviations.

## Why the two-state agent drifts

In this simulator, the accelerations of the cart and the pole depend on the pole's state and the
applied force, but not on the cart's position or velocity. Take two episodes with identical pole
states and identical actions, whose carts start with different velocities. Every push changes both
cart velocities by the same amount, so the difference between them persists until an episode ends.
The cart velocity itself still changes with every push.

The two-state agent's actions depend only on the pole. Two starts with the same pole state therefore
always receive the same actions, and the agent can neither detect nor remove a difference in cart
velocity. Correcting the pole's initial tilt and spin adds further cart velocity, which it cannot
see either.

The four-state agent can see the cart and learned to keep it on the track. It does not hold the cart
at the centre: it typically swings between about 0 and 1.1 m to one side. The reward does not depend
on the cart's position, so nothing encourages centring.

## Method

- **Algorithm:** Double DQN with experience replay, a target network and epsilon-greedy exploration.
  The online network selects the next action and the target network evaluates it.
- **Network:** inputs, 256 and 128 hidden units with LeakyReLU, then two outputs.
- **Actions:** output 0 pushes left and output 1 pushes right, with 50 N, 100 times per second.
- **Failure:** the cart's centre passes 2 m from the middle, or the pole tilts more than 60°.
- **Reward:** close to 1 when the pole is upright and still, and -5 on failure.
- **Training:** 300,000 environment steps, discount factor 0.99, episodes of up to 7.5 s. Reaching
  the time limit is not treated as failure, so the learning target still bootstraps.
- **Initial states:** uniform within ±0.10 m, ±0.05 m/s, ±0.05 rad and ±0.05 rad/s.

Observations are given in this order, each divided by a fixed scale:

| Variable | Divided by | `2-state` input | `4-state` input |
| --- | --- | --- | --- |
| Cart position | 2 m | | 1 |
| Cart velocity | 3 m/s | | 2 |
| Pole angle from upright | π/3 rad | 1 | 3 |
| Pole angular velocity | 5 rad/s | 2 | 4 |

### Choosing the checkpoints

Three training seeds were run for each agent at discount factors 0.97 and 0.99. The greedy policy was
tested every 10,000 steps on 20 validation starts, for 30 s each. The discount factor, training seed
and checkpoint were all chosen by validation survival. Ties between seeds were broken by the smallest
cart displacement; this tie-break was adopted after earlier evaluation results had been seen, which
is why the results above come from a new set of starts.

| Agent | Training seed | Checkpoint step |
| --- | --- | --- |
| `2-state` | 2 | 240,000 |
| `4-state` | 2 | 100,000 |

`config.yaml` holds the configuration as trained and the source commit. Its `evaluation` section lists
an earlier set of starts; the final set, seeds 40000 to 40099, is recorded in `metrics.json`.

## Usage

```
git clone -b feature/cartpole-refactor https://github.com/samiosborn/Reinforcement-Learning.git cartpole
cd cartpole
uv sync
source .venv/bin/activate
python code/evaluate.py --config configs/4-state.yaml --pretrained
```

This downloads the weights once, caches them and runs on a CPU. To fetch only the weights:

```python
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

weights = load_file(hf_hub_download("samiosborn/cartpole-ddqn", "4-state/model.safetensors"))
```

## Limitations

- **Training is unstable.** Performance swung widely between checkpoints, and later ones were often
  much worse. These results depend on choosing the checkpoint by validation.
- **Few training seeds.** Three seeds per setting are not enough for statistical claims about the
  algorithm or the discount factor. The 100 starts measure variation between starts, not between
  training runs.
- **Narrow initial states.** Performance outside the tested starting range is not reliable. For
  example, the four-state agent left the track within 6 s when it started 1 m to the right.
- **Simulation only.** The physics has no friction, noise or delay, and gravity is 4 m/s². The
  agents are not suited to a real cart-pole.

## Licence

MIT
