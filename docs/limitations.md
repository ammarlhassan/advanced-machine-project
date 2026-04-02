# Limitations

## Scope

This project is deliberately narrow. It demonstrates a clean RL benchmarking workflow on a small handcrafted environment. It does not claim to cover large-scale training, distributed rollouts, offline RL, or deployment concerns.

## Environment modeling

The interactive environment treats intermediate reward cells as collectible once per episode. Deep agents observe reward availability explicitly, but the DP transition model does not encode that reward-memory state, so Value Iteration ignores those collectible bonuses and plans against the navigation objective alone. That keeps the state space small and the comparison readable, but it is still a modeling simplification.

## Evaluation depth

The benchmark now includes fixed seeds, bootstrap confidence intervals, transfer evaluation, and dedicated ablation configs, which is better than a single-run comparison. It is still modest by research standards. There is no large hyperparameter sweep, formal significance testing, or automated experiment scheduler.

## Representation

Tabular agents operate on position-index states. Deep agents use a simple handcrafted observation that concatenates a position one-hot vector with reward-availability bits. That is the right representation for this benchmark, but it still does not say much about learned representation quality or out-of-distribution generalization.

## Optimization depth

The repo now includes modern discrete-control baselines, but not every added method is equally strong on the reference preset. In particular, on-policy methods remain sensitive to sparse rewards and training budget. Those results are still useful, but they should be read as controlled comparisons, not as polished wins.

## Recurrent methods

Recurrent PPO is intentionally not part of the active benchmark surface yet. Adding it credibly would require a dedicated partially observable task where memory changes the result, not just another policy class on the same fully engineered benchmark.

## Portfolio positioning

The repo is strongest as evidence of engineering judgment and reproducible experimentation on a small RL system. It is weaker as evidence of frontier RL research depth on its own.
