# Presentation Outline
## Reinforcement Learning Game from Scratch
### AIE322 Advanced ML - Final Project

---

## Slide 1: Title Slide

**Title**: Reinforcement Learning Game from Scratch

**Subtitle**: Implementing and Comparing RL Algorithms on GridWorld

**Team**: [Team Member Names]

**Course**: AIE322 Advanced Machine Learning

**Date**: [Presentation Date]

---

## Slide 2: Problem Statement & Motivation

### What is Reinforcement Learning?
- Learning through interaction with environment
- Agent learns to maximize cumulative reward
- Balance exploration vs exploitation

### Why GridWorld?
- Classic RL benchmark
- Intuitive visualization
- Scalable complexity
- Clear success/failure metrics

### Project Goals
1. Build custom game environment
2. Implement 3 RL algorithm categories
3. Compare performance
4. Add research-inspired extension

---

## Slide 3: Environment Design

### GridWorld Components
- **Grid**: NxN cells (5×5, 8×8, 12×12)
- **Agent**: Blue circle, starts top-left
- **Walls**: Dark gray, impassable
- **Rewards**: Gold, collectible (+0.5 to +1.0)
- **Goal**: Green, terminal (+10.0)
- **Pits**: Red, terminal (-5.0)

### State & Action Space
- **States**: Grid positions (0 to N²-1)
- **Actions**: UP, DOWN, LEFT, RIGHT

### Visual: Show 8×8 grid with all elements

---

## Slide 4: Algorithm 1 - Value Iteration (DP)

### Key Idea
- Compute optimal value function V*(s)
- Requires transition model P(s'|s,a)
- Iterative Bellman updates

### Update Rule
```
V(s) ← max_a Σ P(s'|s,a)[R + γV(s')]
```

### Pros & Cons
✅ Guaranteed optimal policy
✅ Fast convergence (<100 iterations)
❌ Requires model knowledge
❌ Doesn't scale to large state spaces

### Visual: Convergence plot (delta vs iterations)

---

## Slide 5: Algorithm 2 - Q-Learning (TD)

### Key Idea
- Learn Q(s,a) from experience
- Model-free, off-policy
- ε-greedy exploration

### Update Rule
```
Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]
```

### Pros & Cons
✅ No model required
✅ Can learn optimal policy
❌ Slower than DP
❌ Needs exploration tuning

### Visual: Learning curve (reward vs episodes)

---

## Slide 6: Algorithm 3 - REINFORCE (Policy Gradient)

### Key Idea
- Directly optimize policy π_θ(a|s)
- Use gradient ascent on expected return
- Monte Carlo sampling

### Update Rule
```
θ ← θ + α ∇log π(a|s) G_t
```

### Variance Reduction
- Value baseline: subtract V(s) from returns
- Entropy bonus: encourage exploration

### Pros & Cons
✅ Flexible policy representation
✅ Can learn stochastic policies
❌ High variance
❌ Sample inefficient

### Visual: Policy loss + entropy over training

---

## Slide 7: BONUS - PPO + GAE

### Why PPO?
- State-of-the-art policy gradient
- Addresses instability of vanilla PG
- Better sample efficiency

### Key Innovations
1. **Clipped Objective**: Prevents destructive updates
   ```
   L = min(ratio × A, clip(ratio) × A)
   ```

2. **GAE**: Low-variance advantage estimation
   ```
   A^GAE = Σ (γλ)^l δ_{t+l}
   ```

### Results
- Faster convergence than REINFORCE
- More stable learning curves
- Higher final performance

### Visual: PPO vs REINFORCE comparison

---

## Slide 8: Experimental Results

### Performance Comparison Table

| Algorithm | Mean Reward | Success Rate | Time |
|-----------|-------------|--------------|------|
| Value Iteration | 8.52 | 95% | <1s |
| Q-Learning | 7.48 | 85% | 10s |
| REINFORCE | 6.52 | 75% | 30s |
| PPO+GAE | 8.12 | 90% | 45s |

### Key Findings
1. DP best when model available
2. PPO best model-free method
3. REINFORCE needs variance reduction
4. All algorithms learn good policies

### Visual: Comparative bar chart

---

## Slide 9: Learning Curves

### Training Progress Comparison

**Left Plot**: Reward vs Episodes (smoothed)
- Q-Learning: Blue line
- REINFORCE: Orange line
- PPO: Green line

**Right Plot**: Cumulative Mean Reward
- Shows convergence behavior
- PPO most stable
- REINFORCE most variable

### Value Iteration Convergence
- Exponential decay in value changes
- Converges in ~50 iterations

### Visual: Side-by-side learning curves

---

## Slide 10: Visualizations

### Learned Policies
- Show arrows on grid
- Compare optimal paths
- Highlight differences between algorithms

### Value Heatmaps
- Higher values near goal
- Lower values in corners/dead ends
- Walls shown as masked

### Agent Behavior GIF
- Live demo or recorded GIF
- Shows trained agent navigating
- Collecting rewards, reaching goal

---

## Slide 11: Challenges & Solutions

### 1. Sparse Rewards
- **Problem**: Only goal gives reward
- **Solution**: Small step penalty + intermediate rewards

### 2. Exploration
- **Problem**: Getting stuck in local optima
- **Solution**: ε-decay schedule, entropy bonus

### 3. High Variance in PG
- **Problem**: Unstable training
- **Solution**: Baseline, return normalization, GAE

### 4. Neural Network Stability
- **Problem**: Policy collapse
- **Solution**: Gradient clipping, small LR, PPO clipping

---

## Slide 12: Conclusion

### What We Built
✅ Custom GridWorld environment
✅ Value Iteration (DP)
✅ Q-Learning (TD)
✅ REINFORCE (PG)
✅ PPO + GAE (Bonus)
✅ Comprehensive analysis

### Key Takeaways
1. Model-based > Model-free (when possible)
2. Policy gradients need variance reduction
3. PPO is robust and practical
4. Environment design matters

### Future Work
- DQN (Q-Learning + Neural Nets)
- Continuous action spaces
- Multi-agent scenarios

---

## Slide 13: Demo

### Live Demonstration
1. Show environment rendering
2. Run trained Value Iteration agent
3. Run trained Q-Learning agent
4. Run trained PPO agent
5. Compare behavior side-by-side

### Backup: Pre-recorded GIFs
- comparison.gif: All agents simultaneously
- Individual agent GIFs

---

## Slide 14: Q&A

### Common Questions

**Q: Why does Value Iteration converge faster?**
A: It has full knowledge of transitions; TD/PG must estimate from samples.

**Q: Why is PPO better than REINFORCE?**
A: Clipped objective prevents bad updates; GAE reduces variance; multiple epochs improve sample efficiency.

**Q: How did you handle exploration?**
A: ε-greedy for Q-Learning (decaying ε); entropy bonus for PG methods.

**Q: What's the hardest part?**
A: Reward shaping and hyperparameter tuning. Small changes have big effects.

### Thank You!
Questions?

---

## Demo Script

### What to Show Live

1. **Environment (30 seconds)**
   ```bash
   python env/gridworld.py
   ```
   - Show grid rendering
   - Explain cell types
   - Show agent movement

2. **Value Iteration (1 minute)**
   - Show convergence in terminal
   - Display value heatmap
   - Show optimal policy arrows

3. **Q-Learning Training (30 seconds)**
   - Show live training progress
   - Display final Q-values

4. **PPO vs REINFORCE (1 minute)**
   - Show learning curves
   - Highlight stability difference

5. **Comparison GIF (30 seconds)**
   - Play pre-recorded comparison
   - Narrate differences

### Backup Plan
If live demo fails:
- Have GIFs ready in assets/
- Have screenshots of plots
- Have video recording as backup

---

## Preparation Checklist

### Before Presentation
- [ ] Test all code runs without errors
- [ ] Generate fresh plots
- [ ] Create/update GIFs
- [ ] Practice demo sequence
- [ ] Prepare backup materials
- [ ] Test projector/screen sharing

### Materials Needed
- [ ] Laptop with code
- [ ] Slides (PDF backup)
- [ ] GIFs in assets/
- [ ] Printed summary (optional)

### Time Allocation (10 minutes total)
- Introduction: 1 minute
- Environment: 1 minute
- Algorithms: 4 minutes (1 min each)
- Results: 2 minutes
- Demo: 2 minutes
- Q&A: + extra time
