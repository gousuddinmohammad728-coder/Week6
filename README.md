# Week 6: Policy Gradient Methods (Reinforcement Learning)

## Overview
This project implements key Policy Gradient methods using PyTorch and Gymnasium environments. It covers both discrete and continuous action spaces, along with variance reduction and Actor-Critic learning.

## Algorithms Implemented
- REINFORCE (Monte Carlo Policy Gradient)
- REINFORCE with Baseline (Value Function)
- Actor-Critic (TD Learning)

## Environments Used
- CartPole-v1 (Discrete Action Space)
- Pendulum-v1 (Continuous Action Space)

## Key Concepts Covered
- Policy Gradient Theorem
- Log-probability gradient: ∇log π(a|s)
- Return (Gₜ) computation
- Advantage function: A(s,a) = Gₜ − V(s)
- TD Error: δ = r + γV(s') − V(s)
- Variance reduction using baselines
- Exploration via entropy
- Gaussian policies for continuous control

## File Structure

week6_policy_gradient_methods.py
README.md
requirements.txt


## Installation

Install dependencies:

pip install -r requirements.txt


## How to Run

Run the main script:

python week6_policy_gradient_methods.py
or
open in notebook and run all the cells


## Output

The program generates the following plots:

1. CartPole Learning Curve  
   - REINFORCE vs REINFORCE with Baseline  
   - Shows variance reduction and faster convergence

2. Pendulum Learning Curve  
   - Actor-Critic performance over time

3. Policy Entropy  
   - Measures exploration during training

4. TD Error Magnitude  
   - Shows stability of Actor-Critic updates

## Implementation Details

### REINFORCE
- Uses Monte Carlo returns
- Updates policy using:
  loss = -log π(a|s) * Gₜ

### REINFORCE with Baseline
- Uses value network V(s)
- Advantage:
  A = Gₜ − V(s)
- Reduces variance significantly

### Actor-Critic
- Actor: policy network
- Critic: value function
- Uses TD error:
  δ = r + γV(s') − V(s)

## Requirements
- Python 3.8+
- PyTorch
- Gymnasium
- NumPy
- Matplotlib

## Notes
- Moving average smoothing is applied for clearer plots
- Continuous action space handled via Gaussian policy
- Code is modular and follows PyTorch best practices