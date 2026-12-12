# BriscolAI 🃏🤖

High-performance Multi-Agent Reinforcement Learning (MAPPO) system for **4-Player Briscola (2 vs 2 partnership)** with pure vectorized NumPy game simulation, GPU acceleration, and an interactive terminal application.

---

## ⚡ Key Highlights

- **Ultra-Fast Vectorized Engine (`engine.py`):** Pure NumPy vectorized batch simulation achieving **>200,000 steps/sec** on CPU (AMD Ryzen 7 3700X), eliminating IPC and multiprocessing overhead.
- **Egocentric Coordinate Canonicalization (`environment.py`):** Observation vectors are dynamically projected from the active player's perspective:
  - Seat 0: Self
  - Seat 1: Right Opponent
  - Seat 2: Teammate
  - Seat 3: Left Opponent
- **Centralized Training with Decentralized Execution (CTDE):**
  - **Actor (Decentralized, 367 dims):** Hand multi-hot (40), Trump card (40), Chronological trick table (120), Trick order (4), Discard history (160), Stock ratio (1), Team scores (2).
  - **Critic (Centralized, 527 dims):** Global state containing all 4 players' hands, stock composition, trump, discard history, and true scores.
  - **Action Masking:** Boolean mask of length 3 guaranteeing only valid hand cards can be chosen.
- **MAPPO with Self-Play League (`train.py`):**
  - Generalized Advantage Estimation (GAE with $\lambda = 0.95, \gamma = 0.99$).
  - PPO clipped surrogate objective ($\epsilon = 0.2$), entropy regularization, Huber value loss.
  - Historical checkpoint pool (80% self-play vs current policy, 20% vs league checkpoints) to prevent cyclic exploitability.
- **Interactive CLI Game (`play_cli.py`):**
  - Beautiful terminal interface powered by `rich` with Italian card suits (Denari ♦, Coppe ♥, Spade ♠, Bastoni ♣).
  - Play as Player 0 with an AI Partner (Player 2) against two AI Opponents (Players 1 & 3).

---

## 📁 Repository Structure

```
BriscolAI/
├── engine.py              # Pure NumPy vectorized 4-player Briscola engine
├── environment.py         # Egocentric canonicalized RL environment & CTDE features
├── models.py              # PyTorch Actor & Critic neural networks with action masking
├── train.py               # MAPPO self-play training loop with league checkpoints
├── plot_training.py       # 4-panel Matplotlib training curves dashboard
├── play_cli.py            # Rich interactive CLI match against AI
├── metrics.csv            # Auto-logged training metrics (win rate, score, losses, entropy)
├── training_curves.png    # Auto-generated 4-panel training curve dashboard
├── requirements.txt       # Python dependencies
├── best_actor.pt          # Best saved actor policy checkpoint
├── checkpoints/           # Historical league checkpoints
└── tests/
    ├── test_engine.py     # Rule validation & scoring verification tests
    ├── test_environment.py# Observation dimensions & masking tests
    ├── test_models.py     # Neural network forward & backward tests
    └── test_cli_smoke.py  # Single-game execution smoke test
```

---

## 🚀 Quick Start

### 1. Installation

Ensure Python 3.10+ is installed with PyTorch (CUDA enabled):

```bash
pip install -r requirements.txt
```

### 2. Run Verification Tests

Run the test suite to verify the simulation engine, rule accuracy, and network forward passes:

```bash
python tests/test_engine.py
python tests/test_environment.py
python tests/test_models.py
python tests/test_cli_smoke.py
```

### 3. Train the AI (MAPPO)

Launch training with GPU acceleration and 256 parallel environments:

```bash
python train.py --num_envs 256 --iterations 200 --lr 0.0003 --checkpoint_interval 20
```

**Training Arguments:**
- `--num_envs`: Number of parallel games simulated simultaneously (default: 256).
- `--iterations`: Number of training iterations (default: 100).
- `--lr`: Learning rate (default: `3e-4`).
- `--checkpoint_interval`: Iteration frequency for saving historical checkpoints (default: 20).

Training outputs real-time metrics:
- **FPS:** Simulation + model training throughput (~3,000 - 5,000 steps/sec with neural network backprop).
- **WinRate & DrawRate:** Percentage of games won/drawn by Team 0.
- **MeanScore:** Team 0 average points (out of 120).
- **PolLoss & ValLoss:** PPO surrogate and value losses.
- **Entropy:** Policy entropy.

The best-performing model is automatically saved to `best_actor.pt` and `checkpoints/best_actor.pt`.

---

### 4. Play an Interactive Game in the CLI

Launch the interactive match:

```bash
python play_cli.py
```

Optional CLI flags:
- `--model <path>`: Specify path to actor checkpoint (default: `best_actor.pt`).
- `--delay <seconds>`: AI turn animation delay in seconds (default: `0.6`).

**Controls:**
- When prompted, press `1`, `2`, or `3` to choose which card from your hand to play.

---

### 5. Visualize Learning Curves & Evolution 📈

During and after training, metrics are automatically logged to `metrics.csv` and plotted in `training_curves.png`.

To view or regenerate the 4-panel dashboard:

```bash
# View in an interactive window
python plot_training.py --show

# Or regenerate the high-res PNG image
python plot_training.py --out my_curves.png
```

**The 4 Panes in the Dashboard:**
1. **Win Rate (%)**: Real-time and smoothed win rate against opponents with 50% parity baseline.
2. **Mean Match Points (out of 120)**: Team points evolution with 60-point winning threshold.
3. **Critic Value Loss**: Prediction accuracy of the centralized critic.
4. **Policy Entropy**: Transition from random exploration to decisive expert play.

---

### 6. Play with the Graphical Web GUI (Authentic Bresciane Cards) 🃏✨

Launch the full visual card table in your browser with real Bresciane cards:

```bash
python play_gui.py
```

- **Features:**
  - Automatically opens `http://localhost:8000` in your default browser.
  - Authentic high-definition **Carte Bresciane** (Denari, Coppe, Spade, Bastoni + il dorso originale).
  - Modern green-felt card table with card hover animations, glowing turn indicators, and live score tracker.
  - Interactive click-to-play with real-time **AI Coach recommendation** (`★ AI` badge on your best card).
  - Persistent **Mano Precedente** panel displaying past tricks and strategic AI evaluations.
