 🚖 Taxi Driver Navigation using Q-Learning (Custom 5×5 Grid)

 📌 Project Overview

This project implements a **Reinforcement Learning (RL)** solution for the **Taxi Driver Navigation Problem** using the **Q-Learning algorithm**. A custom **5×5 grid environment** was developed from scratch, where a taxi agent learns to navigate the grid, pick up a passenger from a designated location, and safely drop them off at the destination while maximizing cumulative rewards.

Unlike the built-in Gymnasium Taxi environment, this project uses a custom-designed environment to demonstrate the fundamental concepts of reinforcement learning in a simple and easy-to-understand manner.



 🎯 Objectives

* Design a custom 5×5 grid-world environment.
* Implement the Q-Learning algorithm from scratch.
* Enable the taxi agent to learn the optimal path.
* Maximize cumulative rewards through trial and error.
* Visualize the learning progress.
* Save the trained Q-table for future use.



 🧠 Reinforcement Learning Concepts Used

* Agent
* Environment
* States
* Actions
* Rewards
* Q-Table
* Exploration vs Exploitation (ε-Greedy)
* Learning Rate (α)
* Discount Factor (γ)

---

 🗂️ Project Structure

```text
Taxi-Driver-Q-Learning/
│
├── Taxi_Driver.ipynb          # Jupyter Notebook
├── Taxi_Q_Table.npy           # Saved Q-Table
├── README.md                  # Project Documentation
|__ app.py                     # code                   
```

---
 🛠️ Technologies Used

* Python 3
* NumPy
* Matplotlib
* Jupyter Notebook

---

 📍 Environment Details

 Grid Size

```text
5 × 5
```

 Symbols

| Symbol | Description               |
| ------ | ------------------------- |
| T      | Taxi                      |
| T*     | Taxi carrying passenger   |
| P      | Passenger Pickup Location |
| D      | Passenger Destination     |
| .      | Empty Cell                |

 Sample Grid

```text
+-----------------------+
| P | . | . | . | . |
| . | . | . | . | . |
| . | . | T | . | . |
| . | . | . | . | . |
| . | . | . | . | D |
+-----------------------+
```

---

 🎮 Action Space

| Action | Description       |
| ------ | ----------------- |
| 0      | Move Up           |
| 1      | Move Down         |
| 2      | Move Left         |
| 3      | Move Right        |
| 4      | Pick Up Passenger |
| 5      | Drop Passenger    |

---

 🌍 State Space

The environment contains:

* 25 Taxi Positions
* 2 Passenger Status

Total States:

```text
25 × 2 = 50 States
```

---

 🏆 Reward System

| Action              | Reward |
| ------------------- | ------ |
| Valid Move          | -1     |
| Successful Pickup   | +20    |
| Successful Drop-off | +50    |
| Invalid Pickup      | -10    |
| Invalid Drop-off    | -10    |

---

 ⚙️ Q-Learning Parameters

| Parameter           | Value |
| ------------------- | ----- |
| Learning Rate (α)   | 0.1   |
| Discount Factor (γ) | 0.95  |
| Initial Epsilon     | 1.0   |
| Minimum Epsilon     | 0.01  |
| Epsilon Decay       | 0.995 |
| Episodes            | 5000  |
| Maximum Steps       | 100   |

---

 📊 Workflow

1. Initialize the environment.
2. Create the Q-table.
3. Select actions using the ε-greedy policy.
4. Execute actions in the environment.
5. Receive rewards.
6. Update the Q-table.
7. Repeat for multiple episodes.
8. Evaluate the trained agent.
9. Save the learned Q-table.

---

 📈 Results

* Successfully trained the taxi agent using Q-Learning.
* Learned efficient navigation paths within the custom 5×5 grid.
* Achieved successful passenger pickup and drop-off.
* Demonstrated reward improvement over training episodes.
* Generated and saved the learned Q-table for reuse.


 ▶️ How to Run

1. Clone the repository.

```bash
git clone https://github.com/your-username/Taxi-Driver-Q-Learning.git
```

2. Navigate to the project directory.

```bash
cd Taxi-Driver-Q-Learning
```

3. Install the required libraries.

```bash
pip install numpy matplotlib notebook
```

4. Launch Jupyter Notebook.

```bash
jupyter notebook
```

5. Open `Taxi_Driver.ipynb` and run all cells in sequence.

---

 📸 Suggested GitHub Screenshots

Include screenshots of:

* Initial 5×5 Grid
* Training Progress
* Reward Graph
* Final Taxi Navigation
* Successful Passenger Drop-off

Store them in an `images/` folder and reference them here if desired.

---

 🚀 Future Improvements

* Implement Deep Q-Network (DQN).
* Add multiple passengers.
* Introduce obstacles in the environment.
* Randomize pickup and destination locations.
* Develop a graphical interface using Pygame or Tkinter.
* Compare Q-Learning with SARSA and other reinforcement learning algorithms.

---

 👨‍💻 Author

R. Sugan

Bachelor of Engineering (Computer Science and Engineering)

Reinforcement Learning | Artificial Intelligence | Machine Learning | Python Development

---

 📄 License

This project is intended for educational and learning purposes. Feel free to use, modify, and improve it with proper attribution.
