"""
🚕 Gymnasium Taxi Driver — Q-Learning Visualizer
Run with: streamlit run taxi_app.py
Requires: pip install streamlit gymnasium plotly pandas numpy
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import gymnasium as gym
import random
import time

# ============================================================
# Page Config
# ============================================================
st.set_page_config(page_title="🚕 Taxi Q-Learning Visualizer", layout="wide", page_icon="🚕")

st.markdown("""
<style>
.big-font { font-size:42px !important; text-align:center; }
.metric-card {
    background: linear-gradient(135deg, #1f2937, #111827);
    padding: 20px; border-radius: 14px; text-align:center;
    border: 1px solid #374151;
}
.grid-cell {
    font-size: 34px; text-align: center; line-height: 60px;
    height: 60px; width: 60px; border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='big-font'>🚕 Gymnasium Taxi Driver — Q-Learning</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:#9CA3AF;'>Navigate a grid, pick up 🧍 the passenger, drop them at 🏁 the destination — powered by a Q-table.</p>", unsafe_allow_html=True)

# ============================================================
# Constants & Emoji Legend
# ============================================================
ACTIONS = ["⬇️ South", "⬆️ North", "➡️ East", "⬅️ West", "🧍 Pickup", "🏁 Dropoff"]
ACTION_SIZE = 6
STATE_SIZE = 500  # gym Taxi-v3 has 500 discrete states

TAXI_EMPTY = "🚕"
TAXI_FULL = "🚖"
PASSENGER = "🧍"
DEST = "🏁"
WALL = "🧱"
ROAD = "⬜"

with st.expander("🗺️ Emoji Legend", expanded=False):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(f"### {TAXI_EMPTY}\nEmpty Taxi")
    c2.markdown(f"### {TAXI_FULL}\nTaxi + Passenger")
    c3.markdown(f"### {PASSENGER}\nPassenger waiting")
    c4.markdown(f"### {DEST}\nDestination")
    c5.markdown(f"### {WALL}\nWall")

# ============================================================
# Sidebar — Hyperparameters
# ============================================================
st.sidebar.header("⚙️ Hyperparameters")
episodes = st.sidebar.slider("Episodes", 100, 10000, 2000, step=100)
max_steps = st.sidebar.slider("Max Steps / Episode", 50, 300, 100, step=10)
alpha = st.sidebar.slider("Learning Rate (α)", 0.01, 1.0, 0.1)
gamma = st.sidebar.slider("Discount Factor (γ)", 0.5, 0.999, 0.99)
epsilon_start = st.sidebar.slider("Initial Epsilon (ε)", 0.1, 1.0, 1.0)
epsilon_decay = st.sidebar.slider("Epsilon Decay", 0.90, 0.9999, 0.995, format="%.4f")
epsilon_min = st.sidebar.slider("Min Epsilon", 0.0, 0.2, 0.01)

if "Q_table" not in st.session_state:
    st.session_state.Q_table = None
    st.session_state.reward_history = None
    st.session_state.epsilon_history = None
    st.session_state.steps_history = None

# ============================================================
# Training
# ============================================================
tab_train, tab_test = st.tabs(["🏋️ Training Phase", "🎮 Testing Phase"])

with tab_train:
    st.subheader("Train the Agent using Q-Learning")
    train_btn = st.button("🚀 Start Training", type="primary", use_container_width=True)

    if train_btn:
        env = gym.make("Taxi-v4")
        Q_table = np.zeros((STATE_SIZE, ACTION_SIZE))
        epsilon = epsilon_start

        reward_history = []
        epsilon_history = []
        steps_history = []

        progress = st.progress(0)
        status = st.empty()
        chart_placeholder = st.empty()

        update_every = max(1, episodes // 100)

        for episode in range(episodes):
            state, _ = env.reset()
            total_reward = 0
            steps_taken = 0
            done = False

            for step in range(max_steps):
                if random.uniform(0, 1) < epsilon:
                    action = random.randint(0, ACTION_SIZE - 1)
                else:
                    action = int(np.argmax(Q_table[state]))

                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                old_value = Q_table[state, action]
                next_max = np.max(Q_table[next_state])
                new_value = old_value + alpha * (reward + gamma * next_max - old_value)
                Q_table[state, action] = new_value

                state = next_state
                total_reward += reward
                steps_taken += 1
                if done:
                    break

            reward_history.append(total_reward)
            epsilon_history.append(epsilon)
            steps_history.append(steps_taken)
            epsilon = max(epsilon * epsilon_decay, epsilon_min)

            if episode % update_every == 0 or episode == episodes - 1:
                progress.progress((episode + 1) / episodes)
                status.markdown(f"**Episode {episode+1}/{episodes}** | Reward: `{total_reward}` | ε: `{epsilon:.4f}`")

        env.close()
        st.session_state.Q_table = Q_table
        st.session_state.reward_history = reward_history
        st.session_state.epsilon_history = epsilon_history
        st.session_state.steps_history = steps_history
        status.markdown("✅ **Training Completed Successfully!**")
        st.balloons()

    if st.session_state.reward_history is not None:
        rh = st.session_state.reward_history
        eh = st.session_state.epsilon_history
        sh = st.session_state.steps_history
        window = max(1, len(rh) // 50)
        rolling = pd.Series(rh).rolling(window, min_periods=1).mean()

        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(f"<div class='metric-card'><h3>🏆 Best Reward</h3><h2>{max(rh):.0f}</h2></div>", unsafe_allow_html=True)
        m2.markdown(f"<div class='metric-card'><h3>📈 Avg (last 100)</h3><h2>{np.mean(rh[-100:]):.1f}</h2></div>", unsafe_allow_html=True)
        m3.markdown(f"<div class='metric-card'><h3>🪜 Avg Steps (last 100)</h3><h2>{np.mean(sh[-100:]):.1f}</h2></div>", unsafe_allow_html=True)
        m4.markdown(f"<div class='metric-card'><h3>🎲 Final ε</h3><h2>{eh[-1]:.3f}</h2></div>", unsafe_allow_html=True)

        st.markdown("### 📊 Reward Curve")
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=rh, mode="lines", name="Episode Reward", line=dict(color="#374151", width=1), opacity=0.4))
        fig.add_trace(go.Scatter(y=rolling, mode="lines", name=f"Rolling Avg ({window})", line=dict(color="#22D3EE", width=3)))
        fig.update_layout(template="plotly_dark", height=420, xaxis_title="Episode", yaxis_title="Total Reward",
                           legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### 🎲 Epsilon Decay")
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(y=eh, mode="lines", line=dict(color="#F472B6", width=3)))
            fig2.update_layout(template="plotly_dark", height=320, xaxis_title="Episode", yaxis_title="Epsilon")
            st.plotly_chart(fig2, use_container_width=True)
        with c2:
            st.markdown("### 🪜 Steps per Episode")
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(y=sh, mode="lines", line=dict(color="#A78BFA", width=1.5), opacity=0.7))
            fig3.update_layout(template="plotly_dark", height=320, xaxis_title="Episode", yaxis_title="Steps")
            st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("👈 Set your hyperparameters and click **Start Training** to begin.")

# ============================================================
# Testing Phase
# ============================================================
with tab_test:
    st.subheader("Test the Trained Taxi Agent")

    if st.session_state.Q_table is None:
        st.warning("⚠️ Train the agent first in the **Training Phase** tab.")
    else:
        colA, colB = st.columns([1, 1])
        with colA:
            speed = st.slider("Animation speed (sec/step)", 0.1, 2.0, 0.6)
        with colB:
            run_test = st.button("🎬 Run Test Simulation", type="primary", use_container_width=True)

        grid_placeholder = st.empty()
        log_placeholder = st.empty()
        result_placeholder = st.empty()

        # Taxi-v3 map geometry: 4 named stops + wall layout
        LOC_NAMES = ["R", "G", "Y", "B"]
        LOC_COORDS = {0: (0, 0), 1: (0, 4), 2: (4, 0), 3: (4, 3)}
        LOC_EMOJI = {0: "🔴", 1: "🟢", 2: "🟡", 3: "🔵"}
        # True = wall immediately to the right of that column, per row
        WALLS_RIGHT = [
            [False, True, False, False],
            [False, True, False, False],
            [False, False, False, False],
            [True, False, True, False],
            [True, False, True, False],
        ]

        def render_emoji_grid(taxi_row, taxi_col, pass_idx, dest_idx):
            """Build a polished HTML emoji grid for the Taxi-v4 environment."""
            in_taxi = pass_idx == 4
            cells_html = ""
            for r in range(5):
                cells_html += "<tr>"
                for c in range(5):
                    content = ""
                    bg = "#0F172A"
                    border_extra = ""

                    if (r, c) == LOC_COORDS[dest_idx]:
                        bg = "#3B0764"
                        content = DEST

                    if not in_taxi and (r, c) == LOC_COORDS[pass_idx]:
                        bg = "#7C2D12"
                        content = PASSENGER

                    for li, coord in LOC_COORDS.items():
                        if (r, c) == coord and content == "":
                            bg = "#1E293B"
                            content = LOC_EMOJI[li]

                    if (r, c) == (taxi_row, taxi_col):
                        bg = "#FACC15"
                        content = TAXI_FULL if in_taxi else TAXI_EMPTY

                    if c < 4 and WALLS_RIGHT[r][c]:
                        border_extra = "border-right: 5px solid #F87171;"

                    cells_html += (
                        f"<td style='background:{bg};{border_extra} "
                        f"width:64px;height:64px;text-align:center;vertical-align:middle;"
                        f"font-size:30px;border-radius:6px;'>{content}</td>"
                    )
                cells_html += "</tr>"

            legend = (
                f"<div style='margin-top:10px;font-size:14px;color:#9CA3AF;'>"
                f"🔴 R &nbsp; 🟢 G &nbsp; 🟡 Y &nbsp; 🔵 B &nbsp;|&nbsp; "
                f"{PASSENGER} Passenger waiting &nbsp;|&nbsp; {DEST} Destination &nbsp;|&nbsp; "
                f"{TAXI_EMPTY} Empty Taxi &nbsp;|&nbsp; {TAXI_FULL} Taxi + Passenger &nbsp;|&nbsp; "
                f"<span style='color:#F87171;'>━</span> Wall</div>"
            )
            return "<table style='border-collapse:separate;border-spacing:4px;margin:auto;'>" + cells_html + "</table>" + legend

        if run_test:
            env = gym.make("Taxi-v4")
            Q_table = st.session_state.Q_table
            state, _ = env.reset()
            done = False
            total_reward = 0
            step_count = 0
            log_lines = []

            taxi_row, taxi_col, pass_idx, dest_idx = env.unwrapped.decode(state)
            grid_placeholder.markdown(render_emoji_grid(taxi_row, taxi_col, pass_idx, dest_idx), unsafe_allow_html=True)
            log_placeholder.markdown(f"### 🚦 Starting Simulation\nPassenger at **{LOC_NAMES[pass_idx]}**, heading to **{LOC_NAMES[dest_idx]}**")
            time.sleep(speed)

            while not done and step_count < max_steps:
                action = int(np.argmax(Q_table[state]))
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                taxi_row, taxi_col, pass_idx, dest_idx = env.unwrapped.decode(next_state)
                step_count += 1
                total_reward += reward
                log_lines.append(f"**Step {step_count}** → Action: {ACTIONS[action]} | Reward: `{reward}`")

                grid_placeholder.markdown(render_emoji_grid(taxi_row, taxi_col, pass_idx, dest_idx), unsafe_allow_html=True)
                emoji_now = TAXI_FULL if pass_idx == 4 else TAXI_EMPTY
                log_placeholder.markdown(
                    f"### {emoji_now} Step {step_count}\n"
                    f"**Action:** {ACTIONS[action]}  \n"
                    f"**Reward:** `{reward}`  \n"
                    f"**Cumulative Reward:** `{total_reward}`"
                )

                state = next_state
                time.sleep(speed)

            env.close()
            if total_reward > 0:
                result_placeholder.success(f"🎉 **Task Completed Successfully!** Final Reward: `{total_reward}` in `{step_count}` steps {TAXI_FULL}➡️{DEST}")
                st.balloons()
            else:
                result_placeholder.info(f"🏁 Episode ended. Final Reward: `{total_reward}` in `{step_count}` steps.")

            with st.expander("📜 Full Action Log"):
                st.markdown("\n\n".join(log_lines))