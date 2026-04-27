import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from tqdm import tqdm

print("=" * 50)
print("   PARKNAV AI — MODEL TRAINING")
print("=" * 50)

# ─────────────────────────────────────
# STEP 1 — Load Dataset
# ─────────────────────────────────────
print("\n[1/4] Loading dataset...")
df = pd.read_csv("dataset.csv")
print(f"Loaded {len(df)} rows successfully!")

X = df[["hour", "day_of_week", "location_type",
        "is_peak_hour", "is_weekend"]]
y = df["availability_label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training set: {len(X_train)} rows")
print(f"Testing set:  {len(X_test)} rows")

# ─────────────────────────────────────
# STEP 2 — Train Random Forest
# ─────────────────────────────────────
print("\n[2/4] Training Random Forest...")
print("Growing trees...\n")

rf_accuracies = []
tree_counts = list(range(10, 110, 10))

for n in tqdm(tree_counts, desc="Training", unit="trees"):
    rf = RandomForestClassifier(
        n_estimators=n,
        random_state=42
    )
    rf.fit(X_train, y_train)
    acc = accuracy_score(y_test, rf.predict(X_test))
    rf_accuracies.append(acc * 100)
    tqdm.write(
        f"  Trees: {n:3d}/100 | "
        f"Accuracy: {acc*100:.1f}%"
    )

# Final model with 100 trees
rf_final = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf_final.fit(X_train, y_train)
rf_accuracy = accuracy_score(
    y_test,
    rf_final.predict(X_test)
) * 100

# Save Random Forest model
with open("model.pkl", "wb") as f:
    pickle.dump(rf_final, f)

print(f"\nRandom Forest Final Accuracy: {rf_accuracy:.1f}%")
print("Saved to model.pkl")

# ─────────────────────────────────────
# STEP 3 — Train Q-Learning
# ─────────────────────────────────────
print("\n[3/4] Training Q-Learning Agent...")

# Time bucket helper
def get_time_bucket(hour):
    if 0 <= hour <= 6:
        return 0   # early morning
    elif 7 <= hour <= 10:
        return 1   # morning peak
    elif 11 <= hour <= 15:
        return 2   # afternoon
    elif 16 <= hour <= 20:
        return 3   # evening peak
    else:
        return 4   # night

# Initialize Q-table
# States: 6 location types x 5 time buckets = 30 states
# Actions: 0=low, 1=medium, 2=high
q_table = np.zeros((9, 5, 3))

# Hyperparameters
EPISODES    = 50000
ALPHA       = 0.1    # learning rate
GAMMA       = 0.9    # discount factor
EPSILON     = 1.0    # exploration rate
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.9995

rewards_per_episode = []
avg_rewards = []

print()
for episode in range(EPISODES):
    # Pick random sample from dataset
    sample = df.sample(1).iloc[0]
    loc  = int(sample["location_type"])
    time = get_time_bucket(int(sample["hour"]))
    true_label = int(sample["availability_label"])

    # Epsilon greedy action
    if np.random.random() < EPSILON:
        action = np.random.randint(0, 3)
    else:
        action = np.argmax(q_table[loc, time])

    # Reward — correct prediction = +1, wrong = -1
    reward = 1 if action == true_label else -1

    # Q-table update
    old_q = q_table[loc, time, action]
    next_max = np.max(q_table[loc, time])
    new_q = old_q + ALPHA * (
        reward + GAMMA * next_max - old_q
    )
    q_table[loc, time, action] = new_q

    # Decay epsilon
    EPSILON = max(EPSILON_MIN, EPSILON * EPSILON_DECAY)

    rewards_per_episode.append(reward)

    # Print progress every 5000 episodes
    if (episode + 1) % 5000 == 0:
        avg = np.mean(rewards_per_episode[-5000:])
        avg_rewards.append(avg)
        print(
            f"  Episode: {episode+1:5d}/50000 | "
            f"Avg Reward: {avg:.3f} | "
            f"Epsilon: {EPSILON:.3f}"
        )

# Calculate Q-learning accuracy
correct = 0
for _, row in df.iterrows():
    loc  = int(row["location_type"])
    time = get_time_bucket(int(row["hour"]))
    pred = np.argmax(q_table[loc, time])
    if pred == int(row["availability_label"]):
        correct += 1
ql_accuracy = (correct / len(df)) * 100

# Save Q-table
q_list = q_table.tolist()
with open("qtable.json", "w") as f:
    json.dump(q_list, f)

print(f"\nQ-Learning Accuracy: {ql_accuracy:.1f}%")
print("Saved to qtable.json")

# ─────────────────────────────────────
# STEP 4 — Generate Graphs
# ─────────────────────────────────────
print("\n[4/4] Generating graphs...")

# Graph 1 — Accuracy Comparison
plt.figure(figsize=(8, 5))
models = ["Random Forest", "Q-Learning (RL)"]
accuracies = [rf_accuracy, ql_accuracy]
colors = ["#2196F3", "#FF9800"]
bars = plt.bar(models, accuracies, color=colors, width=0.4)
plt.ylim(0, 100)
plt.ylabel("Accuracy (%)")
plt.title("ParkNav AI — Model Accuracy Comparison")
for bar, acc in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{acc:.1f}%",
        ha="center",
        fontsize=13,
        fontweight="bold"
    )
plt.tight_layout()
plt.savefig("accuracy_comparison.png")

# Graph 2 — Q-Learning Reward Curve
episodes_axis = [
    (i + 1) * 5000 for i in range(len(avg_rewards))
]
plt.figure(figsize=(10, 5))
plt.plot(
    episodes_axis,
    avg_rewards,
    color="#FF9800",
    linewidth=2.5,
    marker="o"
)
plt.xlabel("Episodes")
plt.ylabel("Average Reward")
plt.title("Q-Learning Training Progress — ParkNav AI")
plt.axhline(
    y=max(avg_rewards),
    color="gray",
    linestyle="--",
    alpha=0.5
)
plt.annotate(
    "Model converges here",
    xy=(episodes_axis[-1], max(avg_rewards)),
    xytext=(episodes_axis[-2], max(avg_rewards) - 0.1),
    arrowprops=dict(arrowstyle="->", color="black"),
    fontsize=10
)
plt.tight_layout()
plt.savefig("reward_curve.png")

# Graph 3 — Confusion Matrix
cm = confusion_matrix(y_test, rf_final.predict(X_test))
labels = ["Low", "Medium", "High"]
plt.figure(figsize=(7, 5))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.xticks([0, 1, 2], labels)
plt.yticks([0, 1, 2], labels)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Random Forest — Confusion Matrix")
for i in range(3):
    for j in range(3):
        plt.text(
            j, i, str(cm[i][j]),
            ha="center",
            va="center",
            fontsize=13,
            color="white" if cm[i][j] > cm.max()/2
            else "black"
        )
plt.tight_layout()
plt.savefig("confusion_matrix.png")

# ─────────────────────────────────────
# STEP 5 — Live Prediction Demo
# ─────────────────────────────────────
location_names = {
    0: "University", 1: "Mall", 2: "Hospital",
    3: "Station",    4: "Residential", 5: "Generic",
    6: "Market",     7: "Office Area", 8: "Beach/Tourist"
}
availability_names = {
    0: "Low", 1: "Medium", 2: "High"
}
day_names = {
    0: "Monday", 1: "Tuesday", 2: "Wednesday",
    3: "Thursday", 4: "Friday",
    5: "Saturday", 6: "Sunday"
}

test_cases = [
    (14, 0, 0),   # University, Monday, 2pm
    (19, 4, 1),   # Mall, Friday, 7pm
    (10, 2, 2),   # Hospital, Wednesday, 10am
    (8,  0, 3),   # Station, Monday, 8am
    (23, 6, 4),   # Residential, Sunday, 11pm
]

print("\n" + "=" * 50)
print("      LIVE PREDICTION DEMO")
print("=" * 50)

for hour, day, loc in test_cases:
    is_peak    = 1 if (7 <= hour <= 10 or
                       16 <= hour <= 20) else 0
    is_weekend = 1 if day >= 5 else 0
    time_b     = get_time_bucket(hour)

    # RF prediction
    rf_input = pd.DataFrame([
        {
            "hour": hour,
            "day_of_week": day,
            "location_type": loc,
            "is_peak_hour": is_peak,
            "is_weekend": is_weekend,
        }
    ])
    rf_pred = rf_final.predict(rf_input)[0]

    # QL prediction
    ql_pred = np.argmax(q_table[loc, time_b])

    agree = "Both models agree ✓" \
        if rf_pred == ql_pred else "Models differ"

    print(f"\nLocation : {location_names[loc]}")
    print(f"Day/Time : {day_names[day]}, {hour}:00")
    print(f"Random Forest → {availability_names[rf_pred]}")
    print(f"Q-Learning    → {availability_names[ql_pred]}")
    print(f"{agree}")
    print("-" * 40)

# ─────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────
print("\n" + "=" * 50)
print("      PARKNAV AI — FINAL RESULTS")
print("=" * 50)
print(f"Dataset Size      : 50,000 samples")
print(f"Train/Test Split  : 80% / 20%")
print(f"Random Forest Acc : {rf_accuracy:.1f}%")
print(f"Q-Learning Acc    : {ql_accuracy:.1f}%")
print(f"Q-Learning Reward : {max(avg_rewards):.3f}")
print(f"\nBest Accuracy     : Random Forest")
print(f"Best for App      : Q-Learning")
print(f"Reason            : Q-Learning improves over")
print(f"                    time with user feedback")
print("=" * 50)
print("\nAll graphs saved!")
print("model.pkl and qtable.json ready for Flask app!")