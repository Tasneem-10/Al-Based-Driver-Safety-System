"""Training and evaluation. Only EAR is a model input."""
import csv
from collections import Counter
from pathlib import Path
from uuid import uuid4

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "team_data"
NEW = ROOT / "new_data"
RESULTS = ROOT / "results"
ORIGINAL.mkdir(exist_ok=True)
NEW.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
N = 12
FIELDS = ["Member", "Round", "EAR", "Closed"]


def save_session(member, rows):
    """A separate file per completed session. Never overwrite old readings."""
    path = NEW / f"{member}_{uuid4().hex[:12]}.csv"
    with path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        writer.writerows((member, *row) for row in rows)
    return path


def load_sessions(folder):
    rows = []
    seen = set()
    expected = Counter({(i, label): N for i in range(1, 6) for label in (0, 1)})
    for path in sorted(folder.glob("*.csv")):
        try:
            with path.open(encoding="utf-8-sig", newline="") as file:
                batch = [(r["Member"], int(r["Round"]), float(r["EAR"]), int(r["Closed"]))
                         for r in csv.DictReader(file)]
            member = batch[0][0]
            if member not in ("P01", "P02") or any(
                    p != member or not 0 <= v <= 2 for p, i, v, y in batch):
                raise ValueError
            if Counter((i, y) for p, i, v, y in batch) != expected:
                raise ValueError
        except (KeyError, IndexError, ValueError, TypeError, csv.Error) as error:
            raise ValueError(f"Check session file {path.name}") from error
        signature = tuple(sorted((i, y, v) for p, i, v, y in batch))
        if signature not in seen:
            rows.extend(batch)
            seen.add(signature)
    if not rows:
        raise ValueError(f"No sessions in {folder.name}. Choose Original or collect data.")
    return rows


def measure(model, x, y):
    """Closed = positive. Matrix rows are true labels, columns are predictions."""
    pred = model.predict(x)
    counts = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(Accuracy=accuracy_score(y, pred),
                Precision=precision_score(y, pred, zero_division=0),
                Recall=recall_score(y, pred, zero_division=0),
                F1=f1_score(y, pred, zero_division=0),
                **dict(zip(["TN", "FP", "FN", "TP"], counts)))


def train(folder):
    # 1. Keep adjacent frames from a round together.
    rows = load_sessions(folder)
    x = np.array([[row[2]] for row in rows])
    y = np.array([row[3] for row in rows])
    rounds = np.array([row[1] for row in rows])
    fit, valid, test = rounds <= 3, rounds == 4, rounds == 5

    # 2. Each model sees the same training subset. Scaling is learned on it too.
    models = {
        "Tree": DecisionTreeClassifier(criterion="entropy", max_depth=1, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression())
    }
    scores = {}
    for name, model in models.items():
        model.fit(x[fit], y[fit])
        scores[name] = measure(model, x[valid], y[valid])

    # 3. Resolve ties by recall and then model order. Test only the winner.
    winner = max(scores, key=lambda name: (scores[name]["F1"], scores[name]["Recall"]))
    final = measure(models[winner], x[test], y[test])
    records = [("Validation", name, score) for name, score in scores.items()]
    records.append(("Test", winner, final))

    # 4. Separate exports keep the supplied baseline files untouched.
    label = "Original" if folder == ORIGINAL else "New"
    prefix = label.lower()
    with (RESULTS / f"{prefix}_combined.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS + ["Split"])
        for i, row in enumerate(rows):
            split = "Train" if fit[i] else "Validation" if valid[i] else "Test"
            writer.writerow([*row, split])
    with (RESULTS / f"{prefix}_metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Split", "Model", *final.keys()])
        for split, name, score in records:
            writer.writerow([split, name, *score.values()])

    members = sorted({row[0] for row in rows})
    lines = [f"{label} | {', '.join(members)} | {len(rows)} samples",
             f"Train {fit.sum()} | Validation {valid.sum()} | Test {test.sum()}"]
    for split, name, score in records:
        lines.append(f"{split} | {name}   " + "   ".join(
            f"{key} {score[key]:.1%}" for key in ["Accuracy", "Precision", "Recall", "F1"]))
    lines.append("Test counts   " + "   ".join(f"{k} {final[k]}" for k in ["TN","FP","FN","TP"]))
    lines.append(f"Selected by validation F1, then recall: {winner}")
    return models[winner], winner, "\n".join(lines)


if __name__ == "__main__":
    folders = [f for f in (ORIGINAL, NEW) if any(f.glob("*.csv"))]
    if not folders:
        print("Collect a session in the app first.")
    for folder in folders:
        print(train(folder)[2])
