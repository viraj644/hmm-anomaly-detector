import logging
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
from hmmlearn.hmm import GaussianHMM

logging.getLogger("hmmlearn").setLevel(logging.ERROR)

SEED = 42
TRAIN_LENGTH = 5000
TEST_LENGTH = 3000
WINDOW = 30
THRESHOLD_PERCENTILE = 0.1
STATE_RANGE = range(2, 7)
RESTARTS = 5
ANOMALIES = [(600, 640), (1500, 1600), (2300, 2380)]


def simulate_normal(length, rng):
    means = np.array([20.0, 50.0, 75.0])
    stds = np.array([1.5, 2.5, 3.0])
    transitions = np.array([
        [0.97, 0.03, 0.00],
        [0.02, 0.96, 0.02],
        [0.00, 0.04, 0.96],
    ])
    states = np.empty(length, dtype=int)
    states[0] = 1
    for t in range(1, length):
        states[t] = rng.choice(3, p=transitions[states[t - 1]])
    return rng.normal(means[states], stds[states])


def build_test_stream(length, rng):
    stream = simulate_normal(length, rng)
    labels = np.zeros(length, dtype=bool)
    start, end = ANOMALIES[0]
    stream[start:end] += rng.normal(25, 8, end - start)
    start, end = ANOMALIES[1]
    stream[start:end] += np.linspace(0, 30, end - start)
    start, end = ANOMALIES[2]
    stream[start:end] += rng.normal(0, 12, end - start)
    for start, end in ANOMALIES:
        labels[start:end] = True
    return stream, labels


def fit_hmm(series, n_states):
    best_model, best_score = None, -np.inf
    for seed in range(RESTARTS):
        model = GaussianHMM(
            n_components=n_states,
            covariance_type="diag",
            n_iter=200,
            tol=1e-4,
            random_state=seed,
        )
        model.fit(series[:, None])
        score = model.score(series[:, None])
        if score > best_score:
            best_model, best_score = model, score
    return best_model


def bic(model, series):
    k = model.n_components
    n_params = k * k + 2 * k - 1
    return -2 * model.score(series[:, None]) + n_params * np.log(len(series))


def select_states(series):
    split = int(len(series) * 0.8)
    fit_part, val_part = series[:split], series[split:]
    rows = []
    for k in STATE_RANGE:
        model = fit_hmm(fit_part, k)
        rows.append({
            "states": k,
            "loglik": model.score(fit_part[:, None]),
            "bic": bic(model, fit_part),
            "val": model.score(val_part[:, None]) / len(val_part),
        })
    best = min(rows, key=lambda r: r["bic"])["states"]
    return best, rows


def save_selection_report(rows, best, path="model_selection.txt"):
    lines = [
        "states  train_loglik        BIC   val_loglik_per_sample",
        *[f"{r['states']:>6}  {r['loglik']:>12.1f}  {r['bic']:>9.1f}  {r['val']:>10.4f}" for r in rows],
        "",
        f"selected hidden states: {best}",
        "criterion: lowest BIC on the first 80% of the normal data, "
        "cross-checked with log-likelihood per sample on the held-out 20%.",
        f"each candidate was fitted with {RESTARTS} random restarts and the best log-likelihood was kept.",
        "the selected model was then refitted on the full normal data.",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return "\n".join(lines)


def plot_selection(rows, best, path="model_selection.png"):
    states = [r["states"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(states, [r["bic"] for r in rows], marker="o", color="steelblue")
    ax.axvline(best, color="red", linestyle="--", label=f"selected: {best} states")
    ax.set_xlabel("number of hidden states")
    ax.set_ylabel("BIC (lower is better)")
    ax.set_title("Model selection")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def window_scores(model, series, window):
    return np.array([
        model.score(series[i:i + window, None]) / window
        for i in range(len(series) - window + 1)
    ])


class StreamDetector:
    def __init__(self, model, window, threshold):
        self.model = model
        self.threshold = threshold
        self.buffer = deque(maxlen=window)

    def update(self, value):
        self.buffer.append(value)
        if len(self.buffer) < self.buffer.maxlen:
            return None
        window = np.array(self.buffer)[:, None]
        score = self.model.score(window) / len(window)
        return score, score < self.threshold


def run_stream(model, stream, window, threshold):
    detector = StreamDetector(model, window, threshold)
    scores = np.full(len(stream), np.nan)
    alarms = np.zeros(len(stream), dtype=bool)
    for t, value in enumerate(stream):
        result = detector.update(value)
        if result is not None:
            scores[t], alarms[t] = result
    return scores, alarms


def to_regions(mask):
    edges = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def evaluate(alarms, labels, window):
    ends = range(window - 1, len(labels))
    truth = np.array([labels[t - window + 1:t + 1].any() for t in ends])
    pred = alarms[window - 1:]
    tp = int((truth & pred).sum())
    fp = int((~truth & pred).sum())
    fn = int((truth & ~pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    caught = sum(alarms[a:b + window - 1].any() for a, b in ANOMALIES)
    return {
        "windows": len(truth),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "events_caught": f"{caught}/{len(ANOMALIES)}",
    }


def plot_results(stream, scores, alarms, threshold, window, path="anomaly_detection.png"):
    t = np.arange(len(stream))
    flagged = np.zeros(len(stream), dtype=bool)
    for i in np.where(alarms)[0]:
        flagged[i - window + 1:i + 1] = True

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(14, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.6]}
    )
    top.plot(t, stream, color="steelblue", linewidth=0.8, label="sensor reading")
    for k, (a, b) in enumerate(to_regions(flagged)):
        top.axvspan(a, b, color="red", alpha=0.25, label="detected anomaly" if k == 0 else None)
    floor = stream.min() - 6
    for k, (a, b) in enumerate(ANOMALIES):
        top.plot([a, b], [floor, floor], color="black", linewidth=5,
                 solid_capstyle="butt", label="injected anomaly" if k == 0 else None)
    top.set_ylabel("sensor value")
    top.set_title("Sensor stream with detected anomaly regions")
    top.legend(loc="upper right", ncol=3)

    bottom.plot(t, scores, color="darkgreen", linewidth=0.8, label="window log-likelihood")
    bottom.axhline(threshold, color="red", linestyle="--", label=f"threshold ({threshold:.2f})")
    bottom.set_xlabel("time step")
    bottom.set_ylabel("log-lik / sample")
    bottom.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.show()


def main():
    rng = np.random.default_rng(SEED)
    train = simulate_normal(TRAIN_LENGTH, rng)
    test, labels = build_test_stream(TEST_LENGTH, rng)

    best_states, rows = select_states(train)
    print(save_selection_report(rows, best_states))
    plot_selection(rows, best_states)

    model = fit_hmm(train, best_states)
    order = np.argsort(model.means_.ravel())
    print("\nlearned states (mean, std):")
    for i in order:
        print(f"  mean {model.means_[i, 0]:6.2f}   std {np.sqrt(model.covars_.reshape(-1)[i]):5.2f}")

    train_scores = window_scores(model, train, WINDOW)
    threshold = np.percentile(train_scores, THRESHOLD_PERCENTILE)
    print(f"\ntraining window log-likelihood per sample: "
          f"mean {train_scores.mean():.3f}, min {train_scores.min():.3f}")
    print(f"threshold (percentile {THRESHOLD_PERCENTILE}): {threshold:.3f}")

    scores, alarms = run_stream(model, test, WINDOW, threshold)
    print("\ndetection results:")
    for name, value in evaluate(alarms, labels, WINDOW).items():
        shown = f"{value:.3f}" if isinstance(value, float) else value
        print(f"  {name:<16}{shown}")

    plot_results(test, scores, alarms, threshold, WINDOW)


if __name__ == "__main__":
    main()
