import numpy as np

from recicla.site import CLASS_IDS


def choose_threshold(
    targets: np.ndarray, probabilities: np.ndarray, min_coverage: float = .70,
) -> float:
    hits = probabilities.argmax(axis=1) == targets
    confidence = probabilities.max(axis=1)
    # Calibrar con validación y conservar la cobertura solicitada.
    candidates = []
    for threshold in np.arange(0, 1.01, .05).round(2):
        accepted = confidence >= threshold
        coverage = float(accepted.mean())
        if coverage >= min_coverage and accepted.any():
            candidates.append((float(hits[accepted].mean()), coverage, float(threshold)))
    best = max(candidates, key=lambda candidate: candidate[:2], default=(0., 0., 0.))
    return best[2]


def evaluate(targets: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    predicted = probabilities.argmax(axis=1)
    hits = predicted == targets
    accepted = probabilities.max(axis=1) >= threshold
    matrix = np.zeros((len(CLASS_IDS), len(CLASS_IDS)), dtype=int)
    np.add.at(matrix, (targets, predicted), 1)
    with_rejection = np.zeros((len(CLASS_IDS), len(CLASS_IDS) + 1), dtype=int)
    decisions = np.where(accepted, predicted, len(CLASS_IDS))
    np.add.at(with_rejection, (targets, decisions), 1)
    support = matrix.sum(axis=1)
    f1_denominator = support + matrix.sum(axis=0)
    f1_per_class = np.divide(
        2 * np.diag(matrix), f1_denominator,
        out=np.zeros(len(CLASS_IDS), dtype=float), where=f1_denominator != 0,
    )
    return {
        "count": int(len(targets)),
        "accuracy": float(hits.mean()),
        "macro_f1": float(f1_per_class.mean()),
        "coverage": float(accepted.mean()),
        "accepted_count": int(accepted.sum()),
        "rejected_count": int((~accepted).sum()),
        "accepted_accuracy": float(hits[accepted].mean()) if accepted.any() else None,
        "correct_and_accepted_rate": float((hits & accepted).mean()),
        "support": dict(zip(CLASS_IDS, support.tolist())),
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_with_rejection": with_rejection.tolist(),
    }
