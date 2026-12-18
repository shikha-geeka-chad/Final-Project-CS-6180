"""Evaluate four encoder group probabilities on development spectra and molecules."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from data import Corpus
from group_labels import GROUPS
from train import make_model

HERE = Path(__file__).resolve().parent
THRESHOLD = 0.5
BATCH_SIZE = 128


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metrics(frame, unit):
    per_group = {}
    for group in GROUPS:
        truth = frame[f"truth_{group}"].to_numpy(dtype=int)
        score = frame[f"prob_{group}"].to_numpy(dtype=float)
        assert set(np.unique(truth)) <= {0, 1} and truth.min() == 0 and truth.max() == 1
        chosen = score >= THRESHOLD
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, chosen, average="binary", zero_division=0)
        per_group[group] = {"n": len(truth), "positives": int(truth.sum()),
                            "prevalence": float(truth.mean()),
                            "average_precision": float(average_precision_score(truth, score)),
                            "auroc": float(roc_auc_score(truth, score)),
                            "accuracy_at_0_5": float((chosen == truth).mean()),
                            "precision_at_0_5": float(precision),
                            "recall_at_0_5": float(recall),
                            "f1_at_0_5": float(f1)}
    return {"unit": unit, "decision_threshold": THRESHOLD,
            "group_metrics": per_group,
            "macro_average_precision": float(np.mean([x["average_precision"] for x in per_group.values()])),
            "macro_auroc": float(np.mean([x["auroc"] for x in per_group.values()])),
            "macro_f1_at_0_5": float(np.mean([x["f1_at_0_5"] for x in per_group.values()]))}


def main():
    out = HERE / "development"
    assert (out / "query_spectra.parquet").exists()
    assert not (out / "group_metrics.json").exists()
    freeze = json.loads((HERE / "development_freeze.json").read_text())
    assert sha(HERE / "group_predict.py") == freeze["v3_group_evaluation_code_sha256"]
    assert sha(HERE / "best.pt") == freeze["v3_checkpoint_sha256"]
    label_manifest = json.loads((HERE / "group_label_manifest.json").read_text())
    assert label_manifest["keys_with_conflicting_labels_across_source_smiles"].get("development", 0) == 0
    torch.set_num_threads(8)
    corpus = Corpus()
    rows = np.asarray(corpus.development_indices)
    settings = json.loads((HERE / "dataset_settings.json").read_text())
    vocabulary = json.loads((HERE / "vocab.json").read_text())
    model = make_model(settings, vocabulary).cuda().eval()
    checkpoint = torch.load(HERE / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(rows), BATCH_SIZE):
            part = rows[start:start+BATCH_SIZE]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model.predict_group_logits(*corpus.inputs(part))
            probabilities.append(logits.float().sigmoid().cpu().numpy())
    scores = np.concatenate(probabilities)
    labels = np.asarray(corpus.group_labels[rows], dtype=np.uint8)
    query = pd.read_parquet(out / "query_spectra.parquet",
                            columns=["sample_id", "train_row_index"])
    assert np.array_equal(query.train_row_index.to_numpy(), rows)
    spectrum = query.copy()
    for column, group in enumerate(GROUPS):
        spectrum[f"truth_{group}"] = labels[:, column]
        spectrum[f"prob_{group}"] = scores[:, column]
    spectrum.to_parquet(out / "group_predictions_per_spectrum.parquet", index=False)
    molecule_rows = []
    for sample_id, group in spectrum.groupby("sample_id", sort=True):
        record = {"sample_id": int(sample_id), "spectra": len(group)}
        for name in GROUPS:
            assert group[f"truth_{name}"].nunique() == 1
            record[f"truth_{name}"] = int(group[f"truth_{name}"].iloc[0])
            record[f"prob_{name}"] = float(group[f"prob_{name}"].mean())
        molecule_rows.append(record)
    molecule = pd.DataFrame(molecule_rows)
    assert len(molecule) == 300
    molecule.to_csv(out / "group_predictions_per_molecule.csv", index=False)
    result = {"checkpoint_selected_epoch": checkpoint["selected_epoch"],
              "spectrum": metrics(spectrum, "spectrum"),
              "molecule": metrics(molecule, "molecule; average probabilities across all spectra"),
              "labels_from": "RDKit group definitions on development normalized_smiles, evaluation only",
              "model_inputs": "spectrum peaks, precursor/adduct and query-visible metadata only",
              "molecule_label_conflicts": 0,
              "group_head_used_for_generation_ranking": False,
              "final_holdout_evaluated": False}
    (out / "group_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
