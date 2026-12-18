"""Pool generated structures and rank by fixed multi-spectrum SMILES likelihood."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
from data import Corpus  # noqa: E402
from train import make_model  # noqa: E402

MASS_PPM = 10.0
LIKELIHOOD_BATCH = 64
OUTPUT_LIMIT = 25


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def candidate_tokens(smiles, max_tokens):
    texts = list(smiles)
    lengths = [len(s)+2 for s in texts]
    if any(length > max_tokens for length in lengths):
        raise ValueError("Generated candidate exceeds target positional capacity; do not truncate")
    padded = ((max(lengths)+7)//8)*8
    target = np.zeros((len(texts), padded), dtype=np.int64)
    for j, smi in enumerate(texts):
        encoded = smi.encode("ascii")
        if any(c < 32 or c > 126 for c in encoded):
            raise ValueError("Generated canonical SMILES has unknown character")
        target[j, 0] = 1
        target[j, 1:1+len(encoded)] = np.frombuffer(encoded, dtype=np.uint8).astype(np.int64)-28
        target[j, 1+len(encoded)] = 2
    return target


@torch.no_grad()
def score_one_spectrum(model, inputs, target):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        memory, src_pad = model.encode(*inputs)
    scores = []
    for start in range(0, len(target), LIKELIHOOD_BATCH):
        part = torch.from_numpy(target[start:start+LIKELIHOOD_BATCH].copy()).cuda()
        count = len(part)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.decode(part[:, :-1], memory.expand(count, -1, -1), src_pad.expand(count, -1))
            logp = F.log_softmax(logits.float(), dim=-1)
            answer = part[:, 1:]
            selected = logp.gather(-1, answer[:, :, None]).squeeze(-1)
            valid = answer.ne(0)
            per_token_mean = (selected*valid).sum(dim=1)/valid.sum(dim=1)
        scores.extend(per_token_mean.cpu().tolist())
    return np.asarray(scores, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partition", choices=("development",), required=True)
    args = parser.parse_args()
    phase = args.partition
    out_dir = HERE / phase
    assert (out_dir / "generated_per_spectrum.parquet").exists()
    assert not (out_dir / "ranked_top25.csv").exists(), f"{phase} already ranked"
    development_freeze = json.loads((HERE / "development_freeze.json").read_text())
    assert sha256(HERE / "rank_generated.py") == development_freeze["v2_ranking_code_sha256"]
    assert sha256(HERE / "best.pt") == development_freeze["v2_checkpoint_sha256"]
    assert MASS_PPM == development_freeze["mass_ppm"] and OUTPUT_LIMIT == development_freeze["output_limit"]
    if phase == "final_holdout":
        frozen = json.loads((HERE / "generation_freeze.json").read_text())
        assert sha256(HERE / "rank_generated.py") == frozen["ranking_code_sha256"]
        assert sha256(HERE / "best.pt") == frozen["checkpoint_sha256"]
        assert MASS_PPM == frozen["mass_ppm"] and OUTPUT_LIMIT == frozen["output_limit"]
    torch.set_num_threads(8)
    corpus = Corpus()
    settings = json.loads((HERE / "dataset_settings.json").read_text())
    vocabulary = json.loads((HERE / "vocab.json").read_text())
    checkpoint = torch.load(HERE / "best.pt", map_location="cpu", weights_only=False)
    model = make_model(settings, vocabulary).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    raw = pd.read_parquet(out_dir / "generated_per_spectrum.parquet")
    query = pd.read_parquet(out_dir / "query_spectra.parquet")
    assert query.sample_id.nunique() == 300
    started = time.monotonic()
    all_candidates = []
    structure_rows = []
    ranked_rows = []
    for number, (sample_id, q) in enumerate(query.groupby("sample_id", sort=True), 1):
        generated = raw[raw.sample_id.eq(sample_id)].sort_values(["train_row_index", "beam_rank"])
        valid = generated[generated.complete_valid_candidate].copy()
        pooled = valid.drop_duplicates("candidate_key", keep="first").copy()
        target_mass = float(q.neutral_mass_da.median())
        assert np.isfinite(target_mass) and target_mass > 0
        pooled["mass_error_ppm"] = abs(pooled.candidate_mass_da-target_mass)/target_mass*1e6
        pooled["mass_compatible"] = pooled.mass_error_ppm.le(MASS_PPM)
        if len(pooled):
            tokens = candidate_tokens(pooled.canonical_smiles, settings["max_tokens"])
            scores = np.mean([score_one_spectrum(model, corpus.inputs([int(row)]), tokens)
                              for row in q.train_row_index], axis=0)
            pooled["mean_length_normalized_log_likelihood"] = scores
        else:
            pooled["mean_length_normalized_log_likelihood"] = pd.Series(dtype=float)
        pooled["sample_id"] = sample_id
        pooled["raw_occurrences"] = pooled.candidate_key.map(valid.candidate_key.value_counts())
        all_candidates.append(pooled[["sample_id", "candidate_key", "canonical_smiles", "candidate_mass_da",
                                      "mass_error_ppm", "mass_compatible", "raw_occurrences",
                                      "mean_length_normalized_log_likelihood"]])
        selected = pooled[pooled.mass_compatible].sort_values(
            ["mean_length_normalized_log_likelihood", "candidate_key"], ascending=[False, True]).head(OUTPUT_LIMIT)
        for rank, rec in enumerate(selected.itertuples(index=False), 1):
            ranked_rows.append({"sample_id": sample_id, "rank": rank, "candidate_key": rec.candidate_key,
                                "smiles": rec.canonical_smiles, "score": rec.mean_length_normalized_log_likelihood,
                                "mass_error_ppm": rec.mass_error_ppm})
        structure_rows.append({"sample_id": sample_id, "query_spectra": len(q),
                               "raw_generated_strings": len(generated),
                               "complete_valid_strings_before_dedup": len(valid),
                               "distinct_official_keys_after_dedup": len(pooled),
                               "mass_compatible_distinct_keys": int(pooled.mass_compatible.sum()),
                               "returned_candidates": len(selected), "query_neutral_mass_da": target_mass})
        if number % 25 == 0:
            print(f"Pooled/ranked {number}/300 structures; elapsed {(time.monotonic()-started)/60:.1f} min", flush=True)
    candidate_frame = pd.concat(all_candidates, ignore_index=True)
    candidate_frame.to_parquet(out_dir / "pooled_candidates.parquet", index=False)
    pd.DataFrame(structure_rows).to_csv(out_dir / "candidate_counts.csv", index=False)
    pd.DataFrame(ranked_rows, columns=["sample_id", "rank", "candidate_key", "smiles", "score", "mass_error_ppm"]).to_csv(
        out_dir / "ranked_top25.csv", index=False)
    summary = {"partition": phase, "structures": 300, "spectra": len(query),
               "raw_generated_strings": len(raw), "rdkit_parseable_strings": int(raw.rdkit_parseable.sum()),
               "complete_valid_candidates": int(raw.complete_valid_candidate.sum()),
               "pooled_distinct_structure_candidates": len(candidate_frame),
               "mass_compatible_distinct_candidates": int(candidate_frame.mass_compatible.sum()),
               "returned_ranked_candidates": len(ranked_rows),
               "likelihood": "mean log probability per non-padding character/EOS token, then arithmetic mean over all query spectra",
               "mass": "median neutral mass estimated from precursor m/z and adduct across query spectra, ±10 ppm; no true formula",
               "deduplication": "RDKit 2026.03.3 stereo-free canonical tautomer InChIKey prefix, first occurrence by query row and beam rank",
               "seconds": time.monotonic()-started}
    (out_dir / "ranking_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
