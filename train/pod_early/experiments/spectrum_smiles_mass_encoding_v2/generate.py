"""Generate beam candidates independently from every query spectrum."""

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
from rdkit import Chem, RDLogger

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fixed_split_keys import canonicalize, init_worker  # noqa: E402
from data import Corpus  # noqa: E402
from train import make_model  # noqa: E402

BEAM_WIDTH = 32
MAX_DECODE_TOKENS = 512
SPECTRA_PER_GPU_BATCH = 8


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.no_grad()
def decode_beams(model, corpus, indices):
    outputs = []
    for start in range(0, len(indices), SPECTRA_PER_GPU_BATCH):
        part = indices[start:start+SPECTRA_PER_GPU_BATCH]
        inputs = corpus.inputs(part)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            memory, src_pad = model.encode(*inputs)
            memory = memory.repeat_interleave(BEAM_WIDTH, dim=0)
            src_pad = src_pad.repeat_interleave(BEAM_WIDTH, dim=0)
            beams = torch.ones((len(part), BEAM_WIDTH, 1), device="cuda", dtype=torch.long)
            scores = torch.full((len(part), BEAM_WIDTH), float("-inf"), device="cuda")
            scores[:, 0] = 0
            finished = torch.zeros((len(part), BEAM_WIDTH), device="cuda", dtype=torch.bool)
            for _ in range(MAX_DECODE_TOKENS-1):
                logits = model.decode(beams.reshape(len(part)*BEAM_WIDTH, -1), memory, src_pad)[:, -1]
                next_logp = F.log_softmax(logits.float(), dim=-1).reshape(len(part), BEAM_WIDTH, -1)
                next_logp[:, :, [0, 1, 3]] = float("-inf")  # PAD/BOS/UNK are not printable outputs.
                next_logp = next_logp.masked_fill(finished[:, :, None], float("-inf"))
                next_logp[:, :, 2] = torch.where(finished, torch.zeros_like(scores), next_logp[:, :, 2])
                combined = scores[:, :, None]+next_logp
                new_scores, flat = combined.reshape(len(part), -1).topk(BEAM_WIDTH, dim=1)
                prev = flat // next_logp.shape[-1]
                nxt = flat % next_logp.shape[-1]
                beams = torch.cat((beams.gather(1, prev[:, :, None].expand(-1, -1, beams.shape[-1])),
                                   nxt[:, :, None]), dim=-1)
                finished = finished.gather(1, prev) | nxt.eq(2)
                scores = new_scores
                if finished.all():
                    break
        outputs.extend([(b.cpu().tolist(), s.cpu().tolist()) for b, s in zip(beams, scores)])
        if (start//SPECTRA_PER_GPU_BATCH+1) % 10 == 0:
            print(f"Decoded {min(start+SPECTRA_PER_GPU_BATCH,len(indices)):,}/{len(indices):,} spectra", flush=True)
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partition", choices=("development",), required=True)
    args = parser.parse_args()
    phase = args.partition
    out_dir = HERE / phase
    out_dir.mkdir(exist_ok=True)
    assert not (out_dir / "generated_per_spectrum.parquet").exists(), f"{phase} already generated"
    development_freeze = json.loads((HERE / "development_freeze.json").read_text())
    assert sha256(HERE / "generate.py") == development_freeze["v2_generation_code_sha256"]
    assert sha256(HERE / "best.pt") == development_freeze["v2_checkpoint_sha256"]
    assert BEAM_WIDTH == development_freeze["beam_width"] and MAX_DECODE_TOKENS == development_freeze["max_decode_tokens"]
    if phase == "final_holdout":
        frozen = json.loads((HERE / "generation_freeze.json").read_text())
        assert sha256(HERE / "generate.py") == frozen["generate_sha256"]
        assert sha256(HERE / "best.pt") == frozen["checkpoint_sha256"]
        assert sha256(HERE / "rank_generated.py") == frozen["ranking_code_sha256"]
        assert BEAM_WIDTH == frozen["beam_width"] and MAX_DECODE_TOKENS == frozen["max_decode_tokens"]
    RDLogger.DisableLog("rdApp.*")
    init_worker()
    torch.set_num_threads(8)
    corpus = Corpus()
    indices = np.asarray(corpus.development_indices if phase == "development" else corpus.final_indices)
    assign = pd.read_parquet(HERE / "row_assignments.parquet",
                             columns=["train_row_index", "metric_key", "partition", "neutral_mass_da", "precursor_mz", "adduct"])
    queries = assign[assign.partition.eq(phase)].copy()
    assert np.array_equal(queries.train_row_index.to_numpy(), indices)
    keys = sorted(queries.metric_key.unique())
    id_for_key = {key: i for i, key in enumerate(keys)}
    queries["sample_id"] = queries.metric_key.map(id_for_key)
    queries.drop(columns=["metric_key", "partition"]).to_parquet(out_dir / "query_spectra.parquet", index=False)
    pd.DataFrame({"sample_id": range(len(keys)), "metric_key": keys}).to_csv(out_dir / "truth_mapping.csv", index=False)
    settings = json.loads((HERE / "dataset_settings.json").read_text())
    vocabulary = json.loads((HERE / "vocab.json").read_text())["tokens"]
    checkpoint = torch.load(HERE / "best.pt", map_location="cpu", weights_only=False)
    model = make_model(settings, {"tokens": vocabulary}).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    started = time.monotonic()
    decoded = decode_beams(model, corpus, indices)
    rows = []
    for query, (sequences, scores) in zip(queries.itertuples(index=False), decoded):
        for beam_rank, (tokens, score) in enumerate(zip(sequences, scores), 1):
            eos = 2 in tokens
            end = tokens.index(2) if eos else len(tokens)
            raw = "".join(vocabulary[t] for t in tokens[1:end] if t >= 4)
            mol = Chem.MolFromSmiles(raw)
            parseable = mol is not None
            key = mass = canonical = None
            if eos and parseable:
                _, key, mass = canonicalize(raw)
                if key is not None:
                    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
            rows.append({"sample_id": int(query.sample_id), "train_row_index": int(query.train_row_index),
                         "beam_rank": beam_rank, "beam_log_probability": float(score),
                         "ended_with_eos": eos, "generated_smiles": raw,
                         "rdkit_parseable": parseable, "complete_valid_candidate": key is not None,
                         "candidate_key": key,
                         "candidate_mass_da": mass, "canonical_smiles": canonical})
    result = pd.DataFrame(rows)
    result.to_parquet(out_dir / "generated_per_spectrum.parquet", index=False)
    summary = {"partition": phase, "structures": len(keys), "spectra": len(indices),
               "raw_beam_strings": len(result), "ended_with_eos": int(result.ended_with_eos.sum()),
               "rdkit_parseable_strings": int(result.rdkit_parseable.sum()),
               "complete_valid_candidates": int(result.complete_valid_candidate.sum()),
               "beam_width": BEAM_WIDTH, "max_decode_tokens": MAX_DECODE_TOKENS,
               "checkpoint_selected_epoch": checkpoint["selected_epoch"],
               "seconds": time.monotonic()-started}
    (out_dir / "generation_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
