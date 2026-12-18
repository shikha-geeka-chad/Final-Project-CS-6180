# Training code

Two trees. `ace_kit/` is the training code from the Hugging Face model repo `knis27/enveda-casmi26-ace-kit`. `pod_early/` is the earlier spectrum-to-SMILES and dual-encoder code from this machine. `pod_frigid/` is the FRIGID insertion used in the submissions. Weights are not in this repo. Spectra come from the Kaggle competition `enveda-CASMI26-molecule-id-mass-spectra`.

A file name says what it trains. Running one of these scripts trains that model. It does not reproduce a leaderboard score by itself. The leaderboard numbers are in `analysis/leaderboard_scores.csv`.

These scripts need the contest data, RDKit 2026.03.3, and PyTorch. Several also need a public checkpoint named in the script (DreaMS `ssl_model.ckpt`, a base GLACIER or ICEBERG checkpoint). They were written for an 8-GPU machine. A laptop can read them. It cannot finish a 5-fold run.

## What is not here, because the trainer is not on disk

These runs are described in `docs/trained_models.md`. The script that produced the checkpoint was not in the workspace when this repo was assembled, so it was not rewritten from memory.

| Checkpoint | What it was | Why there is no trainer file |
|---|---|---|
| `mist_np_promoted.pt` | MIST encoder soup at step 6,000, the encoder FRIGID reads | Only the insertion cell survived. The soup-building script did not. |
| Stage-4 A and B, Stage-5 α soup | Fine-tune of v80, then a weight average with v80 | The stage trainers are not in this workspace. |
| GLACIER timsTOF intensity heads | Five folds on top of frozen base GLACIER | The fold trainer is not in this workspace. |
| R0 | Fold-clean copy of v80 | The refit script is not in this workspace. |

## Ace kit: one command trains one family

Run from `train/ace_kit`. Data preparation, in order:

```bash
python src/prepare_data.py          # canonical InChIKey-14 tables and splits
python src/pack_spectra.py          # packed spectra
python src/precompute_fp10226.py    # 10,226-bit fingerprint targets
```

Then a fold loop. Replace the script with the row you want from the table.

```bash
for f in 0 1 2 3 4; do
  python src/models/train_spec2fp_10226_v2.py --fold $f
done
```

| Script | Trains | Saved as |
|---|---|---|
| `src/models/train_fiora_posneg_v2.py` | FIORA all-polarity bond-cleavage GNN, version 2 | `models/fiora_posneg_v2/` |
| `src/models/train_fiora_posneg.py` | FIORA all-polarity, first version | earlier FIORA checkpoints |
| `research_v13/train_ace_fiora_v3_contr.py` | FIORA version 3, contrastive fine-tune | contrastive FIORA head |
| `src/models/train_glacier_posneg.py` | GLACIER all-polarity forward simulator | `models/glacier_posneg_v1_ep23_fp32/` |
| `src/models/train_glacier_posneg_v2.py` | GLACIER all-polarity, version 2 | GLACIER v2 checkpoints |
| `research_v13/train_ace_glacier_v3_contr.py` | GLACIER version 3, hard-Tanimoto contrastive | `models/glacier_posneg_v3_contr_fp16/` |
| `src/models/train_iceberg_posneg.py` | ICEBERG all-polarity intensity model | `models/iceberg_posneg/` |
| `src/models/train_spec2fp_10226_v2.py` | Spec2FP, spectrum to 10,226-bit fingerprint, version 2 | `models/spec2fp_10226_v2/` |
| `src/models/train_spec2fp_10226.py` | Spec2FP, first 10,226-bit version | earlier Spec2FP checkpoints |
| `src/models/train_spec2fp_pro.py` | Spec2FP Pro | Spec2FP Pro checkpoints |
| `src/models/train_ultrams_10226_v2.py` | UltraMS, spectrum to 10,226-bit fingerprint, version 2 | `models/ultrams_10226_v2/` |
| `src/models/train_ultrams_10226.py` | UltraMS, first 10,226-bit version | earlier UltraMS checkpoints |
| `src/models/train_ultrams_fp.py` | UltraMS fingerprint head | UltraMS fingerprint checkpoints |
| `src/models/train_dreams_10226.py` | DreaMS backbone fine-tuned onto 10,226 bits | `models/dreams_10226/` |
| `src/models/train_dreams_fp.py` | DreamsFP fingerprint fine-tune of DreaMS | `dreamsfp_d2.pt` |
| `src/models/train_msnovelist_10226_v2.py` | MSNovelist version 2, fingerprint to SMILES | `models/msnovelist_10226/` |
| `src/models/train_msnovelist_10226_v3.py` | MSNovelist version 3 | same directory, v3 checkpoint |
| `src/models/train_msnovelist_10226.py` | MSNovelist, first 10,226-bit version | earlier MSNovelist checkpoints |
| `src/models/train_ace_fragcross_gnn.py` | FragCross v1, graph-to-peak, no fingerprint | `models/ace_fragcross_gnn_v1/` |
| `research_v15/train_ace_fragcross_v2.py` | FragCross v2 | `models/ace_fragcross_gnn_v2/` |
| `src/models/train_ace_msalign.py` | MSAlign, spectrum aligned to a chemical-language model | `models/ace_msalign_super/` |
| `research_v13/train_ace_physcross_setx.py` | PhysCross set transformer | `models/ace_physcross_setx/` |
| `research_v15/train_ace_dualphys_setx.py` | DualPhys set transformer | DualPhys checkpoints |
| `physbreak_v2/train_physbreak.py` | PhysBreak bond-cleavage ranker | `models/physbreak_v2/` |
| `src/models/train_isomercross_pro.py` | IsomerCross pairwise isomer scorer | `models/isomercross_pro/` |
| `src/models/train_isomercross_pro_v2.py` | IsomerCross version 2 | IsomerCross v2 checkpoints |
| `src/models/train_ace_fwdfrag_gps.py` | Forward-fragment graph scorer | GPS fragment checkpoints |
| `src/models/train_meta_ranker.py` | Meta ranker on top of the family scores | meta-ranker JSON |
| `src/models/train_eval_ace_v12_meta.py` | Fits and checks the v12 meta blend | v12 blend report |
| `rayk_v12_rrkm/ms_gen_fwd_dag_v12.py` | Generative fragmentation DAG | `models/rayk_v12_rrkm/` |
| `rayk_v12_rrkm/ms_neural_rrkm_v1.py` | Neural RRKM rate model | same directory |

Evaluation scripts next to the trainers (`eval_*.py`, `bench_*.py`) score a finished checkpoint. They do not train.

## Early experiments on this machine

Run from `train/pod_early/experiments/<directory>`. Each `train.py` writes a checkpoint in that directory. These predate the Ace kit.

| Script | Trains |
|---|---|
| `experiments/spectrum_smiles_generation_full_v1/train.py` | V1 spectrum-to-SMILES transformer |
| `experiments/spectrum_smiles_mass_encoding_v2/train.py` | V2 generator, multiscale fragment-mass encoding |
| `experiments/spectrum_smiles_group_supervision_v3/train.py` | V3 generator with chemical-group supervision |
| `experiments/class2_spectrum_structure_multitask_v1/train.py` | Class 2 candidate ranker |
| `experiments/class2_spectrum_structure_hard_negative_pubchem_v1/train.py` | Same ranker with PubChem hard negatives |
| `experiments/class2_dual_encoder_pubchem_v1/train.py` | Dual encoder, version 1 |
| `experiments/class2_dual_encoder_pubchem_v2/train.py` | Dual encoder, version 2 |
| `experiments/class2_dual_encoder_pubchem_v3/train.py` | Dual encoder, version 3 |
| `experiments/class2_dual_encoder_v4_np_balanced/train_v4.py` | Dual encoder, version 4, natural-product balanced |
| `experiments/class1_cosine_fixed_v1/run.py` | Does not train. Scores library cosine on the fixed Class 1 split. |
| `experiments/class3_analog_enum_v1/run_class3_benchmark.py` | Does not train. Generates one-step analogs and scores them. |
| `experiments/class3_analog_enum_v2/run_class3_v2.py` | Does not train. Same analog benchmark, version 2. |

`scripts/fixed_split.py` rebuilds the frozen Class 1 / Class 2 split those trainers read.

## FRIGID

`pod_frigid/insert_frigid_candidate_ranks_5_to_8.py` does not train FRIGID. It loads the official decoder `DLM.ckpt` and the encoder soup `mist_np_promoted.pt`, generates candidates for weak lists, and inserts at most one. Ranks 1–4 stay. This is the cell behind submissions `59077390` and the lighter rank-8 insert `59329811`.

The decoder is the Coley release, Apache-2.0 code with a CC BY-NC 4.0 checkpoint. The encoder soup was trained on this machine. The script that built the soup is one of the missing files above.
