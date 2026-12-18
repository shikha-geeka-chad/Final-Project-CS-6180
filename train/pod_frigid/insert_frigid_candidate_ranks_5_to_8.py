# Budgeted FRIGID class-3 stage on the 0.511 list.
# Ranks 1-4 stay. A failure leaves submission.csv unchanged.
import base64, csv, math, os, re, subprocess, sys, time, types, importlib.util
from pathlib import Path

import numpy as np

_FRIGID_T0 = time.time()
_INPUT = Path("/kaggle/input")
_ROOT = Path("/kaggle/working")


def _find(name):
    hits = list(_INPUT.rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


decoder_path = _find("DLM.ckpt")
bionemo_root = decoder_path.parent
soup_path = bionemo_root / "mist_np_promoted.pt"
tokenizer_path = next(bionemo_root.rglob("tokenizer.json"))
wheel = next(bionemo_root.rglob("bionemo_moco-0.0.2.1-py3-none-any.whl"))
canopus = _find("mist_canopus_aug.ckpt")
v31_pt = _find("v31_selected.pt")
graph_v2 = _find("graph_features_v2.py")
our_root = graph_v2.parents[2]
settings_path = our_root / "experiments/spectrum_smiles_group_supervision_v3/dataset_settings.json"
if not soup_path.is_file() or not settings_path.is_file():
    raise FileNotFoundError("soup or V3.1 settings missing")
print(
    "FRIGID_FILES",
    "soup", soup_path.stat().st_size,
    "decoder", decoder_path.stat().st_size,
    "v31", v31_pt.stat().st_size,
    flush=True,
)

_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))
if not _rerun:
    blob = torch_load = None
    import torch
    blob = torch.load(soup_path, map_location="cpu", weights_only=False)
    assert isinstance(blob, dict) and "model" in blob and len(blob["model"]) == 85, "soup state dict"
    print("FRIGID_FAST_OK", "tensors", len(blob["model"]), "kind", blob.get("kind"), "submission unchanged", flush=True)
else:
    original = None
    sub_path = _ROOT / "submission.csv"
    try:
        packages = [
            "bionemo-moco==0.0.2.1", "jaxtyping==0.2.36", "wadler-lindig==0.1.7", "pot==0.9.5",
            "typeguard==4.4.2", "lightning==2.5.1", "pytorch-lightning==2.5.1",
            "lightning-utilities==0.14.3", "torchmetrics==1.7.1", "hydra-core==1.3.2",
            "omegaconf==2.3.0", "antlr4-python3-runtime==4.9.3", "safe-mol==0.1.13",
            "datamol==0.13.0", "loguru==0.8.0",
        ]
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(wheel.parent),
            "--no-deps", *packages,
        ])
        length_wheel = _find("ngboost-0.5.1-py3-none-any.whl")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(length_wheel.parent),
            "--no-deps", "ngboost==0.5.1", "scikit-learn==1.4.2", "threadpoolctl==3.8.0",
        ])
        import pandas as pd
        import torch
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
        from rdkit.Chem.MolStandardize import rdMolStandardize
        from rdkit import DataStructs
        RDLogger.DisableLog("rdApp.*")

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        elapsed = time.time() - float(globals().get("NB_T0", _FRIGID_T0))
        budget = min(2400.0, 8.4 * 3600 - elapsed - 600.0)
        print("FRIGID_BUDGET", round(budget, 1), "elapsed_h", round(elapsed / 3600, 2), flush=True)
        if budget < 180:
            raise RuntimeError("session budget below 180s")

        evidence_path = _ROOT / "frozen_candidate_evidence.parquet"
        if not sub_path.is_file() or not evidence_path.is_file():
            raise RuntimeError("submission or evidence missing")
        original = sub_path.read_bytes()
        with sub_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or list(rows[0]) != ["molecule_id", "smiles"]:
            raise RuntimeError("unexpected submission columns")
        order = [row["molecule_id"] for row in rows]
        lists = {row["molecule_id"]: row["smiles"] for row in rows}

        evidence = pd.read_parquet(evidence_path)
        lib, pool, top1 = {}, {}, {}
        for mid, frame in evidence.groupby("molecule_id", sort=False):
            lib[str(mid)] = float(frame["library_max"].max())
            pool[str(mid)] = int(len(frame))
            lead = frame[frame["baseline_rank"] == 1]
            score = 0.0
            if len(lead):
                for column in ("ice", "gl"):
                    if column in lead.columns and pd.notna(lead.iloc[0][column]):
                        score = float(lead.iloc[0][column])
                        break
            top1[str(mid)] = score

        test = pd.read_parquet(_find("test.parquet"))
        prefer = ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+HCOO]-", "[M+Na]+", "[M+Cl]-", "[M+NH4]+", "[M+K]+"]

        def neutral_mass(precursor, adduct):
            parsed = re.match(r"^\[(\d*)M((?:[+-][A-Za-z0-9]+)*)\](\d*)([+-])$", str(adduct or ""))
            if parsed is None or not np.isfinite(precursor) or precursor <= 0:
                return float(precursor)
            copies = int(parsed.group(1) or 1)
            charge_mag = int(parsed.group(3) or 1)
            charge = charge_mag if parsed.group(4) == "+" else -charge_mag
            delta = 0.0
            table = Chem.GetPeriodicTable()
            for sign, term in re.findall(r"([+-])([^+-]+)", parsed.group(2)):
                leading = re.match(r"^(\d+)([A-Za-z].*)$", term)
                mult, formula = (int(leading.group(1)), leading.group(2)) if leading else (1, term)
                mass = 0.0
                parts = list(re.finditer(r"([A-Z][a-z]?)(\d*)", formula))
                if not parts or "".join(part.group(0) for part in parts) != formula:
                    return float(precursor)
                for part in parts:
                    atomic = table.GetAtomicNumber(part.group(1))
                    mass += int(part.group(2) or 1) * table.GetMostCommonIsotopeMass(atomic)
                delta += (1 if sign == "+" else -1) * mult * mass
            value = (float(precursor) * charge_mag - delta + charge * 0.000548579909065) / copies
            return float(value) if value > 0 else float(precursor)

        spectra = {}
        for row in test.itertuples(index=False):
            adduct = str(row.adduct)
            if "[2M" in adduct:
                continue
            mass = neutral_mass(float(row.precursor_mz), adduct)
            mz = np.asarray(row.ms2_mzs)
            item = (adduct, mass, mz, np.asarray(row.ms2_normalized_intensities), row)
            previous = spectra.get(str(row.molecule_id))
            rank = prefer.index(adduct) if adduct in prefer else len(prefer)
            prev_rank = prefer.index(previous[0]) if previous and previous[0] in prefer else len(prefer)
            if previous is None or rank < prev_rank or (rank == prev_rank and len(mz) > len(previous[2])):
                spectra[str(row.molecule_id)] = item

        eligible = []
        for mid in order:
            spec = spectra.get(str(mid))
            if spec is None or lib.get(str(mid), 1.0) >= 0.70 or spec[1] > 500:
                continue
            parts = [piece for piece in lists[mid].split(";") if piece]
            if len(parts) < 4:
                continue
            eligible.append((lib[str(mid)], pool.get(str(mid), 99), top1.get(str(mid), 0.0), str(mid)))
        eligible.sort()
        cap = int(math.ceil(0.25 * len(eligible))) if eligible else 0
        chosen = eligible[:cap]
        print("FRIGID_ELIGIBLE", len(eligible), "cap", cap, flush=True)

        # Decoder, soup encoder, V3.1. Built once, then the timer stops the queue.
        import torch
        from bionemo.moco.distributions.prior import DiscreteMaskedPrior
        from bionemo.moco.distributions.time import UniformTimeDistribution
        from bionemo.moco.interpolants import MDLM
        from bionemo.moco.schedules.noise.continuous_noise_transforms import LogLinearExpNoiseTransform
        _ = MDLM(time_distribution=UniformTimeDistribution(), prior_distribution=DiscreteMaskedPrior(num_classes=1880, mask_dim=4), noise_schedule=LogLinearExpNoiseTransform())

        pkg = next(p for p in map(Path, sys.path) if (p / "safe" / "tokenizer.py").is_file()) / "safe"
        safe_mod = types.ModuleType("safe")
        safe_mod.__path__ = [str(pkg)]
        safe_mod.__package__ = "safe"
        safe_mod.__file__ = str(pkg / "__init__.py")
        sys.modules["safe"] = safe_mod

        def _load_mod(qualname, path):
            spec = importlib.util.spec_from_file_location(qualname, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[qualname] = mod
            spec.loader.exec_module(mod)
            return mod

        import transformers.utils as tf_utils

        def _offline_unused(*args, **kwargs):
            raise RuntimeError("unused")

        for _name in ("download_url", "extract_commit_hash", "is_offline_mode", "is_remote_url", "working_or_temp_dir"):
            if not hasattr(tf_utils, _name):
                setattr(tf_utils, _name, _offline_unused)
        _load_mod("safe._exception", pkg / "_exception.py")
        safe_mod.utils = _load_mod("safe.utils", pkg / "utils.py")
        safe_mod.converter = _load_mod("safe.converter", pkg / "converter.py")
        safe_mod.SAFEConverter = safe_mod.converter.SAFEConverter
        safe_mod.decode = safe_mod.converter.decode
        safe_mod.encode = safe_mod.converter.encode
        tokmod = _load_mod("safe.tokenizer", pkg / "tokenizer.py")
        SAFETokenizer = tokmod.SAFETokenizer
        try:
            import datasets  # noqa: F401
        except Exception:
            datasets = types.ModuleType("datasets")
            distributed = types.ModuleType("datasets.distributed")
            distributed.split_dataset_by_node = lambda dataset, *args, **kwargs: dataset
            datasets.distributed = distributed
            sys.modules["datasets"] = datasets
            sys.modules["datasets.distributed"] = distributed

        source = _find("dlm/model.py").parents[1]
        sys.path.insert(0, str(source))
        bracket = types.ModuleType("dlm.utils.bracket_safe_converter")
        bracket.safe2bracketsafe = lambda text, *args, **kwargs: text
        bracket.bracketsafe2safe = lambda text, *args, **kwargs: text
        bracket.BracketSAFEConverter = type("BracketSAFEConverter", (), {})
        sys.modules["dlm.utils.bracket_safe_converter"] = bracket
        import dlm.model as model_mod
        import dlm.utils.utils_data as data_mod

        def get_tokenizer(hf_cache_dir=None):
            tokenizer = SAFETokenizer.load(str(tokenizer_path)).get_pretrained()
            tokenizer.add_tokens(["<", ">"])
            return tokenizer

        model_mod.get_tokenizer = get_tokenizer
        data_mod.get_tokenizer = get_tokenizer
        import dlm.bert_with_cross_attention as bert_mod

        def _hidden_and_extra(layer_outputs):
            if torch.is_tensor(layer_outputs):
                return layer_outputs, ()
            return layer_outputs[0], layer_outputs[1:]

        def _layer_forward(self, hidden_states, attention_mask=None, head_mask=None, encoder_hidden_states=None, encoder_attention_mask=None, past_key_value=None, output_attentions=False, condition_embeddings=None, condition_mask=None, fingerprint_embeddings=None, fingerprint_mask=None):
            layer_outputs = self.bert_layer(hidden_states, attention_mask=attention_mask, head_mask=head_mask, encoder_hidden_states=encoder_hidden_states, encoder_attention_mask=encoder_attention_mask, past_key_value=past_key_value, output_attentions=output_attentions)
            hidden_states, extra = _hidden_and_extra(layer_outputs)
            if self.has_cross_attention and condition_embeddings is not None:
                hidden_states = self.cross_attention(hidden_states=hidden_states, condition_embeddings=condition_embeddings, condition_mask=condition_mask)
            if self.has_fingerprint_cross_attention and fingerprint_embeddings is not None:
                hidden_states = self.fingerprint_cross_attention(hidden_states=hidden_states, condition_embeddings=fingerprint_embeddings, condition_mask=fingerprint_mask)
            return (hidden_states,) + extra

        bert_mod.BertLayerWithCrossAttention.forward = _layer_forward
        _orig_init = bert_mod.BertLayerWithCrossAttention.__init__

        def _tag_init(self, config, cross_attention_layer=None, fingerprint_cross_attention_layer=None):
            _orig_init(self, config, cross_attention_layer, fingerprint_cross_attention_layer)
            if self.fingerprint_cross_attention is not None:
                for param in self.fingerprint_cross_attention.parameters():
                    param._skip_ema = True

        bert_mod.BertLayerWithCrossAttention.__init__ = _tag_init
        import dlm.sampler as sampler_mod
        from dlm.utils.ema import ExponentialMovingAverage
        ExponentialMovingAverage.copy_to = lambda self, parameters: None
        _orig_load = sampler_mod._load_checkpoint_with_fallback

        def _load_with_weights(path, map_location, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _orig_load(path, map_location, **kwargs)

        sampler_mod._load_checkpoint_with_fallback = _load_with_weights

        def _apply_named_ema(loaded):
            named = [(name, param) for name, param in loaded.backbone.named_parameters() if param.requires_grad]
            skip = {"cls.predictions.decoder.weight", "cls.predictions.decoder.bias"}
            skip |= {name for name, _param in named if "fingerprint_cross_attention" in name}
            primary = [(name, param) for name, param in named if name not in skip]
            shadow = loaded.ema.shadow_params
            if len(primary) != len(shadow):
                raise RuntimeError(f"EMA {len(primary)} != {len(shadow)}")
            with torch.no_grad():
                for (_name, param), source_tensor in zip(primary, shadow):
                    param.copy_(source_tensor.to(param.device))
                by_name = dict(named)
                if by_name.get("bert.embeddings.word_embeddings.weight") is not None and by_name.get("cls.predictions.decoder.weight") is not None:
                    by_name["cls.predictions.decoder.weight"].copy_(by_name["bert.embeddings.word_embeddings.weight"])
                if by_name.get("cls.predictions.bias") is not None and by_name.get("cls.predictions.decoder.bias") is not None:
                    by_name["cls.predictions.decoder.bias"].copy_(by_name["cls.predictions.bias"])

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mist_src = _find("casmi_mist_fp.py").parent
        sys.path.insert(0, str(mist_src))
        import casmi_mist_fp
        encoder = casmi_mist_fp.load_encoder(canopus, device)
        soup = torch.load(soup_path, map_location="cpu", weights_only=False)
        encoder.load_state_dict(soup["model"], strict=True)
        encoder.eval()
        print("FRIGID_SOUP_OK", len(soup["model"]), flush=True)

        release = _ROOT / "frigid_release"
        source_link = release / "source"
        if not source_link.exists():
            source_link.parent.mkdir(parents=True, exist_ok=True)
            source_link.symlink_to(our_root)
        py = _ROOT / "frigid_py"
        py.mkdir(exist_ok=True)
        (py / "v31_common.py").write_text(
            "from pathlib import Path\nRELEASE = Path(%r)\nN_RICH = 2215\n" % str(release)
        )
        (py / "v31_model.py").write_bytes(base64.b64decode(V31_MODEL_B64))
        sys.path.insert(0, str(py))
        from v31_model import DualEncoderV31
        import json as _json
        settings = _json.loads(settings_path.read_text())
        v31 = DualEncoderV31(len(settings["adduct_vocabulary"]) + 1, len(settings["instrument_vocabulary"]) + 1)
        v31.load_state_dict(torch.load(v31_pt, map_location="cpu", weights_only=False)["model"], strict=True)
        v31.to(device).eval()
        graphs = _load_mod("frigid_graphs", graph_v2)
        print("FRIGID_V31_OK", flush=True)

        sampler = sampler_mod.Sampler(str(decoder_path), config_overrides={"use_shared_cross_attention": True})
        _apply_named_ema(sampler.model)
        mask = sampler.model.backbone.get_extended_attention_mask

        def _sampler_mask(attention_mask, input_shape, third=None, dtype=None, _mask=mask, _model=sampler.model):
            if isinstance(third, torch.dtype):
                dtype = third
            if dtype is None:
                dtype = next(_model.parameters()).dtype
            return _mask(attention_mask, input_shape, dtype)

        sampler.model.backbone.get_extended_attention_mask = _sampler_mask
        sampler.load_length_predictor(str(_find("ngboost_length.joblib")), str(_find("ngboost_length_features.json")))
        npx_model = globals().get("_NPX_MODEL")
        npx_feats = globals().get("_NPX_FEATS")
        if npx_model is None or npx_feats is None:
            raise RuntimeError("live NPX model was not trained")

        enum = rdMolStandardize.TautomerEnumerator()
        morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)

        def counts(formula):
            out = {}
            for element, number in re.findall(r"([A-Z][a-z]?)(\d*)", formula or ""):
                out[element] = out.get(element, 0) + (int(number) if number else 1)
            return out

        def official_key(smiles):
            mol = Chem.MolFromSmiles(smiles or "")
            if mol is None:
                return None
            try:
                Chem.RemoveStereochemistry(mol)
                mol = enum.Canonicalize(mol)
                Chem.SanitizeMol(mol)
                key = Chem.MolToInchiKey(mol)
            except Exception:
                return None
            return key[:14] if key and len(key) >= 14 else None

        def rich(smiles):
            out = np.zeros(2215, np.float32)
            mol = Chem.MolFromSmiles(smiles or "")
            if mol is None:
                return out
            try:
                Chem.RemoveStereochemistry(mol)
                counted = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False).GetCountFingerprintAsNumPy(mol)
                from rdkit.Chem import MACCSkeys
                maccs = MACCSkeys.GenMACCSKeys(mol)
                bits = np.zeros(maccs.GetNumBits(), np.float32)
                DataStructs.ConvertToNumpyArray(maccs, bits)
                out[:2048] = np.log1p(counted.astype(np.float32))
                out[2048:] = bits[:167]
            except Exception:
                return out
            return out

        def spectrum_tensors(row, adduct_vocab, instrument_vocab):
            precursor = float(row["precursor_mz"])
            mass = neutral_mass(precursor, str(row.get("adduct") or ""))
            mz = np.asarray(row.get("ms2_mzs"), np.float64).reshape(-1)
            intensity = np.asarray(row.get("ms2_normalized_intensities"), np.float64).reshape(-1)
            count = min(len(mz), len(intensity))
            mz, intensity = mz[:count], intensity[:count]
            good = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity >= 0.005) & (mz <= precursor + 2.0)
            mz, intensity = mz[good], intensity[good]
            if len(mz) > 128:
                keep = np.argpartition(intensity, -128)[-128:]
                mz, intensity = mz[keep], intensity[keep]
            order_idx = np.argsort(mz, kind="stable")
            mz, intensity = mz[order_idx], intensity[order_idx]
            total = float(intensity.sum())
            if total > 0:
                intensity = intensity / total
            peak_raw = np.zeros((128, 2), np.float32)
            kept = min(len(mz), 128)
            if kept:
                peak_raw[:kept, 0] = mz[:kept]
                peak_raw[:kept, 1] = intensity[:kept]
            mask = np.arange(128) >= kept
            peak_x = np.stack((
                np.clip(peak_raw[:, 0] / 500, 0, 4),
                np.log1p(peak_raw[:, 0]) / 7,
                np.clip(peak_raw[:, 0] / max(precursor, 1.0), 0, 4),
                np.clip((precursor - peak_raw[:, 0]) / 500, -1, 4),
                peak_raw[:, 1],
                np.log1p(peak_raw[:, 1] * 100) / 5,
                peak_raw[:, 0],
            ), axis=-1).astype(np.float32)
            peak_x[mask] = 0
            energies = np.asarray(row.get("collision_energy_ev") or [], np.float64).reshape(-1)
            energies = energies[np.isfinite(energies)]
            mean_energy = float(energies.mean()) if len(energies) else 0.0
            mode = str(row.get("ionization_mode") or "").lower()
            polarity = -1.0 if mode.startswith("neg") or str(row.get("adduct") or "").endswith("-") else 1.0
            meta = np.asarray([mass / 500, precursor / 500, mean_energy / 50, float(len(energies) > 0), polarity], np.float32)
            return {
                "peak_x": peak_x, "mask": mask, "meta": meta,
                "adduct_id": int(adduct_vocab.get(str(row.get("adduct") or ""), 0)),
                "instrument_id": int(instrument_vocab.get(str(row.get("instrument_type") or ""), 0)),
            }

        def query_vector(spec_row):
            item = spectrum_tensors({
                "precursor_mz": float(spec_row.precursor_mz),
                "adduct": str(spec_row.adduct),
                "instrument_type": str(getattr(spec_row, "instrument_type", "") or ""),
                "ionization_mode": str(getattr(spec_row, "ionization_mode", "") or ""),
                "ms2_mzs": spec_row.ms2_mzs,
                "ms2_normalized_intensities": spec_row.ms2_normalized_intensities,
                "collision_energy_ev": getattr(spec_row, "collision_energy_ev", []),
            }, settings["adduct_vocabulary"], settings["instrument_vocabulary"])
            with torch.inference_mode():
                z, _aux = v31.encode_spectrum(
                    torch.as_tensor(item["peak_x"][None], device=device),
                    torch.as_tensor(item["mask"][None], device=device),
                    torch.as_tensor(item["meta"][None], device=device),
                    torch.as_tensor([item["adduct_id"]], device=device),
                    torch.as_tensor([item["instrument_id"]], device=device),
                )
            return z.float().cpu().numpy()[0]

        def structure_cosine(smiles_list, query):
            output = np.zeros(len(smiles_list), np.float32)
            mols = []
            for text in smiles_list:
                mol, _key = None, None
                parsed = Chem.MolFromSmiles(text or "")
                mols.append(parsed)
            features = []
            for mol in mols:
                try:
                    features.append(None if mol is None else graphs.featurize_mol(mol))
                except Exception:
                    features.append(None)
            present = [(i, item) for i, item in enumerate(features) if item is not None and len(item[0])]
            if not present:
                return output
            nodes, edges, attrs, fps, offset = [], [], [], [], 0
            for _i, item in present:
                node_x, edge_index, edge_attr, fp = item
                nodes.append(np.asarray(node_x, np.float32))
                if np.asarray(edge_index).size:
                    edges.append(np.asarray(edge_index, np.int64) + offset)
                attrs.append(np.asarray(edge_attr, np.float32))
                fps.append(np.asarray(fp, np.float32))
                offset += len(node_x)
            owners = [np.full(len(item[0]), slot, np.int64) for slot, (_i, item) in enumerate(present)]
            rich_rows = np.stack([rich(smiles_list[i]) for i, _item in present])
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                encoded = v31.structure(
                    torch.as_tensor(np.stack(fps), device=device),
                    torch.as_tensor(rich_rows, device=device),
                    torch.as_tensor(np.concatenate(nodes), device=device),
                    torch.as_tensor(np.concatenate(edges, axis=1) if edges else np.empty((2, 0), np.int64), device=device),
                    torch.as_tensor(np.concatenate(attrs) if attrs else np.empty((0, 8), np.float32), device=device),
                    torch.as_tensor(np.concatenate(owners), device=device),
                    len(present),
                )
            vectors = np.zeros((len(smiles_list), 256), np.float32)
            for slot, vector in zip([i for i, _item in present], encoded.float().cpu().numpy()):
                vectors[slot] = vector
            return vectors @ query

        started = time.monotonic()
        changed = 0
        for _lib, _pool, _top, mid in chosen:
            if time.monotonic() - started > budget:
                print("FRIGID_BUDGET_STOP", changed, flush=True)
                break
            parts = [piece for piece in lists[mid].split(";") if piece]
            seen_formula, formulas = set(), []
            for piece in parts:
                mol = Chem.MolFromSmiles(piece)
                if mol is None:
                    continue
                formula = rdMolDescriptors.CalcMolFormula(mol)
                if formula not in seen_formula:
                    seen_formula.add(formula)
                    formulas.append(formula)
                if len(formulas) == 2:
                    break
            if not formulas:
                continue
            spec = spectra[mid]
            mz, intensity, adduct = spec[2], spec[3], spec[0]
            existing = {official_key(piece) for piece in parts}
            existing.discard(None)
            survivors = {}
            for formula in formulas:
                raw_fp = casmi_mist_fp.fingerprint(encoder, mz, intensity, formula, adduct, device)
                fingerprint = (raw_fp >= 0.25).astype(np.float32)
                samples = sampler.unified_conditioned_generation(
                    formula=formula, fingerprint=fingerprint, num_samples=16,
                    softmax_temp=0.8, randomness=0.5, min_add_len=18,
                )
                target = counts(formula)
                soup_bits = DataStructs.ExplicitBitVect(4096)
                for index, bit in enumerate(fingerprint.tolist()):
                    if bit:
                        soup_bits.SetBit(int(index))
                for smiles in samples:
                    mol = Chem.MolFromSmiles(smiles) if smiles else None
                    if mol is None or counts(rdMolDescriptors.CalcMolFormula(mol)) != target:
                        continue
                    key = official_key(smiles)
                    if key is None or key in existing or key in survivors:
                        continue
                    vector = npx_feats(smiles)
                    if vector is None:
                        continue
                    prob = float(npx_model.predict_proba(np.asarray(vector, np.float32).reshape(1, -1))[0, 1])
                    cand = morgan.GetFingerprint(mol)
                    tan = float(DataStructs.TanimotoSimilarity(soup_bits, cand))
                    if prob < 0.50 or tan < 0.35:
                        continue
                    survivors[key] = {"smiles": smiles, "p_np": prob, "tan": tan}
            if not survivors:
                continue
            keys = list(survivors)
            cosine = structure_cosine([survivors[key]["smiles"] for key in keys], query_vector(spec[4]))
            ranked = []
            for key, value in zip(keys, cosine.tolist()):
                item = survivors[key]
                logit = float(np.clip(np.log(item["p_np"] / (1 - item["p_np"])), -4, 4))
                item["score"] = logit + float(value) + item["tan"]
                ranked.append(item)
            ranked.sort(key=lambda item: -item["score"])
            insert = [item["smiles"] for item in ranked[:3]]
            if not insert:
                continue
            merged = parts[:4] + insert + parts[4:]
            # Drop a tail duplicate of an inserted key and keep 25.
            kept, seen = [], set()
            for piece in merged:
                key = official_key(piece)
                token = key or piece
                if token in seen:
                    continue
                seen.add(token)
                kept.append(piece)
                if len(kept) == 25:
                    break
            if kept[:4] != parts[:4]:
                continue
            lists[mid] = ";".join(kept)
            changed += 1
            print("FRIGID_INSERT", mid, len(insert), flush=True)
        if changed:
            tmp = sub_path.with_name("submission.csv.frigid")
            with tmp.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["molecule_id", "smiles"])
                for mid in order:
                    writer.writerow([mid, lists[mid]])
            os.replace(tmp, sub_path)
        print("FRIGID_DONE", "changed", changed, "cap", cap, flush=True)
    except Exception as exc:
        print("FRIGID_SKIPPED", type(exc).__name__, str(exc)[:400], flush=True)
        if original is not None:
            try:
                sub_path.write_bytes(original)
            except Exception:
                pass
