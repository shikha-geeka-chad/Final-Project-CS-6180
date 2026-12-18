"""Check target identity canonicalization and representative exact mass edits."""
from __future__ import annotations
import importlib.util,json,sys
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
V1=ROOT/'experiments/class2_dual_encoder_pubchem_v1'
sys.path.insert(0,str(V1))
from graph_features import canonicalize_smiles as official_canonicalize
spec=importlib.util.spec_from_file_location('class3_analog_mutator',HERE/'analog_mutator.py')
mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)

fixtures={
 'add_CH2':'CCO','add_O':'CC','add_H2':'C=CC','add_CH2O':'CCO','add_acetyl':'CCO',
 'add_H2O':'C=CC','add_formyl':'CCO','add_carboxyl':'CC','add_C2H4':'CCO',
 'add_prenyl':'CCO','add_hexose':'CCO','add_deoxyhexose':'CCO','add_pentose':'CCO',
 'del_CH2':'CC','del_O':'CCO','del_H2':'CCC','del_CH2O':'COc1ccccc1',
 'del_acetyl':'CC(=O)OC','del_H2O':'CCO','del_CO2':'CC(=O)O',
 'ox_CH2_to_CO':'CCC','add_F':'CC','add_Cl':'CC','swap_NH2_to_OH':'CCN'}
rule={r.op_type:r for r in mod.BIOCHEMICAL_SHIFTS}
rows=[];fails=[]
for op,smi in fixtures.items():
 seed=Chem.MolFromSmiles(smi);seed_mass=Descriptors.ExactMolWt(seed);products=mod.apply_shift_operation(seed,op)
 valid=[]
 for p in products:
  canon=mod.canonicalize_to_ik14(p)
  if canon is None:continue
  delta=canon[2]-seed_mass;expected=rule[op].delta_mass
  if abs(delta-expected)<0.00002:valid.append((canon[0],canon[1],delta))
 rows.append({'op_type':op,'seed_smiles':smi,'raw_products':len(products),'mass_compatible_products':len(valid),'expected_delta_da':rule[op].delta_mass,'observed_example_delta_da':valid[0][2] if valid else None})
 if not valid:fails.append(op)
# Test normalized connectivity against the graph builder's official metric-key routine.
canon_pairs=[]
for smi in ['CC(=O)C','C=C(O)C','C[C@H](O)C','C[C@@H](O)C']:
 m=Chem.MolFromSmiles(smi);ours=mod.canonicalize_to_ik14(m);_,official=official_canonicalize(smi)
 canon_pairs.append({'smiles':smi,'ours':ours[0] if ours else None,'official':official,'match':bool(ours and ours[0]==official)})
report={'rdkit_version':__import__('rdkit').rdBase.rdkitVersion,'official_key_matches':canon_pairs,'mass_edit_checks':rows,'failed_operations':fails,'status':'pass' if not fails and all(x['match'] for x in canon_pairs) else 'fail'}
(HERE/'mutator_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
if fails or not all(x['match'] for x in canon_pairs):raise SystemExit(1)
