"""Deterministic normalized element/ring-count targets from RDKit molecules."""
from __future__ import annotations
import re
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

ELEMENT_ORDER=('C','H','N','O','P','S','F','Cl','Br','I')
FORMULA_DIM=12
ELEMENT_SCALE=np.log1p(100.0)
RING_SCALE=np.log1p(20.0)

def features_from_mol(mol):
    if mol is None: raise ValueError('invalid molecule')
    formula=rdMolDescriptors.CalcMolFormula(mol)
    counts={}
    for element,count in re.findall(r'([A-Z][a-z]?)(\d*)',formula):
        counts[element]=counts.get(element,0)+(int(count) if count else 1)
    values=[np.log1p(counts.get(e,0))/ELEMENT_SCALE for e in ELEMENT_ORDER]
    rings=rdMolDescriptors.CalcNumRings(mol)
    aromatic=rdMolDescriptors.CalcNumAromaticRings(mol)
    values.extend((np.log1p(rings)/RING_SCALE,np.log1p(aromatic)/RING_SCALE))
    return np.asarray(values,dtype=np.float32)

def features_from_smiles(smiles):
    mol=Chem.MolFromSmiles(str(smiles))
    if mol is None:raise ValueError(f'RDKit could not parse SMILES: {smiles!r}')
    return features_from_mol(mol)

