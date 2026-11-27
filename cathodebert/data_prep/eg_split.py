"""Element-balanced random split of Energy-GNoME.

Taken from energy_gnome/dataset/utils.py of Energy-GNoME (De Angelis et al.,
https://github.com/paolodeangelis/Energy-GNoME, commit 19a7344, license CC BY 4.0) without the plotting and logging
parts; the algorithm and the use of the random seed are unchanged.
Elements are processed from the rarest to the most common; the samples containing each element are split with
sklearn train_test_split, and samples already assigned are skipped, so every element appears in both sets.
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402
import pandas as pd
from pymatgen.core.composition import Composition
from sklearn.model_selection import train_test_split


def extract_species_from_formula(formula):
    try:
        comp = Composition(formula)
        return list(comp.elements[i].symbol for i in range(len(comp.elements)))
    except Exception:
        return []


def get_element_statistics(df, species):
    species_dict = {k: [] for k in species}
    for entry in df.itertuples():
        for specie in entry.species:
            species_dict[specie].append(entry.Index)
    stats = pd.DataFrame({'symbol': species})
    stats['data'] = stats['symbol'].astype('object')
    for specie in species:
        index_value = stats.index[stats['symbol'] == specie].values[0]
        stats.at[index_value, 'data'] = species_dict[specie]
    stats['count'] = stats['data'].apply(len)
    return stats


def split_data(df, test_size, seed):
    idx_train, idx_test = [], []
    df = df[df['data'].str.len() > 0].sort_values('count')
    for _, entry in df.iterrows():
        df_specie = entry.to_frame().T.explode('data')
        try:
            idx_train_s, idx_test_s = train_test_split(df_specie['data'].values, test_size=test_size, random_state=seed)
        except Exception:
            pass
        else:
            idx_train += [k for k in idx_train_s if k not in idx_train + idx_test]
            idx_test += [k for k in idx_test_s if k not in idx_train + idx_test]
    return idx_train, idx_test


def train_valid_test_split(df, species, valid_size, test_size, seed=12):
    dev_size = valid_size + test_size
    if abs(dev_size - test_size) < 1e-8:
        stats = get_element_statistics(df, species)
        idx_train, idx_test = split_data(stats, test_size, seed)
        idx_valid = []
    elif abs(dev_size - valid_size) < 1e-8:
        stats = get_element_statistics(df, species)
        idx_train, idx_valid = split_data(stats, valid_size, seed)
        idx_test = []
    else:
        stats = get_element_statistics(df, species)
        idx_train, idx_dev = split_data(stats, dev_size, seed)
        stats_dev = get_element_statistics(df.iloc[idx_dev], species)
        idx_valid, idx_test = split_data(stats_dev, test_size / dev_size, seed)
        idx_train += df[~df.index.isin(idx_train + idx_valid + idx_test)].index.tolist()
    assert len(set(idx_train) & set(idx_test)) == 0 and len(set(idx_train) & set(idx_valid)) == 0
    return idx_train, idx_valid, idx_test


def random_split_by_formula(formulas, valid_size=0.0, test_size=0.2, seed=42):
    """Energy-GNoME random_split, branch that uses formulas (no cif_path). Returns positional indices."""
    df = pd.DataFrame({'formula': list(formulas)})
    df['species'] = df['formula'].apply(extract_species_from_formula)
    species = sorted(set(sum(df['species'].tolist(), [])))
    return train_valid_test_split(df, species, valid_size=valid_size, test_size=test_size, seed=seed)
