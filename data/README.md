# Data

## Files in this folder

| File | Content | Source / licence |
|---|---|---|
| `splits/split1…5.json`, `split_summary.json` | the five train / validation / test splits (Materials Project battery ids and material ids per ion) | ids from Materials Project v2023.11.1 |
| `mp_ids/` | Materials Project ids used in this work (no properties, no structures): `positives_electrodes.csv` (1,369 insertion electrodes), `negatives.csv` (1,369 other materials), `synthesizability_mp_structures.csv` (4,742 MP structures with experimental records, positives of CathodeBERT-Synth), `intermediate_task_materials.csv` (55,916 materials for intermediate-task training) | Materials Project v2023.11.1 (CC BY 4.0) |

## Files you download or build yourself

The scripts download or build the following files at the paths below (relative to `CATHODEBERT_ROOT`; large intermediate files go to `CATHODEBERT_LARGE`, default `large/`).

| Path | What | How to get it |
|---|---|---|
| `large/mp_materials_2023-11-01/` | Materials Project database release v2023.11.1 (materials documents) | `python -I -X utf8 cathodebert/data_prep/fetch_mp_archive_materials.py` (public AWS Open Data bucket `materialsproject-build`, no key needed) |
| `data/mp_insertion_electrodes_history/2023-11-01/` | Materials Project insertion electrodes of the same release (`nelements=1 … 6` parquet / json parts) | Materials Project AWS Open Data archive (`materialsproject-build`, insertion-electrode collection of 2023-11-01) |
| `data/mp_structures/` | current Materials Project structures and `theoretical` flags of the electrode materials | `cathodebert/data_prep/fetch_mp_structures.py`; needs your own key in the environment variable `MP_API_KEY` |
| `data/energy_gnome/2026-10-05/` | Energy-GNoME cathode candidates: `{ion}_candidates.json`, `cif/{ion}/*.CIF`, merged table `candidates.csv` | `data_prep/fetch_energy_gnome.py`; Energy-GNoME repository https://github.com/paolodeangelis/Energy-GNoME (commit 19a7344, CC BY 4.0); De Angelis et al., Energy and AI 22 (2025) 100605 |
| `data/prescreen/` | the 8,991 candidates (radioactive elements, As and Pb removed) | `data_prep/prescreen.py` |
| `data/dataset/` | positives (1,369 electrodes with four properties) and negatives | `data_prep/build_dataset.py` (from the MP archive) |
| `data/texts/` | structure description cards and crystal strings of positives, negatives and candidates; text augmentation | `text_gen/make_texts.py`, `postprocess_texts.py`, `augment_texts.py` |
| `data/cathodesynth/`, `data/cod/` | synthesizability data: COD structures, MP experimental structures, CSLLM negative structures | `data_prep/cathodesynth_data.py`, `cathodesynth_add_mp.py`; COD (https://www.crystallography.net, CC0); CSLLM negatives: Figshare 29086931 (CC BY 4.0) into `large/cathodesynth/` |

Materials Project data are used under CC BY 4.0; materials that Materials Project took over from GNoME are excluded.

The optional CSLLM model loaded by `cathodebert/training/embed.py` is built with Meta Llama 3 (Meta Llama 3 Community
License). MACE and DFT reference voltages used in the paper are from Alghamdi N. et al., J. Phys. Mater. 9 (2026) 045007.
