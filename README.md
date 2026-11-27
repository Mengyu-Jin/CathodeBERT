# CathodeBERT

Code for the CathodeBERT paper: fine-tuned language models that read crystal structures as text and score cathode
candidates for Na, K, Mg, Ca and Al batteries.

| Model | Base model | Output |
|---|---|---|
| CathodeBERT-Cls | MatSciBERT | cathode probability |
| CathodeBERT-Prop | BatteryBERT | voltage, volume expansion, stability |
| CathodeBERT-Synth | MatSciBERT | synthesizability probability |

## Installation

Python 3.12 with a GPU build of PyTorch, then `pip install -r requirements.txt`.

Data sources are listed in `data/README.md`. Path arguments that start with `weights/`, `models/`, `large/`, `data/`,
`results/` or `output/` follow the folders set in `cathodebert/config.py`. Scripts that query Materials Project read the
key from the environment variable `MP_API_KEY`.

## 1. Data and text

```
python -I -X utf8 cathodebert/data_prep/fetch_energy_gnome.py           # Energy-GNoME candidates and CIF files
python -I -X utf8 cathodebert/data_prep/prescreen.py                    # 8,991 candidates
python -I -X utf8 cathodebert/data_prep/fetch_mp_archive_materials.py   # MP v2023.11.1 archive
python -I -X utf8 cathodebert/data_prep/extract_archive_structures.py
python -I -X utf8 cathodebert/data_prep/fetch_mp_structures.py          # needs MP_API_KEY
python -I -X utf8 cathodebert/data_prep/build_dataset.py                # 1,369 positives, 1,369 negatives
python -I -X utf8 cathodebert/data_prep/make_splits.py                  # data/splits/split1..5 (already in the repository)
python -I -X utf8 cathodebert/text_gen/make_texts.py                    # cards and crystal strings
python -I -X utf8 cathodebert/text_gen/postprocess_texts.py
python -I -X utf8 cathodebert/text_gen/augment_texts.py                 # text augmentation for CathodeBERT-Cls
# synthesizability data
python -I -X utf8 cathodebert/data_prep/cathodesynth_data.py
python -I -X utf8 cathodebert/data_prep/cathodesynth_add_mp.py           # needs MP_API_KEY
# intermediate-task data (56k MP materials) and training of the CathodeBERT-Prop starting point
python -I -X utf8 cathodebert/data_prep/mp_pretrain_data.py --ions Li,Na,K,Mg,Ca,Al,Zn,Y,Rb,Cs --exclude-battery-ions Li,Zn,Y,Rb,Cs --out large/mp_pretrain_all
python -I -X utf8 cathodebert/text_gen/mp_pretrain_cards.py --out-dir large/mp_pretrain_all
python -I -X utf8 cathodebert/training/pretrain_mp.py --model batterybert-cased --data-dir large/mp_pretrain_all --out models/batterybert-cased-mpall
```

Base models (`models/<name>`, i.e. `$CATHODEBERT_MODELS/<name>`): MatSciBERT (`m3rg-iitd/matscibert`) and BatteryBERT (`batterydata/batterybert-cased`) from Hugging Face.

## 2. Training

Each command trains the five splits (`data/splits/split1..5`), writes test metrics, test predictions and candidate scores to
`$CATHODEBERT_ROOT/results/phase4x/<out-tag>/`, and stores the weights under `weights/`.

```
# CathodeBERT-Cls
python -I -X utf8 cathodebert/training/finetune.py --model matscibert --kind card --task cls --aug card \
    --out-tag SAVE_V2_E_ms_card_cls_aug --save-model weights/CathodeBERT-Cls

# CathodeBERT-Prop: five models with the same configuration (model 1-3 with three --run-seed values), then their mean
python -I -X utf8 cathodebert/training/finetune.py --model batterybert-cased-mpall --kind card --task reg --patience 8 --run-seed <run-seed> \
    --out-tag SAVE_V2_EN_bbmpall_card_reg_pat8_r1 --save-model weights/CathodeBERT-Prop/model1
#   ... two further --run-seed values -> _r2, model2;  _r3, model3
#   ... (no --run-seed) --out-tag SAVE_V2_BF_bbmpall_card_reg_pat8 -> model4;  --out-tag SAVE_BF_bbmpall_card_reg_pat8 -> model5
python -I -X utf8 cathodebert/training/ensemble_eval.py --name FIVE_V2_BF_card_reg_pat8 --lm SAVE_V2_EN_bbmpall_card_reg_pat8_r1 \
    SAVE_V2_EN_bbmpall_card_reg_pat8_r2 SAVE_V2_EN_bbmpall_card_reg_pat8_r3 SAVE_V2_BF_bbmpall_card_reg_pat8 SAVE_BF_bbmpall_card_reg_pat8

# CathodeBERT-Synth: positives from MP experimental structures or COD, three runs each (6 models)
python -I -X utf8 cathodebert/training/cathodesynth_train.py --positives mp_exp --round-coords 4 --seed <seed>
#   ... two further --seed values, and --positives cod with the same three values
#   checkpoints are written to $CATHODEBERT_LARGE/cathodesynth/matscibert_<tag>.pt; copy them to $CATHODEBERT_WEIGHTS/CathodeBERT-Synth/model1..6/
```

## 3. Scoring materials

`score_candidates.py` scores any materials with the weights in `weights/`:

```
python -I -X utf8 cathodebert/scoring/score_candidates.py --texts data/texts/candidates.jsonl --out output/scores.csv [--device cuda|cpu]
```

Input: one JSON object per line with `id`, `ion`, `card` (structure description card, from `text_gen/make_texts.py`) and
`material_string` (crystal string). Averaging as in the paper: CathodeBERT-Cls, mean of 5 splits; CathodeBERT-Prop, mean of
5 models × 5 splits, then negative values of volume expansion and both stabilities set to 0; CathodeBERT-Synth, mean of 6 models;
standard deviations with ddof = 1.

## Licence

Code: MIT. Data: Materials Project, Energy-GNoME and CSLLM, CC BY 4.0; GNoME structures, CC BY-NC 4.0; COD, CC0.
