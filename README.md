# CEDO
PyTorch code for IJCAI 2025 paper "Cause-Effect Driven Optimization for Robust Medical Visual Question Answering with Language Biases".  
  
# Requirements
* python 3.7.11
* pytorch 1.10.2+cu113
* torchvision 0.11.3+cu113

# Installation
```bash
conda create -n CEDO python=3.7
conda activate CEDO
pip install -r requirements.txt
```

## Data Setup
keep file in the folders set by `utils/config.py`.
The new constructed dataset `slake-cp` and `vqa-rad-cp` are provided in `data/`.

## Preprocessing

The preprocessing steps are as follows:

1. process questions and dump dictionary:
    ```
    python tools/create_dictionary.py
    ```

2. process answers and question types, and generate the frequency-based margins:
    ```
    python tools/compute_softscore.py
    ```
3. convert image features to h5:
    ```
    python tools/detection_features_converter.py 
    ```

## Model training instruction
```
    python main.py --name test-VQA --gpu 0 --dataset DATASET
   ```
Set `DATASET` to a specfic dataset such as `slake`, `slake-cp`, `vqa-rad`, and `vqa-rad-cp`. 

## Model evaluation instruction
```
    python main.py --name test-VQA --test
   ```

## Errata

### Corrections to the [IJCAI 2025 paper](https://ijcai.org/proceedings/2025/0280.pdf#page=6)

In Tables 1 and 2, “Increased” denotes CEDO’s accuracy minus the highest baseline accuracy in the same column, in percentage points (pp).

- **Table 1 · SLAKE-CP, Open.** The gain is **5.40 pp** over GGE-iter (66.70 − 61.30). The published 6.20 pp corresponds to a comparison with RMLVQA (60.50%).
- **Table 2 · VQA-RAD, Open.** The gain over UpDn is **7.26 pp** (58.66 − 51.40). The table incorrectly reports 7.62 pp.
- **Table 3 · VQA-CE.** SAN’s Easy score is **68.45%**. The published 24.96% belongs to the adjacent VQA-CP v2 column in [Dancette et al., Table 1](https://arxiv.org/pdf/2104.03149#page=7). The highest scores are **63.52%** for UpDn on Overall, **35.71%** for CEDO on Counter, and **76.69%** for UpDn on Easy.
- **Section 4.3 · VQA-CE.** CEDO’s overall accuracy (60.05%) is **1.23 pp above MSCD** (58.82%) and **3.47 pp below UpDn** (63.52%). On Counter, CEDO leads MSCD by 0.04 pp (35.71 − 35.67).
- **Tables 1–3 · References.** UpDn should be credited to [Anderson et al. (CVPR 2018)](https://openaccess.thecvf.com/content_cvpr_2018/papers/Anderson_Bottom-Up_and_Top-Down_CVPR_2018_paper.pdf). [Basu et al. (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/papers/Basu_RMLVQA_A_Margin_Loss_Approach_for_Visual_Question_Answering_With_CVPR_2023_paper.pdf) introduce RMLVQA.

These corrections do not affect the overall accuracy rankings or the main conclusions of our paper. We apologize for any confusion caused.
