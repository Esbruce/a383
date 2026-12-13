# Data

Raw data is not committed. Put downloaded files in `data/raw/`, which git ignores.

| File | Source | Used by |
|---|---|---|
| `raw/GBR_NP.zip` | [Human Fertility Database](https://www.humanfertility.org), United Kingdom, all data in text format. Download needs a free account, and the HFD terms do not allow redistribution. | `scripts/make_figure1.py`, panel a: cohort fertility (`GBR_NPccfrVH.txt`) and mean age at birth (`GBR_NPmabVH.txt`) |

The model's other inputs are numbers quoted in the code and in the top-level README:

- **Mean age at childbearing in the UK**: 26.8 in 1970 and 30.9 in 2023. Source: UN World Population Prospects 2024.
- **SD of age at childbearing**: used for the width of the parental window in `scripts/run_age_model.py`. Source: UN World Population Prospects 2024.

To use the HFD file from somewhere else, pass its path:

```
python scripts/make_figure1.py path/to/GBR_NP.zip
```
