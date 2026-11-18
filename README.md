# [SIGKDD'27] SqLinear

This repository provides the official implementation of **[SqLinear: Balanced Square Partitioning Makes Linear Interaction Sufficient for Large-Scale Traffic Forecasting](https://arxiv.org/abs/2606.21072)**.

![SqLinear architecture](standard_forecasting/img/sqlinear_architecture.png)

## 📈 Forecasting scenarios

| Scenario | History length | Forecast length | Code |
| --- | ---: | ---: | --- |
| Standard forecasting | 12 | 12 | [standard_forecasting](standard_forecasting/) |
| Long-horizon forecasting | 96 | 48, 96, 192, 672 | [long_horizon_forecasting](long_horizon_forecasting/) |

```text
.
├── standard_forecasting/
│   ├── config/                 # Four dataset configurations
│   ├── lib/                    # Data and evaluation utilities
│   ├── models/                 # SqLinear implementation
│   └── main.py                 # Experiment entry point
└── long_horizon_forecasting/
    ├── baselines/SqLinear/     # Model and 16 dataset/horizon configurations
    ├── basicts/                # BasicTS training framework
    ├── experiments/            # Experiment entry points
    └── scripts/SqLinear.sh     # Runs all 16 long-horizon configurations
```

## 📂 Data preparation

Download the datasets from [LargeST](https://github.com/liuxu77/LargeST).

- **Standard forecasting** `standard_forecasting/data/<DATASET>/`
- **Long-horizon forecasting** `long_horizon_forecasting/datasets/<DATASET>/`

## 🚀 Training

### Standard forecasting

```bash
cd standard_forecasting
python main.py --config config/SD.conf --mode train
```

### Long-horizon forecasting

```bash
cd long_horizon_forecasting
python experiments/train_seed.py -c baselines/SqLinear/SD_96_672.py -g 0
```

To run all long-horizon configurations from the repository root:

```bash
bash long_horizon_forecasting/scripts/SqLinear.sh
```

## 📄 Citation

If you find the SqLinear helpful in your research, please consider to star this repository and cite this [paper](https://arxiv.org/abs/2606.21072).

```bibtex
@article{su2026sqlinear,
  title   = {{SqLinear}: Balanced Square Partitioning Makes Linear Interaction Sufficient for Large-Scale Traffic Forecasting},
  author  = {Su, Yongfeng and Li, Hongwen and Zhang, Zijian and Fang, Ziquan and Chen, Lu and Jensen, Christian S. and Gao, Hong and Han, Yinjun},
  journal = {arXiv preprint arXiv:2606.21072},
  year    = {2026},
  url     = {https://arxiv.org/abs/2606.21072}
}
```

## Acknowledgement

We thank [PatchSTG](https://github.com/LMissher/PatchSTG), [BasicTS](https://github.com/GestaltCogTeam/BasicTS), and [FaST](https://github.com/yijizhao/FaST) for making their implementations and experiment tools available.

## License

Original SqLinear code and the included BasicTS code are covered by the [Apache License 2.0](LICENSE). PatchSTG code is covered by its [MIT license](licenses/PatchSTG.txt).
