# MV-TSHGNN

We propose a Multi-View Time-Series Hypergraph Neural Network (MV-TSHGNN) method. The framework is composed of two main parts: the construction of a multi-view time-series hypergraph structure and the learning process of multi-view time-series hypergraph convolutions.

```bash
conda create -n mvthgnn python=3.8 -y
conda activate mvthgnn

python -m pip install "numpy<1.24" scipy scikit-learn matplotlib \
  PyYAML tqdm tensorboardX thop h5py "torchpack==0.2.2"
```

### Restore torchlight

```bash
mkdir -p work
git clone --depth 1 https://github.com/Uason-Chen/CTR-GCN.git work/CTR-GCN-upstream
cp -R work/CTR-GCN-upstream/torchlight/torchlight torchlight/
python -m pip install -e ./torchlight

python -c "import torch; from torchlight import DictAction; print(torch.__version__, torch.cuda.is_available()); print(hasattr(torch.nn, 'Hardswish'))"
```

## Data Preparation

### NTU RGB+D 60 / 120

Request access to the skeleton datasets through the [official NTU RGB+D dataset website](https://rose1.ntu.edu.sg/dataset/actionRecognition/) and download the following archives:

- `nturgbd_skeletons_s001_to_s017.zip`: the NTU RGB+D 60 skeleton data.
- `nturgbd_skeletons_s018_to_s032.zip`: the additional skeleton data for NTU RGB+D 120. Both archives are required to prepare NTU120.

Organize the raw skeleton files and processed data as follows:

```text
data/
├── nturgbd_raw/
│   ├── nturgb+d_skeletons/       # .skeleton files from S001–S017
│   └── nturgb+d_skeletons120/    # .skeleton files from S018–S032
├── ntu/
│   ├── NTU60_CS.npz             # Cross-Subject
│   └── NTU60_CV.npz             # Cross-View
└── ntu120/
    ├── statistics/             # Included NTU120 split metadata
    ├── NTU120_CSub.npz          # Cross-Subject
    └── NTU120_CSet.npz          # Cross-Setup
```

#### Generate NTU120 data

`data/ntu120/` contains scripts for all three preprocessing stages. After preparing both parts of the raw data, run the following commands in order:

```bash
cd data/ntu120
python get_raw_skes_data.py
python get_raw_denoised_data.py
python seq_transformation.py
cd ../..
```

These scripts read the skeleton data, remove noisy skeletons, translate and align the sequences, and generate `.npz` files for the two NTU120 evaluation protocols.

#### Generate NTU60 data

```bash
cd data/ntu
python get_raw_skes_data.py
python get_raw_denoised_data.py
python seq_transformation.py
cd ../..
```

NTU60 and NTU120 use different data splits and numbers of classes. Use the metadata and transformation scripts corresponding to each dataset.

## Training & Testing

### Training

To train the fusion model on NTU60 under the Cross-Subject protocol, run:

```bash
python main_fusion.py \
  --config config/nturgbd-cross-subject/default_st.yaml \
  --model model.efficient.FusionModel \
  --work-dir work_dir/ntu60/xsub/mvthgnn_joint \
  --device 0 \
  --num-worker 4 \
  --save-epoch 0
```

To use a different evaluation protocol, change `--config` and `--work-dir` while keeping the `--model model.efficient.FusionModel` override shown above:

| Dataset | Protocol | Configuration |
| --- | --- | --- |
| NTU60 | Cross-Subject | `config/nturgbd-cross-subject/default_st.yaml` |
| NTU60 | Cross-View | `config/nturgbd-cross-view/default.yaml` |
| NTU120 | Cross-Subject | `config/nturgbd120-cross-subject/default.yaml` |
| NTU120 | Cross-Setup | `config/nturgbd120-cross-set/default.yaml` |

## Acknowledgements

We thank [CTR-GCN](https://github.com/Uason-Chen/CTR-GCN) for its skeleton-based action recognition implementation and experimental framework. The data preprocessing code retains Microsoft copyright notices; see [SGN](https://github.com/microsoft/SGN) for related preprocessing. Parts of the graph convolution code also acknowledge [ST-GCN](https://github.com/yysijie/st-gcn).

## Citation

```bibtex
@article{ma2024multi,
  title={Multi-view time-series hypergraph neural network for action recognition},
  author={Ma, Nan and Wu, Zhixuan and Feng, Yifan and Wang, Cheng and Gao, Yue},
  journal={IEEE Transactions on Image Processing},
  volume={33},
  pages={3301--3313},
  year={2024},
  publisher={IEEE}
}
```
