#!/bin/bash

# 激活conda环境
source activate ctrgcn

# 运行Python脚本
python inference.py --config ./config/police/default.yaml --input-path /home/mn/8T/code/CTR-GCN/data/data/ --work-dir ./work_dir/police20240815/csub/ctrgcn --device 0
