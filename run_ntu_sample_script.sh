c#!/bin/bash

# 激活conda环境
source activate ctrgcn

# 运行Python脚本
python main_fusion.py --config ./config/nturgbd-cross-subject/default_st.yaml --work-dir ./work_dir/20240815/csub/ctrgcn --device 0
