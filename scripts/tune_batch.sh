#!/bin/bash

# 定义网络列表
networks=("mobilenet_v2" "inception_v3" "densenet_121" "bert_base" "bert_tiny" "deeplabv3_resnet50" "vit" "detr" "wide_resnet_50")

# 循环执行每个网络的调优
for network in "${networks[@]}"
do
    echo "开始调优网络: $network"
    python tune_network.py \
        --network "$network" \
        --psa rtx_3080 \
        --target cuda \
        --n-trials 2000 \
        --cost-model pam \
        --group_type sketch \
        --result-file "${network}.tsv" > "${network}.out" 2>&1
    
    echo "完成网络: $network"
    echo "------------------------"
done

echo "所有网络调优完成！"
