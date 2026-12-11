#!/bin/bash
# ==============================================================================
# Project: SAVC Ablation Study
# Description: 运行消融实验的命令合集
# Modules: Baseline | HFF | CVC | Soft | HFF & MV | Final (All)
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. CIFAR-100
# ------------------------------------------------------------------------------

# [1] Baseline
python test.py -project cvcdc -dataset cifar100 \
    -base_mode 'ft_cos' -new_mode 'avg_cos' \
    -lr_base 0.1 -lr_new 0.001 -decay 0.0005 -epochs_base 600 -schedule Cosine \
    -gpu 0 -temperature 16 -moco_dim 32 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.995 \
    -size_crops 32 18 -min_scale_crops 0.9 0.2 -max_scale_crops 1.0 0.7 -num_crops 2 4 \
    -alpha 0.2 -beta 0.8 -constrained_cropping -fantasy rotation2

# [2] + HFF (Hierarchical Feature Fusion)
python test.py \
    -project cvcdc -dataset cifar100 -method hff \
    -base_mode 'ft_cos' -new_mode 'avg_cos' \
    -epochs_base 600 -batch_size_base 128 \
    -lr_base 0.1 -lr_new 0.001 -decay 0.0005 -schedule Cosine \
    -gpu 0 -temperature 16 \
    -moco_dim 32 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.995 \
    -size_crops 32 16 -min_scale_crops 0.9 0.2 -max_scale_crops 1.0 0.7 -num_crops 2 4 \
    -constrained_cropping -alpha 0.2 -beta 0.8 -fantasy rotation2 \
    -use_vit True -patch_size 8 -fusion_dim 512 -vit_dim 64

# [3] + CVC (Cross-View Consistency/Contrastive)
python test.py \
    -project cvcdc -dataset cifar100 -method cvc \
    -base_mode 'ft_cos' -new_mode 'avg_cos' \
    -epochs_base 600 -lr_base 0.1 -lr_new 0.001 -decay 0.0005 -schedule Cosine \
    -gpu 0 -temperature 16 \
    -moco_dim 32 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.995 \
    -size_crops 32 16 -min_scale_crops 0.9 0.2 -max_scale_crops 1.0 0.7 -num_crops 2 4 \
    -alpha 0.2 -beta 0.8 -constrained_cropping -fantasy rotation2

# [4] + Soft
python test.py -project cvcdc -dataset cifar100 -method soft  -base_mode 'ft_cos' -new_mode 'avg_cos' -lr_base 0.1 -lr_new 0.001 -decay 0.0005 -epochs_base 600 -schedule Cosine -gpu 0 -temperature 16 -moco_dim 32 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.995 -size_crops 32 16 -min_scale_crops 0.9 0.2 -max_scale_crops 1.0 0.7 -num_crops 2 4 -alpha 0.2 -beta 0.8 -constrained_cropping -fantasy rotation2 -batch_size_base 128  -use_soft True 

# [5] + HFF & CVC (Hierarchical Feature Fusion & Cross-View Consistency/Contrastive)
python test.py -project cvcdc -dataset cifar100 -method hff_cvc -base_mode 'ft_cos' -new_mode 'avg_cos' -lr_base 0.1 -lr_new 0.001 -decay 0.0005 -epochs_base 600 -schedule Cosine -gpu 0 -temperature 16 -moco_dim 32 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.995 -size_crops 32 16 -min_scale_crops 0.9 0.2 -max_scale_crops 1.0 0.7 -num_crops 2 4 -alpha 0.2 -beta 0.8 -constrained_cropping -fantasy rotation2 -batch_size_base 128 -use_vit True -patch_size 8 -fusion_dim 512 -vit_dim 64  -use_soft True -use_multiview True

# [6] Final (HFF + Soft + MV + CVC)
python test.py -project cvcdc -dataset cifar100 -method final \
    -base_mode 'ft_cos' -new_mode 'avg_cos' \
    -lr_base 0.1 -lr_new 0.001 -decay 0.0005 -epochs_base 600 -schedule Cosine \
    -gpu 0 -temperature 16 -moco_dim 32 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.995 \
    -size_crops 32 16 -min_scale_crops 0.9 0.2 -max_scale_crops 1.0 0.7 -num_crops 2 4 \
    -alpha 0.2 -beta 0.8 -constrained_cropping -fantasy rotation2 \
    -batch_size_base 128 -use_vit True -use_soft True -use_multiview True


# ------------------------------------------------------------------------------
# 2. Cub200
# ------------------------------------------------------------------------------

# [1] Baseline
python test.py -project cvcdc -dataset cub200     -base_mode 'ft_cos' -new_mode 'avg_cos'     -lr_base 0.1 -lr_new 0.001 -decay 0.0005 -schedule Cosine     -gpu 0 -temperature 16 -moco_dim 128 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.995     -size_crops 32 18 -min_scale_crops 0.9 0.2 -max_scale_crops 1.0 0.7 -num_crops 2 4     -alpha 0.2 -beta 0.8 -constrained_cropping -fantasy rotation2

# [2] + HFF (Hierarchical Feature Fusion)
python test.py -project cvcdc -dataset cub200 -method hff -base_mode 'ft_cos' -new_mode 'avg_cos' -gamma 0.1 -lr_base 0.002 -lr_new 0.000005 -decay 0.0005 -epochs_base 120 -schedule Milestone -milestones 60 80 100 -gpu '0' -temperature 16 -moco_dim 128 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.999 -size_crops 224 96 -min_scale_crops 0.2 0.05 -max_scale_crops 1.0 0.14 -num_crops 2 4 -constrained_cropping -alpha 0.2 -beta 0.8 -fantasy rotation2 -batch_size_base 110 -use_vit True -fusion_dim 512 -patch_size 32 -vit_dim 512

# [3] + CVC (Cross-View Consistency/Contrastive)
python test.py -project cvcdc -dataset cub200 -method cvc  -base_mode 'ft_cos' -new_mode 'avg_cos' -gamma 0.1 -lr_base 0.002 -lr_new 0.000005 -decay 0.0005 -epochs_base 120 -schedule Milestone -milestones 60 80 100  -gpu '0' -temperature 16 -moco_dim 128 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.999 -size_crops 224 96 -min_scale_crops 0.2 0.05 -max_scale_crops 1.0 0.14 -num_crops 2 4 -constrained_cropping -alpha 0.2 -beta 0.8 -fantasy rotation2

# [4] + Soft
python test.py -project cvcdc -dataset cub200  -method soft    -base_mode 'ft_cos' -new_mode 'avg_cos'     -lr_base 0.1 -lr_new 0.001 -decay 0.0005 -epochs_base 600 -schedule Cosine     -gpu 0 -temperature 16 -moco_dim 128 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.995     -size_crops 32 18 -min_scale_crops 0.9 0.2 -max_scale_crops 1.0 0.7 -num_crops 2 4     -alpha 0.2 -beta 0.8 -constrained_cropping -fantasy rotation2

# [5] + HFF & CVC (Hierarchical Feature Fusion & Cross-View Consistency/Contrastive)
python test.py -project cvcdc -dataset cub200 -method hff_cvc  -base_mode 'ft_cos' -new_mode 'avg_cos' -gamma 0.1 -lr_base 0.002 -lr_new 0.000005 -decay 0.0005 -epochs_base 120 -schedule Milestone -milestones 60 80 100  -gpu '0' -temperature 16 -moco_dim 128 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.999 -size_crops 224 96 -min_scale_crops 0.2 0.05 -max_scale_crops 1.0 0.14 -num_crops 2 4 -constrained_cropping -alpha 0.2 -beta 0.8 -fantasy rotation2 -batch_size_base 64 -use_vit True -patch_size 32 -fusion_dim 512 -vit_dim 512 -use_multiview True -mv_pos_num 4
# [6] Final (HFF + Soft + CVC)
python test.py -project cvcdc -dataset cub200 -method final -base_mode 'ft_cos' -new_mode 'avg_cos' -gamma 0.1 -lr_base 0.002 -lr_new 0.000005 -decay 0.0005 -epochs_base 120 -schedule Milestone -milestones 60 80 100  -gpu '1' -temperature 16 -moco_dim 128 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.999 -size_crops 224 96 -min_scale_crops 0.2 0.05 -max_scale_crops 1.0 0.14 -num_crops 2 4 -constrained_cropping -alpha 0.2 -beta 0.8 -fantasy rotation2 -batch_size_base 64 -use_vit True -patch_size 32 -fusion_dim 512 -vit_dim 512  -use_soft True -softmax_t 16 -shift_weight 0.1 -use_multiview True -mv_pos_num 4



# ------------------------------------------------------------------------------
# 3. Mini-ImageNet
# ------------------------------------------------------------------------------

# [1] Baseline
python test.py -project cvcdc -dataset mini_imagenet \
    -base_mode 'ft_cos' -new_mode 'avg_cos' -gamma 0.1 \
    -lr_base 0.002 -lr_new 0.000005 -decay 0.0005 -epochs_base 120 -schedule Milestone -milestones 60 80 100 \
    -gpu '0' -temperature 16 -moco_dim 128 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.999 \
    -size_crops 224 96 -min_scale_crops 0.2 0.05 -max_scale_crops 1.0 0.14 -num_crops 2 4 \
    -constrained_cropping -alpha 0.2 -beta 0.8 -fantasy rot_color_perm12

# [2] + HFF
python test.py -project cvcdc -dataset mini_imagenet -method hff  -base_mode 'ft_cos' -new_mode 'avg_cos' -gamma 0.1 -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -epochs_base 120 -schedule Milestone -milestones 40 70 100  -gpu 0 -temperature 16 -moco_dim 128 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.999 -size_crops 84 42 -min_scale_crops 0.2 0.05 -max_scale_crops 1.0 0.14 -num_crops 2 4 -constrained_cropping -alpha 0.2 -beta 0.8 -fantasy rot_color_perm12 -batch_size_base 64 -use_vit True -fusion_dim 512 -patch_size 21 -vit_dim 512

# [3] + CVC
python test.py -project cvcdc -dataset mini_imagenet -method cvc     -base_mode 'ft_cos' -new_mode 'avg_cos' -gamma 0.1     -lr_base 0.002 -lr_new 0.000005 -decay 0.0005 -epochs_base 120 -schedule Milestone -milestones 60 80 100     -gpu '0' -temperature 16 -moco_dim 128 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.999     -size_crops 224 96 -min_scale_crops 0.2 0.05 -max_scale_crops 1.0 0.14 -num_crops 2 4     -constrained_cropping -alpha 0.2 -beta 0.8 -fantasy rot_color_perm12

# [4] + Soft
python test.py -project cvcdc -dataset mini_imagenet -method soft     -base_mode 'ft_cos' -new_mode 'avg_cos' -gamma 0.1     -lr_base 0.002 -lr_new 0.000005 -decay 0.0005 -epochs_base 120 -schedule Milestone -milestones 60 80 100     -gpu '0' -temperature 16 -moco_dim 128 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.999     -size_crops 224 96 -min_scale_crops 0.2 0.05 -max_scale_crops 1.0 0.14 -num_crops 2 4     -constrained_cropping -alpha 0.2 -beta 0.8 -fantasy rot_color_perm12


# [5] + HFF & MV
python test.py -project cvcdc -dataset mini_imagenet -method hff_cvc  -base_mode 'ft_cos' -new_mode 'avg_cos' -gamma 0.1 -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -epochs_base 120 -schedule Milestone -milestones 40 70 100  -gpu 0 -temperature 16 -moco_dim 128 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.999 -size_crops 84 42 -min_scale_crops 0.2 0.05 -max_scale_crops 1.0 0.14 -num_crops 2 4 -constrained_cropping -alpha 0.2 -beta 0.8 -fantasy rot_color_perm12 -batch_size_base 64 -use_vit True -fusion_dim 512 -patch_size 21 -vit_dim 512

# [6] Final (All Modules)
python test.py -project cvcdc -method final  -dataset mini_imagenet -base_mode 'ft_cos' -new_mode 'avg_cos' -gamma 0.1 -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -epochs_base 120 -schedule Milestone -milestones 40 70 100  -gpu '0' -temperature 16 -moco_dim 128 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.999 -size_crops 84 42 -min_scale_crops 0.2 0.05 -max_scale_crops 1.0 0.14 -num_crops 2 4 -constrained_cropping -alpha 0.2 -beta 0.8 -fantasy rot_color_perm12 -batch_size_base 64 -use_vit True -patch_size 21 -vit_dim 512 -fusion_dim 512 -use_multiview True -mv_pos_num 2 -use_soft True -softmax_t 16 -shift_weight 0.1 





# 5.13跑代码
python test.py -project cvcdc -dataset cub200 -method final -base_mode 'ft_cos' -new_mode 'avg_cos' -gamma 0.1 -lr_base 0.002 -lr_new 0.000005 -decay 0.0005 -epochs_base 120 -schedule Milestone -milestones 60 80 100  -gpu '1' -temperature 16 -moco_dim 128 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.999 -size_crops 224 96 -min_scale_crops 0.2 0.05 -max_scale_crops 1.0 0.14 -num_crops 2 4 -constrained_cropping -alpha 0.2 -beta 0.8 -fantasy rotation2 -batch_size_base 64 -use_vit True -patch_size 32 -fusion_dim 512 -vit_dim 512  -use_soft True -softmax_t 16 -shift_weight 0.1 -use_multiview True -mv_pos_num 4

python test.py -project cvcdc -method final  -dataset mini_imagenet -base_mode 'ft_cos' -new_mode 'avg_cos' -gamma 0.1 -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -epochs_base 120 -schedule Milestone -milestones 40 70 100  -gpu '0' -temperature 16 -moco_dim 128 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.999 -size_crops 84 42 -min_scale_crops 0.2 0.05 -max_scale_crops 1.0 0.14 -num_crops 2 4 -constrained_cropping -alpha 0.2 -beta 0.8 -fantasy rot_color_perm12 -batch_size_base 64 -use_vit True -patch_size 21 -vit_dim 512 -fusion_dim 512 -use_multiview True -mv_pos_num 2 -use_soft True -softmax_t 16 -shift_weight 0.1 

python test.py -project cvcdc -dataset cifar100 -method final  -base_mode 'ft_cos' -new_mode 'avg_cos' -lr_base 0.1 -lr_new 0.001 -decay 0.0005 -epochs_base 600 -schedule Cosine  -gpu 0 -temperature 16 -moco_dim 32 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.995  -size_crops 32 16 -min_scale_crops 0.9 0.2 -max_scale_crops 1.0 0.7 -num_crops 2 4 -alpha 0.2 -beta 0.8 -constrained_cropping -fantasy rotation2 -batch_size_base 128 -use_vit True -use_soft True -use_multiview True


