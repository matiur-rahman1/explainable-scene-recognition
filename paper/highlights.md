# Highlights

- Strict-FP32 benchmark of 5 vision models on Intel, SUN397-100, and NWPU-RESISC45.
- Swin Grad-CAM failure is a pre-norm hook artifact fixed at the final LayerNorm.
- VG-LayerCAM stabilizes Swin pre-norm hooks across all 3 domains and 5 XAI metrics.
- SAC-PGD-AT stabilizes ResNet-50 CAMs (p<=0.02) without boosting robust accuracy.
- Official AutoAttack exposes 6/6 Swin PGD-AT/SAC collapse (<7%), unlike TRADES/MART.
