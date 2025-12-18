# MERITS: Multimodal Exponential Moving Average-guided Representation for Integrated Tumor-segmentation and Survival Prediction

Glioblastoma survival prediction depends on reliable tumor delineation and informative feature fusion. Staged pipelines typically segment first, then compute handcrafted radiomics, and finally learn a survival model, which introduces error propagation and discards segmentation uncertainty. MERITS frames survival prediction as a knowledge distillation problem where a segmentation backbone provides soft probability maps and a multimodal Transformer learns survival risk under EMA teacher guidance.

The segmentation module is SwinPAC-UNETR, a Swin-UNETR backbone augmented with attention gates, pyramid pooling, and 3D CBAM to improve multi-scale tumor delineation. The survival module tokenizes volumetric cues via adaptive pooling to a fixed 4×4×4 grid and adds two auxiliary tokens: a mask-conditioned global average pooling (MGAP) token computed over a tumor region and a clinical token from tabular covariates (age and extent of resection). A Transformer encoder models interactions among [CLS], spatial tokens, MGAP, and clinical token, and a linear head outputs a Cox risk score.

Training uses Cox partial likelihood plus ranking-aware losses to align optimization with concordance-based evaluation, while an EMA teacher (temporal averaging of student weights) provides a stable target for distillation on risk predictions. A curriculum mechanism blends ground-truth and predicted tumor masks to improve robustness to segmentation uncertainty.

