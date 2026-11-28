# Panda V2 Notebooks

These notebooks use the Panda V2 models on the four detectors they were trained for. Each notebook downloads the models and data it needs from the Hugging Face Hub on first use, and runs on one GPU with the `demo` dependency group installed (`uv sync`).

| | Liquid argon TPC | sPHENIX TPC | Water Cherenkov | High-pressure xenon TPC |
|---|---|---|---|---|
| **Data** | [PILArNet-M](https://huggingface.co/datasets/DeepLearnPhysics/PILArNet-M) | [TPCpp-10M](https://huggingface.co/datasets/DeepLearnPhysics/tpcpp-10m) | [WAND SK-like](https://huggingface.co/datasets/DeepLearnPhysics/wand-sk-like) | [NEXT-AISS](https://huggingface.co/datasets/DeepLearnPhysics/next-aiss) |
| **Dataset** | [dataset](lartpc/dataset.ipynb) | [dataset](sphenix/dataset.ipynb) | [dataset](wc/dataset.ipynb) | [dataset](next/dataset.ipynb) |
| **Encoder features** | [base](lartpc/base.ipynb) | [base](sphenix/base.ipynb) | [base](wc/base.ipynb) | [base](next/base.ipynb) |
| **Panoptic segmentation** | [particles and interactions](lartpc/panoptic_segmentation.ipynb) | [tracks](sphenix/panoptic_segmentation.ipynb) | [Cherenkov rings](wc/ring_panoptic_segmentation.ipynb) | |
| **Semantic segmentation** | [8 motif and particle-type classes](lartpc/semantic_segmentation.ipynb) | [particle type and noise](sphenix/semantic_segmentation.ipynb) | | |
| **Event classification** | | | | [0νββ against ²¹⁴Bi](next/event_classification.ipynb) |

- **Dataset:** the labels of each detector's test events, event displays, and batching with the evaluation transform the models were trained with.
- **Encoder features:** the pretrained encoder's per-point features, with an event coloured by their principal components and a linear probe trained on them.
- **Panoptic segmentation:** the fine-tuned instance model's objects, each with its class, compared with the truth. On the water Cherenkov detector, rings overlap and come with a momentum, direction and vertex.
- **Semantic segmentation:** the fine-tuned semantic segmentation model, with per-class F1 over 200 test events.
- **Event classification:** the fine-tuned classifier on 1,000 test events of each class.
