# STC-YOLO

Source implementation accompanying **Shape-Prior-Guided Archaeological Kurgan Detection in Very-High-Resolution Remote Sensing Imagery**.

STC-YOLO combines a shallow P2 detection branch, the Circular Enhancement Module (CEM), and attention operations for archaeological candidate detection. The model graph is supplied explicitly in YAML; its connections, including retained bypasses, are preserved from the source snapshot.

## Repository scope

This is a **code-only distribution**. It contains model source, model configurations, a portable training template and a command-line entry point. Dataset files, partition manifests, reference annotations, cached predictions, measured result tables, trained checkpoints and local machine/runtime records are not distributed here. Users supply their own authorized inputs and checkpoints. The code alone does not reproduce the manuscript's reported numerical results.

The bundled `ultralytics/` directory contains the framework source used by the custom implementation. In particular, `ultralytics/data/` contains Python data-loading code, not a dataset. The snapshot is based on Ultralytics 8.3.82 and retains its original source notices and license. Install this local source when using the custom models.

## Contents

| Item | Purpose |
| --- | --- |
| `configs/models/` | Five single-class, n-scale model graphs |
| `configs/train.yaml` | Portable algorithm defaults |
| `run.py` | List models, run synthetic checks, train, evaluate and predict |
| `ultralytics/nn/Extramodule/cem_module.py` | Active CEM implementation |
| `ultralytics/nn/Extramodule/CA.py` | Coordinate attention implementation |
| `ultralytics/nn/Extramodule/MSCA.py` | Multi-scale convolutional attention implementation |
| `ultralytics/nn/Extramodule/Triplet_Attention.py` | Triplet attention implementation |
| `ultralytics/nn/tasks.py` | Model parsing and module integration |

Supported names: `stc-yolo`, `yolov8`, `yolov8-cem`, `yolov8-p2`, `yolov8-p2-cem`.

These configurations are the main detector and associated controls. They are not a complete distribution of every comparison detector or every historical experiment.

## Installation

Use a separate Python environment and install the bundled source from this repository's root:

```bash
python -m pip install -e .
```

Dependency requirements are defined in `pyproject.toml` and `requirements.txt`. Select a PyTorch installation appropriate to your own operating system. No computer-specific environment snapshot is supplied.

## Synthetic model checks

These commands require no dataset or trained weights and do not perform training:

```bash
python run.py list
python run.py smoke --model stc-yolo
python run.py smoke --all
```

The synthetic check constructs a model on the CPU and verifies that its output is finite. It is an implementation check, not an accuracy or timing experiment.

## Train with your own data

Supply a YOLO-format dataset definition and authorized images/labels. `dataset.yaml` below is a user-created input, not a file included in this repository.

```bash
python run.py train --model stc-yolo --data dataset.yaml
python run.py train --model yolov8 --data dataset.yaml --epochs 100 --batch 4
```

The training template initializes a model from its architecture without pretrained weights. Dataset definitions determine the target classes during training. Runtime options, including device and output directory, can be supplied with command-line arguments; use `python run.py train --help` for details.

## Evaluate or predict with your own checkpoint

```bash
python run.py evaluate --weights model.pt --data dataset.yaml --split test
python run.py predict --weights model.pt --source images
```

`model.pt` and `images` are user-provided inputs. Generated outputs and local runtime settings are ignored by Git. Do not commit private inputs or generated research outputs.

## License and attribution

See `LICENSE` and `THIRD_PARTY_NOTICES.md`. Original Ultralytics AGPL-3.0 notices are retained. The upstream framework and established attention components are credited separately from the study's CEM integration. No new blanket license is assigned to third-party material.

## Research use

Outputs represent detection candidates. Independent archaeological evidence is needed to establish site identity. This source release does not provide a geographically validated archaeological inventory.
