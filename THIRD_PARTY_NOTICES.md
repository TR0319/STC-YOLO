# Third-party notices

The `ultralytics/` source tree is a research-modified snapshot based on Ultralytics 8.3.82. The upstream AGPL-3.0 license and copyright/source notices are retained in `LICENSE`, source headers and package metadata. Upstream project: https://github.com/ultralytics/ultralytics.

The local integration includes the Circular Enhancement Module, attention-module integration in the model parser, model configurations and a portable command-line wrapper. The public model graphs preserve the selected source connections; configuration comments, unused duplicate CEM files and dataset-specific configuration files are omitted from this distribution. Class-count and scale defaults are made explicit for the supplied single-class models.

Coordinate Attention, multi-scale convolutional attention and Triplet Attention are established components. Their inclusion does not imply that the individual attention operations or the P2 detection branch originated in this study.

The upstream package metadata identifies its original framework authors and maintainers. Those fields are upstream attribution, not a declaration of manuscript authorship. Existing third-party notices continue to apply. No dataset, trained checkpoint or third-party imagery license is granted by this source distribution.
