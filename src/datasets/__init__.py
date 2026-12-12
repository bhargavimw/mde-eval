"""Dataset loaders.

Each loader returns ``(image, gt_depth, valid_mask, meta)`` where ``image`` is
a float tensor in ``[0, 1]`` of shape ``(3, H, W)``, ``gt_depth`` is a float
tensor of shape ``(1, H, W)`` in meters, ``valid_mask`` is a boolean tensor of
shape ``(1, H, W)`` marking pixels with valid ground truth, and ``meta`` is a
dict of dataset-specific metadata.
"""
