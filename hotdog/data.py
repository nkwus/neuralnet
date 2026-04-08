"""Dataset helpers for Food-101 hotdog binary classification."""

import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets

HOTDOG_CLASS = "hot_dog"


class BinarySubset(Subset):
    """A Subset that relabels items to binary: 1 if the original label matches
    ``positive_label``, 0 otherwise."""

    def __init__(
        self,
        dataset: Dataset,
        indices: list[int],
        positive_label: int,
    ) -> None:
        super().__init__(dataset, indices)
        self._positive_label = positive_label

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img, label = self.dataset[self.indices[idx]]
        return img, 1 if label == self._positive_label else 0

    def __getitems__(self, indices: list[int]) -> list[tuple[torch.Tensor, int]]:
        return [self.__getitem__(idx) for idx in indices]


def hotdog_binary_subset(dataset: datasets.Food101, seed: int = 42) -> BinarySubset:
    """Filter a Food-101 dataset to a balanced hotdog / not-hotdog split.

    Returns a :class:`BinarySubset` where label 1 = hotdog and 0 = not hotdog.
    """
    hotdog_idx = dataset.class_to_idx[HOTDOG_CLASS]
    labels = dataset._labels

    hotdog_indices: list[int] = []
    other_indices: list[int] = []
    for i, label in enumerate(labels):
        if label == hotdog_idx:
            hotdog_indices.append(i)
        else:
            other_indices.append(i)

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(other_indices), generator=generator)
    other_indices = [other_indices[j] for j in perm[: len(hotdog_indices)].tolist()]

    all_indices = hotdog_indices + other_indices
    return BinarySubset(dataset, all_indices, positive_label=hotdog_idx)
