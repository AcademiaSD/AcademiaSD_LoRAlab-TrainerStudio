import os
import random


class BucketEpochSampler:
    def __init__(self, buckets, batch_size=1, rng=None):
        self._buckets = {}
        for size in sorted(buckets.keys()):
            items = list(buckets[size])
            if items:
                self._buckets[size] = sorted(items)
        if not self._buckets:
            raise ValueError("BucketEpochSampler requires at least one non-empty bucket.")
        self.batch_size = max(1, int(batch_size))
        self._rng = rng if rng is not None else random
        self._batches = []

    def set_batch_size(self, batch_size):
        self.batch_size = max(1, int(batch_size))

    def _refill(self):
        if not self._buckets:
            raise ValueError("No buckets left to sample.")
        bs = max(1, int(self.batch_size))
        batches = []
        for size in sorted(self._buckets.keys()):
            shuffled = list(self._buckets[size])
            self._rng.shuffle(shuffled)
            for i in range(0, len(shuffled), bs):
                batches.append((size, shuffled[i:i + bs]))
        self._rng.shuffle(batches)
        self._batches = batches

    def next_batch(self, batch_size=None):
        if batch_size is not None:
            self.set_batch_size(batch_size)
        if not self._batches:
            self._refill()
        return self._batches.pop()

    def drop_bucket(self, size):
        self._buckets.pop(size, None)
        self._batches = [batch for batch in self._batches if batch[0] != size]
        if not self._buckets:
            raise ValueError("No buckets left to sample.")

    def __len__(self):
        return sum(len(items) for items in self._buckets.values())

    def __bool__(self):
        return bool(self._buckets)


class FlatEpochSampler:
    def __init__(self, entries, rng=None):
        items = list(entries)
        if not items:
            raise ValueError("FlatEpochSampler requires at least one entry.")
        if all(isinstance(item, (str, os.PathLike)) for item in items):
            items.sort(key=os.fspath)
        elif all(isinstance(item, dict) and isinstance(item.get("name"), str) for item in items):
            items.sort(key=lambda item: item["name"])
        self._entries = items
        self._rng = rng if rng is not None else random
        self._queue = []

    def _refill(self):
        shuffled = list(self._entries)
        self._rng.shuffle(shuffled)
        self._queue = shuffled

    def next_item(self):
        if not self._queue:
            self._refill()
        return self._queue.pop()

    def __len__(self):
        return len(self._entries)

    def __bool__(self):
        return bool(self._entries)
