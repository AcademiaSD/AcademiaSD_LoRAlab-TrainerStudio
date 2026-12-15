import os
import random
import zlib

_MASK64 = 0xFFFFFFFFFFFFFFFF


def _epoch_seed(seed, epoch):
    z = ((int(seed) & _MASK64) ^ (((int(epoch) + 1) * 0x9E3779B97F4A7C15) & _MASK64)) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


class BucketEpochSampler:
    def __init__(self, buckets, batch_size=1, rng=None, seed=None, pad_last=True):
        self._buckets = {}
        for size in sorted(buckets.keys()):
            items = list(buckets[size])
            if items:
                self._buckets[size] = sorted(items)
        if not self._buckets:
            raise ValueError("BucketEpochSampler requires at least one non-empty bucket.")
        self.batch_size = max(1, int(batch_size))
        self.pad_last = bool(pad_last)
        self._rng = rng if rng is not None else random
        self._seed = int(seed) if (seed is not None and rng is None and int(seed) > 0) else None
        self._batches = []
        self._cursor = 0
        self._cached_epoch = None
        self._cached_bs = None
        self._cached_batches = []

    def set_batch_size(self, batch_size):
        bs = max(1, int(batch_size))
        if bs != self.batch_size:
            self.batch_size = bs
            self._cached_epoch = None
            self._cached_bs = None
            self._cached_batches = []

    def _epoch_len(self):
        bs = max(1, int(self.batch_size))
        return sum((len(items) + bs - 1) // bs for items in self._buckets.values())

    def epoch_of(self, step):
        # Época a la que pertenece un paso (contado desde 0), con el tamaño de batch actual.
        return max(0, int(step)) // self._epoch_len()

    def _build_epoch(self, rng):
        if not self._buckets:
            raise ValueError("No buckets left to sample.")
        bs = max(1, int(self.batch_size))
        batches = []
        for size in sorted(self._buckets.keys()):
            shuffled = list(self._buckets[size])
            rng.shuffle(shuffled)
            for i in range(0, len(shuffled), bs):
                chunk = shuffled[i:i + bs]
                if self.pad_last and 0 < len(chunk) < bs and len(shuffled) > len(chunk):
                    target = min(bs, len(shuffled))
                    need = target - len(chunk)
                    if need > 0:
                        others = shuffled[:-len(chunk)]
                        chunk = chunk + others[:need]
                batches.append((size, chunk))
        rng.shuffle(batches)
        return batches

    def _refill(self):
        self._batches = self._build_epoch(self._rng)

    def next_batch(self, batch_size=None, step=None):
        if batch_size is not None:
            self.set_batch_size(batch_size)
        if self._seed is not None:
            if not self._buckets:
                raise ValueError("No buckets left to sample.")
            bs = max(1, int(self.batch_size))
            idx = self._cursor if step is None else max(0, int(step))
            self._cursor = idx + 1
            epoch, pos = divmod(idx, self._epoch_len())
            if self._cached_epoch != epoch or self._cached_bs != bs:
                self._cached_batches = self._build_epoch(random.Random(_epoch_seed(self._seed, epoch)))
                self._cached_epoch = epoch
                self._cached_bs = bs
            size, names = self._cached_batches[pos]
            return size, list(names)
        if not self._batches:
            self._refill()
        return self._batches.pop()

    def drop_bucket(self, size):
        self._buckets.pop(size, None)
        self._batches = [batch for batch in self._batches if batch[0] != size]
        self._cached_epoch = None
        self._cached_bs = None
        self._cached_batches = []
        if not self._buckets:
            raise ValueError("No buckets left to sample.")

    def __len__(self):
        return sum(len(items) for items in self._buckets.values())

    def __bool__(self):
        return bool(self._buckets)


class FlatEpochSampler:
    def __init__(self, entries, rng=None, seed=None):
        items = list(entries)
        if not items:
            raise ValueError("FlatEpochSampler requires at least one entry.")
        if all(isinstance(item, (str, os.PathLike)) for item in items):
            items.sort(key=os.fspath)
        elif all(isinstance(item, dict) and isinstance(item.get("name"), str) for item in items):
            items.sort(key=lambda item: item["name"])
        self._entries = items
        self._rng = rng if rng is not None else random
        self._seed = int(seed) if (seed is not None and rng is None and int(seed) > 0) else None
        self._queue = []
        self._cursor = 0
        self._cached_epoch = None
        self._cached_items = []

    def _build_epoch(self, rng):
        shuffled = list(self._entries)
        rng.shuffle(shuffled)
        return shuffled

    def _refill(self):
        self._queue = self._build_epoch(self._rng)

    def next_item(self, step=None):
        if self._seed is not None:
            idx = self._cursor if step is None else max(0, int(step))
            self._cursor = idx + 1
            epoch, pos = divmod(idx, len(self._entries))
            if self._cached_epoch != epoch:
                self._cached_items = self._build_epoch(random.Random(_epoch_seed(self._seed, epoch)))
                self._cached_epoch = epoch
            return self._cached_items[pos]
        if not self._queue:
            self._refill()
        return self._queue.pop()

    def __len__(self):
        return len(self._entries)

    def __bool__(self):
        return bool(self._entries)


def sigma_band(seed, name, epoch, bands=3, start_epochs=0, start_band=0):
    """Franja de ruido de una imagen en una época (issue 108).

    Cada imagen recorre todas las franjas, en orden aleatorio, una vez cada `bands` épocas: así no
    le tocan tres sigmas altos o tres bajos seguidos. Depende solo de (seed, imagen, época), y por
    eso reanudar da las mismas franjas sin guardar nada.

    Con start_epochs > 0, las primeras épocas usan todas la franja start_band (0 = la de menos
    ruido) y la rotación empieza después.
    """
    bands = max(1, int(bands))
    epoch = max(0, int(epoch))
    start_epochs = max(0, int(start_epochs or 0))
    if epoch < start_epochs:
        return min(max(0, int(start_band or 0)), bands - 1)
    cycle, pos = divmod(epoch - start_epochs, bands)
    order = list(range(bands))
    key = zlib.crc32(os.fspath(name).encode("utf-8"))
    random.Random(_epoch_seed((int(seed) & _MASK64) ^ (key << 32), cycle)).shuffle(order)
    return order[pos]
