"""Three-tier expert store for batch-1 MoE decoding: VRAM slots (A), pinned host slots (B), blob file (C).

- Exclusive tiers: an expert is in at most one of A, B. A device table addr[l, e] holds the byte address of
  the expert (VRAM or pinned host; the fused kernel reads pinned host memory zero-copy) or 0 if it is only
  in the file.
- File reads: one contiguous blob per expert (blob size is a multiple of 4096), read straight into a pinned
  B slot by a thread pool. direct=True bypasses the OS cache (FILE_FLAG_NO_BUFFERING on Windows, O_DIRECT on
  Linux, F_NOCACHE on macOS) so the RAM budget is honoured exactly; direct=False lets the OS page cache act
  as an extra tier.
- Scores: frequency with exponential decay, implemented with growing increments (score += g^t) so no
  per-token decay loop is needed; ordering is identical to decaying every score by 1/g per token.
"""
import torch

from pockettitan.core.blobio import SYS, BlobFile  # noqa: F401  (moved to the backend-free core; re-exported)
from pockettitan.core.heap import LazyMinHeap  # noqa: F401


class PinnedSlots:
    """n slots of `size` bytes of host memory, allocated in chunks, each slot 4096-byte aligned (direct I/O).
    pinned=True: page-locked (needed when the GPU reads the slots zero-copy; Windows limits the total to
    ~10 GB on a 32 GB machine). pinned=False: ordinary pageable memory (slots only read by the CPU)."""

    def __init__(self, n, size, chunk=64, pinned=True):
        self.n, self.size, self.chunk, self.chunks, self.addr, self.base = n, size, chunk, [], [], []
        for i in range(0, n, chunk):
            m = min(chunk, n - i)
            t = torch.empty(m * size + 4096, dtype=torch.uint8, pin_memory=pinned)
            off = (-t.data_ptr()) % 4096
            self.chunks.append(t)
            self.base.append(off)
            self.addr += [t.data_ptr() + off + j * size for j in range(m)]

    def view(self, s):
        c, j = divmod(s, self.chunk)
        o = self.base[c] + j * self.size
        return self.chunks[c][o:o + self.size]
