"""Pack a TinyStories uint16 token stream into story-aware causal training blocks."""

from array import array

import numpy as np
import torch


EOS_ID = 50256
IGNORE_INDEX = -100


class StoryBlocks:
    """Pack adjacent stories in source order; shuffle the resulting blocks each epoch.

    A block of width n starting at s uses ids[s:s+n] as its inputs and
    ids[s+1:s+n+1] as its labels. Lookahead across block boundaries preserves
    every next-token target, including the final EOS. Attention within a block
    spans its packed stories. Only padding labels are ignored.
    """

    def __init__(self, path, length, seed, *, pad_to_context=False):
        if length < 1:
            raise ValueError("Block length must be positive")
        self.ids = np.memmap(path, mode="r", dtype="<u2")
        self.targets = len(self.ids) - 1
        if self.targets < 1 or self.ids[-1] != EOS_ID:
            raise ValueError("Expected at least two token IDs and a terminal TinyStories EOS")
        self.length = length
        self.seed = seed
        # Reusing one CUDA allocation shape avoids WDDM spilling dynamic activations to host RAM.
        self.pad_to_context = pad_to_context

        # Scan the memory map in chunks to bound temporary storage. Each EOS
        # closes one source story. Store only the packed widths, never the corpus.
        widths = array("q")
        story_start = pending = stories = long_stories = 0
        for offset in range(0, len(self.ids), 4 << 20):
            chunk = self.ids[offset:offset + (4 << 20)]
            for eos in (np.flatnonzero(chunk == EOS_ID) + offset).tolist():
                body_length = eos - story_start
                stories += 1
                long_stories += body_length > length
                # The terminal EOS is a target only; earlier EOS tokens are also inputs.
                story_width = min(eos + 1, self.targets) - story_start
                story_start = eos + 1
                if pending + story_width > length:
                    if pending:
                        widths.append(pending)
                    pending = 0
                # Start a long story on a fresh block. A body of exactly 'length'
                # stays intact and uses its EOS as the full block's lookahead.
                while story_width > length:
                    widths.append(length)
                    story_width -= length
                pending += story_width
        if pending:
            widths.append(pending)

        self.lengths = np.frombuffer(widths, dtype=np.int64)
        self.size = len(self.lengths)
        self.starts = np.empty(self.size, dtype=np.int64)
        self.starts[0] = 0
        np.cumsum(self.lengths[:-1], out=self.starts[1:])
        if int(self.starts[-1] + self.lengths[-1]) != self.targets:
            raise RuntimeError("Packed blocks do not cover the training targets")
        self.stats = {
            "stories": stories,
            "stories_with_body_over_context": long_stories,
            "stories_with_body_within_context": stories - long_stories,
            "blocks": self.size,
            "targets": self.targets,
            "context_length": length,
            "full_width_blocks": int(np.count_nonzero(self.lengths == length)),
            "mean_block_length": self.targets / self.size,
            "full_width_utilization": self.targets / (self.size * length),
        }

    def order(self, epoch):
        return np.random.default_rng(self.seed + epoch).permutation(self.size)

    def count(self, block_ids):
        return int(self.lengths[block_ids].sum())

    def batches(self, block_ids, micro_batch, device):
        """Yield right-padded input IDs and labels; only real target positions incur loss."""
        if micro_batch < 1:
            raise ValueError("Microbatch size must be positive")
        for first in range(0, len(block_ids), micro_batch):
            group = block_ids[first:first + micro_batch]
            lengths = self.lengths[group]
            width = self.length if self.pad_to_context else int(lengths.max())
            inputs = np.full((len(group), width), EOS_ID, dtype=np.int64)
            labels = np.full((len(group), width), IGNORE_INDEX, dtype=np.int64)
            for i, (start, count) in enumerate(zip(self.starts[group], lengths)):
                row = self.ids[start:start + count + 1]
                inputs[i, :count] = row[:-1]
                labels[i, :count] = row[1:]
            yield torch.from_numpy(inputs).to(device), torch.from_numpy(labels).to(device)
