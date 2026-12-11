"""Blockwise uniform rejection sampling for large Top-K training sets."""

import numpy as np


class UniformNegativeSampler:
    def __init__(self, user_count, item_count, clicked_set):
        self.item_count = item_count
        self.bit_values = (1 << np.arange(8)).astype(np.uint8)
        self.blocked = np.zeros((user_count, (item_count + 7) // 8), dtype=np.uint8)
        for user, items in clicked_set.items():
            if len(items) >= item_count - 1:
                raise ValueError(f'User {user} has no available negative item')
            positives = np.fromiter(items, dtype=np.int32, count=len(items))
            np.bitwise_or.at(self.blocked[user], positives // 8, self.bit_values[positives % 8])

    def fill(self, users, output):
        users = np.asarray(users, dtype=np.int32)
        for start in range(0, len(users), 32768):
            end = min(start + 32768, len(users))
            block = output[start:end]
            block[:] = np.random.randint(1, self.item_count, size=block.shape, dtype=np.int32)
            block_users = users[start:end, None]
            invalid = self.blocked[block_users, block // 8] & self.bit_values[block % 8] != 0
            row, column = np.nonzero(invalid)
            while len(row):
                replacements = np.random.randint(1, self.item_count, size=len(row), dtype=np.int32)
                block[row, column] = replacements
                rejected = (
                    self.blocked[block_users[row, 0], replacements // 8]
                    & self.bit_values[replacements % 8]
                ) != 0
                row, column = row[rejected], column[rejected]
