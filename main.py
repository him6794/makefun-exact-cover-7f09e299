#!/usr/bin/env python3
"""Exact cover: lexicographically smallest sorted row indices, or -1.

Greedy row-by-row: for rows in index order, take row i whenever it
fits the uncovered columns and the remaining columns are still
coverable by later rows (bitmask column-first search, memoized on
(row_start, remaining_mask)). Taking the earliest feasible row at
each step gives the lexicographically smallest ascending cover.
Stdlib only.
"""
import os
import sys
from bisect import bisect_left
from functools import lru_cache


def solve_instance(row_masks, num_cols):
    R = len(row_masks)
    col_rows = [[] for _ in range(num_cols)]
    for i, mask in enumerate(row_masks):
        m = mask
        while m:
            b = m & -m
            col_rows[b.bit_length() - 1].append(i)
            m ^= b
    full = (1 << num_cols) - 1
    row_pc = [m.bit_count() for m in row_masks]
    odd_rows = [i for i in range(R) if row_pc[i] & 1]

    _rm = row_masks; _cr = col_rows
    @lru_cache(maxsize=None)
    def feasible(start, rem):
        """Can `rem` (uncovered columns) be covered by rows >= start?"""
        if rem == 0:
            return True
        not_rem = ~rem
        _rm = row_masks; _cr = col_rows; _odd = odd_rows
        if rem.bit_count() & 1:
            # Covering an odd number of columns needs an odd-popcount row.
            for i in _odd[bisect_left(_odd, start):]:
                if _rm[i] & not_rem == 0:
                    break
            else:
                return False
        # Pick the uncovered column with fewest usable rows: count
        # first, build the candidate list only for the winning column.
        best_col = -1
        best_cnt = 1 << 30
        m = rem
        while m:
            b = m & -m
            c = b.bit_length() - 1
            m ^= b
            cnt = 0
            for i in _cr[c]:
                if i >= start and not (_rm[i] & not_rem):
                    cnt += 1
                    if cnt >= best_cnt:
                        break
            if cnt == 0:
                return False
            if cnt < best_cnt:
                best_cnt = cnt
                best_col = c
                if cnt == 1:
                    break
        best = [i for i in _cr[best_col]
                if i >= start and not (_rm[i] & not_rem)]
        _feas = feasible
        for i in best:
            if _feas(start, rem & ~_rm[i]):
                return True
        return False

    if not feasible(0, full):
        return None
    chosen = []
    covered = 0
    for i in range(R):
        if row_masks[i] & covered:
            continue
        if feasible(i + 1, full & ~covered & ~row_masks[i]):
            chosen.append(i)
            covered |= row_masks[i]
            if covered == full:
                return chosen
    return None


def solve_text(data):
    lines = data.split('\n')
    pos = 0
    while pos < len(lines) and not lines[pos].strip():
        pos += 1
    if pos >= len(lines):
        return ''
    t = int(lines[pos].strip())
    pos += 1
    out = []
    for _ in range(t):
        while pos < len(lines) and not lines[pos].strip():
            pos += 1
        R, C = map(int, lines[pos].split())
        pos += 1
        row_masks = []
        for _ in range(R):
            mask = 0
            if pos < len(lines) and lines[pos].strip():
                for x in lines[pos].split():
                    mask |= 1 << int(x)
            pos += 1
            row_masks.append(mask)
        sol = solve_instance(row_masks, C)
        out.append(' '.join(map(str, sol)) if sol is not None else '-1')
    return '\n'.join(out) + ('\n' if out else '')


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR') or '/input'
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR') or '/output'
    if os.path.isdir(in_dir):
        for name in sorted(x for x in os.listdir(in_dir) if x.endswith('.in')):
            with open(os.path.join(in_dir, name), 'rb') as fh:
                data = fh.read().decode()
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, name[:-3] + '.out'), 'w') as fh:
                fh.write(solve_text(data))
        return
    sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == '__main__':
    main()
