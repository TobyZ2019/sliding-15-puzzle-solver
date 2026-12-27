import sys
import heapq

# Manhattan distance MD[tile][pos]
MD = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    _gr, _gc = divmod(_t - 1, 4)
    for _p in range(16):
        _r, _c = divmod(_p, 4)
        MD[_t][_p] = abs(_r - _gr) + abs(_c - _gc)

# Neighbour positions of each blank position
NB = []
for _p in range(16):
    _r, _c = divmod(_p, 4)
    _ns = []
    if _r > 0:
        _ns.append(_p - 4)
    if _r < 3:
        _ns.append(_p + 4)
    if _c > 0:
        _ns.append(_p - 1)
    if _c < 3:
        _ns.append(_p + 1)
    NB.append(_ns)

_row_cache = {}
_col_cache = {}


def _line_extra(tiles, goal_line, axis):
    vals = []
    for t in tiles:
        if t:
            gr, gc = divmod(t - 1, 4)
            if axis == 0:
                if gr == goal_line:
                    vals.append(gc)
            elif gc == goal_line:
                vals.append(gr)
    e = 0
    for i in range(len(vals)):
        vi = vals[i]
        for j in range(i + 1, len(vals)):
            if vi > vals[j]:
                e += 2
    return e


def _row_extra(state, r):
    key = state[r * 4:r * 4 + 4]
    v = _row_cache.get((r, key))
    if v is None:
        v = _line_extra(key, r, 0)
        _row_cache[(r, key)] = v
    return v


def _col_extra(state, c):
    key = state[c::4]
    v = _col_cache.get((c, key))
    if v is None:
        v = _line_extra(key, c, 1)
        _col_cache[(c, key)] = v
    return v


def _lc(state):
    return (sum(_row_extra(state, r) for r in range(4))
            + sum(_col_extra(state, c) for c in range(4)))


def solve(board):
    start = bytes(board)
    blank = start.index(0)
    mh0 = sum(MD[t][p] for p, t in enumerate(start) if t)
    lc0 = _lc(start)
    # heap items: (f, -g, blank, state, manhattan, linear_conflict)
    heap = [(mh0 + lc0, 0, blank, start, mh0, lc0)]
    seen = {start: 0}
    md = MD
    nb = NB
    push = heapq.heappush
    pop = heapq.heappop
    while heap:
        f, neg_g, blank, state, mh, lc = pop(heap)
        g = -neg_g
        if g > seen.get(state, 999):
            continue
        if mh == 0:
            return g
        ba = bytearray(state)
        br, bc = divmod(blank, 4)
        for np_ in nb[blank]:
            t = ba[np_]
            ba[blank] = t
            ba[np_] = 0
            ns = bytes(ba)
            ng = g + 1
            if ng < seen.get(ns, 999):
                seen[ns] = ng
                nmh = mh + md[t][blank] - md[t][np_]
                # linear conflict changes only on affected lines
                nr, nc = divmod(np_, 4)
                if nr == br:  # horizontal move: two columns change
                    nlc = (lc - _col_extra(state, bc) - _col_extra(state, nc)
                           + _col_extra(ns, bc) + _col_extra(ns, nc))
                else:  # vertical move: two rows change
                    nlc = (lc - _row_extra(state, br) - _row_extra(state, nr)
                           + _row_extra(ns, br) + _row_extra(ns, nr))
                push(heap, (ng + nmh + nlc, -ng, np_, ns, nmh, nlc))
            ba[np_] = t
            ba[blank] = 0
    return -1


def main():
    data = sys.stdin.buffer.read().split()
    if len(data) < 16:
        return
    board = [int(x) for x in data[:16]]
    sys.stdout.write(str(solve(board)) + "\n")


if __name__ == "__main__":
    main()
