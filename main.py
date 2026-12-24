import sys
sys.setrecursionlimit(10000)

def solve_one(U, masks):
    full = (1 << U) - 1
    masks = list({m for m in masks if m})
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    masks.sort(key=lambda m: -m.bit_count())
    keep = []
    for m in masks:
        for k in keep:
            if m & ~k == 0:
                break
        else:
            keep.append(m)
    masks = keep
    M = len(masks)
    sizes = [m.bit_count() for m in masks]
    elem_sets = [[] for _ in range(U)]
    for i, m in enumerate(masks):
        mm = m
        while mm:
            b = mm & -mm
            elem_sets[b.bit_length() - 1].append(i)
            mm ^= b
    neigh = [0] * U
    for e in range(U):
        u = 0
        for i in elem_sets[e]:
            u |= masks[i]
        neigh[e] = u
    maxsize = sizes[0]

    # upper bound: randomized greedy + redundancy removal + 2-for-1 swaps
    best = M + 1
    seed = 1234567
    for variant in range(1):
        uncovered = full
        chosen = []
        while uncovered:
            bi = -1; bg = -1
            for i, m in enumerate(masks):
                g = (m & uncovered).bit_count()
                if not g:
                    continue
                if variant:
                    seed = (seed * 1103515245 + 12345) & 0x7fffffff
                    g = g * 16 + (seed % 13 if variant > 1 else (i * 7) % 11)
                if g > bg:
                    bg = g; bi = i
            chosen.append(bi)
            uncovered &= ~masks[bi]
        improved = True
        while improved:
            improved = False
            for idx in range(len(chosen) - 1, -1, -1):
                u = 0
                for j, c in enumerate(chosen):
                    if j != idx:
                        u |= masks[c]
                if u == full:
                    chosen.pop(idx); improved = True
            if len(chosen) >= 2:
                # try replace a pair by one set
                inset = set(chosen)
                for a in range(len(chosen)):
                    done = False
                    for b in range(a + 1, len(chosen)):
                        u = 0
                        for j, c in enumerate(chosen):
                            if j != a and j != b:
                                u |= masks[c]
                        need = full & ~u
                        for i, m in enumerate(masks):
                            if i not in inset and need & ~m == 0:
                                chosen = [c for j, c in enumerate(chosen) if j != a and j != b] + [i]
                                improved = True; done = True
                                break
                        if done:
                            break
                    if done:
                        break
        if len(chosen) < best:
            best = len(chosen)
        if variant == 0 and best <= (U + maxsize - 1) // maxsize:
            break

    memo = {}
    best_box = [best]

    def packing_lb(uncovered):
        cand = uncovered
        cnt = 0
        while cand:
            be = (cand & -cand).bit_length() - 1
            cnt += 1
            cand &= ~neigh[be]
        return cnt

    def dfs(uncovered, depth):
        if not uncovered:
            if depth < best_box[0]:
                best_box[0] = depth
            return
        if depth + 1 >= best_box[0]:
            return
        prev = memo.get(uncovered)
        if prev is not None and prev <= depth:
            return
        memo[uncovered] = depth
        bits = uncovered.bit_count()
        if depth + (bits + maxsize - 1) // maxsize >= best_box[0]:
            return
        lb = packing_lb(uncovered)
        if depth + lb >= best_box[0]:
            return
        mm = uncovered; be = -1; bc = 10 ** 9
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            c = len(elem_sets[e])
            if c < bc:
                bc = c; be = e
                if c <= 2:
                    break
            mm ^= b
        # candidate sets covering be, drop those dominated w.r.t. uncovered
        cands = []
        for i in elem_sets[be]:
            cands.append((masks[i] & uncovered, i))
        cands.sort(key=lambda x: -x[0].bit_count())
        filtered = []
        for cm, i in cands:
            for fm, _ in filtered:
                if cm & ~fm == 0:
                    break
            else:
                filtered.append((cm, i))
        for cm, i in filtered:
            dfs(uncovered & ~cm, depth + 1)

    dfs(full, 0)
    return best_box[0]

def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    it = iter(data)
    T = next(it)
    out = []
    for _ in range(T):
        U = next(it); M = next(it)
        masks = []
        for _ in range(M):
            k = next(it)
            m = 0
            for _ in range(k):
                m |= 1 << next(it)
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    sys.stdout.write("\n".join(out) + "\n")

if __name__ == "__main__":
    main()
