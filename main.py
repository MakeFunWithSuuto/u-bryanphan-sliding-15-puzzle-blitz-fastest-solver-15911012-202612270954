import gc
import os

# Disable cyclic GC: the solver creates no reference cycles and runs short per-case processes.
gc.disable()

# Disjoint 5-5-5 additive pattern database groups (asymmetric under main-diagonal reflection):
#   Group 0: {1, 2, 3, 4, 6}
#   Group 1: {5, 9, 10, 13, 14}
#   Group 2: {7, 8, 11, 12, 15}
# Each table is direct-indexed by 5 x 4-bit tile positions (16^5 = 1,048,576 bytes).
# Main-diagonal reflection provides a second independent admissible 5-5-5 lower bound
# using the exact same three tables.

GROUPS = (
    (1, 2, 3, 4, 6),
    (5, 9, 10, 13, 14),
    (7, 8, 11, 12, 15),
)

MIR_POS = tuple(((p & 3) << 2) | (p >> 2) for p in range(16))
MIR_TILE = tuple(
    [0] + [(((t - 1) & 3) << 2) + ((t - 1) >> 2) + 1 for t in range(1, 16)]
)

ADJ = tuple(
    tuple(
        ((r + dr) << 2) | (c + dc)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        if 0 <= r + dr < 4 and 0 <= c + dc < 4
    )
    for p in range(16)
    for r, c in ((p >> 2, p & 3),)
)

MD_LUT = tuple(
    tuple(
        0 if t == 0 else abs((p >> 2) - ((t - 1) >> 2)) + abs((p & 3) - ((t - 1) & 3))
        for p in range(16)
    )
    for t in range(16)
)

GOAL_ROW = tuple(-1 if t == 0 else (t - 1) >> 2 for t in range(16))
GOAL_COL = tuple(-1 if t == 0 else (t - 1) & 3 for t in range(16))


def _linear_conflict_md(board):
    md = 0
    for p, t in enumerate(board):
        if t:
            md += MD_LUT[t][p]
    if md == 0:
        return 0
    lc = 0
    for r in range(4):
        base = r << 2
        m = -1
        for c in range(4):
            t = board[base + c]
            if t and GOAL_ROW[t] == r:
                gc_ = GOAL_COL[t]
                if gc_ > m:
                    m = gc_
                else:
                    lc += 2
    for c in range(4):
        m = -1
        for r in range(4):
            t = board[(r << 2) + c]
            if t and GOAL_COL[t] == c:
                gr_ = GOAL_ROW[t]
                if gr_ > m:
                    m = gr_
                else:
                    lc += 2
    return md + lc


def solve_easy_exact(cells, node_budget=5000):
    """Exact IDA* with Manhattan + linear conflict for shallow boards.
    Returns proven optimal move count if solved within node_budget, else -1.
    """
    board = list(cells)
    md0 = 0
    b0 = 0
    for p, t in enumerate(board):
        if t:
            md0 += MD_LUT[t][p]
        else:
            b0 = p
    if md0 == 0:
        return 0
    h0 = _linear_conflict_md(board)
    if h0 > 26:
        return -1

    nodes = 0
    adj = ADJ
    md_lut = MD_LUT

    def dfs(b, pb, md, rem):
        nonlocal nodes
        nodes += 1
        if nodes > node_budget:
            return 2  # budget exceeded
        nrem = rem - 1
        for nb in adj[b]:
            if nb == pb:
                continue
            t = board[nb]
            nmd = md + md_lut[t][b] - md_lut[t][nb]
            if nmd == 0:
                return 1
            if nmd > nrem:
                continue
            board[b] = t
            board[nb] = 0
            res = dfs(nb, b, nmd, nrem)
            board[nb] = t
            board[b] = 0
            if res:
                return res
        return 0

    for limit in range(h0, 28, 2):
        res = dfs(b0, -1, md0, limit)
        if res == 1:
            return limit
        if res == 2:
            return -1
    return -1


def _build_move_tables():
    go = [0] * 16
    so = [0] * 16
    gm = [0] * 16
    sm = [0] * 16
    for gi, grp in enumerate(GROUPS):
        for slot, tile in enumerate(grp):
            sh = (4 - slot) * 4
            go[tile] = gi
            so[tile] = sh
            mt = MIR_TILE[tile]
            gm[mt] = gi
            sm[mt] = sh

    moves_bp = [None] * 544
    for b in range(16):
        b4 = b * 4
        mb = MIR_POS[b]
        all_moves = []
        for nb in ADJ[b]:
            nb4 = nb * 4
            d = b - nb
            md = mb - MIR_POS[nb]
            nbp = (nb << 5) | b
            row = [None] + [
                (
                    (t << nb4) ^ (t << b4),
                    go[t],
                    d << so[t],
                    gm[t],
                    md << sm[t],
                )
                for t in range(1, 16)
            ]
            all_moves.append((nb, nbp, nb4, tuple(row)))
        moves_bp[(b << 5) | 16] = tuple((nbp, nb4, row) for _, nbp, nb4, row in all_moves)
        for pb in range(16):
            moves_bp[(b << 5) | pb] = tuple(
                (nbp, nb4, row) for nb, nbp, nb4, row in all_moves if nb != pb
            )
    return moves_bp


def load_pdbs():
    import binascii
    import zlib

    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, "pdb.txt"), "rb") as f:
        raw = zlib.decompress(binascii.a2b_base64(f.read()))
    n = 1 << 20
    return raw[:n], raw[n : 2 * n], raw[2 * n : 3 * n]


def solve_board_pdb(cells, pdbs, moves_bp):
    p0, p1, p2 = pdbs
    board = 0
    pos = [0] * 16
    for p, t in enumerate(cells):
        board |= t << (p * 4)
        pos[t] = p

    b0 = pos[0]
    mp = MIR_POS
    i0 = (pos[1] << 16) | (pos[2] << 12) | (pos[3] << 8) | (pos[4] << 4) | pos[6]
    i1 = (pos[5] << 16) | (pos[9] << 12) | (pos[10] << 8) | (pos[13] << 4) | pos[14]
    i2 = (pos[7] << 16) | (pos[8] << 12) | (pos[11] << 8) | (pos[12] << 4) | pos[15]
    m0 = (
        (mp[pos[1]] << 16)
        | (mp[pos[5]] << 12)
        | (mp[pos[9]] << 8)
        | (mp[pos[13]] << 4)
        | mp[pos[6]]
    )
    m1 = (
        (mp[pos[2]] << 16)
        | (mp[pos[3]] << 12)
        | (mp[pos[7]] << 8)
        | (mp[pos[4]] << 4)
        | mp[pos[8]]
    )
    m2 = (
        (mp[pos[10]] << 16)
        | (mp[pos[14]] << 12)
        | (mp[pos[11]] << 8)
        | (mp[pos[15]] << 4)
        | mp[pos[12]]
    )

    v0 = p0[i0]
    v1 = p1[i1]
    v2 = p2[i2]
    ho = v0 + v1 + v2
    if ho == 0:
        return 0
    u0 = p0[m0]
    u1 = p1[m1]
    u2 = p2[m2]
    hm = u0 + u1 + u2
    h0 = ho if ho >= hm else hm

    # Exact f-contour DFS-A* over all solvable depths (God's number for 15-puzzle is 80).
    # Buckets are allocated lazily per f-layer to avoid allocating unused high-f rows.
    max_f = 80
    buckets = [None] * (max_f + 4)
    buckets[h0] = [[] for _ in range(h0 + 1)]
    buckets[h0][0].append((board, (b0 << 5) | 16, i0, i1, i2, m0, m1, m2))
    best_g = {}
    best_g_get = best_g.get
    cur_f = 0
    bf2 = None

    def push_far(nf, ng, item):
        if nf <= max_f:
            layer = buckets[nf]
            if layer is None:
                layer = [[] for _ in range(nf + 1)]
                buckets[nf] = layer
            layer[ng].append(item)

    def dfs(brd, bp, g, x0, x1, x2, y0, y1, y2, v0, v1, v2, u0, u1, u2, ho, hm):
        ng = g + 1
        rem = cur_f - ng
        bf2_app = bf2[ng].append
        for nbp, nb4, row in moves_bp[bp]:
            bx, go, d_o, gm, d_m = row[(brd >> nb4) & 15]
            if go == 0:
                nx0 = x0 + d_o
                nv0 = p0[nx0]
                nho = ho - v0 + nv0
                nx1 = x1
                nx2 = x2
                nv1 = v1
                nv2 = v2
            elif go == 1:
                nx1 = x1 + d_o
                nv1 = p1[nx1]
                nho = ho - v1 + nv1
                nx0 = x0
                nx2 = x2
                nv0 = v0
                nv2 = v2
            else:
                nx2 = x2 + d_o
                nv2 = p2[nx2]
                nho = ho - v2 + nv2
                nx0 = x0
                nx1 = x1
                nv0 = v0
                nv1 = v1

            if nho == 0:
                return True

            if gm == 0:
                ny0 = y0 + d_m
                ny1 = y1
                ny2 = y2
                if nho > rem:
                    if nho == rem + 2:
                        bf2_app((brd ^ bx, nbp, nx0, nx1, nx2, ny0, ny1, ny2))
                    else:
                        push_far(ng + nho, ng, (brd ^ bx, nbp, nx0, nx1, nx2, ny0, ny1, ny2))
                    continue
                nu0 = p0[ny0]
                nhm = hm - u0 + nu0
                nu1 = u1
                nu2 = u2
            elif gm == 1:
                ny0 = y0
                ny1 = y1 + d_m
                ny2 = y2
                if nho > rem:
                    if nho == rem + 2:
                        bf2_app((brd ^ bx, nbp, nx0, nx1, nx2, ny0, ny1, ny2))
                    else:
                        push_far(ng + nho, ng, (brd ^ bx, nbp, nx0, nx1, nx2, ny0, ny1, ny2))
                    continue
                nu1 = p1[ny1]
                nhm = hm - u1 + nu1
                nu0 = u0
                nu2 = u2
            else:
                ny0 = y0
                ny1 = y1
                ny2 = y2 + d_m
                if nho > rem:
                    if nho == rem + 2:
                        bf2_app((brd ^ bx, nbp, nx0, nx1, nx2, ny0, ny1, ny2))
                    else:
                        push_far(ng + nho, ng, (brd ^ bx, nbp, nx0, nx1, nx2, ny0, ny1, ny2))
                    continue
                nu2 = p2[ny2]
                nhm = hm - u2 + nu2
                nu0 = u0
                nu1 = u1

            nbrd = brd ^ bx
            if nhm > rem:
                if nhm == rem + 2:
                    bf2_app((nbrd, nbp, nx0, nx1, nx2, ny0, ny1, ny2))
                else:
                    push_far(ng + nhm, ng, (nbrd, nbp, nx0, nx1, nx2, ny0, ny1, ny2))
                continue

            if best_g_get(nbrd, 99) <= ng:
                continue
            best_g[nbrd] = ng
            if dfs(
                nbrd,
                nbp,
                ng,
                nx0,
                nx1,
                nx2,
                ny0,
                ny1,
                ny2,
                nv0,
                nv1,
                nv2,
                nu0,
                nu1,
                nu2,
                nho,
                nhm,
            ):
                return True
        return False

    for f in range(h0, max_f + 1, 2):
        bf = buckets[f]
        if bf is None:
            continue
        cur_f = f
        nf2 = f + 2
        bf2 = buckets[nf2]
        if bf2 is None:
            bf2 = [[] for _ in range(nf2 + 1)]
            buckets[nf2] = bf2
        for g in range(f, -1, -1):
            stk = bf[g]
            while stk:
                brd, bp, x0, x1, x2, y0, y1, y2 = stk.pop()
                if best_g_get(brd, 99) <= g:
                    continue
                v0 = p0[x0]
                v1 = p1[x1]
                v2 = p2[x2]
                u0 = p0[y0]
                u1 = p1[y1]
                u2 = p2[y2]
                ho = v0 + v1 + v2
                hm = u0 + u1 + u2
                nh = ho if ho >= hm else hm
                if g + nh > f:
                    push_far(g + nh, g, (brd, bp, x0, x1, x2, y0, y1, y2))
                    continue
                best_g[brd] = g
                if dfs(
                    brd, bp, g, x0, x1, x2, y0, y1, y2, v0, v1, v2, u0, u1, u2, ho, hm
                ):
                    return f
        buckets[f] = None
    raise RuntimeError("No solution found")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    entries = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not entries:
        return
    in_name = entries[0]
    in_path = os.path.join(in_dir, in_name)
    out_path = os.path.join(out_dir, in_name[:-3] + ".out")

    with open(in_path, "r", encoding="utf-8") as f:
        nums = [int(x) for x in f.read().split()]

    pdbs = None
    moves_bp = None
    answers = []
    for offset in range(0, len(nums), 16):
        board = nums[offset : offset + 16]
        ans = solve_easy_exact(board)
        if ans < 0:
            if pdbs is None:
                pdbs = load_pdbs()
                moves_bp = _build_move_tables()
            ans = solve_board_pdb(board, pdbs, moves_bp)
        answers.append(str(ans))

    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
