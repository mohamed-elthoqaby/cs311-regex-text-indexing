"""
CS311 Individual Final Project — Phase 2
Student: Mohamed Atef Ali | ID: 24030142

Paper: "Text Indexing for Regular Expression Matching"
Authors: Daniel Gibney & Sharma V. Thankachan (Algorithms, MDPI, 2021, 14(5), 133)
DOI: https://doi.org/10.3390/a14050133

How to run in VS Code:
    Open this file and click the Run (▶) button at the top right,
    OR run `python regex_indexing.py` in the VS Code terminal.

What this single file does (5 simple parts):
    Part 1: Parse a regular expression into a Parse Tree + simplify (p*)* = p*
    Part 2: Build Solution Graphs for leaves, OR (|), Concat (.), and Star (*)
    Part 3: Precompute small patterns (size <= tau) as Boolean Reachability Matrices
    Part 4: Query matches via BFS on G (end positions) and G^R (start positions)
    Part 5: Independent Thompson NFA baseline to verify 100% match equivalence
"""

from collections import deque
from dataclasses import dataclass, field


# ==============================================================================
# PART 1: REGEX PARSER & PARSE TREE (Section 1.1 & Section 3.2 Star Contraction)
# ==============================================================================

@dataclass(frozen=True)
class Node:
    """One node in the regular expression parse tree."""
    kind: str                  # 'SYM', 'EPS', 'EMPTY', 'OR', 'CONCAT', 'STAR'
    value: str = ""            # character for 'SYM'
    left: "Node | None" = None
    right: "Node | None" = None

    def size(self) -> int:
        """Count total vertices |p| in the parse tree."""
        total = 1
        if self.left:
            total += self.left.size()
        if self.right:
            total += self.right.size()
        return total

    def key(self) -> str:
        """Unique string key used to look up precomputed subtrees in the index."""
        if self.kind == "SYM":
            return self.value
        if self.kind == "EPS":
            return "@"
        if self.kind == "EMPTY":
            return "#"
        if self.kind == "STAR":
            return f"({self.left.key()})*"
        if self.kind == "CONCAT":
            return f"({self.left.key()}.{self.right.key()})"
        if self.kind == "OR":
            return f"({self.left.key()}|{self.right.key()})"
        raise ValueError(f"Unknown node kind: {self.kind}")


def contract_stars(node: Node) -> Node:
    """Apply (p*)* = p* so nested stars do not inflate the parse tree (Sec 3.2)."""
    if node.kind in ("SYM", "EPS", "EMPTY"):
        return node
    if node.kind == "STAR":
        child = contract_stars(node.left)
        return child if child.kind == "STAR" else Node("STAR", left=child)
    return Node(node.kind, left=contract_stars(node.left), right=contract_stars(node.right))


def parse_regex(pattern: str) -> Node:
    """
    Parse a regex string into a star-contracted parse tree.
    Syntax: letters/digits, '|' (OR), '.' or juxtaposition (Concat),
            '*' (Star), '@' (epsilon / empty string), '#' (empty set).
    """
    # Step 1: Clean spaces and normalize symbols
    s = pattern.replace(" ", "").replace("◦", ".").replace("ε", "@").replace("∅", "#")
    if not s:
        return Node("EPS")

    # Step 2: Insert explicit '.' where concatenation is implicit (e.g., "ab" -> "a.b")
    explicit = []
    for i, ch in enumerate(s):
        explicit.append(ch)
        if i + 1 < len(s):
            nxt = s[i + 1]
            if (ch.isalnum() or ch in ")*@#") and (nxt.isalnum() or nxt in "(@#"):
                explicit.append(".")
    expr = "".join(explicit)
    pos = [0]  # mutable index for recursive descent

    def parse_or() -> Node:
        node = parse_concat()
        while pos[0] < len(expr) and expr[pos[0]] == "|":
            pos[0] += 1
            node = Node("OR", left=node, right=parse_concat())
        return node

    def parse_concat() -> Node:
        node = parse_star()
        while pos[0] < len(expr) and expr[pos[0]] == ".":
            pos[0] += 1
            node = Node("CONCAT", left=node, right=parse_star())
        return node

    def parse_star() -> Node:
        node = parse_atom()
        while pos[0] < len(expr) and expr[pos[0]] == "*":
            pos[0] += 1
            node = Node("STAR", left=node)
        return node

    def parse_atom() -> Node:
        ch = expr[pos[0]]
        if ch == "(":
            pos[0] += 1
            node = parse_or()
            pos[0] += 1  # consume ')'
            return node
        pos[0] += 1
        if ch == "@":
            return Node("EPS")
        if ch == "#":
            return Node("EMPTY")
        return Node("SYM", value=ch)

    return contract_stars(parse_or())


# ==============================================================================
# PART 2: SOLUTION GRAPHS — MERGING RULES (Section 3.1 & Lemma 3)
# ==============================================================================

@dataclass
class SolutionGraph:
    """
    Directed graph G with start layer V1 and end layer V2 (each of size |T|+1).
    A path from V1[i] to V2[j] exists iff substring T[i:j] matches pattern p.
    """
    text_len: int
    start: list[int]
    end: list[int]
    adj: dict[int, list[int]] = field(default_factory=dict)


def new_layer(count: int, next_id: list[int], adj: dict[int, list[int]]) -> list[int]:
    """Allocate `count` fresh vertex IDs and add them to adjacency list `adj`."""
    layer = list(range(next_id[0], next_id[0] + count))
    next_id[0] += count
    for v in layer:
        adj[v] = []
    return layer


def build_leaf_graph(text: str, node: Node, next_id: list[int]) -> SolutionGraph:
    """Build Solution Graph for a single symbol, epsilon (@), or empty set (#)."""
    n = len(text)
    adj: dict[int, list[int]] = {}
    v1 = new_layer(n + 1, next_id, adj)
    v2 = new_layer(n + 1, next_id, adj)

    if node.kind == "EPS":
        for i in range(n + 1):
            adj[v1[i]].append(v2[i])            # empty match at every boundary
    elif node.kind == "SYM":
        for i, ch in enumerate(text):
            if ch == node.value:
                adj[v1[i]].append(v2[i + 1])    # character match T[i] == symbol
    return SolutionGraph(n, v1, v2, adj)


def merge_or(g1: SolutionGraph, g2: SolutionGraph, next_id: list[int]) -> SolutionGraph:
    """OR operator (p1 | p2): create W1, W2 and route through G1 or G2."""
    n = g1.text_len
    adj = {**g1.adj, **g2.adj}
    w1 = new_layer(n + 1, next_id, adj)
    w2 = new_layer(n + 1, next_id, adj)
    for i in range(n + 1):
        adj[w1[i]].extend([g1.start[i], g2.start[i]])
        adj[g1.end[i]].append(w2[i])
        adj[g2.end[i]].append(w2[i])
    return SolutionGraph(n, w1, w2, adj)


def merge_concat(g1: SolutionGraph, g2: SolutionGraph) -> SolutionGraph:
    """Concatenation (p1 . p2): connect end of G1 directly to start of G2."""
    adj = {**g1.adj, **g2.adj}
    for i in range(g1.text_len + 1):
        adj[g1.end[i]].append(g2.start[i])
    return SolutionGraph(g1.text_len, g1.start, g2.end, adj)


def merge_star(g1: SolutionGraph, next_id: list[int]) -> SolutionGraph:
    """Kleene Star (p1*): add skip edges (0 repeats) and loop-back edges."""
    n = g1.text_len
    adj = dict(g1.adj)
    w1 = new_layer(n + 1, next_id, adj)
    w2 = new_layer(n + 1, next_id, adj)
    for i in range(n + 1):
        adj[w1[i]].append(w2[i])         # 0 repetitions (skip)
        adj[w1[i]].append(g1.start[i])   # enter p1
        adj[g1.end[i]].append(w2[i])     # exit p1
        adj[g1.end[i]].append(g1.start[i])  # loop back for more repetitions
    return SolutionGraph(n, w1, w2, adj)


def build_solution_graph(text: str, root: Node, index: dict | None = None, tau: int = 0) -> tuple[SolutionGraph, int]:
    """
    Build the Solution Graph bottom-up.
    If `index` is provided, any subtree of size <= tau is replaced immediately
    with its precomputed Boolean reachability matrix (Section 3.3).
    """
    next_id = [0]
    hits = [0]

    def build(node: Node) -> SolutionGraph:
        # Use precomputed matrix if available
        if index is not None and node.size() <= tau and node.key() in index:
            hits[0] += 1
            matrix = index[node.key()]
            size = len(matrix)
            adj: dict[int, list[int]] = {}
            v1 = new_layer(size, next_id, adj)
            v2 = new_layer(size, next_id, adj)
            for i in range(size):
                for j in range(size):
                    if matrix[i][j]:
                        adj[v1[i]].append(v2[j])
            return SolutionGraph(size - 1, v1, v2, adj)

        if node.kind in ("SYM", "EPS", "EMPTY"):
            return build_leaf_graph(text, node, next_id)
        if node.kind == "OR":
            return merge_or(build(node.left), build(node.right), next_id)
        if node.kind == "CONCAT":
            return merge_concat(build(node.left), build(node.right))
        if node.kind == "STAR":
            return merge_star(build(node.left), next_id)
        raise ValueError(f"Unknown node kind: {node.kind}")

    return build(root), hits[0]


# ==============================================================================
# PART 3: PRECOMPUTED TEXT INDEX (Section 3.2 — Small Subtree Boolean Matrices)
# ==============================================================================

def compute_reachability_matrix(graph: SolutionGraph) -> list[list[int]]:
    """Compute (|T|+1) x (|T|+1) matrix M where M[i][j] = 1 iff V1[i] reaches V2[j]."""
    size = graph.text_len + 1
    end_idx = {v: i for i, v in enumerate(graph.end)}
    matrix = [[0] * size for _ in range(size)]

    for i, start_v in enumerate(graph.start):
        visited = {start_v}
        q = deque([start_v])
        while q:
            u = q.popleft()
            if u in end_idx:
                matrix[i][end_idx[u]] = 1
            for nxt in graph.adj[u]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
    return matrix


def build_text_index(text: str, alphabet: list[str], tau: int = 2) -> dict[str, list[list[int]]]:
    """
    Precompute Boolean reachability matrices for all small regex parse trees
    of size <= tau over `alphabet` (Section 3.2).
    """
    by_size: dict[int, list[Node]] = {s: [] for s in range(1, tau + 1)}
    trees: dict[str, Node] = {}

    def add_tree(node: Node) -> None:
        node = contract_stars(node)
        sz = node.size()
        if sz <= tau and node.key() not in trees:
            trees[node.key()] = node
            by_size[sz].append(node)

    # Size 1: leaves
    for ch in sorted(set(alphabet)):
        add_tree(Node("SYM", value=ch))
    add_tree(Node("EPS"))
    add_tree(Node("EMPTY"))

    # Sizes 2..tau: combine smaller trees using *, |, and concat
    for sz in range(2, tau + 1):
        for child in by_size[sz - 1]:
            if child.kind != "STAR":
                add_tree(Node("STAR", left=child))
        for left_sz in range(1, sz - 1):
            right_sz = sz - 1 - left_sz
            for left_n in by_size[left_sz]:
                for right_n in by_size[right_sz]:
                    add_tree(Node("OR", left=left_n, right=right_n))
                    add_tree(Node("CONCAT", left=left_n, right=right_n))

    # Store each small pattern's reachability matrix
    index: dict[str, list[list[int]]] = {}
    for k, tree in trees.items():
        sg, _ = build_solution_graph(text, tree)
        index[k] = compute_reachability_matrix(sg)
    return index


# ==============================================================================
# PART 4: QUERYING VIA BFS ON G AND REVERSED GRAPH G^R (Section 3.4, Figure 4)
# ==============================================================================

def query_graph(graph: SolutionGraph) -> tuple[bool, list[int], list[int]]:
    """
    Find existential match, all start positions, and all end positions:
      - Forward BFS from all start vertices V1 -> reachable V2 (ending positions).
      - Reverse graph G^R + BFS from all V2 -> reachable V1 (starting positions).
    """
    # 1. Forward BFS on G
    visited_fwd = set(graph.start)
    q = deque(graph.start)
    while q:
        u = q.popleft()
        for nxt in graph.adj[u]:
            if nxt not in visited_fwd:
                visited_fwd.add(nxt)
                q.append(nxt)
    ends = [i for i, v in enumerate(graph.end) if v in visited_fwd]

    # 2. Reverse BFS on G^R
    rev_adj: dict[int, list[int]] = {v: [] for v in graph.adj}
    for u, nbrs in graph.adj.items():
        for w in nbrs:
            rev_adj[w].append(u)

    visited_rev = set(graph.end)
    q = deque(graph.end)
    while q:
        u = q.popleft()
        for prev in rev_adj[u]:
            if prev not in visited_rev:
                visited_rev.add(prev)
                q.append(prev)
    starts = [i for i, v in enumerate(graph.start) if v in visited_rev]

    return (len(ends) > 0), starts, ends


# ==============================================================================
# PART 5: THOMPSON (1968) NFA BASELINE FOR VERIFICATION
# ==============================================================================

def thompson_match(text: str, pattern: str) -> tuple[bool, list[int], list[int]]:
    """
    Build Thompson's NFA for `pattern` and simulate it on all substrings of `text`.
    Used as ground truth to verify our Solution Graph & Text Index are 100% exact.
    """
    root = parse_regex(pattern)
    trans: dict[int, list[tuple[str | None, int]]] = {}
    nxt_state = [0]

    def state() -> int:
        s = nxt_state[0]
        nxt_state[0] += 1
        trans[s] = []
        return s

    def build_nfa(node: Node) -> tuple[int, int]:
        if node.kind == "EMPTY":
            return state(), state()
        if node.kind == "EPS":
            s, t = state(), state()
            trans[s].append((None, t))
            return s, t
        if node.kind == "SYM":
            s, t = state(), state()
            trans[s].append((node.value, t))
            return s, t
        if node.kind == "CONCAT":
            s1, t1 = build_nfa(node.left)
            s2, t2 = build_nfa(node.right)
            trans[t1].append((None, s2))
            return s1, t2
        if node.kind == "OR":
            s, t = state(), state()
            s1, t1 = build_nfa(node.left)
            s2, t2 = build_nfa(node.right)
            trans[s].extend([(None, s1), (None, s2)])
            trans[t1].append((None, t))
            trans[t2].append((None, t))
            return s, t
        if node.kind == "STAR":
            s, t = state(), state()
            s1, t1 = build_nfa(node.left)
            trans[s].extend([(None, s1), (None, t)])
            trans[t1].extend([(None, s1), (None, t)])
            return s, t
        raise ValueError(node.kind)

    start_s, accept_s = build_nfa(root)

    def eps_closure(states: set[int]) -> set[int]:
        stack = list(states)
        closure = set(states)
        while stack:
            u = stack.pop()
            for sym, v in trans[u]:
                if sym is None and v not in closure:
                    closure.add(v)
                    stack.append(v)
        return closure

    starts, ends = set(), set()
    for i in range(len(text) + 1):
        curr = eps_closure({start_s})
        if accept_s in curr:
            starts.add(i)
            ends.add(i)
        for j in range(i, len(text)):
            moved = {v for u in curr for sym, v in trans[u] if sym == text[j]}
            curr = eps_closure(moved)
            if not curr:
                break
            if accept_s in curr:
                starts.add(i)
                ends.add(j + 1)

    return (len(ends) > 0), sorted(starts), sorted(ends)


# ==============================================================================
# DEMO & AUTOMATED TESTS (Click Run ▶ in VS Code!)
# ==============================================================================

def run_demo_and_tests() -> None:
    print("=" * 72)
    print("CS311 Phase 2: Text Indexing for Regular Expression Matching")
    print("Paper: Gibney & Thankachan (Algorithms, MDPI, 2021, 14(5), 133)")
    print("=" * 72)

    # 1. Paper's exact example from Figures 1–3: T = "aabbab"
    text = "aabbab"
    tau = 3
    index = build_text_index(text, alphabet=["a", "b"], tau=tau)
    print(f"\nText T = '{text}' (|T| = {len(text)}) | Precomputed {len(index)} matrices for tau = {tau}\n")

    test_patterns = [
        "(a.b*)|(b.a*)",  # Exact example from Figures 1–3 in the paper
        "a.b",            # Concatenation
        "(a|b).b.a",      # Restricted regex (OR + Concat only)
        "(a*)*",          # Star contraction: (a*)* -> a*
        "b.b.b",          # No match
        "@",              # Empty string (epsilon)
        "#",              # Empty set (no match)
    ]

    print(f"{'Pattern':<16} | {'Match':<5} | {'Starts':<21} | {'Ends':<21} | {'Hits':<4} | {'Check'}")
    print("-" * 82)

    for pat in test_patterns:
        root = parse_regex(pat)
        # Unindexed Solution Graph
        sg_plain, _ = build_solution_graph(text, root)
        p_ex, p_st, p_en = query_graph(sg_plain)

        # Indexed Solution Graph (tau = 3)
        sg_idx, hits = build_solution_graph(text, root, index=index, tau=tau)
        i_ex, i_st, i_en = query_graph(sg_idx)

        # Thompson NFA ground truth
        t_ex, t_st, t_en = thompson_match(text, pat)

        assert (p_ex, p_st, p_en) == (i_ex, i_st, i_en) == (t_ex, t_st, t_en), f"Mismatch on {pat}!"
        print(f"{pat:<16} | {str(i_ex):<5} | {str(i_st):<21} | {str(i_en):<21} | {hits:<4} | PASS")

    # 2. Show graph size reduction on a larger pattern
    long_text = "ababbabaabbbabaa"
    long_pat = "((a.b)|(b.a)).(a*|b*).((a.b)|(b.b))"
    root_long = parse_regex(long_pat)
    idx_long = build_text_index(long_text, alphabet=["a", "b"], tau=3)

    sg_u, _ = build_solution_graph(long_text, root_long)
    sg_i, hits_long = build_solution_graph(long_text, root_long, index=idx_long, tau=3)
    res_u = query_graph(sg_u)
    res_i = query_graph(sg_i)
    res_t = thompson_match(long_text, long_pat)
    assert res_u == res_i == res_t

    u_edges = sum(len(v) for v in sg_u.adj.values())
    i_edges = sum(len(v) for v in sg_i.adj.values())

    print("\nLarger Query Comparison:")
    print(f"  Text T = '{long_text}' (|T|={len(long_text)}), Pattern = '{long_pat}' (|p|={root_long.size()})")
    print(f"  Unindexed Solution Graph : {len(sg_u.adj)} vertices, {u_edges} edges")
    print(f"  Indexed (tau=3)          : {len(sg_i.adj)} vertices, {i_edges} edges ({hits_long} precomputed hits)")
    print("  All assertions & equivalence checks vs. Thompson NFA: PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    run_demo_and_tests()
