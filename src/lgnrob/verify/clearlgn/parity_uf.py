"""
PART 2.4 -- contraction bookkeeping. THE MAIN CORRECTNESS RISK.

When Theorem 8(b) certifies that a gate is a wire (z_g = z_a) or an inverter
(z_g = 1 - z_a), the gate disappears and every consumer of g must be rewired
to a. Contractions CHAIN: a's own gate may itself have been contracted, and
inverters flip polarity, so a chain of two inverters is the identity. Get
this wrong and the model still builds, still solves, and returns a
PLAUSIBLE BUT WRONG distance -- there is no crash to notice.

So this is not done with a substitution pass. It is a union-find with
parity: every node carries a pointer to a representative plus a parity bit
(0 = same polarity, 1 = inverted), and path compression accumulates parity
by XOR. Every predecessor reference is resolved through this structure at
the moment the model is emitted, so no stale reference can survive.

Constants are handled by the same structure. A gate certified constant is
recorded as a constant AT ITS ROOT, so a node aliased (possibly through an
inversion) to a node that later turns out constant resolves to the correctly
complemented constant, not to a dangling variable.

    resolve(node) -> ("const", v)          the node is certified constant v
                  -> ("var", root, parity) the node equals root XOR parity

Invariants, all asserted:
  * a node is only ever aliased to a node with a SMALLER id, so the
    parent forest points strictly backwards along the topological order and
    cannot cycle (Algorithm 1 processes layers in order, and a gate is only
    ever contracted onto one of its own predecessors);
  * a node is aliased at most once;
  * a root that is marked constant is never subsequently aliased.
"""


class ParityUnionFind:
    """A forest with XOR-accumulating path compression, plus constants.

    `n` is the total number of nodes (input bits + gates); ids are the
    global GateNet node ids, so a predecessor reference can be resolved
    directly without any translation table.
    """

    __slots__ = ("_parent", "_parity", "_const", "_depth", "_chained_inversions", "n")

    def __init__(self, n):
        self.n = n
        self._parent = list(range(n))
        self._parity = [0] * n
        self._const = {}
        # Nodes contracted onto a source that was ITSELF already inverted --
        # the only place the XOR accumulation can be got wrong. Note this is
        # NOT the same as "a deep chain whose final parity is odd": a depth-2
        # chain built from an inverting hop onto a NON-inverted source has odd
        # final parity but exercises no accumulation at all. Getting that
        # distinction wrong makes a mutation test look flaky when it is
        # actually measuring the wrong population.
        self._chained_inversions = 0
        # SEMANTIC chain depth: how many contraction hops separate a node from
        # the surviving node (or input bit) it ultimately stands for. Tracked
        # explicitly because it is NOT visible in the parent array: set_alias
        # resolves its source eagerly, so every parent pointer goes straight to
        # a root and the array is always flat. A chain of three contractions
        # with mixed polarity is exactly the case a polarity bug survives, so
        # "did chains of depth >= 2 actually occur in this run" has to be
        # answerable -- see Reduction.chain_depth_histogram.
        self._depth = [0] * n

    # -- queries -----------------------------------------------------------

    def find(self, node):
        """(root, parity) with `node == root XOR parity`. Iterative, with
        two-pass path compression -- recursion would blow the stack on a
        deep chain, and a deep chain is exactly what a long run of
        contracted gates produces."""
        root = node
        parity = 0
        while self._parent[root] != root:
            parity ^= self._parity[root]
            root = self._parent[root]
        # Second pass: repoint everything on the path directly at the root,
        # accumulating each node's own parity RELATIVE TO THE ROOT.
        cur = node
        cur_parity = parity
        while self._parent[cur] != cur:
            nxt = self._parent[cur]
            nxt_parity = cur_parity ^ self._parity[cur]
            self._parent[cur] = root
            self._parity[cur] = cur_parity
            cur, cur_parity = nxt, nxt_parity
        return root, parity

    def resolve(self, node):
        """("const", v) or ("var", root, parity) -- what a model builder
        should emit for a reference to `node`."""
        root, parity = self.find(node)
        if root in self._const:
            return ("const", self._const[root] ^ parity)
        return ("var", root, parity)

    def is_const(self, node):
        return self.resolve(node)[0] == "const"

    def is_alias(self, node):
        """True iff `node` has been contracted away (constant or aliased)."""
        kind = self.resolve(node)
        return kind[0] == "const" or kind[1] != node

    # -- updates -----------------------------------------------------------

    def set_alias(self, node, src, parity):
        """Declare `node == src XOR parity`, i.e. contract `node` onto `src`.

        `src` may itself be aliased or constant; it is resolved first, so
        the forest stays shallow and a double inversion collapses to the
        identity immediately (parity 1 XOR parity 1 = 0) rather than being
        rediscovered at resolve time.
        """
        assert node < self.n and src < self.n
        assert src < node, (
            f"contraction must point BACKWARDS along the topological order "
            f"(node {node} -> {src}); a forward or self reference would create "
            f"a cycle and silently produce an unconstrained variable"
        )
        assert self._parent[node] == node and node not in self._const, (
            f"node {node} was already contracted -- a gate is classified once"
        )
        # Depth is taken from the ORIGINAL source, before resolution: that is
        # the semantic chain, which eager resolution then flattens.
        self._depth[node] = self._depth[src] + 1
        resolved = self.resolve(src)
        if resolved[0] == "const":
            self._const[node] = resolved[1] ^ parity
            return
        _, root, src_parity = resolved
        if src_parity:
            self._chained_inversions += 1
        self._parent[node] = root
        self._parity[node] = parity ^ src_parity

    def set_const(self, node, value):
        """Declare `node == value`. Applied to a node that is still its own
        root (a gate is classified exactly once, before anything downstream
        can reference it)."""
        assert value in (0, 1), value
        root, parity = self.find(node)
        assert root == node, (
            f"node {node} is aliased to {root}; a constant must be recorded at "
            f"the root, or a reference through the alias would resolve to a "
            f"variable that no longer exists"
        )
        assert node not in self._const or self._const[node] == (value ^ parity)
        self._const[node] = value ^ parity

    # -- introspection (instrumentation / tests) --------------------------

    def chain_depth(self, node):
        """Number of contraction hops between `node` and what it stands for.
        0 for an input bit or a surviving gate."""
        return self._depth[node]

    def n_chained_inversions(self):
        """How many contractions in this run landed on an already-inverted
        source, i.e. how many times the XOR accumulation actually had to do
        something. If this is 0, a test cannot claim to have exercised it."""
        return self._chained_inversions

    def constants(self):
        return dict(self._const)

    def n_constants(self):
        return len(self._const)

    def n_aliased(self):
        return sum(1 for i in range(self.n)
                   if self._parent[i] != i and i not in self._const)
