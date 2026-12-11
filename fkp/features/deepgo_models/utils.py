"""
Utility functions from DeepGO repository.

Adapted to avoid external dependencies like DGL.
"""

import math
from collections import Counter, deque

BIOLOGICAL_PROCESS = "GO:0008150"
MOLECULAR_FUNCTION = "GO:0003674"
CELLULAR_COMPONENT = "GO:0005575"
HAS_FUNCTION = "http://mowl.borg/has_function"

FUNC_DICT = {
    "cc": CELLULAR_COMPONENT,
    "mf": MOLECULAR_FUNCTION,
    "bp": BIOLOGICAL_PROCESS,
}

NAMESPACES = {
    "cc": "cellular_component",
    "mf": "molecular_function",
    "bp": "biological_process",
}


def load_normal_forms(go_file: str, terms_dict: dict[str, int]):
    """Parse and load normalized ontology axioms file.

    Parameters
    ----------
    go_file
        Path to a file with normal forms.
    terms_dict
        Dictionary with GO classes that are predicted.

    Returns
    -------
    nf1, nf2, nf3, nf4
        Normal form axiom lists.
    relations
        Dictionary mapping relation IDs to indices.
    zclasses
        Dictionary mapping zero-shot class IDs to indices.
    """
    nf1 = []
    nf2 = []
    nf3 = []
    nf4 = []
    relations = {}
    zclasses = {}

    def get_index(go_id):
        if go_id in terms_dict:
            index = terms_dict[go_id]
        elif go_id in zclasses:
            index = zclasses[go_id]
        else:
            zclasses[go_id] = len(terms_dict) + len(zclasses)
            index = zclasses[go_id]
        return index

    def get_rel_index(rel_id):
        if rel_id not in relations:
            relations[rel_id] = len(relations)
        return relations[rel_id]

    with open(go_file) as f:
        for line in f:
            line = line.strip().replace("_", ":")
            if line.find("SubClassOf") == -1:
                continue
            left, right = line.split(" SubClassOf ")
            # C SubClassOf D
            if len(left) == 10 and len(right) == 10:
                go1, go2 = left, right
                nf1.append((get_index(go1), get_index(go2)))
            elif left.find("and") != -1:  # C and D SubClassOf E
                go1, go2 = left.split(" and ")
                go3 = right
                nf2.append((get_index(go1), get_index(go2), get_index(go3)))
            elif left.find("some") != -1:  # R some C SubClassOf D
                rel, go1 = left.split(" some ")
                go2 = right
                nf3.append((get_rel_index(rel), get_index(go1), get_index(go2)))
            elif right.find("some") != -1:  # C SubClassOf R some D
                go1 = left
                rel, go2 = right.split(" some ")
                nf4.append((get_index(go1), get_rel_index(rel), get_index(go2)))

    return nf1, nf2, nf3, nf4, relations, zclasses


class Ontology:
    """Gene Ontology loader and accessor."""

    def __init__(self, filename: str = "data/go.obo", with_rels: bool = False):
        self.ont = self.load(filename, with_rels)
        self.ic = None
        self.ic_norm = 0.0
        self.ancestors = {}

    def has_term(self, term_id: str) -> bool:
        return term_id in self.ont

    def get_term(self, term_id: str) -> dict | None:
        if self.has_term(term_id):
            return self.ont[term_id]
        return None

    def calculate_ic(self, annots):
        """Calculate information content for GO terms."""
        cnt = Counter()
        for x in annots:
            cnt.update(x)
        self.ic = {}
        for go_id, n in cnt.items():
            parents = self.get_parents(go_id)
            if len(parents) == 0:
                min_n = n
            else:
                min_n = min([cnt[x] for x in parents])

            self.ic[go_id] = math.log2(min_n / n)
            self.ic_norm = max(self.ic_norm, self.ic[go_id])

    def get_ic(self, go_id: str) -> float:
        if self.ic is None:
            raise RuntimeError("Not yet calculated")
        if go_id not in self.ic:
            return 0.0
        return self.ic[go_id]

    def get_norm_ic(self, go_id: str) -> float:
        return self.get_ic(go_id) / self.ic_norm

    def load(self, filename: str, with_rels: bool) -> dict:
        """Load GO ontology from OBO file."""
        ont = {}
        obj = None
        with open(filename) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line == "[Term]":
                    if obj is not None:
                        ont[obj["id"]] = obj
                    obj = {}
                    obj["is_a"] = []
                    obj["part_of"] = []
                    obj["regulates"] = []
                    obj["alt_ids"] = []
                    obj["is_obsolete"] = False
                    continue
                elif line == "[Typedef]":
                    if obj is not None:
                        ont[obj["id"]] = obj
                    obj = None
                else:
                    if obj is None:
                        continue
                    l_split = line.split(": ")
                    if l_split[0] == "id":
                        obj["id"] = l_split[1]
                    elif l_split[0] == "alt_id":
                        obj["alt_ids"].append(l_split[1])
                    elif l_split[0] == "namespace":
                        obj["namespace"] = l_split[1]
                    elif l_split[0] == "is_a":
                        obj["is_a"].append(l_split[1].split(" ! ")[0])
                    elif with_rels and l_split[0] == "relationship":
                        it = l_split[1].split()
                        # add all types of relationships
                        obj["is_a"].append(it[1])
                    elif l_split[0] == "name":
                        obj["name"] = l_split[1]
                    elif l_split[0] == "is_obsolete" and l_split[1] == "true":
                        obj["is_obsolete"] = True
            if obj is not None:
                ont[obj["id"]] = obj
        for term_id in list(ont.keys()):
            for t_id in ont[term_id]["alt_ids"]:
                ont[t_id] = ont[term_id]
            if ont[term_id]["is_obsolete"]:
                del ont[term_id]
        for term_id, val in ont.items():
            if "children" not in val:
                val["children"] = set()
            for p_id in val["is_a"]:
                if p_id in ont:
                    if "children" not in ont[p_id]:
                        ont[p_id]["children"] = set()
                    ont[p_id]["children"].add(term_id)

        return ont

    def get_ancestors(self, term_id: str) -> set[str]:
        """Get all ancestor terms for a given GO term."""
        if term_id not in self.ont:
            return set()
        if term_id in self.ancestors:
            return self.ancestors[term_id]
        term_set = set()
        q = deque()
        q.append(term_id)
        while len(q) > 0:
            t_id = q.popleft()
            if t_id not in term_set:
                term_set.add(t_id)
                for parent_id in self.ont[t_id]["is_a"]:
                    if parent_id in self.ont:
                        q.append(parent_id)
        self.ancestors[term_id] = term_set
        return term_set

    def get_prop_terms(self, terms) -> set[str]:
        """Get propagated terms including all ancestors."""
        prop_terms = set()
        for term_id in terms:
            prop_terms |= self.get_ancestors(term_id)
        return prop_terms

    def get_parents(self, term_id: str) -> set[str]:
        """Get immediate parent terms."""
        if term_id not in self.ont:
            return set()
        term_set = set()
        for parent_id in self.ont[term_id]["is_a"]:
            if parent_id in self.ont:
                term_set.add(parent_id)
        return term_set

    def get_namespace_terms(self, namespace: str) -> set[str]:
        """Get all terms in a given namespace."""
        terms = set()
        for go_id, obj in self.ont.items():
            if obj["namespace"] == namespace:
                terms.add(go_id)
        return terms

    def get_namespace(self, term_id: str) -> str:
        return self.ont[term_id]["namespace"]

    def get_term_set(self, term_id: str) -> set[str]:
        """Get all descendant terms for a given GO term."""
        if term_id not in self.ont:
            return set()
        term_set = set()
        q = deque()
        q.append(term_id)
        while len(q) > 0:
            t_id = q.popleft()
            if t_id not in term_set:
                term_set.add(t_id)
                for ch_id in self.ont[t_id]["children"]:
                    q.append(ch_id)
        return term_set
