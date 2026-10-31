"""Build domain compositions from assembled domains."""

import typing as t
from collections import abc
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from random import sample

import polars as pl
from lXtractor.chain import ChainSequence
from lXtractor.core.segment import Segment, resolve_overlaps
from lXtractor.ext import PyHMMer
from lXtractor.util import apply
from loguru import logger
from more_itertools.recipes import consume
from toolz import merge, dissoc, curry


def parse_tmh_predictions(path: Path) -> pl.DataFrame:
    """Parse and normalize tm predictions so they look like the rest of domain annotations."""
    return (
        pl.read_csv(path)
        .rename(
            {
                "source_file": "PathName",
                "domain_type": "DomainName",
                "start": "DomainStart",
                "end": "DomainEnd",
                "protein_id": "ParentID",
            }
        )
        .filter(pl.col("tmhmm_predicted") & pl.col("phobius_predicted"))
        .with_columns(
            pl.col("ParentID").str.split("|").list.get(0).alias("ParentName"),
            pl.lit("tm").alias("DomainCategory"),
            pl.col("PathName").str.strip_suffix(".fasta"),
            pl.concat_str(
                pl.col("DomainName"),
                pl.lit("|"),
                pl.col("DomainStart"),
                pl.lit("-"),
                pl.col("DomainEnd"),
                pl.lit("<-("),
                pl.col("ParentID"),
                pl.lit(")"),
            ).alias("DomainID"),
        )
        .select(
            "PathName",
            "ParentID",
            "ParentName",
            "DomainID",
            "DomainName",
            "DomainCategory",
            "DomainStart",
            "DomainEnd",
        )
    )


def prepare_psk_predictions(base_path: Path) -> pl.DataFrame:
    files = base_path.glob("*.csv")
    files = filter(lambda x: x.stat().st_size > 1, files)

    return (
        pl.concat(
            pl.read_csv(p).with_columns(pl.lit(p.parent.name).alias("PathName")) for p in files
        )
        .with_columns(pl.col("label").eq(1).alias("is_psk"))
        .select("ParentID", "HitID", "is_psk")
        .rename({"HitID": "DomainID"})
    )


def iter_segments(df: pl.DataFrame) -> abc.Iterator[Segment]:
    for row in df.iter_rows(named=True):
        s = Segment(
            row["DomainStart"],
            row["DomainEnd"],
            row["DomainName"],
            meta={
                "category": row["DomainCategory"],
                "score": row["DomainScore"],
                "cov_hmm": row["DomainHmmCov"],
                "is_psk": row["is_psk"],
            },
        )
        if row.get("DomainSeq"):
            s.add_seq("seq1", row["DomainSeq"])
        yield s


@dataclass
class CategorizedDomains:
    pk_domains: list[Segment]
    other_domains: list[Segment]
    fam_pk_plants: list[Segment]
    fam_pk_animals: list[Segment]
    fam_non_pk: list[Segment]
    other: list[Segment]

    @classmethod
    def build(
        cls,
        segments: abc.Iterable[Segment],
        cat_pk_fam_plant: str = "plants_pkfam",
        cat_pk_fam_animal: str = "kincore_pkfam",
        cat_fam_generic: str = "pfam_family",
        pk_valid_names: abc.Sequence[str] = ("PSKD",),
        allowed_domain_cats: abc.Sequence[str] = ("pfam_domain", "pfam_motif"),
        value_fn: abc.Callable[[Segment], float] = lambda x: x.meta["score"],
    ) -> t.Self:
        non_categorized, tm_domains = [], []
        pk_domains, other_domains, fam_pk_plants, fam_pk_animals, fam_non_pk = [], [], [], [], []
        containers = {
            cat_pk_fam_animal: fam_pk_animals,
            cat_pk_fam_plant: fam_pk_plants,
            cat_fam_generic: fam_non_pk,
            "tm": tm_domains,
        }
        for s in segments:
            if s.name in pk_valid_names:
                pk_domains.append(s)
                continue
            cat = s.meta["category"]
            if cat in allowed_domain_cats:
                other_domains.append(s)
                continue
            cont = containers.get(cat, non_categorized)
            cont.append(s)

        pk_domains = list(resolve_overlaps(pk_domains, value_fn=value_fn))

        # Select those that don't overlap with PK domains
        other_domains = [x for x in other_domains if not any_overlaps(x, pk_domains)]
        tm_domains = [x for x in tm_domains if not any_overlaps(x, pk_domains)]

        # Resolve overlaps among scored domains
        other_domains = list(resolve_overlaps(other_domains, value_fn=value_fn))
        # Resolve non-overlapping other domains and tm by cumulative length
        other_domains = list(resolve_overlaps(other_domains + tm_domains))

        return cls(
            pk_domains, other_domains, fam_pk_plants, fam_pk_animals, fam_non_pk, non_categorized
        )

    @property
    def beta_fingers(self) -> list[Segment]:
        return list(filter(lambda x: "finger" in x.meta["category"], self.other))

    def iter_all(self, with_other: bool = False) -> abc.Iterator[Segment]:
        yield from chain(
            self.pk_domains,
            self.other_domains,
            self.fam_pk_plants,
            self.fam_pk_animals,
            self.fam_non_pk,
            self.other if with_other else [],
        )

    def to_df(self) -> pl.DataFrame:
        def to_row(s: Segment) -> dict[str, str | int]:
            return {
                "DomainName": s.name,
                "DomainStart": s.start,
                "DomainEnd": s.end,
                "DomainCategory": s.meta["category"],
                "DomainScore": s.meta["score"],
                "DomainHmmCov": s.meta["cov_hmm"],
            }

        return pl.DataFrame(map(to_row, self.iter_all()))


@dataclass
class Hit:
    domain: Segment
    family: Segment | None
    tag: str = ""

    def fmt(
        self,
        with_fam: bool = False,
        with_boundaries: bool = False,
    ) -> str:
        base = f"{self.domain.name}{self.tag}"

        if with_fam:
            if self.family is not None:
                base += f"--{self.family.name}"

        if with_boundaries:
            base = f"{self.domain.start}__{base}__{self.domain.end}"

        return f"<{base}>"


@dataclass
class PkHit:
    domain: Segment
    family: Segment | None
    beta_finger: Segment | None
    triad: str
    tag: str = ""
    fam_tag: str = ""
    finger_tag: str = "+"

    def fmt(
        self,
        with_fam: bool = False,
        allow_unk: bool = False,
        with_beta_finger: bool = False,
        with_boundaries: bool = False,
    ) -> str:
        base = f"{self.domain.name}{self.tag}"
        if with_beta_finger and self.beta_finger is not None:
            base += self.finger_tag

        if with_fam:
            if self.family is not None:
                base += f"--{self.family.name}{self.fam_tag}"
            else:
                if allow_unk:
                    base += f"--Unk"

        if with_boundaries:
            base = f"{self.domain.start}__{base}__{self.domain.end}"

        return f"<{base}>"


def any_overlaps(s: Segment, s_with: list[Segment]) -> bool:
    return any(s.overlaps(x) for x in s_with)


def max_overlap(
    s: Segment,
    s_with: list[Segment],
    value_fn: abc.Callable[[Segment], float] = lambda x: x.meta["score"],
    threshold: float = 0.5,
) -> Segment | None:
    """Find overlap of s that maximizes a value function and covers at least `threshold` of s"""
    overlaps = list(
        filter(lambda x: x.overlaps(s) and len(x.overlap_with(s)) / len(x) >= threshold, s_with)
    )
    if overlaps:
        return max(overlaps, key=value_fn)
    return None


def pull_triad(s: Segment, pf00069: PyHMMer) -> str:
    cs = ChainSequence.from_string(str(s["seq1"]), s.start, s.end)
    consume(pf00069.annotate(cs, new_map_name="PK"))
    triad = {30: "X", 123: "X", 141: "X"}
    for ch in cs.children:
        m = ch.get_map("PK", "seq1")
        for k in triad.keys():
            if k in m and m[k] is not None:
                triad[k] = m[k]
    return "".join(triad.values())


def process_pk_hits(
    domains: CategorizedDomains,
    pf00069: PyHMMer,
    value_fn: abc.Callable[[Segment], float] = lambda x: x.meta["score"],
    threshold_fam: float = 0.5,
    threshold_beta_finger: float = 0.0,
) -> abc.Iterator[PkHit]:

    for s in domains.pk_domains:

        beta_finger = max_overlap(s, domains.beta_fingers, value_fn, threshold_beta_finger)
        ov_fam = max_overlap(s, domains.fam_pk_plants, value_fn, threshold_fam)
        fam_tag = ""
        if ov_fam is None:
            ov_fam = max_overlap(s, domains.fam_pk_animals, value_fn, threshold_fam)
            if ov_fam is not None:
                fam_tag = "*"
        tag = "*" if s.meta["is_psk"] else ""

        yield PkHit(s, ov_fam, beta_finger, pull_triad(s, pf00069), tag=tag, fam_tag=fam_tag)


def process_non_pk_hits(
    domains: CategorizedDomains,
    value_fn: abc.Callable[[Segment], float] = lambda x: x.meta["score"],
    threshold_fam: float = 0.5,
    skip_nonoverlapping_families: bool = False,
) -> abc.Iterator[Hit]:

    for s in domains.other_domains:
        ov_fam = max_overlap(s, domains.fam_non_pk, value_fn, threshold_fam)
        yield Hit(s, ov_fam)

    if not skip_nonoverlapping_families:
        fam_non_pk = list(resolve_overlaps(domains.fam_non_pk, value_fn))
        others = domains.pk_domains + domains.other_domains
        for s in fam_non_pk:
            if not any_overlaps(s, others):
                yield Hit(s, None, tag="^")


def strip_pskd_num(col: str) -> pl.Expr:
    return pl.col(col).str.replace(r"PSKD_\d+", "PSKD")


def prepare_df(
    base_path: Path, tm_path: Path, beta_finger_path: Path, psk_pred_base: Path
) -> pl.DataFrame:
    df = pl.read_csv(base_path).with_columns(
        strip_pskd_num("DomainID"), strip_pskd_num("DomainName")
    )
    uq_parents = set(df["ParentID"].unique().to_list())
    df_tm = parse_tmh_predictions(tm_path)
    df_psk = prepare_psk_predictions(psk_pred_base).with_columns(strip_pskd_num("DomainID"))
    df_bf = pl.read_csv(beta_finger_path).drop("ParentID_PSKD")

    uq_parents_tm = set(df_tm["ParentID"].unique().to_list())
    uq_parents_bf = set(df_bf["ParentID"].unique().to_list())
    uq_parents_psk = set(df_psk["ParentID"].unique().to_list())

    missing_tm = uq_parents_tm - uq_parents
    missing_bf = uq_parents_bf - uq_parents
    missing_psk = uq_parents_psk - uq_parents

    logger.info(
        f"Data assembly. Base: {len(df)}. Unique_parents: {len(uq_parents)}. "
        f"Tm: {len(df_tm)}. Beta-finger: {len(df_bf)}. "
        f"{len(missing_tm)} parents from tm missing in base: "
        f"{sample(list(missing_tm), min(len(missing_tm), 20))}. "
        f"{len(missing_bf)} parents from beta-fingers missing in base: "
        f"{sample(list(missing_bf), min(len(missing_bf), 20))}. "
        f"{len(missing_psk)} parents from PSK predictions missing in base: "
        f"{sample(list(missing_psk), min(len(missing_psk), 20))}."
    )

    # df = df.with_columns(pl.col("DomainID").str.replace(r"PSKD_\d+", "PSKD"))
    df = df.join(df_psk, on=("ParentID", "DomainID"), how="left")

    df_missing = df.filter(pl.col("DomainID").str.contains("PSKD") & pl.col("is_psk").is_null())
    if len(df_missing) > 0:
        logger.warning(
            f"Missing PSK predictions for {len(df_missing)} annotated base domains: "
            f"{df_missing['DomainID'].head(30).to_list()}..."
        )

    df_tm = df_tm.filter(pl.col("ParentID").is_in(uq_parents)).join(
        df.select("ParentID", "Source", "Organism").unique(), on="ParentID", how="left"
    )
    df_bf = df_bf.filter(pl.col("ParentID").is_in(uq_parents))

    return pl.concat([df, df_tm, df_bf], how="diagonal").sort(
        "Source", "Organism", "ParentID", "DomainStart"
    )


def fmt_hit(hit: PkHit | Hit, fmt: t.Literal["full", "fam", "short"]) -> str:
    is_pskd = "PSKD" in hit.domain.name
    base_hit = {"with_fam": True, "with_boundaries": True}
    base_pk_hit = merge(base_hit, {"with_beta_finger": True, "allow_unk": is_pskd})

    if isinstance(hit, Hit):
        if fmt == "full":
            kw = base_hit
        elif fmt == "fam":
            kw = dissoc(base_hit, "with_boundaries")
        else:
            kw = {}
    else:
        if fmt == "full":
            kw = base_pk_hit
        elif fmt == "fam":
            kw = dissoc(base_pk_hit, "with_boundaries")
        else:
            kw = {}

    return hit.fmt(**kw)


def process_group(group: pl.DataFrame, pf00069: Path) -> pl.DataFrame:
    segments = list(iter_segments(group))
    pk_hmm = PyHMMer(pf00069)
    domains = CategorizedDomains.build(segments)

    if not domains:
        raise ValueError(f"Failed to build domains for an {len(group)}-sized group {group}")

    try:
        ddf = domains.to_df().select("DomainName", "DomainStart", "DomainEnd")
    except Exception as e:
        raise ValueError(
            f"Failed to build df from {domains} for an {len(group)}-sized group "
            f"{group.rows(named=True)}"
        ) from e
    group = group.join(ddf, how="inner", on=ddf.columns)

    hits: list[Hit | PkHit] = sorted(
        chain(process_pk_hits(domains, pk_hmm), process_non_pk_hits(domains)),
        key=lambda x: x.domain.start,
    )
    fmt_full = "-".join(map(curry(fmt_hit)(fmt="full"), hits))
    fmt_fam = "-".join(map(curry(fmt_hit)(fmt="fam"), hits))
    fmt_dom = "-".join(map(curry(fmt_hit)(fmt="short"), hits))

    triads = ",".join(x.triad for x in hits if isinstance(x, PkHit))

    return group.with_columns(
        pl.lit(fmt_full).alias("DomainCompositionFull"),
        pl.lit(fmt_fam).alias("DomainComposition"),
        pl.lit(fmt_dom).alias("DomainCompositionCleaned"),
        pl.lit(triads).alias("TriadsPF00069"),
    )


def build_compositions(df: pl.DataFrame, pf00069: Path, num_proc: int = 10) -> pl.DataFrame:

    groups = [gg for _, gg in df.group_by("ParentID")]
    ggs = pl.concat(
        apply(
            curry(process_group)(pf00069=pf00069),
            groups,
            verbose=True,
            num_proc=num_proc,
            desc="Done groups",
            use_joblib=True,
        )
    )
    return ggs
    # return df.group_by("Source", "Organism", "ParentID").map_groups(process_group)


if __name__ == "__main__":
    logger.add(Path("/home/edik/Projects/Toma/fkp-data/postprocessed_proteomes/compositions.log"))
    df_inp = prepare_df(
        base_path=Path(
            "/home/edik/Projects/Toma/fkp-data/postprocessed_proteomes/assembled_domains.csv"
        ),
        tm_path=Path(
            "/home/edik/Projects/Toma/fkp-data/proteomes_processed_additional_annotations/"
            "transmembrane_domains_v3.csv"
        ),
        beta_finger_path=Path(
            "/home/edik/Projects/Toma/fkp-data/proteomes_processed_additional_annotations/"
            "beta-fingers_filtered.csv"
        ),
        psk_pred_base=Path(
            "/home/edik/Projects/Toma/fkp-data/FKP-paper/proteomes_processed-predictions_130926/"
        ),
    )
    # logger.info(json.dumps(df_inp.head(100).to_dicts(), indent=2))
    pk_prof = Path("/home/edik/Projects/Toma/fkp-data/PF00069.hmm")
    build_compositions(df_inp, pk_prof, num_proc=20).write_csv(
        "/home/edik/Projects/Toma/fkp-data/postprocessed_proteomes/"
        "domain_compositions_from_assembled.csv"
    )
