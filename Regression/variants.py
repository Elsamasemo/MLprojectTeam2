"""
H2 ADR regression - FEATURE VARIANTS
(one change at a time against the base data)

Each variant is built from the base-cleaned train / test frames.
Anything learned from the data (top-K lists, frequencies) is
learned on TRAIN only and then applied to test.

Model selection happens with GroupKFold cross-validation inside
the train frame; test is used once at the end.

A variant has two parts:
    * the changed data frames (columns added / dropped / replaced)
    * options: instructions for the model runner that are not data changes

Usage:
    variants = all_variants()
    tr, te, options = build_variant(
        variants["agent_top20"], train, test, raw_parts
    )

raw_parts = {"train": train_raw, "test": test_raw}
"""

from dataclasses import dataclass, field
from typing import Callable
import numpy as np
import pandas as pd
import cleaning2

MONTH_BUCKETS = {
    "November": "low",
    "December": "low",
    "January": "low",
    "February": "low",
    "March": "low",
    "April": "mid",
    "October": "mid",
    "May": "high",
    "June": "high",
    "July": "high",
    "August": "high",
    "September": "high",
}
WEAK_FEATURES = [
    "ArrivalDateWeekNumber",
    "HasWaitingList",
    "HasParking",
    "HasPrevBookingsNotCanceled",
    "TotalOfSpecialRequests",
]

@dataclass
class Variant:
    name: str
    test: str
    build: Callable
    options: dict = field(default_factory=dict)
    note: str = ""

def per_frame(fn):
    def build(train, test, raw):
        return fn(train), fn(test)
    return build

def drop_cols(cols):
    return per_frame(lambda d: d.drop(columns=cols))

def raw_col(raw_part, df, col):
    s = raw_part.set_index("RowID")[col]
    if not pd.api.types.is_numeric_dtype(s):
        s = s.astype("string").str.strip()
    return df["RowID"].map(s)

def identity(train, test, raw):
    return train.copy(), test.copy()

# ADR = 0 RULES

def zero_rule_mask(df):
    return (
        df["ZeroNights"].eq(1)
        | df["ZeroGuests"].eq(1)
        | df["ReservedRoomType"].eq("P")
        | df["MarketSegment"].eq("Complementary")
    )

def zero_rule_report(train):
    adr_zero = train["ADR"].eq(0)
    rules = {
        "ZeroNights == 1": train["ZeroNights"].eq(1),
        "ZeroGuests == 1": train["ZeroGuests"].eq(1),
        "ReservedRoomType == P": train["ReservedRoomType"].eq("P"),
        "MarketSegment == Complementary": (
            train["MarketSegment"].eq("Complementary")
        ),
        "ANY rule": zero_rule_mask(train),
    }
    rows = []
    for name, m in rules.items():
        n = int(m.sum())
        rows.append({
            "Rule": name,
            "Rows caught": n,
            "% of caught rows with ADR=0": (
                round(float(adr_zero[m].mean() * 100), 1)
                if n else np.nan
            ),
            "ADR=0 rows caught": int((m & adr_zero).sum()),
            "ADR=0 rows total": int(adr_zero.sum()),
        })
    return pd.DataFrame(rows)

# T2. DATE REPRESENTATION
date_year_month_week = drop_cols(["DateIndex"])
date_index_week_only = drop_cols([
    "ArrivalDateYear",
    "ArrivalDateMonth"
])

# T3. AGENT

def agent_topk(k):
    def build(train, test, raw):
        # Learn top K agents from TRAIN only.
        keep = set(
            train["Agent"].value_counts().head(k).index
        )
        def f(d):
            return d.assign(
                Agent=d["Agent"].where(
                    d["Agent"].isin(keep),
                    "Other"
                )
            )
        return f(train), f(test)
    return build

# T5. COUNTRY

def country_top_prt(k=15):
    def build(train, test, raw):
        # Learn top K countries from TRAIN only.
        keep = set(
            train["Country"].value_counts().head(k).index
        )
        def f(d):
            out = d.assign(
                IsPRT=d["Country"].eq("PRT").astype("int64")
            )
            out["Country"] = out["Country"].where(
                out["Country"].isin(keep),
                "Other"
            )
            return out
        return f(train), f(test)
    return build

def country_frequency(train, test, raw):
    freq = train["Country"].value_counts(normalize=True)

    def f(d):
        out = d.assign(
            CountryFreq=d["Country"].map(freq)
            .fillna(0.0)
            .astype(float)
        )
        return out.drop(columns=["Country"])
    return f(train), f(test)

# T6. COMPANY

def company_top(k=5):
    def build(train, test, raw):
        def company(df, part):
            c = raw_col(
                raw[part],
                df,
                "Company"
            ).astype("string")
            return c.mask(c.str.upper().eq("NULL"))
        # Learn top K companies from TRAIN only.
        top = set(
            company(train, "train")
            .dropna()
            .value_counts()
            .head(k)
            .index
        )
        def f(df, part):
            c = company(df, part)
            grp = (
                c.where(c.isin(top), "OtherCompany")
                .mask(c.isna(), "None")
            )
            return df.assign(
                CompanyGroup=grp.astype("string")
            )
        return f(train, "train"), f(test, "test")
    return build

# T7. SEASON

def _add_season(d):
    season = d["ArrivalDateMonth"].map(MONTH_BUCKETS)
    if season.isna().any():
        raise ValueError("Unknown month names found.")
    return d.assign(
        Season=season.astype("string")
    )
season_added = per_frame(_add_season)

# T8. ASSIGNED ROOM TYPE / MISMATCH

def _mismatch(d):
    return (
        d["ReservedRoomType"] != d["AssignedRoomType"]
    ).astype("int64")
assigned_both = per_frame(
    lambda d: d.assign(
        RoomMismatch=_mismatch(d)
    )
)
assigned_none = drop_cols(["AssignedRoomType"])
assigned_mismatch_only = per_frame(
    lambda d: d.assign(
        RoomMismatch=_mismatch(d)
    ).drop(columns=["AssignedRoomType"])
)

# T9. NIGHTS

nights_total_only = drop_cols([
    "StaysInWeekendNights",
    "StaysInWeekNights"
])
nights_capped = per_frame(
    lambda d: d.assign(
        StaysInWeekendNights=d[
            "StaysInWeekendNights"
        ].clip(upper=3),

        StaysInWeekNights=d[
            "StaysInWeekNights"
        ].clip(upper=6),
    )
)

# COMBINED FEATURE BUILDER
# IMPORTANT: This function is OUTSIDE all_variants().

def combine_builders(*builders):
    """
    Apply multiple feature transformations sequentially.

    Each builder receives:
        train DataFrame
        test DataFrame
        raw_parts

    The output of one builder becomes the input
    of the next builder.
    """
    def build(train, test, raw):
        tr = train.copy()
        te = test.copy()
        for builder in builders:
            tr, te = builder(tr, te, raw)
        return tr, te
    return build

# T10. GUESTS

guests_total_only = drop_cols([
    "Adults",
    "Children"
])
guests_has_children = per_frame(
    lambda d: d.assign(
        HasChildren=(d["Children"] > 0).astype("int64")
    )
)

# T11. LEAD TIME TRANSFORMS
lead_sqrt = per_frame(
    lambda d: d.assign(
        LeadTime=np.sqrt(d["LeadTime"])
    )
)
lead_log1p = per_frame(
    lambda d: d.assign(
        LeadTime=np.log1p(d["LeadTime"])
    )
)

# T13. INTERACTIONS

inter_room_month = per_frame(
    lambda d: d.assign(
        RoomMonth=(
            d["ReservedRoomType"]
            + "_"
            + d["ArrivalDateMonth"]
        ).astype("string")
    )
)
inter_room_guests = per_frame(
    lambda d: d.assign(
        RoomGuests=(
            d["ReservedRoomType"]
            + "_"
            + d["TotalGuests"].clip(upper=4).astype(str)
        ).astype("string")
    )
)
# T15. DUPLICATES

def collapse_train(train, test, raw):
    """Test keeps every original row."""

    feature_cols = [
        c for c in train.columns
        if c not in ("GroupID", "ADR", "RowID")
    ]

    g = train.groupby("GroupID", sort=False)

    out = g[feature_cols + ["RowID"]].first()

    out["ADR"] = g["ADR"].mean()

    out["SampleWeight"] = g["ADR"].size()

    return out.reset_index(), test.copy()


# ============================================================
# T16. SANITY CHECK
# ============================================================

def add_back(col):

    def build(train, test, raw):

        def f(df, part):

            return df.assign(
                **{
                    col: raw_col(
                        raw[part],
                        df,
                        col
                    )
                }
            )

        return f(train, "train"), f(test, "test")

    return build


# ============================================================
# REGISTRY
# ============================================================

def all_variants():

    v = []

    def add(name, test, build, options=None, note=""):

        v.append(
            Variant(
                name,
                test,
                build,
                options or {},
                note
            )
        )

    add("base", "reference", identity)

    # --------------------------------------------------------
    # T1. ADR = 0 handling
    # --------------------------------------------------------

    add(
        "zero_rules",
        "T1_zero_handling",
        identity,
        {"zero_rule": True},
        "predict 0 where zero_rule_mask() is True, model elsewhere"
    )

    add(
        "zero_two_stage",
        "T1_zero_handling",
        identity,
        {"two_stage": True},
        "classify zero vs non-zero, then regress on non-zero"
    )

    # --------------------------------------------------------
    # T2. Date representation
    # --------------------------------------------------------

    add(
        "date_year_month_week",
        "T2_date",
        date_year_month_week
    )

    add(
        "date_index_week_only",
        "T2_date",
        date_index_week_only
    )

    # --------------------------------------------------------
    # T3. Agent
    # --------------------------------------------------------

    for k in (10, 20, 30):

        add(
            f"agent_top{k}",
            "T3_agent",
            agent_topk(k)
        )

    add(
        "agent_target_encoding",
        "T3_agent",
        identity,
        {"target_encode": ["Agent"]},
        "in-fold smoothed target encoding"
    )

    add(
        "agent_native_categorical",
        "T3_agent",
        identity,
        {"native_categorical": True},
        "XGBoost native categorical support"
    )

    # --------------------------------------------------------
    # T4. Target transform
    # --------------------------------------------------------

    add(
        "target_log",
        "T4_target",
        identity,
        {"log_target": True},
        "fit on log of positive ADR, score back in original units"
    )

    # --------------------------------------------------------
    # T5. Country
    # --------------------------------------------------------

    add(
        "country_top15_prt",
        "T5_country",
        country_top_prt(15)
    )

    add(
        "country_frequency",
        "T5_country",
        country_frequency
    )

    # --------------------------------------------------------
    # T6. Company
    # --------------------------------------------------------

    add(
        "company_top5",
        "T6_company",
        company_top(5)
    )

    # ========================================================
    # C1. COMBINED EXPERIMENTS
    # ========================================================

    # C1: Agent Top 20 + Nights Capped

    add(
        "combo_agent20_nights",
        "C1_combinations",
        combine_builders(
            agent_topk(20),
            nights_capped
        )
    )

    # C2: Agent Top 20 + Company Top 5

    add(
        "combo_agent20_company",
        "C1_combinations",
        combine_builders(
            agent_topk(20),
            company_top(5)
        )
    )

    # C3: Agent Top 20 + Country Top 15

    add(
        "combo_agent20_country",
        "C1_combinations",
        combine_builders(
            agent_topk(20),
            country_top_prt(15)
        )
    )

    # C4: Agent Top 20 + Nights Capped + Company Top 5

    add(
        "combo_agent20_nights_company",
        "C1_combinations",
        combine_builders(
            agent_topk(20),
            nights_capped,
            company_top(5)
        )
    )

    # C5: Agent Top 20 + Nights Capped + Country Top 15

    add(
        "combo_agent20_nights_country",
        "C1_combinations",
        combine_builders(
            agent_topk(20),
            nights_capped,
            country_top_prt(15)
        )
    )

    # C6: Agent Top 20 + Company Top 5 + Country Top 15

    add(
        "combo_agent20_company_country",
        "C1_combinations",
        combine_builders(
            agent_topk(20),
            company_top(5),
            country_top_prt(15)
        )
    )

    # C7: All four transformations

    add(
        "combo_all_four",
        "C1_combinations",
        combine_builders(
            agent_topk(20),
            nights_capped,
            company_top(5),
            country_top_prt(15)
        )
    )

    # --------------------------------------------------------
    # T7. Season
    # --------------------------------------------------------

    add(
        "season_added",
        "T7_season",
        season_added
    )

    # --------------------------------------------------------
    # T8. Assigned room / mismatch
    # --------------------------------------------------------

    add(
        "assigned_both",
        "T8_assigned_room",
        assigned_both
    )

    add(
        "assigned_none",
        "T8_assigned_room",
        assigned_none
    )

    add(
        "assigned_mismatch_only",
        "T8_assigned_room",
        assigned_mismatch_only
    )

    # --------------------------------------------------------
    # T9. Nights
    # --------------------------------------------------------

    add(
        "nights_total_only",
        "T9_nights",
        nights_total_only
    )

    add(
        "nights_capped",
        "T9_nights",
        nights_capped
    )

    # --------------------------------------------------------
    # T10. Guests
    # --------------------------------------------------------

    add(
        "guests_total_only",
        "T10_guests",
        guests_total_only
    )

    add(
        "guests_has_children",
        "T10_guests",
        guests_has_children
    )

    # --------------------------------------------------------
    # T11. Lead time
    # --------------------------------------------------------

    add(
        "lead_sqrt",
        "T11_leadtime",
        lead_sqrt,
        note="linear / MLP only"
    )

    add(
        "lead_log1p",
        "T11_leadtime",
        lead_log1p,
        note="linear / MLP only"
    )

    # --------------------------------------------------------
    # T12. Weak features
    # --------------------------------------------------------

    for c in WEAK_FEATURES:

        add(
            f"drop_{c}",
            "T12_weak_features",
            drop_cols([c])
        )

    add(
        "drop_weak_all",
        "T12_weak_features",
        drop_cols(WEAK_FEATURES)
    )

    # --------------------------------------------------------
    # T13. Interactions
    # --------------------------------------------------------

    add(
        "inter_room_month",
        "T13_interactions",
        inter_room_month,
        note="linear only"
    )

    add(
        "inter_room_guests",
        "T13_interactions",
        inter_room_guests,
        note="linear only"
    )

    # --------------------------------------------------------
    # T14. Scaling
    # --------------------------------------------------------

    add(
        "no_scaling",
        "T14_scaling",
        identity,
        {"scale": False},
        "linear / MLP / KNN / SVR only"
    )

    # --------------------------------------------------------
    # T15. Duplicates
    # --------------------------------------------------------

    add(
        "duplicates_weighted",
        "T15_duplicates",
        collapse_train,
        {"use_weights": True}
    )

    # --------------------------------------------------------
    # T16. Sanity check
    # --------------------------------------------------------

    add(
        "sanity_add_IsCanceled",
        "T16_sanity",
        add_back("IsCanceled")
    )

    add(
        "sanity_add_ReservationStatus",
        "T16_sanity",
        add_back("ReservationStatus")
    )

    return {
        x.name: x
        for x in v
    }


# ============================================================
# BUILD VARIANT
# ============================================================

def build_variant(variant, train, test, raw_parts):
    """Return (train, test, options). Inputs are never modified."""

    tr, te = variant.build(
        train,
        test,
        raw_parts
    )

    return tr, te, dict(variant.options)


# ============================================================
# SUMMARY / CHECKS
# ============================================================

def summarize(train, test, raw_parts):
    """One row per variant: what was added / dropped compared with base."""

    base_cols = set(train.columns)

    rows = []

    for name, var in all_variants().items():

        tr, te, opts = build_variant(
            var,
            train,
            test,
            raw_parts
        )

        same_cols = (
            set(te.columns)
            == (set(tr.columns) - {"SampleWeight"})
        )

        problems = []

        if not same_cols:
            problems.append("train/test columns differ")

        for part, d in (
            ("train", tr),
            ("test", te)
        ):

            na = d.isna().sum()
            na = na[na > 0]

            if len(na):
                problems.append(
                    f"{part} missing: {na.to_dict()}"
                )

        rows.append({
            "Variant": name,
            "Test": var.test,
            "Train rows": len(tr),
            "Added": sorted(set(tr.columns) - base_cols),
            "Dropped": sorted(base_cols - set(tr.columns)),
            "Options": opts or "",
            "Problems": problems or "None",
        })

    return pd.DataFrame(rows)


# ============================================================
# MAIN: BUILD, CHECK, AND SAVE ALL VARIANTS
# ============================================================

if __name__ == "__main__":

    pd.set_option("display.max_colwidth", 80)
    pd.set_option("display.width", 250)

    # --------------------------------------------------------
    # Output folder
    # --------------------------------------------------------

    OUT_DIR = cleaning2.OUT_DIR
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. Load data and perform the same train/test split
    # --------------------------------------------------------

    raw = cleaning2.add_group_id(
        cleaning2.load_raw(cleaning2.DATA_PATH)
    )

    train_raw, test_raw = cleaning2.group_train_test_split(raw)

    train, test, params, _ = cleaning2.build_base(
        train_raw,
        test_raw
    )

    raw_parts = {
        "train": train_raw,
        "test": test_raw
    }

    print("Base training shape:", train.shape)
    print("Base testing shape:", test.shape)

    # --------------------------------------------------------
    # 2. Report ADR = 0 rules
    # --------------------------------------------------------

    print("\nADR = 0 rules on TRAIN:")

    print(
        zero_rule_report(train).to_string(index=False)
    )

    # --------------------------------------------------------
    # 3. Build and save every variant
    # --------------------------------------------------------

    variants = all_variants()

    overview = []
    saved_options = {}

    for name, variant in variants.items():

        print(f"\nBuilding variant: {name}")

        # Build variant
        tr, te, options = build_variant(
            variant,
            train,
            test,
            raw_parts
        )

        # Check train/test columns
        expected_test_cols = set(tr.columns) - {"SampleWeight"}

        if set(te.columns) != expected_test_cols:

            raise ValueError(
                f"{name}: Training and testing columns do not match."
            )

        # Check missing values
        if tr.isna().sum().sum() > 0:

            raise ValueError(
                f"{name}: Missing values found in training data."
            )

        if te.isna().sum().sum() > 0:

            raise ValueError(
                f"{name}: Missing values found in testing data."
            )

        # ----------------------------------------------------
        # Save training and testing files
        # ----------------------------------------------------

        train_path = OUT_DIR / f"{name}_train.csv"
        test_path = OUT_DIR / f"{name}_test.csv"

        tr.to_csv(
            train_path,
            index=False
        )

        te.to_csv(
            test_path,
            index=False
        )

        # Save model-level instructions
        saved_options[name] = {
            "options": options,
            "test_group": variant.test,
            "note": variant.note
        }

        # Record overview
        overview.append({
            "Variant": name,
            "Train rows": len(tr),
            "Test rows": len(te),
            "Train columns": len(tr.columns),
            "Test columns": len(te.columns),
            "Options": str(options),
            "Train file": train_path.name,
            "Test file": test_path.name
        })

        print(f"Saved: {train_path.name}")
        print(f"Saved: {test_path.name}")

    # --------------------------------------------------------
    # 4. Save overview and options
    # --------------------------------------------------------

    overview_df = pd.DataFrame(overview)

    overview_df.to_csv(
        OUT_DIR / "variants_overview.csv",
        index=False
    )

    import json

    with open(
        OUT_DIR / "variant_options.json",
        "w"
    ) as f:

        json.dump(
            saved_options,
            f,
            indent=4
        )

    print("\n" + "=" * 70)
    print("ALL VARIANTS SAVED SUCCESSFULLY")
    print("=" * 70)
    print(
        overview_df.to_string(index=False)
    )
    print(f"\nTotal variants: {len(variants)}")
    print(f"Output folder: {OUT_DIR}")