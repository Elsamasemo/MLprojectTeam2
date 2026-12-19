import json
from dataclasses import dataclass, field #for shortcut classes without constructor
from typing import Callable
import numpy as np
import pandas as pd
import cleaning

MONTH_BUCKETS = {
    "November": "low", "December": "low", "January": "low", "February": "low",
    "March": "low", "April": "mid", "October": "mid", "May": "high",
    "June": "high", "July": "high", "August": "high", "September": "high",
}
WEAK_FEATURES = ["HasWaitingList", "HasParking", "HasPrevBookingsNotCanceled"]
LEAD_BINS = [-1, 7, 30, 90, 180, np.inf]
LEAD_LABELS = ["0-7", "8-30", "31-90", "91-180", "180+"]
MIN_COMBO = 30
COMBOS = {
    "combo_agent30_country20": ["agent_top30", "country_top20"],
    "combo_agent30_segcust": ["agent_top30", "inter_segment_customer"],
    "combo_agent30_country20_segcust": ["agent_top30", "country_top20", "inter_segment_customer"],
    "combo_agent30_country20_segcust_season": ["agent_top30", "country_top20", "inter_segment_customer", "season_added"],
    "combo_agent30_country20_segcust_noassigned": ["agent_top30", "country_top20", "inter_segment_customer", "assigned_none"],
    "combo_best_all": ["agent_top30", "country_top20", "inter_segment_customer", "season_added", "assigned_none"],
     # best variants from the neural network run
    "combo_top3": ["zero_two_stage", "country_top10", "nights_total_only"],
    "combo_top5": ["zero_two_stage", "country_top10", "nights_total_only",
                   "guests_total_only", "inter_room_segment"],
    "combo_top10": ["zero_two_stage", "country_top10", "nights_total_only",
                    "guests_total_only", "inter_room_segment", "dayofmonth_keep",
                    "requests_flag", "date_index_month", "drop_HasWaitingList",
                    "assigned_none"],
    # Country Top 10 combinations
    "combo_country10_company5": [
        "country_top10",
        "company_top5",
    ],

    "combo_country10_segment_month": [
        "country_top10",
        "inter_segment_month",
    ],

    "combo_country10_segment_customer": [
        "country_top10",
        "inter_segment_customer",
    ],

    "combo_country10_assigned": [
        "country_top10",
        "assigned_both",
    ],

    "combo_country10_season": [
        "country_top10",
        "season_added",
    ],

    "combo_country10_company5_segment_month": [
        "country_top10",
        "company_top5",
        "inter_segment_month",
    ],

    "combo_country10_company5_segment_customer": [
        "country_top10",
        "company_top5",
        "inter_segment_customer",
    ],

    "combo_country10_assigned_segment_month": [
        "country_top10",
        "assigned_both",
        "inter_segment_month",
    ],

    "combo_country10_season_segment_month": [
        "country_top10",
        "season_added",
        "inter_segment_month",
    ],

    "combo_country10_company5_assigned_segment_month": [
        "country_top10",
        "company_top5",
        "assigned_both",
        "inter_segment_month",
    ],

    # Country Frequency combinations
    "combo_freq_company5": [
        "country_frequency",
        "company_top5",
    ],

    "combo_freq_segment_month": [
        "country_frequency",
        "inter_segment_month",
    ],

    "combo_freq_assigned": [
        "country_frequency",
        "assigned_both",
    ],

    "combo_freq_company5_segment_month": [
        "country_frequency",
        "company_top5",
        "inter_segment_month",
    ],
}

@dataclass #instead of constructor
class Variant:
    name: str
    test: str #experiment category
    build: Callable #function to be applicable
    options: dict = field(default_factory=dict) #create fresh empty dict for extra settings(weights, log, zero rule,...)
    #dict not {} to create new for each object
    note: str = ""

def per_frame(fn):#wrapper func to exec another
    def build(train, test, raw):
        return fn(train), fn(test)
    return build

def per_frame_raw(fn):
    def build(train, test, raw):
        return fn(train, raw["train"]), fn(test, raw["test"])
    return build

def drop_cols(cols):
    return per_frame(lambda d: d.drop(columns=cols))

#We only retrieve values for existing rows not the whole col
def raw_col(raw_part, df, col): #get col by rowID from raw
    s = raw_part.set_index("RowID")[col]
    if not pd.api.types.is_numeric_dtype(s):
        s = s.astype("string").str.strip()
    return df["RowID"].map(s)

def identity(train, test, raw):
    return train.copy(), test.copy()

def combine_builders(*builders): #to combine any numbers of variants
    def build(train, test, raw):
        tr, te = train.copy(), test.copy()
        for builder in builders:
            tr, te = builder(tr, te, raw)
        return tr, te
    return build

def add_back(col): #go back to df r get the col and put it in d
    return per_frame_raw(lambda d, r: d.assign(**{col: raw_col(r, d, col)}))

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
        "MarketSegment == Complementary": train["MarketSegment"].eq("Complementary"),
        "ANY rule": zero_rule_mask(train),
    }
    rows = []
    for name, m in rules.items():
        n = int(m.sum())
        rows.append({
            "Rule": name,
            "Rows caught": n,
            "% caught with ADR=0": round(float(adr_zero[m].mean() * 100), 1) if n else np.nan, #mean works cause the values are binary
            "ADR=0 rows caught": int((m & adr_zero).sum()),
            "ADR=0 rows total": int(adr_zero.sum()),
        })
    return pd.DataFrame(rows)

def agent_topk(k):
    def build(train, test, raw):
        keep = set(train["Agent"].value_counts().head(k).index) #get freq and select top k(head) id, set
        def f(d):
            return d.assign(Agent=d["Agent"].where(d["Agent"].isin(keep), "Other")) #if non topk -> other, it returns new df not modifying
        return f(train), f(test)
    return build

def country_topk(k):
    def build(train, test, raw):
        keep = set(train["Country"].value_counts().head(k).index)
        def f(d):
            return d.assign(Country=d["Country"].where(d["Country"].isin(keep), "oth"))
        return f(train), f(test)
    return build

def country_min_freq(n):
    def build(train, test, raw):
        counts = train["Country"].value_counts()
        keep = set(counts[counts >= n].index)
        def f(d):
            return d.assign(Country=d["Country"].where(d["Country"].isin(keep), "oth"))
        return f(train), f(test)
    return build

def country_frequency(train, test, raw):#freq encoding for country
    freq = train["Country"].value_counts(normalize=True)#count/total
    def f(d):
        out = d.assign(CountryFreq=d["Country"].map(freq).fillna(0.0).astype(float))
        return out.drop(columns=["Country"])
    return f(train), f(test)

def company_top(k):
    def build(train, test, raw):
        def company(df, part):#part=train or test
            c = raw_col(raw[part], df, "Company").astype("string") #get original
            return c.mask(c.str.upper().eq("NULL"))
        top = set(company(train, "train").dropna().value_counts().head(k).index)
        def f(df, part):
            c = company(df, part)
            grp = c.where(c.isin(top), "OtherCompany").mask(c.isna(), "No Company")
            #not top->other, null->no
            return df.assign(CompanyGroup=grp.astype("string"))
        return f(train, "train"), f(test, "test")
    return build

def raw_numeric(col, flag, keep_flag):#like add_back but can drop original col
    def f(d, r):
        out = d.assign(**{col: raw_col(r, d, col)})
        return out if keep_flag else out.drop(columns=[flag])
    return per_frame_raw(f)

prevcancel_uncapped = per_frame_raw(
    lambda d, r: d.assign(PreviousCancellations=raw_col(r, d, "PreviousCancellations"))
)
prevcancel_flag = per_frame(
    lambda d: d.assign(
        HasPreviousCancellations=(d["PreviousCancellations"] > 0).astype("int64")
    ).drop(columns=["PreviousCancellations"])
)
requests_uncapped = per_frame_raw(
    lambda d, r: d.assign(TotalOfSpecialRequests=raw_col(r, d, "TotalOfSpecialRequests"))
)
requests_flag = per_frame(
    lambda d: d.assign(
        HasSpecialRequests=(d["TotalOfSpecialRequests"] > 0).astype("int64")
    ).drop(columns=["TotalOfSpecialRequests"])
)
bookingchanges_raw = add_back("BookingChanges")
bookingchanges_cap3 = per_frame_raw(
    lambda d, r: d.assign(BookingChanges=raw_col(r, d, "BookingChanges").clip(upper=3))
)
bookingchanges_flag = per_frame_raw(
    lambda d, r: d.assign(
        HasBookingChanges=(raw_col(r, d, "BookingChanges") > 0).astype("int64")
    )
)
dayofmonth_keep = add_back("ArrivalDateDayOfMonth")

def _add_dow(d, r):
    day = raw_col(r, d, "ArrivalDateDayOfMonth").astype("int64")
    month = d["ArrivalDateMonth"].map(cleaning.MONTHS).astype("int64")
    date = pd.to_datetime(dict(year=d["ArrivalDateYear"], month=month, day=day))
    return d.assign(ArrivalDOW=date.dt.day_of_week.astype(str).astype("string"))

dow_added = per_frame_raw(_add_dow)

def _add_season(d):
    season = d["ArrivalDateMonth"].map(MONTH_BUCKETS)
    if season.isna().any():
        raise ValueError("Unknown month names found.")
    return d.assign(Season=season.astype("string"))

season_added = per_frame(_add_season)

date_index_only = drop_cols(["ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber"])
date_year_month = drop_cols(["DateIndex", "ArrivalDateWeekNumber"])
date_year_week = drop_cols(["DateIndex", "ArrivalDateMonth"])
date_index_month = drop_cols(["ArrivalDateYear", "ArrivalDateWeekNumber"])

def _mismatch(d):
    return (d["ReservedRoomType"] != d["AssignedRoomType"]).astype("int64")

assigned_both = per_frame(lambda d: d.assign(RoomMismatch=_mismatch(d)))
assigned_none = drop_cols(["AssignedRoomType"])
assigned_mismatch_only = per_frame(
    lambda d: d.assign(RoomMismatch=_mismatch(d)).drop(columns=["AssignedRoomType"])
)
reserved_dropped = drop_cols(["ReservedRoomType"])

nights_total_only = drop_cols(["StaysInWeekendNights", "StaysInWeekNights"])
nights_parts_only = drop_cols(["TotalNights"])
nights_capped = per_frame(
    lambda d: d.assign(
        StaysInWeekendNights=d["StaysInWeekendNights"].clip(upper=3),
        StaysInWeekNights=d["StaysInWeekNights"].clip(upper=6),
    )
)

guests_total_only = drop_cols(["Adults", "Children"])
guests_no_total = drop_cols(["TotalGuests"])
guests_has_children = per_frame(
    lambda d: d.assign(HasChildren=(d["Children"] > 0).astype("int64"))
)


def _guests_with_babies(d, r):
    babies = raw_col(r, d, "Babies").clip(upper=2)
    total = d["Adults"] + d["Children"] + babies
    return d.assign(TotalGuests=total, ZeroGuests=(total == 0).astype("int64"))

guests_with_babies = per_frame_raw(_guests_with_babies)

lead_sqrt = per_frame(lambda d: d.assign(LeadTime=np.sqrt(d["LeadTime"])))
lead_log1p = per_frame(lambda d: d.assign(LeadTime=np.log1p(d["LeadTime"])))
lead_log1p_added = per_frame(lambda d: d.assign(LeadTimeLog=np.log1p(d["LeadTime"])))

def interaction(name, make):
    def build(train, test, raw):
        counts = make(train).value_counts()
        keep = set(counts[counts >= MIN_COMBO].index)
        def f(d):
            k = make(d)
            return d.assign(**{name: k.where(k.isin(keep), "Other").astype("string")})
        return f(train), f(test)
    return build

def _lead_bin(d): #convert numeric leadTime to catigorical
    return pd.cut(d["LeadTime"], LEAD_BINS, labels=LEAD_LABELS).astype(str)

inter_segment_month = interaction("SegmentMonth", lambda d: d["MarketSegment"] + "_" + d["ArrivalDateMonth"])
inter_segment_leadbin = interaction("SegmentLeadBin", lambda d: d["MarketSegment"] + "_" + _lead_bin(d))
inter_room_month = interaction("RoomMonth", lambda d: d["ReservedRoomType"] + "_" + d["ArrivalDateMonth"])
inter_room_segment = interaction("RoomSegment", lambda d: d["ReservedRoomType"] + "_" + d["MarketSegment"])
inter_room_guests = interaction("RoomGuests",lambda d: d["ReservedRoomType"] + "_" + d["TotalGuests"].clip(upper=4).astype(str),)
inter_room_nights = interaction("RoomNights",lambda d: d["ReservedRoomType"] + "_" + d["TotalNights"].clip(upper=7).astype(str),)
inter_segment_customer = interaction("SegmentCustomer", lambda d: d["MarketSegment"] + "_" + d["CustomerType"])
inter_deposit_customer = interaction("DepositCustomer", lambda d: d["DepositType"] + "_" + d["CustomerType"])

def all_variants():
    v = []
    def add(name, test, build, options=None, note=""):
        v.append(Variant(name, test, build, options or {}, note))

    add("base", "reference", identity)

    add("zero_rules", "T1_zero_handling", identity, {"zero_rule": True},
        "predict 0 where zero_rule_mask() is True, model elsewhere")
    add("zero_two_stage", "T1_zero_handling", identity, {"two_stage": True},
        "classify zero vs non-zero, then regress on non-zero")

    add("dayofmonth_keep", "T2_keep_drop", dayofmonth_keep)
    add("guests_with_babies", "T2_keep_drop", guests_with_babies)
    add("bookingchanges_raw", "T2_keep_drop", bookingchanges_raw)
    add("bookingchanges_cap3", "T2_keep_drop", bookingchanges_cap3)
    add("bookingchanges_flag", "T2_keep_drop", bookingchanges_flag)
    add("dow_added", "T2_keep_drop", dow_added)
    add("drop_IsRepeatedGuest", "T2_keep_drop", drop_cols(["IsRepeatedGuest"]))

    add("date_index_only", "T3_date", date_index_only)
    add("date_year_month", "T3_date", date_year_month)
    add("date_year_week", "T3_date", date_year_week)
    add("date_index_month", "T3_date", date_index_month)
    add("season_added", "T3_date", season_added)

    for k in (10, 20, 30, 40, 50):
        add(f"agent_top{k}", "T4_agent", agent_topk(k))
    add("agent_target_encoding", "T4_agent", identity,
        {"target_encode": ["Agent"]}, "in-fold smoothed target encoding")
    add("agent_native_categorical", "T4_agent", identity,
        {"native_categorical": True}, "native categorical support")

    add("country_top10", "T5_country", country_topk(10))
    add("country_top20", "T5_country", country_topk(20))
    add("country_min100", "T5_country", country_min_freq(100))
    add("country_min1000", "T5_country", country_min_freq(1000))
    add("country_frequency", "T5_country", country_frequency)

    add("company_top5", "T6_company", company_top(5))
    add("company_top10", "T6_company", company_top(10))

    add("assigned_both", "T7_room", assigned_both)
    add("assigned_none", "T7_room", assigned_none)
    add("assigned_mismatch_only", "T7_room", assigned_mismatch_only)
    add("reserved_dropped", "T7_room", reserved_dropped)

    add("nights_total_only", "T8_nights", nights_total_only)
    add("nights_parts_only", "T8_nights", nights_parts_only)
    add("nights_capped", "T8_nights", nights_capped)

    add("guests_total_only", "T9_guests", guests_total_only)
    add("guests_no_total", "T9_guests", guests_no_total)
    add("guests_has_children", "T9_guests", guests_has_children)

    add("waitlist_raw", "T10_counts", raw_numeric("DaysInWaitingList", "HasWaitingList", False))
    add("waitlist_both", "T10_counts", raw_numeric("DaysInWaitingList", "HasWaitingList", True))
    add("prevnotcanceled_raw", "T10_counts",
        raw_numeric("PreviousBookingsNotCanceled", "HasPrevBookingsNotCanceled", False))
    add("prevnotcanceled_both", "T10_counts",
        raw_numeric("PreviousBookingsNotCanceled", "HasPrevBookingsNotCanceled", True))
    add("parking_raw", "T10_counts", raw_numeric("RequiredCarParkingSpaces", "HasParking", False))
    add("parking_both", "T10_counts", raw_numeric("RequiredCarParkingSpaces", "HasParking", True))
    add("prevcancel_uncapped", "T10_counts", prevcancel_uncapped)
    add("prevcancel_flag", "T10_counts", prevcancel_flag)
    add("requests_uncapped", "T10_counts", requests_uncapped)
    add("requests_flag", "T10_counts", requests_flag)

    for c in WEAK_FEATURES:
        add(f"drop_{c}", "T11_weak_features", drop_cols([c]))
    add("drop_weak_all", "T11_weak_features", drop_cols(WEAK_FEATURES))

    add("lead_sqrt", "T12_transforms", lead_sqrt, note="mainly for non-tree models")
    add("lead_log1p", "T12_transforms", lead_log1p, note="mainly for non-tree models")
    add("lead_log1p_added", "T12_transforms", lead_log1p_added)
    add("target_log", "T12_transforms", identity, {"log_target": True},
        "fit on log1p(ADR), expm1 before scoring")

    add("inter_segment_month", "T13_interactions", inter_segment_month)
    add("inter_segment_leadbin", "T13_interactions", inter_segment_leadbin)
    add("inter_room_month", "T13_interactions", inter_room_month)
    add("inter_room_segment", "T13_interactions", inter_room_segment)
    add("inter_room_guests", "T13_interactions", inter_room_guests)
    add("inter_room_nights", "T13_interactions", inter_room_nights)
    add("inter_segment_customer", "T13_interactions", inter_segment_customer)
    add("inter_deposit_customer", "T13_interactions", inter_deposit_customer)

    add("sanity_add_IsCanceled", "T15_sanity", add_back("IsCanceled"))
    add("sanity_add_ReservationStatus", "T15_sanity", add_back("ReservationStatus"))

    #connect variants to combos
    index = {x.name: x for x in v} #dict:each variant name with its object
    for cname, parts in COMBOS.items(): #name of combo, parts of it
        missing = [p for p in parts if p not in index]
        if missing: #prevents from creating combination using variant doesn't exist
            raise ValueError(f"{cname}: unknown variants {missing}")
        options = {}
        for p in parts:
            options.update(index[p].options) #collect all options from diff variants to apply
        index[cname] = Variant(
            cname,
            "C_combinations", #unpack diff variants to apply them seq with build
            combine_builders(*[index[p].build for p in parts]),
            options,
            " + ".join(parts),
        )
    return index

def build_variant(variant, train, test, raw_parts):
    tr, te = variant.build(train, test, raw_parts)
    return tr, te, dict(variant.options)

def check_variant(name, tr, te):
    if set(tr.columns) != set(te.columns):
        raise ValueError(f"{name}: train and test columns do not match.")
    if tr.isna().sum().sum() > 0:#for each row in col foe all col
        raise ValueError(f"{name}: missing values in train.")
    if te.isna().sum().sum() > 0:
        raise ValueError(f"{name}: missing values in test.")

if __name__ == "__main__":
    pd.set_option("display.max_colwidth", 80)
    pd.set_option("display.width", 250)

    out_dir = cleaning.OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = cleaning.add_group_id(cleaning.load_raw(cleaning.DATA_PATH))
    train_raw, test_raw = cleaning.group_train_test_split(raw)
    train, test, params, _ = cleaning.build_base(train_raw, test_raw)
    raw_parts = {"train": train_raw, "test": test_raw}

    print("Base train:", train.shape)
    print("Base test:", test.shape)
    print("\nADR = 0 rules on train:")
    print(zero_rule_report(train).to_string(index=False))

    base_cols = set(train.columns)
    variants = all_variants()
    overview = []
    saved_options = {}

    for name, variant in variants.items():
        tr, te, options = build_variant(variant, train, test, raw_parts)
        check_variant(name, tr, te)

        tr.to_csv(out_dir / f"{name}_train.csv", index=False)
        te.to_csv(out_dir / f"{name}_test.csv", index=False)

        saved_options[name] = {
            "options": options,
            "test_group": variant.test,
            "note": variant.note,
        }
        overview.append({
            "Variant": name,
            "Group": variant.test,
            "Train rows": len(tr),
            "Test rows": len(te),
            "Columns": len(tr.columns),
            "Added": sorted(set(tr.columns) - base_cols),
            "Dropped": sorted(base_cols - set(tr.columns)),
            "Options": str(options),
        })
        print(f"Saved {name}")

    overview_df = pd.DataFrame(overview)
    overview_df.to_csv(out_dir / "variants_overview.csv", index=False)
    with open(out_dir / "variant_options.json", "w") as f:
        json.dump(saved_options, f, indent=4)

    print("\n" + overview_df.to_string(index=False))
    print(f"\nTotal variants: {len(variants)}")
    print("Output folder:", out_dir)